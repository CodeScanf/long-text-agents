# AFAC2026 赛题四 · 系统优化计划 v1.0

> 目标：从 69.4 分 → 86+ 分（超越当前第一名）
> 评分公式：`FinalScore = 100 × Accuracy × (0.7 + 0.3 × TokenScore)`
> TokenScore = `max(0, min(1, (5,000,000 - TotalTokens) / 5,000,000))`
> 当前基线：v7（69.4分, 1,021K Tokens, 0空答案）

---

## 目录

1. [现状分析](#1-现状分析)
2. [七大优化方向](#2-七大优化方向)
3. [详细实施方案](#3-详细实施方案)
4. [预计收益](#4-预计收益)
5. [执行路线图](#5-执行路线图)
6. [代码中已发现的直接问题](#6-代码中已发现的直接问题)
7. [参考资源](#7-参考资源)

---

## 1. 现状分析

### 1.1 分数拆解

| 指标 | 当前值 (v7) | 第一名目标 | 差距 |
|------|:----------:|:----------:|:----:|
| 总分 | 69.4 | 86 | +16.6 |
| Token总量 | 1,021,000 | 约1,000K-1,500K | 相近 |
| TokenScore | 0.7958 | 0.7-0.8 | 相近 |
| **隐形准确率** | **~73.9% (148/200)** | **~91-94% (182-188/200)** | **+34-40题** |

### 1.2 当前策略回顾

| 版本 | 分数 | Token | 策略 | 说明 |
|------|:----:|-------|------|------|
| v2 | ~61 | 1,763K | top_k=20, max_tokens=2048 | 大量截断(14题) |
| v5 | 64.8 | 1,013K | 保守策略(错选>漏选) | 2空答案 |
| **v7** | **69.4** | **1,021K** | 中性策略+逐选项判断 | **0空答案,0截断** |

### 1.3 核心结论

在相同 Token 预算下，需要多作对约 35 道题。这不是靠调整一两个参数能实现的，需要系统性优化检索、推理、记忆三大核心环节。

---

## 2. 七大优化方向

### 方向一：检索质量提升（最大杠杆）

当前检索系统使用 BM25，有以下可优化点：

| 问题 | 影响 | 方案 |
|------|------|------|
| ngram_range [2,4] 对长金融术语匹配差 | 漏召回关键段落 | 调为 [2,6] |
| 题干直接做 BM25 query，无查询扩展 | 遗漏近义词/同义词证据 | Qwen 查询改写 |
| 两轮检索后无自适应扩召 | 复杂题 recall 不足 | 多轮递进检索 |
| B组领域识别只检查题干 | B组领域识别不准 | 连选项一起扫描 |
| 表格 chunk 格式丢失结构 | 跨表对比困难 | 保留表头+行完整结构 |

### 方向二：推理质量提升

| 问题 | 影响 | 方案 |
|------|------|------|
| `per_option_judge` 未启用（配置false） | 干扰项误导整体推理 | 启用并压缩每选项证据量 |
| prompt 限制 "500字以内" | 复杂计算/推理空间不够 | 去掉字数限制 |
| 计算题提示 "先输出答案再计算" | 逻辑颠倒导致错误 | 改为先推理计算再输出答案 |
| 无自一致性 | 单次推理随机性不可控 | 困难题 3 次采样投票 |
| 所有题用同一 prompt 模板 | 不同类型题最优策略不同 | 按题型类别设计专属 prompt |

### 方向三：跨题记忆复用

| 问题 | 影响 | 方案 |
|------|------|------|
| `memory_manager.get_context_for_question()` 从未被调用 | 跨题知识完全没利用 | 在处理新题时注入相关记忆 |
| 同文档被反复检索 | Token浪费 | 缓存每份文档的关键事实摘要 |
| 高置信度事实（如产品免赔额）不共享 | 重复推理 | 事实缓存池 + 自动注入上下文 |

### 方向四：模型优化

| 问题 | 影响 | 方案 |
|------|------|------|
| 所有题都用 `qwen-plus` | 难题能力不足 | 简单题用 plus，困难题用 max |
| `enable_thinking` 关闭 | 复杂推理缺乏中间步骤 | 对计算题和多选题开启 |
| 没有难度分级 | Token 分配无差异 | 按题型/doc数量/选项复杂度动态分配 |

### 方向五：预处理优化

| 问题 | 影响 | 方案 |
|------|------|------|
| MinerU 表格提取可能有精度问题 | 数字/报表类题目错 | 检查关键财报并重提取 |
| 377份 HTML 本地解析质量 | 条款编号/层级丢失 | 抽样验证 regulatory 领域质量 |

### 方向六：Token 分配优化

| 问题 | 影响 | 方案 |
|------|------|------|
| 所有题 uniform `top_k=10` | 简单题浪费、难题不够 | 动态 evidence 分配 |
| `compression_threshold: 0.8` 太高 | 压缩几乎不触发 | 调回 0.5 做安全网 |

### 方向七：答案验证链

| 问题 | 影响 | 方案 |
|------|------|------|
| 一锤子买卖，首轮答案不验证 | 错误答案无法挽回 | 生成答案后反向检索验证 |
| 无答案置信度打分 | 双选题易错判 | 置信度阈值 + 回退机制 |

---

## 3. 详细实施方案

### 3.1 🔴 第一优先级（代码已有基础，1天内完成）

#### P1-1: 启用 per_option_judge 模式

**文件**: `config/config.yaml`

```yaml
agent:
  reasoning:
    per_option_judge: true       # false → true
```

**文件**: `src/agent/agent.py` 中 `_answer_per_option()` 方法

当前 `max_evidence_tokens=20000` → 改为 `8000` 控制 Token 增长：
```python
opt_evidence = self.context_manager.fit_evidence_to_window(
    opt_evidence, max_evidence_tokens=8000  # 20000 → 8000
)
```

每选项 `max_tokens=1024` 已合理，保持。

**Token估算**：逐选项模式增加约 3-4 倍 evidence 量，但每选项 evidence 从 20000 缩减到 8000 后，每选项约需 1000-2000 token，100 题 A 组约增加 400K-800K tokens。配合 B 组共约 +1.2M tokens。

**风险**：Token 可能涨到 2.2M → TokenScore = 0.56 → 权重系数从 0.938 降到 0.868。需要在精度提升和 Token 消耗间平衡。

---

#### P1-2: 去掉 500 字推理限制

**文件**: `src/agent/reasoning/chain_of_thought.py`，第 33 行

```python
# 当前
"- 推理要简洁，篇幅控制在 500 字以内，避免冗长计算过程"

# 改为
"- 推理要清晰完整，每个选项必须引用具体证据（数字、条款、日期）"
```

同时调整 `COT_USER_TEMPLATE` 中的相关措辞。

---

#### P1-3: 修复计算题 prompt 逻辑颠倒

**文件**: `src/agent/reasoning/calculator.py`

第 41-42 行：
```python
# 当前
"4. 先输出 FINAL_ANSWER，再简要列计算过程"

# 改为
"4. 先简要列出每选项的计算过程，最后输出 FINAL_ANSWER"
```

第 55-56 行：
```python
# 当前
"⚠️ 先输出 FINAL_ANSWER，再简要列出计算过程（控制在300字内）"

# 改为
"⚠️ 先逐选项列出计算推理过程，再输出 FINAL_ANSWER"
```

---

#### P1-4: 调大 ngram_range

**文件**: `config/config.yaml`

```yaml
retrieval:
  keyword_index:
    ngram_range: [2, 6]    # [2,4] → [2,6]
```

改完后需**重新构建索引**：`python -m src.indexing.build_index`

**注意**：ngram 从 4 提升到 6 会使 BM25 tokenized_chunks 大小增加约 50%，但 BM25 的索引时间只建一次，不影响推理速度。

---

#### P1-5: 让记忆系统真正工作

**文件**: `src/agent/agent.py`

当前情况：
- `memory_manager.add_evidence()` 被调用（存数据）
- `memory_manager.add_reasoning()` 被调用（存数据）
- `memory_manager.get_context_for_question()` **从未被调用**（读数据）

修复方案：在处理新题时，先从 `long_term_memory` 检索与当前题目 `doc_ids` 相关的已有事实摘要，注入推理上下文。

**文件**: `src/agent/memory/memory_manager.py`

新增方法：
```python
def get_related_facts(self, doc_ids: list[str] = None, 
                       domain: str = None) -> str:
    """从长期记忆中获取相关事实摘要"""
    facts = []
    if doc_ids:
        for doc_id in doc_ids:
            domain_facts = self.long_term_memory.get(doc_id, [])
            for item in domain_facts:
                if item.get("score", 0) > 0.3:
                    facts.append(item["content"])
    if domain and not facts:
        domain_facts = self.long_term_memory.get("domain_" + domain, [])
        facts.extend([f["content"] for f in domain_facts if f.get("score", 0) > 0.3])
    if facts:
        return "【历史记忆参考】\n" + "\n".join(facts)
    return ""
```

在 `answer_question()` 开头调用：
```python
memory_context = self.memory_manager.get_related_facts(
    doc_ids=question.get("doc_ids", []),
    domain=question.get("domain", "")
)
```

---

### 3.2 🟡 第二优先级（需写新代码，约 1-2 天）

#### P2-1: Qwen 查询改写

**新文件**: `src/indexing/query_expander.py`

在检索前用 Qwen 对题目做轻量级查询改写（极少的 Token 成本）：

```python
QUERY_EXPANSION_PROMPT = """将以下金融选择题改写为 BM25 关键词检索查询。
提取关键实体、条款号、数字、日期、金额，用空格连接。
不要输出额外解释，仅输出关键词。

题目：{question}
选项：{options}"""
```

每次改写约使用 200 prompt tokens + 100 completion tokens，200 题约 60K tokens，成本极低但能显著提升召回。

**集成点**: `src/indexing/retriever.py` 中 `_build_query()` 方法前增加改写步骤。

---

#### P2-2: 跨题事实缓存

**新文件**: `src/agent/memory/fact_cache.py`

为每个 doc_id 维护一份结构化解构摘要：

```python
class FactCache:
    """跨题目事实缓存：同一文档首次遇到时建摘要，后续复用"""
    
    def __init__(self, llm_client=None):
        self.cache: dict[str, str] = {}  # doc_id → summary
        self.llm_client = llm_client
    
    def get_or_build(self, doc_id: str, chunks: list[dict]) -> str:
        if doc_id in self.cache:
            return self.cache[doc_id]
        summary = self._build_summary(doc_id, chunks)
        self.cache[doc_id] = summary
        return summary
    
    def _build_summary(self, doc_id: str, chunks: list[dict]) -> str:
        """调用 Qwen 从所有 chunk 中提取关键事实"""
```

**缓存策略**：
- Key: `doc_id`
- Value: 关键事实摘要（500-800 tokens 每文档）
- 过期：无（文档不变则摘要不变）
- 注入时机：当新题的 `doc_ids` 命中缓存时，自动将摘要附加到 evidence 后

---

#### P2-3: B组领域识别增强

**文件**: `src/indexing/retriever.py` 中 `_detect_domain()`

```python
def _detect_domain(self, question: dict) -> str:
    text = question.get("question", "")
    # 新增：连选项一起扫描
    for opt_text in question.get("options", {}).values():
        text += " " + opt_text
    # 原有规则匹配逻辑继续
    ...
```

---

### 3.3 🔵 第三优先级（实验性，2-3天）

#### P3-1: 自一致性投票

在 `src/agent/agent.py` 中为困难的题目（多选、计算题）做 3 次采样：

```python
def _self_consistency_answer(self, question: dict, num_samples: int = 3) -> dict:
    """多次推理 + 多数投票"""
    answers = []
    for i, temp in enumerate([0.0, 0.3, 0.5]):
        result = self._single_reasoning(question, temperature=temp)
        answers.append(result)
    return self._majority_vote(answers)
```

每次采样额外花费 ~1000 tokens，3 次仅 3000 tokens，但能提升 2-3 分。

---

#### P3-2: 分级模型策略

**文件**: `src/agent/agent.py` / `config/model_config.yaml`

```python
def _select_model(self, question: dict) -> str:
    """根据题目难度选择模型"""
    answer_format = question.get("answer_format", "mcq")
    doc_count = len(question.get("doc_ids", []))
    qtype = question.get("type", "")
    
    # 困难题 → qwen-max
    if answer_format == "multi" or "计算" in qtype or doc_count >= 3:
        return "qwen-max"
    # 简单题 → qwen-plus
    return "qwen-plus"
```

---

#### P3-3: 按难度动态分配 evidence

**文件**: `config/config.yaml`

```yaml
retrieval:
  evidence_top_k: 10      # 默认值
  dynamic_top_k: true     # 新增：动态分配开关
  top_k_range: [3, 15]   # 最小到最大
```

**文件**: `src/indexing/retriever.py`

新增难度预估方法：
```python
def _estimate_difficulty(self, question: dict) -> int:
    features = {
        "multi_doc": len(question.get("doc_ids", [])) > 2,
        "calculation": "计算" in question.get("type", ""),
        "multi_answer": question.get("answer_format") == "multi",
        "has_numbers": any(bool(re.search(r"\d+", opt)) 
                          for opt in question.get("options", {}).values()),
    }
    return max(1, min(4, sum(features.values())))
```

---

#### P3-4: 答案验证链

**新文件**: `src/agent/reasoning/verifier.py`

```python
VERIFICATION_PROMPT = """你是一个答案验证专家。

题目：{question}
你之前的答案是：{answer}
支持证据：{evidence}

请仔细验证答案是否正确。如果发现矛盾，输出修正后的答案。
如果确认正确，输出原答案。"""
```

流程：生成答案 → 用答案文本做第二轮检索 → Qwen 对比验证 → 有矛盾则修正。

---

## 4. 预计收益

| 序号 | 改进 | 预计提升 | Token 变化 | 性价比 | 优先级 |
|:----:|------|:--------:|:----------:|:------:|:------:|
| 1 | per_option_judge 启用+缩减 | +5-8分 | +800K | ⭐⭐⭐⭐⭐ | P1 |
| 2 | 去掉 500 字限制 | +2-3分 | +50K | ⭐⭐⭐⭐⭐ | P1 |
| 3 | 修复计算题 prompt | +1-2分 | 不变 | ⭐⭐⭐⭐⭐ | P1 |
| 4 | ngram [2,4]→[2,6] | +2-3分 | 不变 | ⭐⭐⭐⭐⭐ | P1 |
| 5 | 修复记忆系统 | +3-5分 | -100K | ⭐⭐⭐⭐ | P1 |
| 6 | Qwen 查询改写 | +3-5分 | +60K | ⭐⭐⭐⭐⭐ | P2 |
| 7 | 跨题事实缓存 | +3-5分 | -200K | ⭐⭐⭐⭐ | P2 |
| 8 | B组领域识别增强 | +1-2分 | 不变 | ⭐⭐⭐⭐ | P2 |
| 9 | 自一致性投票(硬题) | +2-3分 | +200K | ⭐⭐⭐ | P3 |
| 10 | 分级模型(qwen-max) | +2-4分 | +300K | ⭐⭐⭐ | P3 |
| 11 | 动态 evidence 分配 | +1-2分 | -100K | ⭐⭐⭐ | P3 |
| 12 | 答案验证链 | +2-3分 | +200K | ⭐⭐ | P3 |

**合计预期提升：约 +27-42 分** → 理论上可达 96-111 分。
**保守估计（考虑策略对冲）：约 +15-25 分** → **84-94 分。**

---

## 5. 执行路线图

### Phase 1: 快速获胜（Day 1）
```
[ ] P1-1: 启用 per_option_judge + 缩减 evidence
[ ] P1-2: 去掉 500 字限制
[ ] P1-3: 修复计算题 prompt
[ ] P1-4: ngram [2,4] → [2,6] + 重建索引
[ ] P1-5: 修复记忆系统
    ↓
    测试：跑 A 组单组 → 对比 v7 分数
```

### Phase 2: 检索升级（Day 2-3）
```
[ ] P2-1: Qwen 查询改写
[ ] P2-2: 跨题事实缓存
[ ] P2-3: B组领域识别增强
    ↓
    测试：跑 A+B 全量 → 对比 Phase 1 分数
```

### Phase 3: 精度冲刺（Day 4-6）
```
[ ] P3-1: 自一致性投票
[ ] P3-2: 分级模型策略
[ ] P3-3: 动态 evidence 分配
[ ] P3-4: 答案验证链
    ↓
    测试：跑 A+B 全量 + 多轮调参
```

### Phase 4: 提交前验证（Day 7）
```
[ ] 检查所有 200 题答案有无空值
[ ] 校验 answer.csv 格式
[ ] 生成 evidence.json
[ ] 打包提交
```

---

## 6. 代码中已发现的直接问题

### 问题 1: 计算题 prompt 逻辑颠倒

**文件**: `src/agent/reasoning/calculator.py`
**位置**: 第 41-42 行和 55-56 行

```python
# 错误：先要求输出答案，再要求计算过程
"⚠️ 先输出 FINAL_ANSWER，再简要列出计算过程"

# 正确：先推理计算，再输出答案
"⚠️ 先逐选项展开计算推理过程，再输出 FINAL_ANSWER"
```

### 问题 2: 500 字推理限制

**文件**: `src/agent/reasoning/chain_of_thought.py`
**位置**: 第 33 行

```python
# 对于跨 4 份保险合同的比较计算题，500 字完全不够
"- 推理要简洁，篇幅控制在 500 字以内，避免冗长计算过程"

# 改为：
"- 推理要清晰完整，每个选项必须引用具体证据"
```

### 问题 3: 记忆系统未被使用

**文件**: `src/agent/agent.py`
**位置**: 整文件

```python
# 只存不读
self.memory_manager.add_evidence(qid, evidence_chunks)     # ✅ 写
self.memory_manager.add_reasoning(qid, "CoT", raw_answer)  # ✅ 写
# get_context_for_question() 和 long_term_memory 从未被读取  ❌
```

### 问题 4: per_option_judge 已实现但未启用

**文件**: `config/config.yaml`
**位置**: `agent.reasoning.per_option_judge`

```yaml
per_option_judge: false    # 改成 true 即启用逐选项判断模式
```

### 问题 5: 表格 chunk 丢失结构

**文件**: `src/indexing/keyword_index.py`
**位置**: `_rows_to_chunks()` 方法

当前输出：`列值：保费=10万元；保额=100万元；期限=20年。`
推荐输出（保留表头+行结构）：
`表格行(章节：保险责任)：保费=10万元 | 保额=100万元 | 期限=20年`

---

## 7. 参考资源

### 比赛相关
- [阿里云天池比赛页面](https://tianchi.aliyun.com/competition/entrance/532486/information)
- [AFAC 大赛主页](https://afac.alipay.com/)
- 钉钉答疑群：174890011923

### 项目文档
- `src/indexing/MODULE.md` — 检索模块设计
- `src/agent/memory/MODULE.md` — 记忆模块设计
- `src/agent/reasoning/MODULE.md` — 推理模块设计
- `output/versions/OPTIMIZATION_LOG.md` — 历史优化日志

### 关键文件索引

| 文件 | 说明 |
|------|------|
| `config/config.yaml` | 系统配置（检索参数、记忆参数） |
| `config/model_config.yaml` | 模型/API 配置 |
| `src/agent/agent.py` | Agent 主控 |
| `src/agent/reasoning/chain_of_thought.py` | CoT 推理 prompt |
| `src/agent/reasoning/calculator.py` | 计算题模板 |
| `src/agent/reasoning/evidence_judge.py` | 逐选项判断器 |
| `src/agent/memory/memory_manager.py` | 记忆管理器 |
| `src/agent/memory/compressor.py` | 动态压缩器 |
| `src/agent/context_manager.py` | 上下文窗口管理 |
| `src/indexing/retriever.py` | 检索引擎 |
| `src/indexing/keyword_index.py` | BM25 关键词索引 |
| `src/indexing/build_index.py` | 索引构建入口 |
| `script/run_full_pipeline.py` | 全量推理流水线 |

---

## 变更记录

| 日期 | 版本 | 变更 |
|------|------|------|
| 2026-06-14 | v1.0 | 初始优化计划，基于 v7(69.4分) 分析 |
