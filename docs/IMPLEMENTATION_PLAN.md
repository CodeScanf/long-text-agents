# AFAC2026 赛题四 · 实现计划

> 更新日期: 2026-06-12 | 基于深度数据审计 + 比赛规则对齐后修订
> 上次审计: 2026-06-12 — 全量 573 个 .md 文件逐一校验
> 规则依据: [[AFAC2026-赛题四-比赛信息.md]] 第七/八/九节

---

## 〇、比赛规则合规总纲

> ⚠️ **所有实现和代码审核必须遵循本节约束，违反任一即为无效提交。**

### 0.1 核心禁令（优先级最高）

| # | 禁令 | 适用范围 | 说明 |
|---|------|---------|------|
| 🔴 1 | **禁止在任何场景下使用 Embedding 模型** | **全局**（预处理+推理） | 包括但不限于：text-embedding、bge、m3e、stella、任何将文本转为向量的模型 |
| 🔴 2 | 推理阶段仅限 Qwen 系列模型 | 推理问答阶段 | 仅通过阿里云百炼/魔搭社区调用 |
| 🔴 3 | 不得用非 Qwen 向量/排序/召回结果 | 推理问答阶段 | 预处理阶段产生的语义结果不得延续使用 |
| 🔴 4 | 不得用非 Qwen 模型做 rerank/投票/纠错 | 推理问答阶段 | 后处理仅限规则逻辑 |

### 0.2 模型使用边界（对应比赛信息 第七节 + Embedding 禁令）

```
┌──────────────────────────────────────────────────────────────┐
│  预处理阶段                      │  推理问答阶段              │
│  ✅ 可用任意模型/工具             │  ❌ 仅限 Qwen 系列模型     │
│  ✅ OCR/版面/表格/MinerU         │  ❌ 仅限阿里云百炼 API      │
│  ❌ 禁止 Embedding 模型！         │  ❌ 禁止 Embedding 模型！   │
├──────────────────────────────────────────────────────────────┤
│  全局红线 ─────────────────────────────────────────────────  │
│  ❌ 任何 Embedding 模型（预处理/检索/推理全阶段禁止）          │
│  ❌ 不得用非 Qwen 向量/排序/召回结果参与正式答题               │
│  ❌ 不得用非 Qwen 模型做 rerank、候选过滤、答案投票、纠错      │
│  ❌ 不得直接使用预处理阶段语义摘要/FAQ/知识库参与正式答题       │
└──────────────────────────────────────────────────────────────┘
```

### 0.3 技术选型合规性校验

| 技术方案 | 合规？ | 说明 |
|---------|--------|------|
| BM25 关键词检索 | ✅ 合规 | 纯统计算法（TF-IDF 变体），无 embedding/模型依赖 |
| Qwen 模型 API | ✅ 合规 | 赛题唯一允许的推理模型 |
| Embedding 模型（任何） | ❌ **违规** | **全场景禁止**，含预处理/检索/聚类 |
| 向量数据库（FAISS/Milvus 等） | ❌ **违规** | 依赖 embedding 向量 |
| 非 Qwen Reranker | ❌ 违规 | 推理阶段禁止 |
| 非 Qwen 摘要/投票/纠错 | ❌ 违规 | 推理阶段禁止 |
| 语义相似度/聚类 | ❌ **违规** | 依赖 embedding |
| MinerU PDF 解析 | ✅ 合规 | 预处理工具，不产生语义向量 |
| OCR / 版面分析 | ✅ 合规 | 预处理工具，不产生语义向量 |
| 规则型答案后处理 | ✅ 合规 | 纯规则，不涉及模型调用 |

### 0.4 代码审核要求（对应比赛信息 第八节）

```
submission.zip (≤ 1GB)
├── answer.csv              # 答案 + Token 统计
├── evidence.json           # 证据追溯
├── processed_data/          # 清洗/切分/结构化后的长文本
├── agent/                   # Agent 系统完整代码
├── script/                  # 一键运行脚本
├── logs/                    # 实验记录
├── requirements.txt
└── README.md
```

### 0.5 输出格式对齐 Baseline（对应比赛信息 第九节）

- 答案 CSV 格式：`qid,answer,prompt_tokens,completion_tokens,total_tokens`
- 首行为 summary 汇总行
- 多选题：字母序、无分隔符（如 `ABC`）
- 单选题/判断题：单字母（如 `A`）
- evidence.json 需包含 `evidence_retrieval` 数组（含 doc_id / quoted_clause / reasoning）
- Token 统计覆盖**全部模型 API 调用**

---

## 一、现状盘点

### 1.1 数据就绪度（已审计确认）

| 领域 | 原始文件 | 处理后 | 质量 | 备注 |
|------|---------|--------|------|------|
| insurance | 16 PDF | 16 .md | ✅ 18-138KB | MinerU V4 提取，内容完整 |
| financial_contracts | 14 PDF | 14 .md | ✅ 265-1336KB | pymupdf 提取，内容完整 |
| financial_reports | 10 PDF | 10 .md | ✅ 524-1067KB | pymupdf+表格提取，内容完整 |
| research | 20 PDF | 20 .md | ✅ 46-362KB | pymupdf 提取，内容完整 |
| regulatory | 513 文件 | 513 .md | ⚠️ 分层 | 见下方详细说明 |
| **A组题目** | 5×20=100题 | ✅ 已加载 | — | 含 doc_ids |
| **B组题目** | 预计 100题 | ❌ 未找到 | — | 待确认路径 |

### 1.2 Regulatory 质量分层（已审计）

```
processed_data/regulatory/ (513 文件)

├── txt/            6 个 — ✅ 内容完整（29-52KB）
│   └── strict_v3_008~018 央行/外汇局法规
│
├── attachments/  130 个 — ✅ 内容完整（32-94KB 正文类）
│   └── 66 个主文档的附件（法规正文+立法说明）
│   └── ⚠️ 少量修订对比表类附件本身较短（0.5-2KB），属于正常
│
└── html/         377 个 — ⚠️ 分三种
    ├── 有附件类 (~66个): 存根页 0.5-1KB，正文在 attachments/ 里
    ├── 无附件类 (~300个): 正文直接从HTML提取，质量好（如csrc_0262=35KB）
    └── 外链PDF类 (少量): 仅有PDF链接无正文，但A组题目未引用
```

**结论**: A 组 100 题引用的 68 个唯一 doc_id **全部存在且内容充足** (>17KB)，无阻塞问题。

### 1.3 代码模块状态

| 模块 | 状态 | 完成度 | 合规性 |
|------|------|--------|--------|
| `preprocessing/` — PDF解析、OCR、表格提取 | 🟡 骨架 | 60% | ✅ 预处理阶段，禁用 embedding |
| `indexing/` — BM25索引、多轮检索 | 🟡 骨架 | 50% | ✅ BM25 无 embedding 依赖 |
| `agent/` — 流程编排、上下文管理 | 🟡 骨架 | 40% | ⚠️ 待接入 Qwen API |
| `agent/memory/` — 记忆分层、动态压缩 | 🟡 骨架 | 40% | ⚠️ 压缩须用 Qwen，禁用外部摘要模型 |
| `agent/reasoning/` — CoT推理、证据判断 | 🟡 骨架 | 50% | ⚠️ 推理须用 Qwen |
| `inference/` — 答案生成、校验、后处理 | 🟡 骨架 | 60% | ✅ 纯规则后处理 |
| `utils/` — 配置、Token、日志、IO | 🟢 可用 | 80% | ✅ 无模型依赖 |
| `config/` — 系统参数、模型API | 🟢 可用 | 85% | ✅ 无模型依赖 |

### 1.4 关键缺失（阻塞项）

1. **❌ Qwen API 客户端** — `run.py` 中 `llm_client=None`，整个推理链路无法运行
2. **❌ BM25 索引未构建** — 没有 `output/index/keyword_index.pkl`
3. **❌ 检索不支持子目录** — regulatory 的 `.md` 在 `attachments/` `html/` `txt/` 子目录下，`build_index` 只扫 `*.md` 不递归
4. **❌ B组题目未找到** — `questions/` 下仅有 `group_a`
5. **❌ LLM 未与 EvidenceJudge 串联** — 逐选项判断逻辑已写但 agent 未调用

---

## 二、实现路线图

```
Phase 1           Phase 2            Phase 3            Phase 4           Phase 5
[基础设施]   →   [检索优化]    →   [Agent智能]   →   [质量兜底]   →   [生产运行]
  优先              优先               核心               加固              收尾
```

---

### Phase 1: 基础设施 — 打通端到端 🔴 最高优先级

> **目标**: 1 道题完整跑通：题目输入 → 检索 → 推理 → 答案输出
> **验证标准**: 选 ins_a_001，输出格式正确的答案字母 + Token 统计
> **合规检查点**: 
> ① 🔴 全场景禁止 Embedding（代码中不得出现 embedding/vector/encode/FAISS 等）
> ② 所有 LLM 调用均使用 Qwen 系列（仅 `openai` SDK → 百炼 dashscope）
> ③ 检索使用 BM25 纯关键词统计（不依赖任何 ML 模型）
> ④ 后处理为纯规则逻辑

#### Task 1.1: 实现 Qwen API 客户端 `NEW`
- **文件**: `src/agent/llm_client.py`
- **关键实现**:
  - 封装 `openai` SDK 对接 dashscope 兼容接口 (`https://dashscope.aliyuncs.com/compatible-mode/v1`)
  - 参数透传：`enable_thinking=False`、`temperature=0.0`、`max_tokens=8192`、`max_retries=4`
  - 结构化响应对象：`.content` (str) + `.usage` (prompt_tokens / completion_tokens)
  - Rate limit 保护：token bucket 算法，RPM ≤ 120，concurrent ≤ 5
  - 错误处理：超时重试 + 网络异常退避 + 错误码映射
- **复杂度**: 🔴 Medium | **预计**: 2h

#### Task 1.2: 构建全领域 BM25 索引
- **文件**: `src/indexing/build_index.py`, `src/indexing/keyword_index.py`
- **关键修复**:
  - **递归扫描**: `keyword_index.build()` 当前只扫 `domain_path.glob("*.md")`，需改为 `rglob("*.md")` 以覆盖 regulatory 子目录
  - 路径：`set_a/` → `group_a/` 修复（或统一目录名）
  - 输出索引统计（文档数/chunk数/领域分布/索引文件大小）
- **复杂度**: 🟢 Low | **预计**: 1h

#### Task 1.3: LLM 客户端集成 + 端到端验证
- **文件**: `src/agent/run.py`, `src/agent/agent.py`
- **关键实现**:
  - `run.py` 初始化 `QwenClient` 并注入 `FinancialAgent`
  - 选 1 道 insurance 题目（如 `ins_a_001`）跑全流程
  - 验证：检索结果有内容 → LLM 返回非空 → 答案解析正确 → Token 追踪准确
  - 验证 `enable_thinking=False` 生效
- **复杂度**: 🟢 Low | **预计**: 1h

#### Task 1.4: 响应解析健壮化
- **文件**: `src/agent/reasoning/chain_of_thought.py`
- **关键改进**:
  - 防御 Qwen thinking 输出格式（即使关闭也做兜底，过滤 `<thinking>...</thinking>` 标签）
  - 多重 fallback 链：反向搜索 `[ABCD]+` → 全文字符搜索 → 选项关键词匹配 → 空答案标记
  - 记录解析失败的原始响应到 `logs/parse_errors/` 供调试
- **复杂度**: 🟢 Low | **预计**: 1h

---

### Phase 2: 检索优化

> **目标**: 提高证据召回精度，A组用 doc_ids 精准定位，B组全库检索
> **合规检查点**: 
> ① 🔴 检索全程不涉及 embedding/rrerank/语义相似度
> ② 所有排序基于 BM25 分数或规则（RRF 为统计算法，合规）
> ③ 领域识别为规则型关键词映射，不使用分类模型
> ④ 不使用向量数据库（FAISS/Milvus/ChromaDB 等）

#### Task 2.1: doc_ids 精准检索
- **文件**: `src/indexing/retriever.py`
- **当前问题**: 检索不看 `doc_ids`，在全库搜索浪费 token 且引入噪音
- **改进**: 
  - A组：如果有 `doc_ids`，检索时按 `doc_id` 过滤 → 只在指定文档内搜索
  - 将 `doc_ids` 加入查询构建（提升相关 chunk 的 BM25 分数）
- **复杂度**: 🟢 Low | **预计**: 1h

#### Task 2.2: B组检索策略（无 doc_ids 场景）
- **文件**: `src/indexing/retriever.py`
- **关键策略**:
  - 领域自动识别：从题干关键词推断 domain（保险术语→insurance，证监会→regulatory，等等）
  - 限定领域后检索 → 减少候选文档数 60%+
  - 二阶段检索：粗排 BM25 top_k=30 → 精排（选项文本重排序）
- **复杂度**: 🔴 Medium | **预计**: 2h

#### Task 2.3: Section-aware Chunking
- **文件**: `src/indexing/keyword_index.py`
- **改进**: fixed chunk_size=2048 → 按 Markdown 标题 (`##`, `###`) 自然分段
- **保留**: 条款/章节编号作为 chunk 元数据
- **优势**: 避免条款被截断，提高检索精准度
- **复杂度**: 🔴 Medium | **预计**: 2h

#### Task 2.4: 查询构建优化
- **文件**: `src/indexing/retriever.py`
- **改进**:
  - 提取题干中数字/日期/条款编号作为加权关键词
  - 选项文本独立 query → 结果融合（Reciprocal Rank Fusion）
  - 去重 + 分数归一化
- **复杂度**: 🟡 Medium | **预计**: 1.5h

---

### Phase 3: Agent 智能提升

> **目标**: 提高准确率 + 控制 Token 消耗
> **合规检查点**: 
> ① 🔴 所有推理/判断/压缩均使用 Qwen 模型
> ② 不引入非 Qwen 投票/纠错/重排序
> ③ Prompt 模板为静态规则拼接
> ④ 压缩缓存为规则型 key-value 存储

#### Task 3.1: 逐选项证据判断管线 `CRITICAL`
- **文件**: `src/agent/agent.py`
- **核心思路**:
  - 当前：所有证据+所有选项 → 1 次 CoT → 答案（选项间易干扰）
  - 改进：每选项独立检索证据 → 独立 EvidenceJudge 调用 → 汇总 CORRECT 选项
  - **优势**: 减少选项间干扰，单次上下文更小更精准
  - **代价**: LLM 调用 ×4，需用更小 `max_tokens`（建议 1024/选项）控制总量
  - 添加配置开关 `per_option_judge: true/false`
- **复杂度**: 🔴 High | **预计**: 3h

#### Task 3.2: 领域特定 Prompt Engineering
- **文件**: `src/agent/reasoning/chain_of_thought.py`
- **5 领域定制 system prompt**:
  - 保险：保额计算/免赔额/等待期/除外责任/现金价值/退保费用
  - 监管：发文号/生效日期/罚则条款/适用主体/报告时限
  - 合同：权利义务/违约责任/计算公式/生效条件/转让限制
  - 财报：会计科目/金额/比率/附注/合并范围/关联交易
  - 研报：趋势判断/评级变化/关键数据/风险提示/行业对比
- **复杂度**: 🔴 Medium | **预计**: 2h

#### Task 3.3: 计算题专项处理 `NEW`
- **文件**: `src/agent/reasoning/calculator.py`
- **策略**: 
  - 识别 `type: "计算题"` → 提取计算要素（金额/比例/免赔额）
  - 分步计算提示模板（公式→代入→结果→验证）
  - 多选项数值比较时，先让 LLM 算出各选项数值再排序
- **复杂度**: 🔴 Medium | **预计**: 2h

#### Task 3.4: 记忆压缩按需触发
- **文件**: `src/agent/memory/compressor.py`, `agent.py`
- **当前问题**: 触发阈值过高（108K tokens），实际很少触发
- **改进**:
  - 降低压缩阈值到 `max_context × 0.5`（约 64K tokens）
  - 只压缩检索输入部分（evidence），不压缩 system prompt
  - 同文档跨题共享压缩摘要（缓存 key = doc_id）
- **复杂度**: 🟡 Medium | **预计**: 1.5h

---

### Phase 4: 质量兜底

> **目标**: 答案不出低级错误，格式100%合规
> **合规检查点**: 
> ① 🔴 后处理为纯规则，不引入任何模型（含 embedding）
> ② 答案校验/排序/去重均为 Python 原生逻辑

#### Task 4.1: 答案后处理增强
- **文件**: `src/inference/answer_validator.py`, `postprocess.py`
- **改进**:
  - 多选题答案一致性二次校验（用选项数量判断合理性）
  - 判断题 A/B 二值强制
  - 异常答案日志告警
- **复杂度**: 🟢 Low | **预计**: 0.5h

#### Task 4.2: Regulatory 存根文件修复
- **文件**: `src/preprocessing/fix_regulatory_stubs.py` (新)
- **内容**:
  - 识别 82 个 <2KB 存根文件
  - 对有附件的 HTML 存根：在存根末尾追加附件内容链接（相对路径）
  - 对外链 PDF 存根：尝试下载 PDF 并转换（如无法下载则标记）
  - 生成修复报告
- **复杂度**: 🟡 Medium | **预计**: 1.5h

#### Task 4.3: 预处理完整性验证脚本
- **文件**: `script/check_preprocessing.py`
- **检查项**: 文件数量匹配 / 空文件 / <1KB 存根 / 编码正确 / 表格完整性抽样
- **复杂度**: 🟢 Low | **预计**: 0.5h

---

### Phase 5: 生产运行

> **目标**: 全量运行 → 生成提交文件
> **合规检查点**: 
> ① 🔴 输出格式严格对齐第九节 Baseline
> ② 代码结构匹配第八节提交要求（含 agent/ script/ logs/ 等）
> ③ Token 总计 ≤ 5M，代码包 ≤ 1GB
> ④ 最终检查：全场景无 embedding、推理仅 Qwen、检索仅 BM25

#### Task 5.1: 批量推理脚本
- **文件**: `script/run_full_pipeline.py`
- **功能**: 
  - 索引构建 → A组推理 → B组推理 → 结果汇总
  - 断点续跑（检查 `output/` 下已完成题目，跳过重跑）
  - 实时 Token 消耗监控，预算告警（>4M 时提醒）
  - 进度条 + ETA
  - 每 10 题自动保存中间结果
- **复杂度**: 🟡 Medium | **预计**: 2h

#### Task 5.2: 参数快速搜索
- **文件**: `script/hyperparameter_search.py`
- **搜索空间**: 
  - `evidence_top_k`: [5, 10, 15]
  - `per_option_judge`: [true, false]
  - `chunk_size`: [1024, 2048]
- **样本**: 10 题（每领域 2 题），快速验证
- **评估**: 准确率 + Token 消耗双指标
- **复杂度**: 🟡 Medium | **预计**: 1.5h

#### Task 5.3: 提交文件生成
- **输出**: `answer.csv` + `evidence.json`
- **自动校验**: 
  - 答案数量 = 200（或实际题目数）
  - 每个答案格式正确（MCQ=单字母, Multi=字母序, TF=A/B）
  - 无空答案
  - Token 总计 ≤ 5M
- **复杂度**: 🟢 Low | **预计**: 0.5h

#### Task 5.4: 错误分析报告（如有 ground truth）
- **文件**: `script/error_analysis.py`
- **分析维度**: 按领域 / 按题型（计算/推理/判断） / 按错误类型
- **输出**: 错题清单 + 根因猜测 + 改进建议
- **复杂度**: 🟢 Low | **预计**: 1h

---

## 三、执行顺序

```
Phase 1 ──────► Phase 2 ──────► Phase 3 ──────► Phase 4 ──────► Phase 5
[基础设施]      [检索优化]      [Agent智能]     [质量兜底]      [生产运行]
 必须最先         依赖1.2        依赖1.3+2.1     可并行          最后
```

**简化版（最小可行路径）**:
```
1.1 API客户端 → 1.2 索引构建 → 1.3 端到端 → 1.4 解析健壮
    ↓
2.1 doc_ids检索 → (先跑A组看看效果)
    ↓
3.2 Prompt优化 → 3.3 计算题 → (针对性提分)
    ↓
5.1 批量运行 → 5.3 提交文件
```

---

## 四、Token 预算分配（目标 ≤ 4M）

| 阶段 | 每題预算 | ×200題 | 占比 |
|------|---------|--------|------|
| 检索输入 (evidence) | ~6,000 | 1.20M | 30% |
| 系统 Prompt | ~2,000 | 0.40M | 10% |
| 证据压缩调用 | ~1,500 | 0.30M | 7.5% |
| CoT 推理输出 | ~2,500 | 0.50M | 12.5% |
| 最终答案 | ~100 | 0.02M | 0.5% |
| 逐选项判断开销 (×4) | ~4,000 | 0.80M | 20% |
| **合计估算** | **~16,100** | **~3.22M** | **80.5%** |

> 留 ~1.8M buffer 应对 B 组更难的检索 + 重试 + 意外消耗

---

## 五、关键风险

| 风险 | 等级 | 缓解 |
|------|------|------|
| Qwen API 限流 (120 RPM) | 🔴 | Token bucket 速率控制，并发 ≤5，失败自动退避重试 |
| B组无 doc_ids 检索效果差 | 🔴 | 领域自动识别 + 二阶段检索 + query 扩展（全程 BM25） |
| 🔴 **误用 Embedding 模型** | 🔴 | 全场景禁用；代码中不得 import embedding/FAISS/Milvus 等库 |
| 🔴 **代码审核不合规** | 🔴 | 每 Phase 标注合规约束；提交前逐项校验第八节 |
| 逐选项判断 Token 翻倍 | 🟡 | 可配置开关，选项级 max_tokens=1024，按需启用 |
| 计算题准确率低 | 🟡 | 分步计算模板 + 数值提取 + LLM 验算 |
| API 余额不足 | 🟡 | 先跑 10 题估算总量，按需调整策略 |
| 模型输出格式不稳定 | 🟢 | 多重 fallback 解析 + 强制校验 + 错误日志 |

---

## 六、待确认事项

| # | 问题 | 状态 | 影响 |
|---|------|------|------|
| 1 | B组题目路径 — `questions/` 仅有 `group_a/` | ❓ 待确认 | Phase 2.2 设计 |
| 2 | B组 domain 字段 — 无 doc_ids 时是否有 domain？ | ❓ 待确认 | Phase 2.2 领域识别 |
| 3 | Ground truth — 答案标签可用于离线自评？ | ❓ 待确认 | Phase 5 准确率自评 |
| 4 | API 余额 — `sk-72fa...` 够跑 200 题吗？ | ❓ 待确认 | 全量运行可行 |
| 5 | 多选/判断比例 — 从A组看：80%多选 + 15%单选 + 5%判断 | ✅ 已确认 | Phase 3 Prompt 策略 |
| 6 | Regulatory 数据质量 — A组引用的68个doc_id全部健康 | ✅ 已确认 | 无阻塞 |

---

## 七、成功标准

| 指标 | 基线 (全文输入) | 最低目标 | 挑战目标 |
|------|----------------|---------|---------|
| A组准确率 | 17% | ≥ 55% | ≥ 70% |
| B组准确率 | 13% | ≥ 45% | ≥ 60% |
| 总准确率 | 15% | ≥ 50% | ≥ 65% |
| Token 消耗 | 7.5M | ≤ 4M | ≤ 3M |
| **Final Score** | **~11.5** | **≥ 35** | **≥ 47** |

---

## 八、代码审核自检清单（对齐比赛信息 第八节 + Embedding 禁令）

> B 榜前 15 名须提交完整代码。以下逐项自检，全部通过方可提交。

### 8.1 提交结构

- [ ] `submission.zip` 大小 ≤ 1GB
- [ ] 包含 `answer.csv` + `evidence.json` + `processed_data/` + `agent/` + `script/` + `logs/` + `requirements.txt` + `README.md`

### 8.2 输出格式

- [ ] CSV 格式：`qid,answer,prompt_tokens,completion_tokens,total_tokens`，首行 `summary`
- [ ] 多选题：字母序无分隔符（如 `ABC`）；单选/判断：单字母（如 `A`）
- [ ] `evidence.json` 含 `evidence_retrieval` 数组（doc_id + quoted_clause + reasoning）
- [ ] 答案数量 = 200；无空答案；Token 总计 ≤ 5M

### 8.3 合规红线（一票否决）

- [ ] 🔴 **全场景无 Embedding 模型**：`requirements.txt` 无 `sentence-transformers`/`text2vec`/`faiss`/`chromadb`/`milvus` 等；代码无 `embedding`/`vector`/`encode` 相关调用
- [ ] 🔴 **推理阶段仅 Qwen**：所有 LLM 调用仅通过 `openai` SDK 连接百炼 dashscope；无任何非 Qwen API key 或 endpoint
- [ ] 🔴 **检索仅 BM25**：`indexing/` 模块无任何 ML 模型依赖；无向量检索/语义相似度计算
- [ ] 🔴 **后处理仅规则**：`inference/` 模块无模型调用（答案排序/去重/校验均为纯 Python 逻辑）
- [ ] 🔴 **预处理语义结果隔离**：预处理阶段产生的任何结构化信息不作为答题输入

### 8.4 可复现性

- [ ] 支持一键运行（`bash script/run_full_pipeline.sh` 或 `python script/run_full_pipeline.py`）
- [ ] README 说明环境配置和运行步骤
- [ ] 依赖锁定（`requirements.txt` 含版本号）

---

## 九、变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-12 | 🔴 Embedding 禁令 | 新增全局禁令：任何场景下禁止使用 embedding 模型 |
| 2026-06-12 | 规则对齐修订 | 新增 §0 合规总纲 + §8 代码审核自检清单；每 Phase 标注合规约束 |
| 2026-06-12 | 数据审计 | 全量 573 .md 逐一校验，确认数据就绪 |
| 2026-06-12 | Phase 重构 | Phase 2 (预处理补全) 降级为 Phase 4 (质量兜底)，预处理问题不阻塞 |
| 2026-06-12 | 初版 | 基于项目骨架状态制定 5 阶段计划 |

---

> 📋 **下一步**: Phase 1 开工 — 实现 Qwen API 客户端。
> ⚠️ **始终牢记**: ① 全场景禁止 Embedding ② 推理仅 Qwen ③ 检索仅 BM25 ④ 后处理仅规则。
