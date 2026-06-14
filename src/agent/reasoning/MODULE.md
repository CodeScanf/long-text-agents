---
module: agent/reasoning
description: 推理引擎 — 思维链提示、逐选项证据判断、答案聚合
dependencies: [src/utils, src/agent/memory]
---

# 推理引擎模块 (agent/reasoning)

## 职责

基于检索到的文档证据，引导 Qwen 模型进行多步逻辑推理，判断每个选项真伪。

## 文件清单

| 文件 | 职责 |
|------|------|
| `chain_of_thought.py` | 思维链提示模板，构建多步推理 prompt，解析模型响应 |
| `evidence_judge.py` | 逐选项证据判断，输出 CORRECT/INCORRECT/UNCERTAIN |

## 设计决策

### CoT 提示策略

1. System prompt 定义 6 步推理流程
2. User prompt = 题目 + 选项 + 证据
3. 答案解析从响应末尾反向搜索 `[ABCD]+` 模式

### Evidence Judge 判断策略

- 逐选项独立判断
- 三种判决：CORRECT / INCORRECT / UNCERTAIN
- 聚合：所有 CORRECT 选项的字母排序拼接

### 答案格式

| 题型 | format | 规则 |
|------|--------|------|
| 单选 | mcq | 单个字母如 `A` |
| 多选 | multi | 字母序拼接如 `ABC` |
| 判断 | tf | `A` 或 `B` |

## 关键接口

```python
cot = ChainOfThought(config)
sys_p, user_p = cot.build_prompt(question, evidence_text)
answer = cot.parse_response(llm_response, answer_format)

judge = EvidenceJudge()
verdict = judge.parse_verdict(llm_response)
# → {"verdict": "CORRECT", "reason": "..."}
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-11 | 初始化 | CoT + EvidenceJudge 骨架 |
