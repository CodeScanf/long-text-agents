---
module: agent
description: Agent 主控 — 编排检索→推理→答案生成全流程，上下文窗口管理
dependencies: [src/indexing, src/agent/memory, src/agent/reasoning, src/inference, src/utils]
---

# Agent 主控模块 (agent)

## 职责

系统中枢，协调检索、记忆管理、推理各子系统，完成单题问答全流程。

## 文件清单

| 文件 | 职责 |
|------|------|
| `agent.py` | `FinancialAgent` 主类，编排 `answer_question` 流程 |
| `context_manager.py` | 上下文窗口管理，Token 估算、证据筛选 |
| `run.py` | CLI 入口 |
| `memory/` | [[memory/MODULE.md]] — 记忆管理子模块 |
| `reasoning/` | [[reasoning/MODULE.md]] — 推理引擎子模块 |

## 核心流程

```
检索 → 上下文适配 → 必要时压缩 → 思维链推理 → 答案解析 → 记忆记录
```

## 设计决策

- **LLM 客户端**：通过 `llm_client` 参数注入，便于测试 mock
- **Token 追踪**：每次调用从 `response.usage` 提取
- **错误容错**：LLM 失败返回空串，不中断批量推理
- **模型**：优先 `qwen3.6-plus`，可回退 `qwen-plus`

## 关键接口

```python
agent = FinancialAgent(retriever, config, model_config, llm_client)
result = agent.answer_question(question)
# → {"qid", "answer", "raw_response", "evidence"}
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-11 | 初始化 | Agent 主控 + 上下文管理骨架 |
