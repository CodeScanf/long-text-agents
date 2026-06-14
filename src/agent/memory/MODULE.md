---
module: agent/memory
description: Agent 记忆管理 — 工作记忆、长期记忆、动态压缩、上下文优化
dependencies: [src/utils, config/model_config.yaml]
---

# 记忆管理模块 (agent/memory)

## 职责

在 Agent 多轮推理过程中管理上下文窗口，触发压缩时保留关键事实、淘汰冗余。

## 文件清单

| 文件 | 职责 |
|------|------|
| `memory_manager.py` | 工作记忆/长期记忆的增删查，触发压缩决策 |
| `compressor.py` | 通过 LLM 对冗余上下文生成精要摘要 |

## 设计决策

### 记忆分层

```
工作记忆 (working_memory)      ← 当前题目的证据和推理
长期记忆 (long_term_memory)    ← 跨题目的高置信度事实，按 domain 分组
```

### 压缩触发条件

`current_tokens / max_context_tokens > compression_threshold`
默认：估算 Token > 128000 × 0.85 = 108800

### 压缩策略

- **有 LLM**：使用 Qwen 提取关键数字/日期/条款编号
- **无 LLM**：简单截断到 4096 字符

## 关键接口

```python
mm = MemoryManager(config)
mm.add_evidence(qid, evidence_list)
mm.should_compress(current_tokens)   # → bool
compressed = mm.compress(compressor) # → str
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-11 | 初始化 | 记忆分层 + 动态压缩骨架 |
