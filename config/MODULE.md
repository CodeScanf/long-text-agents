---
module: config
description: 配置管理 — 系统参数、模型选择、API设置
dependencies: []
---

# 配置模块 (config)

## 职责

集中管理系统运行所需的所有可配置参数。

## 文件清单

| 文件 | 职责 |
|------|------|
| `config.yaml` | 主配置：路径、领域、预处理、检索、Agent、验证 |
| `model_config.yaml` | 模型配置：API 地址、模型名、参数、速率限制 |
| `model_config.local.yaml` | 本地覆盖（不提交 git），存放真实 API Key |

## 关键配置项

```yaml
# config.yaml
paths:           # raw/, questions/, processed_data/, output/, logs/
domains:         # 5个金融领域
evaluation:      # token_budget: 5000000
preprocessing:   # PDF引擎、分块策略、OCR
retrieval:       # BM25、top_k
agent.memory:    # 压缩策略、max_context_tokens
agent.reasoning: # CoT、证据追溯
```
```yaml
# model_config.yaml
dashscope:       # api_key, base_url
models:          # evaluation: qwen3.6-plus, reasoning: qwen-plus
api_params:      # temperature: 0.0, max_tokens: 4096
rate_limit:      # RPM: 120, concurrent: 5
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-11 | 初始化 | 双配置文件骨架 |
