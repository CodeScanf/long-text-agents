---
module: utils
description: 工具函数 — 配置加载、Token计数、日志、IO读写
dependencies: [config/]
---

# 工具模块 (utils)

## 职责

提供项目通用基础设施，被所有其他模块依赖。

## 文件清单

| 文件 | 职责 |
|------|------|
| `config_loader.py` | 加载 YAML 配置，递归解析 `${ENV_VAR}` |
| `token_counter.py` | Token 消耗追踪，按题目/全局统计 |
| `logger.py` | 双输出日志（控制台 INFO + 文件 DEBUG） |
| `io_utils.py` | JSON/CSV 读写，题目加载，答案保存 |

## 设计决策

- **配置优先级**：`model_config.local.yaml` > `model_config.yaml`
- **Token 预算**：硬编码 5,000,000
- **日志**：自动创建 `logs/` 目录

## 关键接口

```python
config = load_config("config.yaml")
tracker = TokenTracker()
tracker.record(qid, TokenUsage(prompt_tokens=100, completion_tokens=50))
logger = setup_logger(__name__)
questions = load_questions("questions", split="A")
save_answer_csv(answers, token_rows, "output/answer.csv")
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-12 | 编码修复 | logger.py: StreamHandler 包装为 UTF-8，解决 Windows GBK 控制台报错 |
| 2026-06-11 | 初始化 | 4 个工具模块骨架 |
