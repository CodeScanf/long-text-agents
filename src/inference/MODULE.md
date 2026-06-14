---
module: inference
description: 答案推理 — 答案生成、格式校验、后处理与统计
dependencies: [src/utils]
---

# 答案推理模块 (inference)

## 职责

将推理中间结果转化为符合比赛提交规范的最终答案，进行格式校验和质量统计。

## 文件清单

| 文件 | 职责 |
|------|------|
| `answer_generator.py` | 整合逐选项判断 → 最终答案字符串 |
| `answer_validator.py` | 答案格式校验与自动修正 |
| `postprocess.py` | 后处理：清洗、准确率统计、评测摘要 |

## 设计决策

### 校验与修正策略

| 场景 | 处理 |
|------|------|
| 含非法字符 | 正则过滤 `[^ABCD]` |
| 多选顺序乱 | 自动排序 |
| 多选有重复 | 去重 |
| 空答案 | 标记 invalid |
| 判断非 A/B | 标记 invalid |

### 评分公式

```
TokenScore = max(0, min(1, (5,000,000 - TotalTokens) / 5,000,000))
FinalScore = 100 × Accuracy × (0.7 + 0.3 × TokenScore)
```

## 关键接口

```python
AnswerValidator.validate("cab", "multi")  # → (True, "ABC")
AnswerValidator.batch_validate(answers, questions)
PostProcessor.compute_accuracy(predictions, ground_truth)
PostProcessor.generate_summary(accuracy, token_tracker)
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-11 | 初始化 | 答案生成+校验+后处理骨架 |
