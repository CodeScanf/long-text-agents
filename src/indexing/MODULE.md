---
module: indexing
description: 索引与检索 — BM25关键词索引、结构索引、多轮检索引擎
dependencies: [src/utils, src/preprocessing]
---

# 索引与检索模块 (indexing)

## 职责

在预处理后的结构化文档上构建可检索索引，根据题目定位相关证据段落。

## 文件清单

| 文件 | 职责 |
|------|------|
| `keyword_index.py` | BM25 关键词索引，支持中文逐字分词 |
| `retriever.py` | 多策略检索引擎，题干+选项多轮检索 |
| `build_index.py` | 索引构建 CLI，序列化到 `output/index/` |

## 设计决策

- **索引方案**：BM25 纯关键词检索（不依赖向量/语义模型，满足赛题限制）
- **分词策略**：中文逐字切分 + 英文按空格切分，确保条款编号精确匹配
- **多轮检索**：第一轮题干 top_k=10，第二轮各选项文本 top_k=3
- **持久化**：pickle → `output/index/keyword_index.pkl`

## 比赛规则约束

- ❌ 不得使用 Qwen 之外的 embedding 模型做语义检索
- ❌ 不得使用非 Qwen 模型生成的向量参与召回/排序/过滤
- ✅ BM25 等纯关键词/统计算法不受此限制

## 关键接口

```python
index = KeywordIndex(config)
index.build(processed_data_dir, domain=None)

retriever = Retriever(index, config)
results = retriever.retrieve_for_question(question_dict)
# → list[{"doc_id", "chunk_id", "content", "score", ...}]
```

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-11 | 初始化 | BM25 索引 + 多轮检索骨架 |
