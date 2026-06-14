---
module: preprocessing
description: 文档预处理 — PDF解析、OCR、表格提取、版面分析、阅读顺序还原
dependencies: [src/utils]
---

# 预处理模块 (preprocessing)

## 职责

将原始金融文档（PDF/HTML/TXT）转换为结构化 Markdown 文本。

## 文件清单

| 文件 | 职责 |
|------|------|
| `pdf_parser.py` | PDF 文本抽取，基于 pymupdf，保留阅读顺序 |
| `table_extractor.py` | 表格识别与 Markdown 转换，基于 pdfplumber |
| `layout_analyzer.py` | 版面结构分析，识别章节/条款/标题层级 |
| `mineru_extractor.py` | MinerU 双模式提取器(V1无鉴权+V4批量+auto回退)，支持PDF物理拆分+合并，HTML链接保留 |
| `html_converter.py` | HTML→MD 批量转换，保留 `<a>` 链接为 Markdown `[text](url)`，过滤导航/页脚噪声 |
| `run.py` | 流水线入口，遍历领域目录批量处理 |

## 设计决策

- **引擎选择**：pymupdf 为主引擎，对中文 PDF 文本抽取质量最优
- **表格处理**：pdfplumber 提取 → Markdown table，便于 LLM 理解
- **阅读顺序**：按 block 坐标排序（y 优先 → x），暂不做复杂多栏检测
- **输出格式**：每份文档一个 `.md` 文件，保留页码标记

## 比赛规则约束

- ✅ 预处理阶段允许使用非 Qwen 模型（OCR、MinerU 等）
- ❌ 预处理产生的语义摘要/FAQ/知识库不得直接用于正式答题
- ❌ 非 Qwen 模型产生的向量/排序/召回结果不得参与答题

## 变更记录

| 日期 | 变更 | 说明 |
|------|------|------|
| 2026-06-12 | 全量提取完成 | 573文件 → 16.6M字符。V4 vlm 50 + V1 pipeline 139 + pymupdf 1 + HTML→MD 377 + TXT→MD 6 |
| 2026-06-12 | HTML链接保留 | 377个证监会HTML页面中的175个链接转为Markdown格式（133 PDF附件+42法规原文引用） |
| 2026-06-12 | 大文件物理拆分 | 对 >10MB PDF 本地拆分(≤20页/块) → V1处理 → MD合并，解决V1轻量API限制 |
| 2026-06-12 | MinerU双模式 | V1(无鉴权/20页/page_range) + V4(批量/Token/vlm) + auto自动回退 |
| 2026-06-12 | 升级 MinerU V4 | mineru_extractor.py 从 V1 迁移到 V4 API：批量上传+批量轮询，Bearer Token 鉴权 |
