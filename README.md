# AFAC2026 赛题四：金融长文本Agent的动态记忆压缩与高效问答

> **比赛页面**：[阿里云天池](https://tianchi.aliyun.com/competition/entrance/532486/information)  
> **出题方**：复旦大学  
> **题型**：AI 大模型赛 · 挑战组

## 项目简介

在金融长文档问答任务中，设计 **Agent 层面的记忆流转、动态压缩和上下文优化策略**，提高长文本阅读理解准确率的同时控制 Token 消耗。

- **5个金融领域**：保险条款、监管法规、金融合同、财务报表、行业研报
- **200道题目**：A榜 100（提供 doc_ids）+ B榜 100（不提供 doc_ids）
- **核心约束**：推理阶段仅使用 Qwen 系列模型（通过阿里云百炼 API）

## 目录结构

```
long-text-agents/
├── raw/                       # 原始文档（PDF/TXT/HTML）
│   ├── insurance/             #   保险条款
│   ├── regulatory/            #   监管法规（含 html/attachments/txt）
│   ├── financial_contracts/   #   金融合同
│   ├── financial_reports/     #   财务报表
│   └── research/              #   行业研报
├── questions/                 # 题目数据（JSON）
│   ├── set_a/                 #   A榜题目
│   └── set_b/                 #   B榜题目
├── processed_data/            # 预处理后的结构化文本
│   ├── insurance/
│   ├── regulatory/
│   ├── financial_contracts/
│   ├── financial_reports/
│   └── research/
├── src/                       # 源代码
│   ├── preprocessing/         #   文档解析、OCR、表格提取、版面分析
│   ├── indexing/              #   关键词索引、结构索引、检索引擎
│   ├── agent/                 #   Agent 系统（记忆管理、推理引擎）
│   │   ├── memory/            #     动态记忆压缩、上下文优化
│   │   └── reasoning/         #     思维链、证据判断
│   ├── inference/             #   答案生成、校验、后处理
│   └── utils/                 #   工具函数（Token计数、日志、IO）
├── script/                    # 可复现运行脚本
│   ├── run_full_pipeline.py   #   全量推理流水线
│   └── test_single_question.py #  单题调试工具
├── config/                    # 配置文件
│   ├── config.yaml            #   系统配置
│   └── model_config.yaml      #   模型/API 配置
├── logs/                      # 实验记录
│   └── parse_errors/          #   答案解析失败详情
├── output/                    # 输出结果
│   ├── answer.csv             #   提交答案
│   ├── evidence.json          #   证据追溯
│   ├── index/                 #   BM25索引
│   ├── intermediate/          #   中间结果
│   └── versions/              #   历史答案版本
├── tests/                     # 单元测试
│   └── test_answer_validator.py
├── notebooks/                 # Jupyter 探索笔记
├── docs/                      # 文档
├── requirements.txt           # Python 依赖
├── .env.example               # 环境变量模板
├── .gitignore
└── README.md
```

## 快速开始

### 1. 环境准备

建议使用项目虚拟环境运行，避免系统 `python` / `pip` 指向不同解释器导致依赖不可见。

```powershell
# Windows PowerShell: 创建并激活虚拟环境（如 .venv 已存在可直接激活）
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装依赖
python -m pip install -r requirements.txt

# 配置 API Key
copy .env.example .env
# 编辑 .env: DASHSCOPE_API_KEY（阿里云百炼 Qwen）
#           MINERU_API_KEY（可选，V4 vlm 更高质量提取）
```

如果不激活虚拟环境，也请显式使用 `.venv` 的解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 文档预处理（一键）

```bash
# 全部文档: PDF + HTML + TXT → 结构化 Markdown
python -m src.preprocessing.run

# 指定 MinerU 模式
python -m src.preprocessing.run --mode v1     # 免费无限额（推荐）
python -m src.preprocessing.run --mode v4     # vlm 更高质量（需 Token）
python -m src.preprocessing.run --mode auto   # 智能回退（默认）

# 单个领域 / 跳过指定格式
python -m src.preprocessing.run --domain insurance
python -m src.preprocessing.run --skip-pdf    # 仅处理 HTML/TXT
```

**输出：** `processed_data/` 下 573 个 `.md` 文件，约 16.6M 字符。

| 领域 | 文件 | 格式 | 引擎 |
|------|------|------|------|
| insurance | 16 | PDF | MinerU V4 vlm |
| research | 20 | PDF | MinerU V4 vlm |
| financial_contracts | 14 | PDF | MinerU V4 vlm |
| financial_reports | 10 | PDF | MinerU V1 + pymupdf |
| regulatory/attachments | 130 | PDF | MinerU V1 + pymupdf |
| regulatory/html | 377 | HTML | 本地解析 + 链接保留 |
| regulatory/txt | 6 | TXT | 章节识别 |

### 3. 运行流程

```powershell
# Step 1: 文档预处理 ✅
python -m src.preprocessing.run

# Step 2: 构建 BM25 关键词索引
python -m src.indexing.build_index

# Step 3: 运行 Agent 推理（简单入口，支持题目级并发）
python -m src.agent.run --set A --output output/answer.csv --workers 5
```

推荐使用完整流水线脚本，支持索引加载/构建、断点续跑、自动保存、证据输出和题目级并发：

```powershell
# A 组全量推理（全新运行，忽略已有 checkpoint）
python script/run_full_pipeline.py --splits A --no-resume

# A 组，默认并发数来自 config/model_config.yaml 的 rate_limit.concurrent_requests
python script/run_full_pipeline.py --splits A

# A/B 两组，显式指定 5 路并发
python script/run_full_pipeline.py --splits A B --workers 5
```

### 4. 单题调试

```powershell
# 测试单个题目（不跑全量，快速验证 prompt 改动）
python script/test_single_question.py res_a_006

# 批量测试多个题目
python script/test_single_question.py fc_a_012 fc_a_020 fin_a_014
```

### 5. 答案版本管理

每次有意义的推理结果备份到 `output/versions/`，附分数：

```
output/versions/
├── OPTIMIZATION_LOG.md          # 优化迭代日志
├── answer_v5_64.8.csv           # 保守策略版本
├── answer_v7_69.4.csv           # 中性策略版本(当前最优)
└── ...
```

并发说明：

- `--workers` 是题目级并发数；默认使用 `config/model_config.yaml` 中的 `rate_limit.concurrent_requests`。
- Qwen API 请求仍由 `QwenClient` 内部限流控制，遵守 `requests_per_minute` 和 `concurrent_requests`。
- checkpoint、intermediate、`answer.csv`、`evidence.json` 均由主线程写入，避免并发写文件。
- 输出顺序按题目加载顺序保存，不受并发完成顺序影响。

## 解题流程

```
文档预处理 → 索引构建 → 题目解析 → 证据检索 → 推理作答 → 答案校验 → 结果汇总
    ✅           ✅           ✅           ✅           ✅           ✅           ✅
```

## 成绩进展

| 版本 | 分数 | Token | 策略 | 说明 |
|------|:----:|-------|------|------|
| Baseline | 15% | 7.5M | 全文输入 Qwen-plus | 官方基线 |
| v2 | ~61 | 1,763K | top_k=20, max_tokens=2048 | 大量截断(14题) |
| v5 | 64.8 | 1,013K | 保守策略(错选>漏选) | 2空答案 |
| **v7** | **69.4** | **1,021K** | **中性策略+逐选项判断** | **0空答案,0截断** |

> 详细优化日志: `output/versions/OPTIMIZATION_LOG.md`

## 评测指标

```
FinalScore = 100 × Accuracy × (0.7 + 0.3 × TokenScore)
TokenScore = max(0, min(1, (5,000,000 - TotalTokens) / 5,000,000))
```

## 模型使用限制

- **预处理阶段**：✅ 允许使用多种工具和非 Qwen 模型
- **推理问答阶段**：❌ 必须严格使用 Qwen 系列模型（通过阿里云百炼 API）
- **边界限制**：❌ 不得使用非 Qwen 模型产生的语义召回/排序/过滤结果参与正式答题

## 本地环境排查

如果运行时出现 `ModuleNotFoundError: No module named 'dotenv'`、`No module named 'yaml'` 或 `No module named 'pytest'`，通常是当前 `python` 没有使用项目虚拟环境。

检查当前解释器：

```powershell
python --version
python -c "import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix)"
```

检查 `.venv` 解释器：

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import yaml, dotenv, openai, rank_bm25; print('ok')"
```

注意：不要混用不同解释器的 `python` 和 `pip`。安装依赖时优先使用：

```powershell
python -m pip install -r requirements.txt
```

或：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 代码审核提交（B榜前15名）

```
submission.zip
├── answer.csv
├── evidence.json
├── processed_data/
├── agent/
├── script/
├── logs/
├── requirements.txt
└── README.md
```

## 参考资料

- [比赛官方页面](https://tianchi.aliyun.com/competition/entrance/532486/information)
- [AFAC 大赛主页](https://afac.alipay.com/)
- 官方答疑群（钉钉）：174890011923
