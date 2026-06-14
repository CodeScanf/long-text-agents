#!/bin/bash
# ============================================
# AFAC2026 赛题四 · 一键运行脚本
# ============================================
set -e

echo "========================================"
echo "  AFAC2026 赛题四 · 一键运行"
echo "========================================"

echo ""
echo "[1/3] 文档预处理..."
python src/preprocessing/run.py

echo ""
echo "[2/3] 构建检索索引..."
python src/indexing/build_index.py

echo ""
echo "[3/3] 运行 Agent 推理（A组）..."
python src/agent/run.py --set A --output output/answer_a.csv

echo ""
echo "========================================"
echo "  运行完成！结果见 output/"
echo "========================================"
