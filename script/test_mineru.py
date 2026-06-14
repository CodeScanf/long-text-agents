"""Test MinerU V4 extraction with a small PDF"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.mineru_extractor import MinerUExtractor
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# 找一个小 PDF 测试
import fitz

small_files = []
for pdf_path in sorted(Path("raw/insurance").glob("*.pdf")):
    doc = fitz.open(pdf_path)
    pages = doc.page_count
    doc.close()
    small_files.append((str(pdf_path), pages))
    print(f"{pdf_path.name}: {pages} 页")

# 选第一个 ≤ 200 页的文件（V4 支持最多 200 页）
target = None
for path, pages in small_files:
    if pages <= 200:
        target = path
        print(f"\n选择: {Path(path).name} ({pages} 页)")
        break

if not target:
    small_files.sort(key=lambda x: x[1])
    target = small_files[0][0]
    print(f"\n无 ≤200 页文件，选最小: {Path(target).name} ({small_files[0][1]} 页)")

if target:
    print(f"\n开始 V4 提取: {Path(target).name}")
    extractor = MinerUExtractor(language="ch", enable_table=True, enable_formula=True)
    result = extractor.extract_file(target, "processed_data/insurance")
    print(f"结果: {result}")
else:
    print("无 PDF 文件可测试")
