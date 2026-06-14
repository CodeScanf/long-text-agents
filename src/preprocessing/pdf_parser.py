"""
PDF 解析器：文本抽取、阅读顺序还原、结构化输出
"""
import fitz  # pymupdf
from pathlib import Path
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class PDFParser:
    """PDF 文档解析器，支持文本抽取和版面结构保留"""

    def __init__(self, config: dict):
        self.preserve_layout = config.get("preserve_layout", True)

    def parse(self, pdf_path: str) -> dict:
        """解析 PDF 文件，返回结构化文档"""
        logger.info(f"解析 PDF: {pdf_path}")
        doc = fitz.open(pdf_path)
        pages = []
        for page_num, page in enumerate(doc, start=1):
            page_data = {
                "page_num": page_num,
                "text": page.get_text("text"),
                "blocks": self._extract_blocks(page),
            }
            pages.append(page_data)
        doc.close()
        return {
            "doc_id": Path(pdf_path).stem,
            "path": str(pdf_path),
            "pages": pages,
        }

    def _extract_blocks(self, page) -> list[dict]:
        """提取页面文本块，保留阅读顺序"""
        blocks = []
        for block in page.get_text("blocks"):
            x0, y0, x1, y1, text, block_type, block_no = block
            blocks.append({
                "bbox": [x0, y0, x1, y1],
                "text": text.strip(),
                "type": "text" if block_type == 0 else "image",
            })
        return blocks

    def to_structured_text(self, parsed: dict) -> str:
        """将解析结果合并为结构化文本，保留标题和段落层次"""
        lines = []
        if parsed.get("title"):
            lines.append(f"# {parsed['title']}\n")
        for page in parsed.get("pages", []):
            lines.append(f"\n## 第{page['page_num']}页\n")
            for block in page.get("blocks", []):
                if block["type"] == "text":
                    lines.append(block["text"])
        return "\n".join(lines)
