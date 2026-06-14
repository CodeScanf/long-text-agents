"""
表格提取器：从 PDF 中识别和解析表格
"""
import pdfplumber
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class TableExtractor:
    """表格提取器，支持 pdfplumber 方案"""

    def __init__(self, config: dict):
        self.config = config

    def extract_from_pdf(self, pdf_path: str) -> list[dict]:
        """从 PDF 提取所有表格"""
        logger.info(f"提取表格: {pdf_path}")
        tables = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_tables = page.extract_tables()
                for t_idx, table in enumerate(page_tables):
                    if table:
                        tables.append({
                            "page": page_num,
                            "table_index": t_idx,
                            "headers": table[0] if table else [],
                            "rows": table[1:] if len(table) > 1 else [],
                        })
        return tables

    def tables_to_markdown(self, tables: list[dict]) -> str:
        """将表格列表转换为 Markdown 格式"""
        md_lines = []
        for t in tables:
            md_lines.append(f"\n### 表格 (第{t['page']}页)\n")
            if t["headers"]:
                md_lines.append("| " + " | ".join(str(h) for h in t["headers"]) + " |")
                md_lines.append("| " + " | ".join(["---"] * len(t["headers"])) + " |")
            for row in t["rows"]:
                md_lines.append("| " + " | ".join(str(c) if c else "" for c in row) + " |")
        return "\n".join(md_lines)
