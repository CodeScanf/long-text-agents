"""
版面分析器：识别文档结构（标题、段落、条款编号、章节等）
"""
import re
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class LayoutAnalyzer:
    """版面结构分析，识别金融文档的层级结构"""

    SECTION_PATTERNS = [
        re.compile(r"^第[一二三四五六七八九十百千]+[章节条]"),
        re.compile(r"^[第]?\s*(\d+)[\.、．]\s*"),
        re.compile(r"^（[一二三四五六七八九十]+）"),
        re.compile(r"^[\(（]\d+[\)）]"),
    ]

    CLAUSE_PATTERN = re.compile(r"^第[一二三四五六七八九十百千]+条")

    def analyze(self, text: str) -> list[dict]:
        """分析文本结构，识别章节和条款边界"""
        lines = text.split("\n")
        sections = []
        current_section = None

        for line in lines:
            line = line.strip()
            if not line:
                continue
            section_type = self._detect_section_type(line)
            if section_type:
                if current_section:
                    sections.append(current_section)
                current_section = {
                    "type": section_type,
                    "heading": line,
                    "content": [],
                    "clause_number": self._extract_clause_number(line),
                }
            elif current_section:
                current_section["content"].append(line)

        if current_section:
            sections.append(current_section)
        return sections

    def _detect_section_type(self, line: str) -> str | None:
        for pattern in self.SECTION_PATTERNS:
            if pattern.match(line):
                return "section"
        if self.CLAUSE_PATTERN.match(line):
            return "clause"
        if len(line) < 50 and not line.endswith("。"):
            return "heading"
        return None

    def _extract_clause_number(self, line: str) -> str | None:
        match = self.CLAUSE_PATTERN.search(line)
        return match.group(0) if match else None
