"""
上下文窗口管理器：优化输入 Token 消耗，控制上下文长度
"""
import re

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

try:
    import html2text
except ImportError:
    html2text = None

_HTML2MD = None
if html2text is not None:
    _HTML2MD = html2text.HTML2Text()
    _HTML2MD.body_width = 0
    _HTML2MD.ignore_links = False
    _HTML2MD.ignore_images = True
    _HTML2MD.ignore_emphasis = False
    _HTML2MD.protect_links = True
    _HTML2MD.unicode_snob = True


class ContextManager:
    """上下文窗口管理，Token 预算控制和上下文裁剪"""

    def __init__(self, config: dict):
        self.max_tokens = config.get("max_context_tokens", 128000)
        self.compression_threshold = config.get("compression_threshold", 0.85)
        self.chars_per_token = 1.5  # 中文粗略估算

    def estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.chars_per_token)

    def fit_evidence_to_window(self, evidence_chunks: list[dict],
                                max_evidence_tokens: int = 25000) -> list[dict]:
        """按 Token 预算筛选证据块"""
        selected = []
        current_tokens = 0
        for chunk in sorted(evidence_chunks, key=lambda x: x.get("score", 0), reverse=True):
            chunk_tokens = self.estimate_tokens(chunk.get("content", ""))
            if current_tokens + chunk_tokens > max_evidence_tokens:
                # 不要因一个过大的高分 chunk 阻断后续较小证据。
                if not selected:
                    trimmed = chunk.copy()
                    max_chars = int(max_evidence_tokens * self.chars_per_token)
                    trimmed["content"] = trimmed.get("content", "")[:max_chars]
                    selected.append(trimmed)
                    current_tokens += self.estimate_tokens(trimmed.get("content", ""))
                continue
            selected.append(chunk)
            current_tokens += chunk_tokens
        logger.info(f"上下文筛选：{len(selected)}/{len(evidence_chunks)} 块，≈{current_tokens}t")
        return selected

    def should_compress(self, current_tokens: int) -> bool:
        return current_tokens / self.max_tokens > self.compression_threshold

    @staticmethod
    def strip_enhanced(text: str) -> str:
        """去掉 <!--ENHANCED--> 块"""
        idx = text.find("<!--ENHANCED-->")
        if idx != -1:
            return text[:idx].rstrip()
        return text

    @staticmethod
    def html_to_markdown(text: str) -> str:
        """将内容中的 HTML 转换为 Markdown（方便 Qwen 阅读表格）"""
        if "<table" not in text and "<tr" not in text:
            return text
        if _HTML2MD is None:
            return re.sub(r"<[^>]+>", " ", text)
        try:
            return _HTML2MD.handle(text)
        except Exception:
            return text

    def merge_evidence(self, chunks: list[dict]) -> str:
        """合并证据块为上下文字符串（HTML表格→Markdown，精简元数据）"""
        parts = []
        for chunk in chunks:
            source = chunk.get("doc_id", "?")
            section = chunk.get("section", "")
            option = chunk.get("option", "")
            meta = f"doc:{source}"
            if section:
                meta += f" sec:{section[:40]}"
            if option:
                meta += f" opt:{option}"
            content = self.strip_enhanced(chunk.get("content", ""))
            content = self.html_to_markdown(content)
            parts.append(f"### [{meta}]\n{content}")
        return "\n\n---\n\n".join(parts)
