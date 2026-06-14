"""
上下文窗口管理器：优化输入 Token 消耗，控制上下文长度
"""
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ContextManager:
    """上下文窗口管理，Token 预算控制和上下文裁剪"""

    def __init__(self, config: dict):
        self.max_tokens = config.get("max_context_tokens", 128000)
        self.compression_threshold = config.get("compression_threshold", 0.85)
        self.chars_per_token = 1.5  # 中文粗略估算

    def estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.chars_per_token)

    def fit_evidence_to_window(self, evidence_chunks: list[dict],
                                max_evidence_tokens: int = 80000) -> list[dict]:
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

    def merge_evidence(self, chunks: list[dict]) -> str:
        """合并证据块为上下文字符串"""
        parts = []
        for chunk in chunks:
            source = chunk.get("doc_id", "未知")
            section = chunk.get("section", "")
            chunk_id = chunk.get("chunk_id", "")
            score = chunk.get("score", 0)
            option = chunk.get("option", "")
            meta = f"doc_id={source} | section={section} | chunk_id={chunk_id} | score={score:.4f}"
            if option:
                meta += f" | option={option}"
            parts.append(f"### [{meta}]\n{chunk.get('content', '')}")
        return "\n\n---\n\n".join(parts)
