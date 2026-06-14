"""
记忆管理器：在多轮推理过程中保留关键事实，淘汰冗余信息
"""
import threading

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class MemoryManager:
    """Agent 记忆管理器，维护工作记忆和长期记忆"""

    def __init__(self, config: dict):
        self.max_tokens = config.get("max_context_tokens", 128000)
        self.compression_threshold = config.get("compression_threshold", 0.85)
        self.key_info_preservation = config.get("key_info_preservation", True)
        self.working_memory: list[dict] = []
        self.long_term_memory: dict[str, list[dict]] = {}
        self._lock = threading.RLock()

    def add_evidence(self, qid: str, evidence: list[dict]):
        with self._lock:
            for ev in evidence:
                self.working_memory.append({
                    "qid": qid,
                    "type": "evidence",
                    "doc_id": ev.get("doc_id"),
                    "content": ev.get("content", ""),
                    "score": ev.get("score", 0),
                })

    def add_reasoning(self, qid: str, step: str, conclusion: str):
        with self._lock:
            self.working_memory.append({
                "qid": qid,
                "type": "reasoning",
                "step": step,
                "conclusion": conclusion,
            })

    def should_compress(self, current_tokens: int) -> bool:
        return current_tokens / self.max_tokens > self.compression_threshold

    def compress(self, compressor) -> str:
        logger.info("触发记忆压缩...")
        with self._lock:
            memory_snapshot = list(self.working_memory)
        summary = compressor.compress(memory_snapshot)
        with self._lock:
            if self.key_info_preservation:
                for item in memory_snapshot:
                    if item.get("type") == "evidence" and item.get("score", 0) > 0.5:
                        domain = item.get("domain", "general")
                        self.long_term_memory.setdefault(domain, []).append(item)
            self.working_memory = [{"type": "compressed_summary", "content": summary}]
        return summary

    def get_context_for_question(self, qid: str) -> str:
        with self._lock:
            relevant = [m.copy() for m in self.working_memory if m.get("qid") == qid]
        return "\n\n".join(
            item.get("content", item.get("conclusion", "")) for item in relevant
        )

    def clear_question(self, qid: str):
        with self._lock:
            self.working_memory = [m for m in self.working_memory if m.get("qid") != qid]
