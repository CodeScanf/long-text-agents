"""
动态压缩器：对过长的上下文进行摘要压缩，保留关键信息
"""
import threading

from src.utils.logger import setup_logger
from src.utils.token_counter import TokenUsage

logger = setup_logger(__name__)


class DynamicCompressor:
    """动态记忆压缩器，通过 LLM 对冗余上下文生成精简摘要

    跨题目压缩缓存: 同一 doc_id 的压缩结果在首次生成后缓存复用，
    避免重复压缩同一文档。
    """

    COMPRESSION_PROMPT = """你是一个金融文档信息压缩助手。请从以下文档片段中提取关键事实信息，
保留精确的数字、日期、比例、条款编号和权利义务关系。以简洁的要点形式输出。

需要压缩的文档片段：
---
{context}
---

关键事实摘要（保留所有精确数值和条款编号）："""

    def __init__(self, model_config: dict):
        self.model_config = model_config
        self._cache: dict[str, str] = {}  # doc_id → compressed_summary
        self._cache_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}

    def compress(self, memory_items: list[dict], llm_client=None) -> str:
        """压缩记忆条目，生成结构化摘要"""
        context = self._format_memory(memory_items)
        if not context.strip():
            return ""

        prompt = self.COMPRESSION_PROMPT.format(context=context)
        if llm_client:
            resp = llm_client.chat(
                messages=[{"role": "user", "content": prompt}],
                model=self._reasoning_model(),
                temperature=0.0,
                max_tokens=2048,
            )
            return resp.content if hasattr(resp, "content") else str(resp)
        logger.warning("无 LLM 客户端，使用简单截断压缩")
        return self._simple_truncate(context, max_chars=4096)

    def compress_evidence(self, evidence_chunks: list[dict], llm_client=None,
                          token_tracker=None, qid: str = "compress") -> str:
        """压缩证据块（带跨题缓存）

        同一 doc_id 的文档仅首次压缩时调用 LLM，后续直接复用缓存结果。
        合规: 压缩由 Qwen 完成，缓存为规则型 key-value 存储。
        """
        if not evidence_chunks:
            return ""

        # 按 doc_id 分组
        by_doc: dict[str, list[dict]] = {}
        for chunk in evidence_chunks:
            doc_id = chunk.get("doc_id", "unknown")
            by_doc.setdefault(doc_id, []).append(chunk)

        compressed_parts = []
        for doc_id, chunks in by_doc.items():
            chunk_key = "|".join(sorted(c.get("chunk_id", "") for c in chunks))
            cache_key = f"{doc_id}:{chunk_key}"
            key_lock = self._get_key_lock(cache_key)
            with key_lock:
                with self._cache_lock:
                    cached_summary = self._cache.get(cache_key)
                if cached_summary is not None:
                    # 命中同一组 chunk 的缓存；不按 doc_id 复用，避免跨题丢证据。
                    compressed_parts.append(
                        f"[{doc_id} - 缓存摘要]\n{cached_summary}"
                    )
                    logger.info(f"压缩缓存命中: {doc_id}")
                    continue

                # 未命中缓存 → 调用 LLM 压缩
                context = "\n---\n".join(
                    f"[{c.get('doc_id', '')}] {c.get('content', '')}"
                    for c in chunks
                )
                if llm_client:
                    prompt = self.COMPRESSION_PROMPT.format(context=context[:32000])
                    resp = llm_client.chat(
                        messages=[{"role": "user", "content": prompt}],
                        model=self._reasoning_model(),
                        temperature=0.0,
                        max_tokens=4096,
                    )
                    if token_tracker and hasattr(resp, "usage") and resp.usage:
                        token_tracker.record(qid, TokenUsage(
                            prompt_tokens=resp.usage.prompt_tokens,
                            completion_tokens=resp.usage.completion_tokens,
                        ))
                    summary = resp.content if hasattr(resp, "content") else str(resp)
                    if not summary.strip():
                        logger.warning(f"压缩结果为空，回退到截断证据: {doc_id}")
                        summary = self._simple_truncate(context, max_chars=4096)
                    else:
                        with self._cache_lock:
                            self._cache[cache_key] = summary  # 缓存同一组 chunk
                    compressed_parts.append(f"[{doc_id}]\n{summary}")
                else:
                    compressed_parts.append(
                        f"[{doc_id}]\n{self._simple_truncate(context, max_chars=4096)}"
                    )

        return "\n\n---\n\n".join(compressed_parts)

    def _get_key_lock(self, cache_key: str) -> threading.Lock:
        with self._cache_lock:
            if cache_key not in self._key_locks:
                self._key_locks[cache_key] = threading.Lock()
            return self._key_locks[cache_key]

    def _reasoning_model(self) -> str:
        return self.model_config.get("models", {}).get("reasoning", {}).get(
            "primary", "qwen-plus"
        )

    def _format_memory(self, items: list[dict]) -> str:
        lines = []
        for item in items:
            t = item.get("type", "")
            if t == "evidence":
                lines.append(f"[证据-{item.get('doc_id', '')}] {item.get('content', '')}")
            elif t == "reasoning":
                lines.append(f"[推理] {item.get('conclusion', '')}")
            elif t == "compressed_summary":
                lines.append(f"[摘要] {item.get('content', '')}")
        return "\n".join(lines)

    def _simple_truncate(self, text: str, max_chars: int = 4096) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n...(内容已截断)"

    def has_cache_for_doc(self, doc_id: str) -> bool:
        """该 doc_id 是否已有压缩摘要缓存"""
        prefix = f"{doc_id}:"
        with self._cache_lock:
            return any(k.startswith(prefix) and v.strip() for k, v in self._cache.items())

    def get_cached_summaries(self, doc_ids: list[str]) -> str:
        """按 doc_id 前缀匹配已有缓存，供同文档后续题目注入"""
        if not doc_ids:
            return ""
        parts = []
        with self._cache_lock:
            for doc_id in doc_ids:
                for key, summary in self._cache.items():
                    if key.startswith(f"{doc_id}:") and summary.strip():
                        parts.append(f"[{doc_id} - 历史摘要]\n{summary}")
                        break
        if parts:
            logger.info(f"注入历史摘要: {len(parts)} 个文档")
        return "\n\n---\n\n".join(parts)
