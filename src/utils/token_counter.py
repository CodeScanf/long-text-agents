"""
Token 计数器：追踪 API 调用全过程的 Token 消耗
"""
import threading
from dataclasses import dataclass, field

TOKEN_BUDGET = 5_000_000


@dataclass
class TokenUsage:
    """单次 API 调用 Token 用量"""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class TokenTracker:
    """全局 Token 追踪器，按题目记录消耗"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    per_question: dict = field(default_factory=dict)  # qid -> TokenUsage
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record(self, qid: str, usage: TokenUsage):
        with self._lock:
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens
            if qid not in self.per_question:
                self.per_question[qid] = TokenUsage()
            existing = self.per_question[qid]
            existing.prompt_tokens += usage.prompt_tokens
            existing.completion_tokens += usage.completion_tokens

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self.prompt_tokens + self.completion_tokens

    @property
    def token_score(self) -> float:
        """Token 效率得分: max(0, min(1, (Budget - Total) / Budget))"""
        total_tokens = self.total_tokens
        return max(0.0, min(1.0, (TOKEN_BUDGET - total_tokens) / TOKEN_BUDGET))

    def get_question_usage(self, qid: str) -> TokenUsage | None:
        """获取单题 Token 用量快照。"""
        with self._lock:
            usage = self.per_question.get(qid)
            if not usage:
                return None
            return TokenUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
            )

    def to_csv_rows(self) -> list[dict]:
        """导出为提交 CSV 的行格式（含 summary 行）"""
        with self._lock:
            prompt_tokens = self.prompt_tokens
            completion_tokens = self.completion_tokens
            per_question = [
                (qid, TokenUsage(
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                ))
                for qid, usage in self.per_question.items()
            ]

        rows = [{
            "qid": "summary",
            "answer": "",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }]
        for qid, usage in per_question:
            rows.append({
                "qid": qid,
                "answer": "",
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total,
            })
        return rows
