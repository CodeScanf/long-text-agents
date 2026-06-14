"""
后处理：答案清洗、准确率统计、结果汇总
"""
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class PostProcessor:
    """答案后处理器"""

    @staticmethod
    def clean_answer(raw_output: str, answer_format: str) -> str:
        """清洗原始模型输出为标准化答案"""
        import re
        cleaned = re.sub(r"[^ABCD]", "", raw_output.upper())
        if answer_format == "multi":
            return "".join(sorted(set(cleaned)))
        elif answer_format in ("mcq", "tf"):
            return cleaned[0] if cleaned else ""
        return cleaned

    @staticmethod
    def compute_accuracy(predictions: dict[str, str],
                         ground_truth: dict[str, str]) -> dict:
        """计算准确率"""
        correct = sum(1 for qid, gt in ground_truth.items()
                      if predictions.get(qid, "") == gt)
        total = len(ground_truth)
        errors = [{"qid": qid, "predicted": predictions.get(qid, ""), "ground_truth": gt}
                  for qid, gt in ground_truth.items() if predictions.get(qid, "") != gt]
        return {"accuracy": correct / total if total else 0, "correct": correct,
                "total": total, "errors": errors}

    @staticmethod
    def generate_summary(accuracy: dict, token_tracker) -> str:
        """生成评测摘要"""
        acc = accuracy["accuracy"]
        ts = token_tracker.token_score
        final = 100 * acc * (0.7 + 0.3 * ts)
        return "\n".join([
            "=" * 50,
            "  AFAC2026 赛题四 · 评测摘要",
            "=" * 50,
            f"  准确率:      {acc:.2%} ({accuracy['correct']}/{accuracy['total']})",
            f"  Total Tokens: {token_tracker.total_tokens:,}",
            f"  Token Score:  {ts:.4f}",
            f"  Final Score:  {final:.2f}",
            "=" * 50,
        ])
