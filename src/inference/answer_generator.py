"""
答案生成器：基于证据判断结果生成最终答案
"""
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class AnswerGenerator:
    """答案生成器，整合多选项判断结果"""

    def aggregate_verdicts(self, option_verdicts: dict[str, dict]) -> str:
        """整合逐选项判断，生成最终答案"""
        correct_options = []
        for opt_key in sorted(option_verdicts.keys()):
            if option_verdicts[opt_key].get("verdict") == "CORRECT":
                correct_options.append(opt_key)
        return "".join(correct_options) if correct_options else ""

    def format_for_submission(self, answer: str, answer_format: str) -> str:
        """格式化答案为提交规范"""
        answer = "".join(c for c in answer.upper() if c in "ABCD")
        if answer_format == "multi":
            return "".join(sorted(set(answer)))
        elif answer_format in ("mcq", "tf"):
            return answer[0] if answer else ""
        return answer
