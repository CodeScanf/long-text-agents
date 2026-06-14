"""
答案校验器：确保输出符合比赛提交格式规范（纯规则，无模型依赖）

合规约束:
  - ✅ 纯规则校验（字母序、去重、格式检查、一致性检测）
  - ❌ 不使用任何模型进行答案质量判断
"""
import re
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class AnswerValidator:
    """答案格式校验器 — 符合赛题提交规范 + 异常检测"""

    @staticmethod
    def validate(answer: str, answer_format: str) -> tuple:
        """校验答案格式，返回 (is_valid, corrected_answer, warnings)"""
        warnings = []
        if not answer or not answer.strip():
            return False, "", ["空答案"]

        cleaned = re.sub(r"[^ABCD]", "", answer.upper())

        if answer_format == "mcq":
            if len(cleaned) == 0:
                return False, "", ["无法提取有效字母"]
            if len(cleaned) > 1:
                warnings.append(f"单选含多字母 '{cleaned}'，取首个")
            return True, cleaned[0], warnings

        elif answer_format == "multi":
            if len(cleaned) == 0:
                return False, "", ["无法提取有效字母"]
            result = "".join(sorted(set(cleaned)))
            if len(result) == 1:
                warnings.append(f"多选仅1项 {result}（可能遗漏）")
            if len(result) == 4:
                warnings.append(f"多选全选 {result}（可能过于激进）")
            return True, result, warnings

        elif answer_format == "tf":
            if cleaned and cleaned[0] in ("A", "B"):
                return True, cleaned[0], []
            return False, "", [f"判断题答案 '{answer}' 非 A/B"]

        return False, "", [f"未知题型: {answer_format}"]

    @staticmethod
    def batch_validate(answers: dict[str, str],
                       questions: list[dict]) -> dict[str, str]:
        """批量校验答案，输出全局异常统计"""
        validated = {}
        fmt_map = {q["qid"]: q.get("answer_format", "mcq") for q in questions}
        empty_count = 0
        warn_count = 0

        for qid, answer in answers.items():
            fmt = fmt_map.get(qid, "mcq")
            is_valid, corrected, warns = AnswerValidator.validate(answer, fmt)

            if not is_valid:
                logger.warning(f"答案无效: {qid} = '{answer}'")
                empty_count += 1
            elif warns:
                warn_count += 1
                logger.warning(f"答案异常: {qid} = '{corrected}' ({'; '.join(warns)})")

            validated[qid] = corrected if is_valid else ""

        # 全局偏置检测
        all_vals = [v for v in validated.values() if v]
        if all_vals:
            unique = set(all_vals)
            if len(unique) == 1:
                logger.warning(
                    f"异常: 全部 {len(all_vals)} 题答案均为 '{list(unique)[0]}'，可能存在模型偏置"
                )

        logger.info(f"校验完成: {len(validated)} 题, 空答案 {empty_count}, 异常 {warn_count}")
        return validated
