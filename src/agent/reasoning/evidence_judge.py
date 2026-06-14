"""
证据判断器：基于检索到的文档证据逐项判断选项真伪
"""
import re

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class EvidenceJudge:
    """证据判断器，逐选项验证"""

    JUDGE_SYSTEM_PROMPT = """你是一个金融文档审查专家。你的任务是基于提供的文档片段，
判断某个选项陈述是否正确。请严格依据文档内容，不要使用外部知识。

请先简要说明理由，引用具体的文档条款或数据。
最后必须单独输出一行，格式严格为：
VERDICT: CORRECT
或
VERDICT: INCORRECT
或
VERDICT: UNCERTAIN"""

    JUDGE_USER_TEMPLATE = """## 陈述
{statement}

## 文档证据
{evidence}

请判断以上陈述的正确性。"""

    def __init__(self, config: dict = None):
        self.config = config or {}

    def build_prompt(self, statement: str, evidence_text: str) -> tuple[str, str]:
        return self.JUDGE_SYSTEM_PROMPT, self.JUDGE_USER_TEMPLATE.format(
            statement=statement, evidence=evidence_text,
        )

    def parse_verdict(self, response: str) -> dict:
        """解析判断结果。

        注意 INCORRECT 包含 CORRECT 子串，必须使用完整词匹配，
        不能简单用 ``"CORRECT" in text`` 判断。
        """
        text = response.strip() if response else ""
        upper = text.upper()

        verdict = "UNCERTAIN"
        label_matches = re.findall(
            r"(?:VERDICT|判断结果|结论)\s*[：:]\s*(UNCERTAIN|INCORRECT|CORRECT)\b",
            upper,
        )
        if label_matches:
            verdict = label_matches[-1]
        else:
            # 兜底只匹配完整词，并以最后出现的 verdict 为准。
            word_matches = re.findall(r"\b(UNCERTAIN|INCORRECT|CORRECT)\b", upper)
            if word_matches:
                verdict = word_matches[-1]

        lines = [line.strip() for line in text.split("\n") if line.strip()]
        reason_lines = [line for line in lines if not re.search(
            r"^(?:VERDICT|判断结果|结论)\s*[：:]",
            line,
            re.IGNORECASE,
        )]
        reason = reason_lines[-1] if reason_lines else text
        return {"verdict": verdict, "reason": reason}
