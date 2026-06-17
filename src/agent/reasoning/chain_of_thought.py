"""
思维链推理：引导 Qwen 模型进行多步推理
"""
import re
import json
from pathlib import Path
from datetime import datetime
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

PARSE_ERROR_DIR = Path("logs/parse_errors")
PARSE_ERROR_DIR.mkdir(parents=True, exist_ok=True)


class ChainOfThought:
    """思维链提示模板和推理执行"""

    COT_SYSTEM_PROMPT = """金融文档问答专家。基于文档证据逐项判断选项。"""

    # ── 三段式 CoT User Prompt（mcq/multi） ─────────────────
    COT_USER_TEMPLATE = """## 题目
{question}

## 选项
{options}

## 证据
{evidence}

【三段式推理】
步骤1 证据映射：标注每段证据与本题关联度（🟢直接相关 🟡部分相关 🔴无关）
⚠️ 多文档防混淆：每个doc的数值/条款仅适用于该文档，不得跨产品/公司借用。
   如"产品A的现金价值"和"产品B的现金价值"是不同的，只取与选项对应的。
步骤2 逐项判断：仅用🟢🟡证据，三级判定：
- CONFIRMED_CORRECT = 有明确字面证据支持（数字/条款号/日期完全匹配）
- INCORRECT = 证据明确矛盾或相反
- EVIDENCE_GAP = 证据不足（视为不选）
步骤3 汇总：收集所有CONFIRMED_CORRECT → 字母序输出

多选规则：无部分分，漏选=错选=0分。仅选有明确证据支撑的。
若全标CORRECT → 逐项重检。

输出格式：
A: CONFIRMED_CORRECT — [doc:X] 条款X.X: "..." ✓
B: INCORRECT — [doc:Y] 条款Y.Y: "..." 与选项矛盾 ✗
...
FINAL_ANSWER: <字母>"""

    # ── 判断题专用 User Prompt ────────────────────────────
    TF_USER_TEMPLATE = """## 题目
{question}

## 选项
{options}

## 证据
{evidence}

【判断题判断规则】
⚠️ 关键：选A=陈述正确，选B=陈述错误
三步验证：
1. 找出证据中与本题直接相关的条款/数据
2. 逐句对比：证据原文究竟说了什么 vs 选项在说什么
3. 一致→A，矛盾→B

特别注意"不/未/除...外/除非"等否定词和"以上/以下/超过"等临界词。

格式：
证据原文：...
选项声称：...
判断：一致/矛盾 → 结论A/B
FINAL_ANSWER: <A或B>"""

    FINAL_OUTPUT_INSTRUCTION = """

⚠️ 格式硬约束：FINAL_ANSWER 必须在最后一行，之后不能有任何内容！
单选→单字母，多选→字母序拼接，判断→A/B。"""

    _STRICT_FINAL_PATTERNS = [
        re.compile(r"^\s*FINAL_ANSWER\s*[：:]\s*([ABCD\s,，、/]+)\s*$", re.IGNORECASE | re.MULTILINE),
        re.compile(r'"answer"\s*:\s*"([ABCD\s,，、/]+)"', re.IGNORECASE),
    ]
    _TAIL_ANSWER_PATTERNS = [
        *_STRICT_FINAL_PATTERNS,
        re.compile(r"(?:最终答案|正确答案|答案|Answer)\s*[：:]\s*([ABCD\s,，、/]+)", re.IGNORECASE),
        re.compile(r"(?:综上|综上所述|因此|所以)\s*[，,]\s*(?:正确选项[为是]?|答案[为是]?|应选|选择)\s*([ABCD\s,，、/]+)", re.IGNORECASE),
        re.compile(r"(?:正确选项[为是]?|应选|选择|答案为)\s*([ABCD\s,，、/]+)(?:\s*[，,。.])", re.IGNORECASE),
    ]

    def __init__(self, config: dict):
        self.enabled = config.get("chain_of_thought", True)

    def build_prompt(self, question: dict, evidence_text: str) -> tuple[str, str]:
        """构建思维链提示（按领域+题型选择模板）"""
        domain = question.get("domain", "")
        answer_format = question.get("answer_format", "mcq")

        # 系统提示 = 领域精简Prompt + 格式约束
        system_prompt = self._get_domain_prompt(domain) + self.FINAL_OUTPUT_INSTRUCTION

        # 用户提示 = 题型专用模板
        options_text = "\n".join(
            f"{k}: {v}" for k, v in question.get("options", {}).items()
        )

        if answer_format == "tf":
            user_prompt = self.TF_USER_TEMPLATE.format(
                question=question.get("question", ""),
                options=options_text,
                evidence=evidence_text,
            )
        else:
            user_prompt = self.COT_USER_TEMPLATE.format(
                question=question.get("question", ""),
                options=options_text,
                evidence=evidence_text,
            )
        return system_prompt, user_prompt

    @staticmethod
    def _get_domain_prompt(domain: str) -> str:
        """根据领域返回专属 system prompt"""
        if domain == "insurance":
            return _INSURANCE_PROMPT
        elif domain == "regulatory":
            return _REGULATORY_PROMPT
        elif domain == "financial_contracts":
            return _CONTRACTS_PROMPT
        elif domain == "financial_reports":
            return _REPORTS_PROMPT
        elif domain == "research":
            return _RESEARCH_PROMPT
        return ChainOfThought.COT_SYSTEM_PROMPT

    def parse_response(self, response: str, answer_format: str,
                       question: dict | None = None) -> str:
        """从思维链响应中提取最终答案。

        优先只信任 FINAL_ANSWER / 答案标记，避免从推理正文中误抽取
        A/B/C/D。兜底也只检查最后几行。
        """
        if not response or not response.strip():
            self._log_error(response, answer_format, question, "空响应")
            return ""

        cleaned = self._strip_thinking(response)
        lines = [line.strip() for line in cleaned.strip().split("\n") if line.strip()]

        # L1: 仅严格的 FINAL_ANSWER / JSON answer 允许在全文中直接命中。
        for pat in self._STRICT_FINAL_PATTERNS:
            matches = pat.findall(cleaned)
            if matches:
                answer = self._fmt(matches[-1], answer_format)
                if answer:
                    return answer

        # L2: 仅在最后几行中允许更宽松的答案标签。
        tail = "\n".join(lines[-5:])
        for pat in self._TAIL_ANSWER_PATTERNS:
            matches = pat.findall(tail)
            if matches:
                answer = self._fmt(matches[-1], answer_format)
                if answer:
                    return answer

        for line in reversed(lines[-3:]):
            line_u = line.upper()
            m = re.fullmatch(r"(?:[\s　]*)([ABCD]{1,4})(?:[\s　]*)", line_u)
            if m:
                return self._fmt(m.group(1), answer_format)
            m = re.search(r"(?:选|选择)\s*([ABCD]{1,4})\s*$", line_u)
            if m:
                return self._fmt(m.group(1), answer_format)

        # L3: 关键词匹配只作为最后兜底，且仅用于模型明确复述了选项文本的情况。
        if question and question.get("options"):
            result = self._keyword_match(cleaned, question["options"])
            if result:
                return self._fmt(result, answer_format)

        # L4 TRUNCATION FALLBACK: 响应可能被截断，从尾部推理中提取选项判断
        if question and question.get("options"):
            result = self._truncation_fallback(cleaned, question, answer_format)
            if result:
                logger.warning(f"截断兜底提取: {result} (原始响应可能被截断)")
                return result

        self._log_error(response, answer_format, question, "未找到可信最终答案标记")
        return ""

    # ── 内部方法 ──────────────────────────────────────────────

    def _strip_thinking(self, text: str) -> str:
        text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?thinking>", "", text, flags=re.IGNORECASE)
        return text.strip()

    def _fmt(self, raw: str, answer_format: str) -> str:
        letters = "".join(c for c in raw.strip().upper() if c in "ABCD")
        if not letters:
            return ""
        if answer_format == "multi":
            return "".join(sorted(set(letters)))
        if answer_format == "tf":
            return letters[0] if letters[0] in "AB" else ""
        return letters[0]

    def _keyword_match(self, text: str, options: dict) -> str:
        text_l = text.lower()
        matched = []
        for letter, opt_text in options.items():
            if opt_text[:15].lower() in text_l:
                matched.append(letter)
        return "".join(matched) if matched else ""

    def _truncation_fallback(self, text: str, question: dict, answer_format: str) -> str:
        """截断兜底：从尾部推理中提取选项 CORRECT/CONFIRMED_CORRECT 判断。"""
        tail = text[-800:] if len(text) > 800 else text
        correct = set()

        for letter in "ABCD":
            if letter not in question.get("options", {}):
                continue
            # CONFIRMED_CORRECT / 结论：CORRECT
            letter_positions = [m.start() for m in re.finditer(rf"\b{letter}\b", tail)]
            for pos in letter_positions:
                after = tail[pos:pos+200]
                if re.search(r"结论\s*[：:]\s*(?:CONFIRMED_)?CORRECT\b", after, re.IGNORECASE):
                    correct.add(letter)
                    break
            # "A: CONFIRMED_CORRECT" 或 "A: CORRECT"
            if letter not in correct and re.search(
                rf"{letter}\s*[:：]\s*(?:CONFIRMED_)?CORRECT\b", tail, re.IGNORECASE
            ):
                correct.add(letter)
            # 中文: "选项A 正确"
            if letter not in correct and re.search(
                rf"(?:选项\s*{letter}|{letter}\s*[\.、．])\s*(?:正确|对的|成立|符合|是)",
                tail, re.IGNORECASE
            ):
                correct.add(letter)
            # "因此/所以/答案[为是]?/最终答案" 后紧跟字母
            m = re.search(rf"(?:因此|所以|答案[为是]?|最终答案)\s*[：:，,\s]*({letter})\b", tail)
            if m:
                correct.add(m.group(1))

        result = "".join(sorted(correct))
        if not result and answer_format in ("mcq", "tf"):
            found = re.findall(r"\b([ABCD])\b", tail[-80:])
            if found:
                result = found[-1]
        return result if result else ""

    def _log_error(self, raw: str, fmt: str, question: dict | None, reason: str):
        qid = question.get("qid", "unknown") if question else "unknown"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        err_file = PARSE_ERROR_DIR / f"parse_error_{qid}_{ts}.json"
        try:
            with open(err_file, "w", encoding="utf-8") as f:
                json.dump({
                    "qid": qid, "answer_format": fmt, "reason": reason,
                    "raw_response": raw[:2000] if raw else "(empty)",
                    "timestamp": datetime.now().isoformat(),
                }, f, ensure_ascii=False, indent=2)
            logger.warning(f"答案解析失败 [{qid}]: {reason} → {err_file.name}")
        except Exception:
            logger.warning(f"答案解析失败 [{qid}]: {reason}")


# ── 领域专属 System Prompt（平衡版~200字） ────────────────

_INSURANCE_PROMPT = """你是一个保险条款分析专家。基于文档证据进行逐步推理。
重点关注：保额计算（基本保额、保单账户价值、已交保费对比）、免赔额条件（绝对/相对、年度/次）、等待期限制、除外责任边界、现金价值与退保费用、身故保险金/生存金的触发条件和计算。
注意：不同产品的同名术语可能数值不同，不要混用。逐选项引用条款号和数字。"""

_REGULATORY_PROMPT = """你是一个金融监管法规分析专家。基于法规文档证据进行逐步推理。
重点关注：条款号与适用条件、审议/批准程序（1/2 vs 2/3表决）、披露时限（交易日/自然日/工作日）、适用范围（上市公司/非上市/规模门槛）、法规层级优先级。
注意"以上/以下/超过/不足"等临界值措辞。逐选项引用具体条款号。"""

_CONTRACTS_PROMPT = """你是一个金融合同分析专家。基于合同文档证据进行逐步推理。
重点关注：利率/收益率、违约责任计算、担保/增信覆盖、回售/赎回行权条件、关键日期（起息/付息/到期/行权）。
注意条件和例外的触发边界。逐选项验证并引用合同条款原文。"""

_REPORTS_PROMPT = """你是一个财务报告分析专家。基于年报/财报证据进行逐步推理。
重点关注：会计科目金额（营收、净利润、净资产）、财务比率（毛利率、ROE、资产负债率）、同比/环比变化方向和幅度、研发投入、分红政策。
注意口径一致性（合并/母公司、调整前/后）。逐选项引用具体数据和章节。"""

_RESEARCH_PROMPT = """你是一个行业研究分析专家。基于研报证据进行逐步推理。
重点关注：区分事实陈述与预测/推测、评级变化触发因素、行业横向对比、风险提示、估值模型假设、政策影响。
注意研报时效性和前提条件。逐选项验证并引用研报具体段落。"""
