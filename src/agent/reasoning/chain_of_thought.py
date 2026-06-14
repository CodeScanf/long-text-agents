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

    COT_SYSTEM_PROMPT = """你是一个专业的金融分析助手。你的任务是基于提供的文档证据，
对金融问题进行逐步推理并给出准确答案。

请遵循以下推理步骤：
1. 明确问题的核心要求和选项含义
2. 逐一检查每个选项，引用支持或反对的具体证据（条款号、数字、日期）
3. 逐选项判断 CORRECT/INCORRECT，仅选有明确证据支持的答案
4. 注意数字、比例、期限、金额的精确性；注意选项间的细微差别

⚠️ 重要规则：
- 多选题必须有明确证据才选，不确定的视为错误。不要默认全选！
- 若证据不足以判断，直接标记为 INCORRECT，不要猜测
- 推理要清晰完整，每个选项必须引用具体证据（数字、条款号、日期）

对于单选题，输出答案字母；对于多选题，按字母顺序输出所有正确答案；对于判断题，输出A或B。

最后必须单独输出一行，格式严格为：FINAL_ANSWER: <答案字母>
例如：FINAL_ANSWER: A 或 FINAL_ANSWER: AC。该行之后不要输出任何内容。"""

    COT_USER_TEMPLATE = """## 题目
{question}

## 选项
{options}

## 参考文档证据
{evidence}

你正在做严格评分的{answer_type}。依据文档证据判断每个选项。

规则：
1. 逐选项判断 CORRECT 或 INCORRECT，必须引用文档中的具体证据（数字、条款、日期）
2. 有证据支持 → CORRECT；证据矛盾或缺失 → INCORRECT
3. 全选前逐项重新核实

格式：
A: CORRECT/INCORRECT — 引用证据
B: CORRECT/INCORRECT — 引用证据
C: CORRECT/INCORRECT — 引用证据
D: CORRECT/INCORRECT — 引用证据

FINAL_ANSWER: <答案字母>"""

    FINAL_OUTPUT_INSTRUCTION = """

⚠️ 答题规则：
- 本题多选无部分分：漏选和错选代价相同。有证据的选项就选，没证据的别选。
- 逐选项判断 CORRECT/INCORRECT，引用关键证据（数字、条款号、日期）
- 如果四个选项全标 CORRECT → 重新逐项核实后再确认

输出格式：
A: CORRECT/INCORRECT — 证据简述
B: CORRECT/INCORRECT — 证据简述
...
FINAL_ANSWER: <答案字母>

单选题只输出一个字母；多选题按字母顺序输出；判断题为A或B。"""

    _STRICT_FINAL_PATTERNS = [
        re.compile(r"^\s*FINAL_ANSWER\s*[：:]\s*([ABCD\s,，、/]+)\s*$", re.IGNORECASE | re.MULTILINE),
        re.compile(r'"answer"\s*:\s*"([ABCD\s,，、/]+)"', re.IGNORECASE),
    ]
    _TAIL_ANSWER_PATTERNS = [
        *_STRICT_FINAL_PATTERNS,
        re.compile(r"(?:最终答案|正确答案|答案|Answer)\s*[：:]\s*([ABCD\s,，、/]+)", re.IGNORECASE),
    ]

    def __init__(self, config: dict):
        self.enabled = config.get("chain_of_thought", True)

    def build_prompt(self, question: dict, evidence_text: str) -> tuple[str, str]:
        """构建思维链系统提示和用户提示（按领域选择专属 prompt）"""
        domain = question.get("domain", "")
        system_prompt = self._get_domain_prompt(domain) + self.FINAL_OUTPUT_INSTRUCTION

        options_text = "\n".join(
            f"{k}: {v}" for k, v in question.get("options", {}).items()
        )
        answer_type_map = {"mcq": "单选题", "multi": "多选题", "tf": "判断题"}
        answer_type = answer_type_map.get(question.get("answer_format", "mcq"), "选择题")
        user_prompt = self.COT_USER_TEMPLATE.format(
            question=question.get("question", ""),
            options=options_text,
            evidence=evidence_text,
            answer_type=answer_type,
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
        """截断兜底：从尾部推理中提取选项 CORRECT/INCORRECT 判断。

        匹配格式: "A：理由...结论：CORRECT" 或 "A: CORRECT"
        """
        tail = text[-800:] if len(text) > 800 else text
        correct = set()

        for letter in "ABCD":
            if letter not in question.get("options", {}):
                continue
            # 新格式: 在选项字母后的段落中查找 "结论：CORRECT"
            # 找 letter 出现位置之后的 "结论：CORRECT"
            letter_positions = [m.start() for m in re.finditer(rf"\b{letter}\b", tail)]
            for pos in letter_positions:
                after = tail[pos:pos+200]  # 选项后的200字符
                if re.search(r"结论\s*[：:]\s*CORRECT\b", after, re.IGNORECASE):
                    correct.add(letter)
                    break
            # 旧格式兜底: "A: CORRECT"
            if letter not in correct and re.search(rf"{letter}\s*[:：]\s*CORRECT\b", tail, re.IGNORECASE):
                correct.add(letter)
            # 中文格式: "选项A 正确"
            if letter not in correct and re.search(
                rf"(?:选项\s*{letter}|{letter}\s*[\.、．])\s*(?:正确|对的|成立|符合|是)",
                tail, re.IGNORECASE
            ):
                correct.add(letter)
            # "因此/所以/最终答案" 后紧跟字母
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


# ── 领域专属 System Prompt ──────────────────────────────────

_INSURANCE_PROMPT = """你是一个保险条款分析专家。基于提供的保险产品文档证据，对问题进行逐步推理。

保险领域重点关注:
- 保额计算规则（基本保额、保单账户价值、已交保费、现金价值比较）
- 免赔额适用条件（绝对免赔/相对免赔、年度/次免赔）
- 等待期/观察期限制（疾病等待期、意外免责）
- 除外责任条款（责任免除事项的精确边界）
- 现金价值与退保费用（退保时间点、退保比例、退保费用率）
- 身故保险金/生存金的触发条件和计算基准

推理步骤:
1. 定位题干涉及的具体产品条款和保障项目
2. 逐产品提取计算公式和参数（保额、账户价值、保费等）
3. 按题干给出的数值代入计算
4. 检查是否有特殊规则（如领取日前/后、年龄段、免赔额优先级）
5. 逐一验证每个选项的数值和排序
6. 输出最终答案

对于单选题输出单个字母，多选题按字母序输出所有正确答案，判断题输出A或B。"""

_REGULATORY_PROMPT = """你是一个金融监管法规分析专家。基于提供的法规文档证据，对问题进行逐步推理。

监管法规领域重点关注:
- 发文号和生效日期（法规的适用时间范围）
- 罚则条款与法律责任（罚款金额、处罚种类、追责主体）
- 适用主体条件（上市公司/非上市/特定行业/规模门槛）
- 审议/批准程序（股东会/董事会/监管机构审批层级）
- 表决比例要求（普通决议1/2 vs 特别决议2/3）
- 报告/披露时限（交易日/自然日/工作日区分）
- 法规层级优先级（法律>行政法规>部门规章>自律规则）
- 新旧法规适用（新法优于旧法、特别法优于一般法）

推理步骤:
1. 确认题干涉及的具体法规名称和条款编号
2. 核对条款原文，关注主体条件、数字、比例、时限
3. 逐选项匹配法规条文，引用具体条款号
4. 注意"以上/以下/超过/不足"等临界值措辞
5. 判断逻辑关系（且/或/除外/另有规定除外）
6. 输出最终答案

对于单选题输出单个字母，多选题按字母序输出所有正确答案，判断题输出A或B。"""

_CONTRACTS_PROMPT = """你是一个金融合同（债券募集说明书/产品协议）分析专家。基于提供的合同文档证据，对问题进行逐步推理。

金融合同领域重点关注:
- 权利义务主体（发行人、受托人、持有人、担保人）
- 违约责任触发条件和计算方式
- 利率/收益率计算公式（固定利率/浮动利率/基准加点）
- 条款生效条件（先决条件、加速到期、交叉违约）
- 担保/抵押/增信措施的覆盖范围
- 回售/赎回选择权的行权条件和时间窗口
- 转让限制（锁定期、合格投资者限制）
- 关键日期（起息日、付息日、到期日、行权日）

推理步骤:
1. 确定题干涉及的合同条款和章节
2. 提取精确的计算公式和参数定义
3. 注意条件和例外的触发边界
4. 逐选项验证，引用合同条款原文
5. 输出最终答案

对于单选题输出单个字母，多选题按字母序输出所有正确答案，判断题输出A或B。"""

_REPORTS_PROMPT = """你是一个上市公司财务报告分析专家。基于提供的年报/财报文档证据，对问题进行逐步推理。

财务报告领域重点关注:
- 会计科目金额精确匹配（营业收入、净利润、净资产、总资产）
- 财务比率计算（毛利率、净利率、ROE、资产负债率、流动比率）
- 现金流量表（经营活动/投资活动/筹资活动现金流净额）
- 附注数据（研发投入明细、关联交易金额、分部报告）
- 合并范围变化（新增/处置子公司影响）
- 同比/环比变化方向和幅度
- 非经常性损益项目识别
- 分红政策（现金分红比例、送转方案）

推理步骤:
1. 定位题干涉及的财务年度和具体指标
2. 从年报附注中提取精确数据
3. 计算比率并与选项比较
4. 注意口径一致性（合并/母公司、调整前/后）
5. 逐选项验证，引用具体章节和数据
6. 输出最终答案

对于单选题输出单个字母，多选题按字母序输出所有正确答案，判断题输出A或B。"""

_RESEARCH_PROMPT = """你是一个金融行业研究分析专家。基于提供的行业研报文档证据，对问题进行逐步推理。

行业研报领域重点关注:
- 趋势判断的时效性和前提条件
- 评级变化的触发因素（业绩、政策、竞争格局）
- 关键指标的预测值与实际值对比
- 行业横向对比（市场份额、估值、增长）
- 风险提示的类别和权重
- 估值模型假设（PE/PB/PS倍数、DCF参数）
- 政策影响的传导路径和时间预期

推理步骤:
1. 确认研报覆盖的公司/行业和时间范围
2. 提取研报中的关键数据和判断
3. 识别判断的确定性（事实/预测/推测）
4. 注意评级和预测的时效性（是否已被后续事件修正）
5. 逐选项验证，引用研报具体段落
6. 输出最终答案

对于单选题输出单个字母，多选题按字母序输出所有正确答案，判断题输出A或B。"""
