"""
计算题专项处理: 识别计算类题目，使用分步计算模板

合规约束:
  - ✅ 计算要素提取和分步模板由 Qwen 完成
  - ✅ 算术验证为纯规则（Python 数值计算辅助）
  - ❌ 不依赖非 Qwen 模型进行数学推理
"""
import re
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

CALCULATION_KEYWORDS = [
    "计算", "金额", "赔付", "退保", "保费",
    "费用", "收益率", "利率", "多少", "合计",
    "差额", "排序", "孰高", "孰低",
]


def is_calculation_question(question: dict) -> bool:
    """判断是否为计算密集型题目（纯规则关键词 + 数值检测）"""
    qtype = question.get("type", "")
    if "计算" in qtype:
        return True
    text = question.get("question", "")
    hits = sum(1 for kw in CALCULATION_KEYWORDS if kw in text)
    has_nums = any(
        re.search(r"\d+\.?\d*", opt)
        for opt in question.get("options", {}).values()
    )
    return hits >= 3 or (hits >= 1 and has_nums)


CALCULATION_SYSTEM_PROMPT = """你是一个金融计算分析专家。请完成计算并判断。

## 流程
1. 提取关键参数（公式、数值、特殊条件）
2. 逐选项代入计算，给出结果
3. 逐选项判断 CORRECT/INCORRECT
4. 先逐选项列出计算推理过程，最后输出 FINAL_ANSWER

最后必须单独输出一行：FINAL_ANSWER: <答案字母>。
单选题只输出一个字母；多选题按字母顺序输出，不使用空格、逗号或其他分隔符。"""

CALCULATION_USER_TEMPLATE = """## 题目
{question}

## 选项
{options}

## 参考文档证据
{evidence}

⚠️ 先逐选项展开计算推理过程，再输出 FINAL_ANSWER。
逐选项：提取关键数值 → 计算 → 判断 CORRECT/INCORRECT → 汇总答案。

格式：
A: CORRECT/INCORRECT — 关键数值简述
B: CORRECT/INCORRECT — 关键数值简述
...

FINAL_ANSWER: <答案字母>"""


def build_calculation_prompt(question: dict, evidence_text: str) -> tuple[str, str]:
    """构建计算题专用提示"""
    options_text = "\n".join(
        f"{k}: {v}" for k, v in question.get("options", {}).items()
    )
    user_prompt = CALCULATION_USER_TEMPLATE.format(
        question=question.get("question", ""),
        options=options_text,
        evidence=evidence_text,
    )
    return CALCULATION_SYSTEM_PROMPT, user_prompt
