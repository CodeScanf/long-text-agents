"""
Qwen 查询改写：为 BM25 生成关键词 query（合规：Qwen 改写 + 规则检索）
"""
from src.utils.logger import setup_logger
from src.utils.token_counter import TokenUsage

logger = setup_logger(__name__)

QUERY_EXPANSION_PROMPT = """将以下金融选择题改写为 BM25 关键词检索查询。
提取关键实体、条款号、数字、日期、金额、产品名，用空格连接。
不要输出解释，仅输出一行关键词。

题目：{question}
选项：
{options}"""


class QueryExpander:
    """用 Qwen 扩展 BM25 检索 query，失败时回退规则 query。"""

    def __init__(self, llm_client, model_config: dict, max_tokens: int = 256):
        self.llm_client = llm_client
        self.model = model_config.get("models", {}).get("reasoning", {}).get(
            "primary", "qwen-plus"
        )
        self.max_tokens = max_tokens
        self._cache: dict[str, str] = {}

    def expand(self, question: dict, token_tracker=None, qid: str = "") -> str:
        qid = qid or question.get("qid", "")
        if qid and qid in self._cache:
            return self._cache[qid]

        options = question.get("options", {})
        options_text = "\n".join(f"{k}: {v}" for k, v in options.items())
        prompt = QUERY_EXPANSION_PROMPT.format(
            question=question.get("question", ""),
            options=options_text,
        )

        try:
            response = self.llm_client.chat(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
            if token_tracker and hasattr(response, "usage") and response.usage:
                token_tracker.record(
                    qid or "query_expand",
                    TokenUsage(
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                    ),
                )
            text = (response.content if hasattr(response, "content") else str(response)).strip()
            # 取首行，去掉常见前缀
            line = text.splitlines()[0].strip() if text else ""
            for prefix in ("关键词：", "关键词:", "查询：", "查询:"):
                if line.startswith(prefix):
                    line = line[len(prefix):].strip()
            if qid and line:
                self._cache[qid] = line
            return line
        except Exception as exc:
            logger.warning(f"查询改写失败 [{qid}]: {exc}")
            return ""
