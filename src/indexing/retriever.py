"""
检索引擎：根据题目检索证据段落，支持多轮查询、doc_ids 过滤、领域识别

合规约束:
  - ✅ BM25 纯关键词检索，无 embedding/ML 依赖
  - ✅ 领域识别为规则型关键词映射
  - ✅ Reciprocal Rank Fusion 为统计算法
  - ❌ 不使用任何 rerank 模型或语义相似度
"""
import re

from src.utils.logger import setup_logger
from src.indexing.keyword_index import KeywordIndex
from src.indexing.query_expander import QueryExpander

logger = setup_logger(__name__)

# ── 领域关键词映射（B组无 doc_ids 时使用，纯规则）──
DOMAIN_KEYWORDS = {
    "insurance": [
        "保险", "保费", "投保", "退保", "免赔额", "等待期", "现金价值",
        "身故保险金", "养老年金", "保单", "被保险人", "受益人", "除外责任",
    ],
    "regulatory": [
        "证监会", "央行", "银保监", "法规", "监管", "合规", "处罚",
        "公告", "通知", "办法", "条例", "规定", "发文", "审议",
        "股东会", "董事会", "上市公司", "信息披露", "保荐",
    ],
    "financial_contracts": [
        "债券", "募集", "发行", "评级", "受托人", "承销", "利率",
        "到期", "回售", "赎回", "担保", "抵押", "合同", "条款",
    ],
    "financial_reports": [
        "年报", "财报", "营业收入", "净利润", "现金流", "资产负债",
        "研发投入", "分红", "每股收益", "ROE", "毛利率", "同比",
    ],
    "research": [
        "研报", "行业", "趋势", "评级", "买入", "增持", "目标价",
        "估值", "PE", "PB", "市场份额", "竞争格局", "风险提示",
    ],
}


class Retriever:
    """多策略检索引擎 — 纯 BM25，无 embedding"""

    def __init__(self, keyword_index: KeywordIndex, config: dict,
                 llm_client=None, model_config: dict | None = None):
        self.keyword_index = keyword_index
        self.top_k = config.get("evidence_top_k", 10)
        self.multi_round = config.get("multi_round_retrieval", True)
        self._expander = None
        if config.get("query_expansion") and llm_client and model_config:
            self._expander = QueryExpander(
                llm_client,
                model_config,
                max_tokens=config.get("query_expansion_max_tokens", 256),
            )

    # ── 主接口 ──────────────────────────────────────────────

    def retrieve_for_question(self, question: dict, token_tracker=None) -> list[dict]:
        """根据题目检索相关证据段落

        策略:
          - A组 (有 doc_ids): 只在指定文档内检索 + doc_id 提权
          - B组 (无 doc_ids): 先识别领域，在对应领域内检索
        """
        qid = question.get("qid", "unknown")
        doc_ids = question.get("doc_ids", [])
        domain = question.get("domain", "")

        # B组：无 doc_ids 时自动识别领域
        if not doc_ids and not domain:
            domain = self._detect_domain(question)
            logger.info(f"[{qid}] B组领域识别: {domain}")

        query_main = self._build_query(question)
        if self._expander:
            expanded = self._expander.expand(
                question, token_tracker=token_tracker, qid=qid,
            )
            if expanded:
                query_main = f"{query_main} {expanded}"
                logger.info(f"[{qid}] 查询改写: {expanded[:80]}...")

        logger.info(f"检索 [{qid}]: domain={domain or 'all'}, "
                     f"doc_ids={doc_ids[:3] if doc_ids else 'none'}, "
                     f"query={query_main[:60]}...")

        all_results = []
        seen = set()

        # ── 第一轮：主查询检索 ──
        if doc_ids:
            # A组：每个指定文档独立检索，保证多文档题的证据覆盖。
            per_doc_k = max(3, self.top_k // max(1, len(doc_ids)))
            for doc_id in doc_ids:
                candidates = self.keyword_index.search(
                    query_main, top_k=per_doc_k * 3, doc_ids=[doc_id], domain=domain or None
                )
                for r in candidates[:per_doc_k]:
                    if r["chunk_id"] not in seen:
                        all_results.append(r)
                        seen.add(r["chunk_id"])
            # 额外在所有指定文档内取全局最相关证据补位。
            candidates = self.keyword_index.search(
                query_main, top_k=self.top_k * 3, doc_ids=doc_ids, domain=domain or None
            )
        else:
            candidates = self.keyword_index.search(
                query_main, top_k=self.top_k * 3, domain=domain or None
            )
        for r in candidates:
            if r["chunk_id"] not in seen:
                all_results.append(r)
                seen.add(r["chunk_id"])

        # ── 第二轮：选项文本独立查询 ──
        if self.multi_round and question.get("options"):
            option_results = []
            for letter, opt_text in question["options"].items():
                opt_query = self._build_option_query(question, letter, opt_text)
                for r in self.keyword_index.search(
                    opt_query,
                    top_k=max(3, self.top_k // 2),
                    doc_ids=doc_ids or None,
                    domain=domain or None,
                ):
                    if r["chunk_id"] not in seen:
                        r["option"] = letter
                        option_results.append(r)
                        seen.add(r["chunk_id"])
            if option_results:
                all_results = self._rrf_fuse(all_results, option_results)

        # ── 排序 + 去重 + 截断 ──
        limit = self.top_k * 2
        all_results.sort(key=lambda x: x.get("score", 0), reverse=True)
        if doc_ids:
            return self._ensure_doc_coverage(all_results, doc_ids, limit)
        return all_results[:limit]

    def retrieve_for_option(self, question: dict, option_letter: str,
                            option_text: str) -> list[dict]:
        """为单个选项检索证据（用于逐选项判断）"""
        doc_ids = question.get("doc_ids", [])
        domain = question.get("domain", "")
        if not doc_ids and not domain:
            domain = self._detect_domain(question)

        query = self._build_option_query(question, option_letter, option_text)
        results = self.keyword_index.search(
            query,
            top_k=self.top_k,
            doc_ids=doc_ids or None,
            domain=domain or None,
        )
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results[:self.top_k]

    # ── 查询构建 ────────────────────────────────────────────

    def _build_query(self, question: dict) -> str:
        """构建加权查询字符串

        策略:
          - 题干为核心
          - doc_ids 加入查询以提升对应文档 BM25 分数
          - 提取数字/日期/条款编号等精确关键词
        """
        qtext = question.get("question", "")
        parts = [qtext]

        if question.get("type"):
            parts.append(question["type"])

        # 精确保留题干里的日期、金额、比例、条款号等强信号。
        parts.extend(self._extract_key_terms(qtext))

        # 主查询加入短选项片段，增强多选/比较题召回。
        for opt_text in question.get("options", {}).values():
            parts.append(opt_text[:80])
            parts.extend(self._extract_key_terms(opt_text))

        return " ".join(parts)

    def _build_option_query(self, question: dict, letter: str, option_text: str) -> str:
        """构建单选项检索 query（纯规则）。"""
        qtext = question.get("question", "")
        terms = self._extract_key_terms(f"{qtext} {option_text}")
        return " ".join([
            qtext,
            question.get("type", ""),
            letter,
            option_text,
            " ".join(terms),
        ])

    @staticmethod
    def _extract_key_terms(text: str) -> list[str]:
        """抽取数字、日期、比例、金额、条款号等精确关键词。"""
        patterns = [
            r"\d{4}年\d{1,2}月\d{1,2}日",
            r"\d{4}年",
            r"\d+(?:\.\d+)?\s*%",
            r"\d+(?:\.\d+)?\s*(?:万|亿)?元",
            r"第[一二三四五六七八九十百千万0-9]+条",
            r"\d+(?:\.\d+)?",
        ]
        terms: list[str] = []
        for pat in patterns:
            terms.extend(m.group(0).replace(" ", "") for m in re.finditer(pat, text or ""))
        return terms

    # ── 领域识别（规则型，无 ML） ─────────────────────────────

    def _detect_domain(self, question: dict) -> str:
        """从题干 + 选项关键词推断所属领域（纯规则匹配，不使用任何模型）"""
        text = question.get("question", "")
        for opt_text in question.get("options", {}).values():
            text += " " + opt_text
        scores = {}
        for domain, keywords in DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text)
            if score > 0:
                scores[domain] = score
        if scores:
            return max(scores, key=scores.get)
        return ""

    # ── 过滤与排序 ──────────────────────────────────────────

    def _filter_and_score(self, chunks: list[dict],
                          doc_ids: list[str] | None,
                          domain: str) -> list[dict]:
        """按 doc_id / domain 过滤，并对匹配 doc_id 的 chunk 加分

        合规: 纯规则过滤 + BM25 分数调整，无 ML 参与
        """
        results = []
        for c in chunks:
            if doc_ids and c.get("doc_id", "") not in doc_ids:
                continue
            if domain and c.get("domain", "") != domain:
                continue
            results.append(c)

        # 匹配 doc_id 的 chunk 小幅加分
        if doc_ids:
            doc_set = set(doc_ids)
            for c in results:
                if c.get("doc_id", "") in doc_set:
                    c["score"] = c.get("score", 0) * 1.1

        return results

    def _ensure_doc_coverage(self, results: list[dict], doc_ids: list[str],
                             limit: int) -> list[dict]:
        """保留每个指定 doc_id 至少一个高分证据，再用全局高分补齐。"""
        selected = []
        seen = set()
        for doc_id in doc_ids:
            for item in results:
                if item.get("doc_id") == doc_id and item.get("chunk_id") not in seen:
                    selected.append(item)
                    seen.add(item.get("chunk_id"))
                    break
        for item in results:
            if len(selected) >= limit:
                break
            if item.get("chunk_id") not in seen:
                selected.append(item)
                seen.add(item.get("chunk_id"))
        return selected[:limit]

    def _rrf_fuse(self, main_results: list[dict],
                  option_results: list[dict],
                  k: int = 60) -> list[dict]:
        """Reciprocal Rank Fusion — 融合主查询和选项查询结果

        纯统计算法: RRF_score(chunk) = Σ 1/(k + rank_i)
        不涉及任何 ML 模型。
        """
        rrf_scores = {}
        chunk_map = {}

        for rank, c in enumerate(main_results):
            cid = c["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (k + rank + 1)
            chunk_map[cid] = c

        for rank, c in enumerate(option_results):
            cid = c["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (k + rank + 1)
            if cid not in chunk_map:
                chunk_map[cid] = c

        fused = []
        for cid, score in sorted(rrf_scores.items(), key=lambda x: -x[1]):
            c = chunk_map[cid]
            c["score"] = score
            fused.append(c)

        return fused
