"""
Find 工具 — Qwen 在推理过程中按需调用关键词正则匹配检索。
直接扫描 processed_data/，通过正则匹配关键词查找相关行 + 上下文。
"""
import re
from pathlib import Path
from src.utils.logger import setup_logger
logger = setup_logger(__name__)

FIND_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "find",
        "description": "在金融文档中搜索匹配关键词的段落（正则匹配，精确查找）",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "doc_ids": {"type": "array", "items": {"type": "string"},
                            "description": "限定搜索文档ID（可选）"},
                "domain": {"type": "string",
                           "enum": ["insurance","regulatory","financial_contracts",
                                    "financial_reports","research"],
                           "description": "限定领域（可选）"},
                "top_k": {"type": "integer", "description": "返回结果数", "default": 3}
            },
            "required": ["query"]
        }
    }
}

CONTEXT_LINES = 5  # 上下行数（控制Token消耗）


class FindToolExecutor:
    """关键词正则匹配搜索，直接扫描 processed_data/ 下的 .md 文件

    流程:
      1. build() 扫描目录，记录所有 .md 文件路径和文档元信息
      2. execute() 接收关键词 → 用正则逐行匹配 → 返回匹配行+上下文
    """

    def __init__(self, processed_dir="processed_data"):
        self.processed_dir = Path(processed_dir)
        self._file_index: list[dict] = []       # [{doc_id, domain, file_path}, ...]
        self._file_path_cache: dict[str, Path] = {}
        self._built = False

    def build(self, domain: str | None = None):
        """扫描 .md 文件，建立文件索引（不加载内容到内存）"""
        logger.info(f"构建文件索引（domain={domain or 'all'}）...")
        self._file_index = []
        self._file_path_cache = {}

        for domain_dir in self.processed_dir.iterdir():
            if not domain_dir.is_dir():
                continue
            dname = domain_dir.name
            if domain and dname != domain:
                continue

            for fp in sorted(domain_dir.rglob("*.md")):
                doc_id = fp.stem
                self._file_index.append({
                    "doc_id": doc_id,
                    "domain": dname,
                    "file_path": fp,
                })
                self._file_path_cache[doc_id] = fp

        self._built = True
        logger.info(f"文件索引就绪：{len(self._file_index)} 文件")

    def _ensure_built(self):
        if not self._built:
            self.build()

    def execute(self, params: dict) -> str:
        """正则匹配关键词，返回匹配行 + 上下文"""
        self._ensure_built()
        query = params.get("query", "").strip()
        doc_ids = params.get("doc_ids")
        domain = params.get("domain")
        top_k = min(params.get("top_k", 3), 5)

        if not query:
            return "错误: 搜索关键词为空"

        # 将查询拆分为独立的关键词
        keywords = self._split_keywords(query)
        if not keywords:
            return "未找到匹配结果。尝试调整搜索词。"

        # 过滤文件列表
        files_to_search = self._file_index
        if doc_ids:
            doc_set = set(doc_ids)
            files_to_search = [f for f in files_to_search if f["doc_id"] in doc_set]
        if domain:
            files_to_search = [f for f in files_to_search if f["domain"] == domain]

        if not files_to_search:
            return "未找到匹配结果。尝试调整搜索词。"

        # 对每个文件进行正则匹配扫描
        all_matches: list[dict] = []
        for file_info in files_to_search:
            matches = self._scan_file(file_info, keywords)
            all_matches.extend(matches)

        # 按匹配关键词数排序，取 top_k
        all_matches.sort(key=lambda m: m["match_count"], reverse=True)
        all_matches = all_matches[:top_k]

        # 去重（同一文件同一区域只保留最佳匹配）
        deduped = self._dedup_matches(all_matches)

        # 格式化输出
        output = []
        for idx, match in enumerate(deduped, 1):
            doc_id = match["doc_id"]
            context = self._get_line_context(match["file_path"], match["line_num"])
            kw_matched = " ".join(match["matched_keywords"])
            output.append(f"--- 结果{idx} [{doc_id}] 匹配关键词: {kw_matched} ---")
            if context:
                output.append(context)
            else:
                output.append(match["line_text"])
            output.append("")

        return "\n".join(output) if output else "未找到匹配结果。尝试调整搜索词。"

    # ── 关键词处理 ────────────────────────────────────────

    @staticmethod
    def _split_keywords(query: str) -> list[str]:
        """将查询拆分为独立关键词，过滤停用词和短词"""
        STOP_WORDS = frozenset({
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
            "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
            "你", "会", "着", "没有", "看", "好", "自己", "这", "他", "她",
            "它", "们", "那", "些", "为", "与", "及", "或", "但", "而",
            "从", "以", "对", "被", "把", "向", "让", "在", "于", "其",
            "中", "等", "之", "年", "月", "日", "元", "万", "亿",
        })
        raw = re.split(r"[\s,，、；;：:？?。！!（）()【】\[\]\"'“”‘’]+", query)
        keywords: list[str] = []
        seen = set()

        def add_keyword(word: str):
            word = word.strip()
            if len(word) < 2 or word in STOP_WORDS or word in seen:
                return
            seen.add(word)
            keywords.append(word)

        for word in raw:
            if not word.strip():
                continue
            add_keyword(word)
            if re.search(r"[\u4e00-\u9fff]", word) and len(word) > 8:
                # 中文长句不会在原文中逐字完全出现，补充 2-6 字片段提高 find 召回。
                for n in (6, 5, 4, 3, 2):
                    for i in range(0, len(word) - n + 1):
                        piece = word[i:i + n]
                        if piece in STOP_WORDS or all(ch in STOP_WORDS for ch in piece):
                            continue
                        add_keyword(piece)
                        if len(keywords) >= 20:
                            return keywords

        return keywords[:20]

    # ── 文件扫描 ──────────────────────────────────────────

    def _scan_file(self, file_info: dict, keywords: list[str]) -> list[dict]:
        """扫描单个文件，返回所有匹配行的信息"""
        fp = file_info["file_path"]
        if not fp.exists():
            return []

        matches = []
        try:
            with open(fp, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except Exception:
            return []

        for line_num, line in enumerate(lines):
            line_text = line.rstrip("\n\r")
            if not line_text.strip():
                continue

            # 检查每个关键词是否匹配（正则）
            matched_kws = []
            for kw in keywords:
                if re.search(re.escape(kw), line_text, re.IGNORECASE):
                    matched_kws.append(kw)

            if matched_kws:
                matches.append({
                    "doc_id": file_info["doc_id"],
                    "domain": file_info["domain"],
                    "file_path": fp,
                    "line_num": line_num,
                    "line_text": line_text[:200],
                    "match_count": len(matched_kws),
                    "matched_keywords": matched_kws,
                })

        return matches

    # ── 去重 ──────────────────────────────────────────────

    @staticmethod
    def _dedup_matches(matches: list[dict]) -> list[dict]:
        """同一文件相邻20行内的多个匹配只保留得分最高的"""
        if not matches:
            return []

        # 按 (doc_id, line_num) 排序
        sorted_m = sorted(matches, key=lambda m: (m["doc_id"], m["line_num"]))
        result = [sorted_m[0]]

        for m in sorted_m[1:]:
            last = result[-1]
            if m["doc_id"] == last["doc_id"] and abs(m["line_num"] - last["line_num"]) < 20:
                # 同一区域，保留匹配词更多的
                if m["match_count"] > last["match_count"]:
                    result[-1] = m
            else:
                result.append(m)

        return result

    # ── 上下文提取 ────────────────────────────────────────

    def _get_line_context(self, file_path: Path, line_num: int) -> str:
        """返回匹配行上下各 CONTEXT_LINES 行的内容"""
        try:
            with open(file_path, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except Exception:
            return ""

        start = max(0, line_num - CONTEXT_LINES)
        end = min(len(lines), line_num + CONTEXT_LINES + 1)

        context = []
        for ln in range(start, end):
            line = lines[ln].rstrip("\n\r")
            prefix = ">" if ln == line_num else " "
            context.append(f"{prefix}{ln+1:>6}| {line}")

        return "\n".join(context)

    # ── 文件定位 ──────────────────────────────────────────

    def _get_file_path(self, doc_id: str) -> Path | None:
        """定位 doc_id 对应的 .md 文件"""
        if doc_id in self._file_path_cache:
            fp = self._file_path_cache[doc_id]
            if fp.exists():
                return fp

        for domain_dir in self.processed_dir.iterdir():
            if not domain_dir.is_dir():
                continue
            for fp in domain_dir.rglob(f"{doc_id}.md"):
                self._file_path_cache[doc_id] = fp
                return fp
            for fp in domain_dir.rglob("*.md"):
                if doc_id in fp.stem:
                    self._file_path_cache[doc_id] = fp
                    return fp
        return None

    @classmethod
    def build_and_return(cls, domain: str | None = None,
                         processed_dir="processed_data") -> "FindToolExecutor":
        """便捷工厂：构建并返回实例"""
        inst = cls(processed_dir=processed_dir)
        inst.build(domain=domain)
        return inst
