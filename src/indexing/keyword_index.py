"""
关键词索引：基于 BM25 的金融文档关键词检索
"""
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class KeywordIndex:
    """BM25 关键词检索引擎"""

    def __init__(self, config: dict):
        self.index_fields = config.get("fields", ["title", "section", "content"])
        self.ngram_range = tuple(config.get("ngram_range", [2, 4]))
        self.bm25: BM25Okapi | None = None
        self.chunks: list[dict] = []
        self.tokenized_chunks: list[list[str]] = []
        self.doc_to_indices: dict[str, list[int]] = defaultdict(list)
        self.domain_to_indices: dict[str, list[int]] = defaultdict(list)
        self.bm25_by_domain: dict[str, BM25Okapi] = {}
        self.bm25_by_doc: dict[str, BM25Okapi] = {}
        self.domain_doc_to_indices: dict[str, list[int]] = defaultdict(list)
        self.bm25_by_domain_doc: dict[str, BM25Okapi] = {}

    def build(self, processed_data_dir: str, domain: str | None = None):
        """构建 BM25 索引"""
        self.chunks = []
        self.tokenized_chunks = []
        self.doc_to_indices = defaultdict(list)
        self.domain_to_indices = defaultdict(list)
        self.bm25_by_domain = {}
        self.bm25_by_doc = {}
        self.domain_doc_to_indices = defaultdict(list)
        self.bm25_by_domain_doc = {}
        data_path = Path(processed_data_dir)
        domains = [domain] if domain else [
            d.name for d in data_path.iterdir() if d.is_dir()
        ]
        for domain_name in domains:
            domain_path = data_path / domain_name
            if not domain_path.exists():
                continue
            for md_file in domain_path.rglob("*.md"):
                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()
                source_key = self._make_source_key(data_path, md_file)
                for chunk in self._split_content(content, md_file.stem, domain_name, source_key=source_key):
                    idx = len(self.chunks)
                    self.chunks.append(chunk)
                    index_text = "\n".join(
                        str(chunk.get(field, ""))
                        for field in self.index_fields
                    )
                    self.tokenized_chunks.append(self._tokenize(index_text))
                    self.doc_to_indices[chunk["doc_id"]].append(idx)
                    self.domain_to_indices[chunk["domain"]].append(idx)
                    self.domain_doc_to_indices[
                        self._domain_doc_key(chunk["domain"], chunk["doc_id"])
                    ].append(idx)
        self.bm25 = BM25Okapi(self.tokenized_chunks) if self.tokenized_chunks else None
        self._build_sub_indexes()
        logger.info(f"索引构建完成：{len(self.chunks)} 个文本块")

    @staticmethod
    def _make_source_key(base_dir: Path, md_file: Path) -> str:
        """为内部 chunk_id 生成稳定、抗碰撞的来源 key。

        外部 doc_id 仍使用文件 stem 以兼容题目 doc_ids；source_key 只用于
        内部 chunk_id，追加相对路径哈希避免中文/符号路径清洗后碰撞。
        """
        rel = md_file.relative_to(base_dir).with_suffix("").as_posix()
        readable = re.sub(r"[^0-9A-Za-z_\-]+", "_", rel).strip("_") or "doc"
        digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
        return f"{readable}_{digest}"

    def search(self, query: str, top_k: int = 10,
               doc_ids: list[str] | None = None,
               domain: str | None = None) -> list[dict]:
        """BM25 关键词检索，优先在 doc/domain 子索引内打分。"""
        self._ensure_base_attrs()
        if not self.bm25 and not self.tokenized_chunks:
            raise RuntimeError("索引未构建，请先调用 build()")
        self._ensure_sub_indexes()
        tokenized_query = self._tokenize(query)
        scored_candidates = self._score_candidates(
            tokenized_query, doc_ids=doc_ids, domain=domain
        )
        top_items = sorted(scored_candidates, key=lambda item: item[1], reverse=True)[:top_k]
        results = []
        for idx, score in top_items:
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def _ensure_base_attrs(self):
        """兼容旧 pickle：补齐基础属性，避免 search 入口 AttributeError。"""
        if not hasattr(self, "index_fields") or self.index_fields is None:
            self.index_fields = ["title", "section", "content"]
        if not hasattr(self, "ngram_range") or self.ngram_range is None:
            self.ngram_range = (2, 4)
        if not hasattr(self, "bm25"):
            self.bm25 = None
        if not hasattr(self, "chunks") or self.chunks is None:
            self.chunks = []
        if not hasattr(self, "tokenized_chunks") or self.tokenized_chunks is None:
            self.tokenized_chunks = []
        if self.chunks and len(self.tokenized_chunks) != len(self.chunks):
            self.tokenized_chunks = [
                self._tokenize("\n".join(str(chunk.get(field, "")) for field in self.index_fields))
                for chunk in self.chunks
            ]
        if not self.bm25 and self.tokenized_chunks:
            self.bm25 = BM25Okapi(self.tokenized_chunks)

    def _candidate_indices(self, doc_ids: list[str] | None = None,
                           domain: str | None = None) -> list[int]:
        """返回过滤后的候选 chunk 下标。"""
        self._ensure_lookup_maps()
        if doc_ids:
            indices = []
            for doc_id in doc_ids:
                indices.extend(self.doc_to_indices.get(str(doc_id), []))
        elif domain:
            indices = list(self.domain_to_indices.get(domain, []))
        else:
            indices = list(range(len(self.chunks)))

        if domain and doc_ids:
            indices = [
                idx for idx in indices
                if self.chunks[idx].get("domain") == domain
            ]
        return indices

    def _build_sub_indexes(self):
        """按 domain/doc_id 构建 BM25 子索引，避免每次检索全库打分。"""
        self._ensure_lookup_maps()
        self.bm25_by_domain = {}
        self.bm25_by_doc = {}
        self.domain_doc_to_indices = defaultdict(list)
        self.bm25_by_domain_doc = {}
        for idx, chunk in enumerate(self.chunks):
            self.domain_doc_to_indices[
                self._domain_doc_key(chunk.get("domain", ""), chunk.get("doc_id", ""))
            ].append(idx)

        for domain, indices in self.domain_to_indices.items():
            tokenized = [self.tokenized_chunks[i] for i in indices if i < len(self.tokenized_chunks)]
            if tokenized:
                self.bm25_by_domain[domain] = BM25Okapi(tokenized)

        for doc_id, indices in self.doc_to_indices.items():
            tokenized = [self.tokenized_chunks[i] for i in indices if i < len(self.tokenized_chunks)]
            if tokenized:
                self.bm25_by_doc[str(doc_id)] = BM25Okapi(tokenized)

        for key, indices in self.domain_doc_to_indices.items():
            tokenized = [self.tokenized_chunks[i] for i in indices if i < len(self.tokenized_chunks)]
            if tokenized:
                self.bm25_by_domain_doc[key] = BM25Okapi(tokenized)

    @staticmethod
    def _domain_doc_key(domain: str, doc_id: str) -> str:
        return f"{domain}\0{doc_id}"

    def _ensure_sub_indexes(self):
        """兼容旧 pickle：缺少子索引时从现有 chunks/tokenized_chunks 重建。"""
        self._ensure_lookup_maps()
        if not hasattr(self, "bm25_by_domain") or self.bm25_by_domain is None:
            self.bm25_by_domain = {}
        if not hasattr(self, "bm25_by_doc") or self.bm25_by_doc is None:
            self.bm25_by_doc = {}
        if not hasattr(self, "domain_doc_to_indices") or self.domain_doc_to_indices is None:
            self.domain_doc_to_indices = defaultdict(list)
        else:
            self.domain_doc_to_indices = defaultdict(list, self.domain_doc_to_indices)
        if not self.domain_doc_to_indices and self.chunks:
            for idx, chunk in enumerate(self.chunks):
                self.domain_doc_to_indices[
                    self._domain_doc_key(chunk.get("domain", ""), chunk.get("doc_id", ""))
                ].append(idx)
        if not hasattr(self, "bm25_by_domain_doc") or self.bm25_by_domain_doc is None:
            self.bm25_by_domain_doc = {}
        if self.tokenized_chunks and (
            not self.bm25_by_domain or not self.bm25_by_doc or not self.bm25_by_domain_doc
        ):
            self._build_sub_indexes()

    def _score_candidates(self, tokenized_query: list[str],
                          doc_ids: list[str] | None = None,
                          domain: str | None = None) -> list[tuple[int, float]]:
        """返回全局 chunk 下标与 BM25 分数，只对候选子集打分。"""
        doc_ids_norm = [str(doc_id) for doc_id in doc_ids] if doc_ids else []

        if doc_ids_norm:
            indices = []
            for doc_id in doc_ids_norm:
                if domain:
                    indices.extend(
                        self.domain_doc_to_indices.get(self._domain_doc_key(domain, doc_id), [])
                    )
                else:
                    indices.extend(self.doc_to_indices.get(doc_id, []))
        elif domain:
            indices = list(self.domain_to_indices.get(domain, []))
        else:
            indices = list(range(len(self.chunks)))

        return self._batch_score_indices(tokenized_query, indices)

    def _batch_score_indices(self, tokenized_query: list[str],
                             indices: list[int]) -> list[tuple[int, float]]:
        """用全局 BM25 的 IDF 语义，仅计算候选下标的分数。"""
        if not self.bm25 or not indices:
            return []
        if hasattr(self.bm25, "get_batch_scores"):
            scores = self.bm25.get_batch_scores(tokenized_query, indices)
            return [
                (global_idx, float(scores[local_idx]))
                for local_idx, global_idx in enumerate(indices)
            ]
        all_scores = self.bm25.get_scores(tokenized_query)
        return [(idx, float(all_scores[idx])) for idx in indices]

    def _ensure_lookup_maps(self):
        """兼容旧 pickle：如果缺少映射则按现有 chunks 重建。"""
        if not hasattr(self, "doc_to_indices") or self.doc_to_indices is None:
            self.doc_to_indices = defaultdict(list)
        else:
            self.doc_to_indices = defaultdict(list, self.doc_to_indices)
        if not hasattr(self, "domain_to_indices") or self.domain_to_indices is None:
            self.domain_to_indices = defaultdict(list)
        else:
            self.domain_to_indices = defaultdict(list, self.domain_to_indices)
        if self.chunks and (not self.doc_to_indices or not self.domain_to_indices):
            doc_map = defaultdict(list)
            domain_map = defaultdict(list)
            for idx, chunk in enumerate(self.chunks):
                doc_map[chunk.get("doc_id", "")].append(idx)
                domain_map[chunk.get("domain", "")].append(idx)
            if not self.doc_to_indices:
                self.doc_to_indices = doc_map
            if not self.domain_to_indices:
                self.domain_to_indices = domain_map

    def _tokenize(self, text: str) -> list[str]:
        """混合词元切分（纯规则，无 embedding/模型依赖）。

        中文字符保证召回，2-4 gram 提升金融术语匹配；数字、日期、
        百分比、金额和条款号保留为精确词元。
        """
        text = text or ""
        tokens: list[str] = []

        # 精确词元：日期、百分比、金额、条款号、英文/数字标识。
        exact_patterns = [
            r"\d{4}年\d{1,2}月\d{1,2}日",
            r"\d{4}年",
            r"\d+(?:\.\d+)?\s*%",
            r"\d+(?:\.\d+)?\s*(?:万|亿)?元",
            r"第[一二三四五六七八九十百千万0-9]+条",
            r"[A-Za-z]+\d*[A-Za-z0-9_\-]*",
            r"\d+(?:\.\d+)?",
        ]
        for pat in exact_patterns:
            tokens.extend(m.group(0).lower().replace(" ", "") for m in re.finditer(pat, text))

        # 连续中文片段：字符 + ngram。
        for segment in re.findall(r"[一-鿿]+", text):
            tokens.extend(segment)
            min_n, max_n = getattr(self, "ngram_range", (2, 4))
            for n in range(min_n, max_n + 1):
                if len(segment) >= n:
                    tokens.extend(segment[i:i + n] for i in range(len(segment) - n + 1))

        # 其他非中文 token。
        for part in re.findall(r"[A-Za-z0-9_\-.%]+", text):
            tokens.append(part.lower())
        return tokens

    def _split_content(self, content: str, doc_id: str, domain: str,
                       chunk_size: int = 2048, overlap: int = 256,
                       source_key: str | None = None) -> list[dict]:
        """按 Markdown 标题自然分段，避免条款被截断

        策略:
          1. 按 ##/###/#### 标题分割为逻辑段落
          2. 段落超过 chunk_size 时在段落内再做固定窗口切分
          3. 保留章节标题作为 chunk 元数据
        合规: 纯规则切分，无 ML 依赖
        """
        chunks = []
        chunk_idx = 0
        source_key = source_key or doc_id

        # 按 Markdown 标题分割
        sections = self._split_by_headers(content)

        for sec_title, sec_body in sections:
            body = sec_body.strip()
            if not body:
                continue

            sec_title_clean = sec_title.strip("# ").strip() if sec_title else ""

            for table_chunk in self._extract_table_row_chunks(
                body, doc_id, domain, sec_title_clean, chunk_idx, source_key
            ):
                chunks.append(table_chunk)
                chunk_idx += 1

            if len(body) <= chunk_size:
                # 段落足够小，作为一个 chunk
                chunks.append({
                    "doc_id": doc_id,
                    "domain": domain,
                    "source_key": source_key,
                    "chunk_id": f"{source_key}_chunk_{chunk_idx:04d}",
                    "content": body,
                    "section": sec_title_clean,
                    "char_start": 0,
                    "char_end": len(body),
                })
                chunk_idx += 1
            else:
                # 段落过大，在段落内做固定窗口切分（保留重叠）
                start = 0
                while start < len(body):
                    end = min(start + chunk_size, len(body))
                    chunks.append({
                        "doc_id": doc_id,
                        "domain": domain,
                        "source_key": source_key,
                        "chunk_id": f"{source_key}_chunk_{chunk_idx:04d}",
                        "content": body[start:end],
                        "section": sec_title_clean,
                        "char_start": start,
                        "char_end": end,
                    })
                    start += chunk_size - overlap
                    chunk_idx += 1

        # 如果没有标题分隔，回退到固定窗口
        if not chunks:
            start = 0
            while start < len(content):
                end = min(start + chunk_size, len(content))
                chunks.append({
                    "doc_id": doc_id,
                    "domain": domain,
                    "source_key": source_key,
                    "chunk_id": f"{source_key}_chunk_{chunk_idx:04d}",
                    "content": content[start:end],
                    "section": "",
                    "char_start": start,
                    "char_end": end,
                })
                start += chunk_size - overlap
                chunk_idx += 1

        return chunks

    def _extract_table_row_chunks(self, body: str, doc_id: str, domain: str,
                                  section: str, start_idx: int,
                                  source_key: str) -> list[dict]:
        """从原始表格生成行级 chunk（仅结构化展开，不生成语义结论）。"""
        chunks: list[dict] = []
        table_no = 0
        for table_text, table_start in self._find_html_tables(body):
            rows, complex_table = self._parse_html_table_rows(table_text)
            chunks.extend(self._rows_to_chunks(
                rows, doc_id, domain, section, start_idx + len(chunks), table_no,
                table_start, table_text, source_key, complex_table=complex_table,
            ))
            table_no += 1

        for table_text, table_start in self._find_markdown_tables(body):
            rows = self._parse_markdown_table_rows(table_text)
            chunks.extend(self._rows_to_chunks(
                rows, doc_id, domain, section, start_idx + len(chunks), table_no,
                table_start, table_text, source_key,
            ))
            table_no += 1
        return chunks

    @staticmethod
    def _find_html_tables(text: str) -> list[tuple[str, int]]:
        return [
            (m.group(0), m.start())
            for m in re.finditer(r"<table.*?</table>", text, flags=re.IGNORECASE | re.DOTALL)
        ]

    @staticmethod
    def _find_markdown_tables(text: str) -> list[tuple[str, int]]:
        tables = []
        lines = text.splitlines(keepends=True)
        offsets = []
        pos = 0
        for line in lines:
            offsets.append(pos)
            pos += len(line)
        i = 0
        while i < len(lines) - 1:
            header_cells = KeywordIndex._split_md_row(lines[i])
            sep_cells = KeywordIndex._split_md_row(lines[i + 1])
            is_separator = bool(sep_cells) and all(
                re.fullmatch(r":?-{3,}:?", cell.replace(" ", ""))
                for cell in sep_cells
            )
            if header_cells and is_separator and len(header_cells) == len(sep_cells):
                start = i
                i += 2
                while i < len(lines):
                    row_cells = KeywordIndex._split_md_row(lines[i])
                    if not row_cells or len(row_cells) != len(header_cells):
                        break
                    i += 1
                tables.append(("".join(lines[start:i]), offsets[start]))
            else:
                i += 1
        return tables

    @staticmethod
    def _split_md_row(line: str) -> list[str]:
        stripped = line.strip()
        if not stripped or "|" not in stripped:
            return []
        return [cell.strip() for cell in stripped.strip("|").split("|")]

    @staticmethod
    def _parse_html_table_rows(table_text: str) -> tuple[list[list[str]], bool]:
        rows = []
        complex_table = bool(re.search(r"\b(?:rowspan|colspan)\s*=", table_text, flags=re.IGNORECASE))
        for row_html in re.findall(r"<tr.*?</tr>", table_text, flags=re.IGNORECASE | re.DOTALL):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, flags=re.IGNORECASE | re.DOTALL)
            clean_cells = [KeywordIndex._clean_cell(cell) for cell in cells]
            if any(clean_cells):
                rows.append(clean_cells)
        return rows, complex_table

    @staticmethod
    def _parse_markdown_table_rows(table_text: str) -> list[list[str]]:
        rows = []
        for line in table_text.splitlines():
            stripped = line.strip()
            if not stripped or "|" not in stripped:
                continue
            cells = KeywordIndex._split_md_row(stripped)
            if all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                continue
            if any(cells):
                rows.append(cells)
        return rows

    @staticmethod
    def _clean_cell(cell: str) -> str:
        cell = re.sub(r"<br\s*/?>", " ", cell, flags=re.IGNORECASE)
        cell = re.sub(r"<.*?>", "", cell, flags=re.DOTALL)
        return re.sub(r"\s+", " ", cell).strip()

    def _rows_to_chunks(self, rows: list[list[str]], doc_id: str, domain: str,
                        section: str, start_idx: int, table_no: int,
                        table_start: int, raw_table: str, source_key: str,
                        complex_table: bool = False) -> list[dict]:
        if len(rows) < 2:
            return []
        headers = rows[0]
        chunks = []
        for row_idx, row in enumerate(rows[1:], start=1):
            if not any(row):
                continue
            raw_row = " | ".join(row)
            table_id = f"table_{start_idx:04d}_{table_no:03d}"
            use_headers = (
                not complex_table
                and len(headers) == len(row)
                and all(headers)
            )
            if use_headers:
                pairs = [f"{headers[col_idx]}={value}" for col_idx, value in enumerate(row)]
                row_text = f"列值：{'；'.join(pairs)}。"
            else:
                generic_pairs = [f"列{col_idx + 1}={value}" for col_idx, value in enumerate(row)]
                row_text = f"原始行列值：{'；'.join(generic_pairs)}。"
            content = (
                f"表格行（原文结构化展开，不含语义结论）。章节：{section}。"
                f"{row_text}原始行：{raw_row}"
            )
            chunks.append({
                "doc_id": doc_id,
                "domain": domain,
                "source_key": source_key,
                "chunk_id": f"{source_key}_{table_id}_row_{row_idx:04d}",
                "content": content,
                "section": section,
                "chunk_type": "table_row",
                "table_id": table_id,
                "row_index": row_idx,
                "headers": headers,
                "raw_row": raw_row,
                "complex_table": complex_table,
                "char_start": max(0, table_start),
                "char_end": max(0, table_start) + len(raw_table),
            })
        return chunks

    @staticmethod
    def _split_by_headers(content: str) -> list[tuple[str, str]]:
        """按 Markdown 标题（##/###/####）分割文档

        Returns:
            [(section_title, section_body), ...]
        """
        # 匹配 Markdown ATX 标题（##, ###, ####）
        header_re = re.compile(r"^(#{2,4})\s+(.+)$", re.MULTILINE)

        # 找到所有标题位置
        splits = [(m.start(), m.group(0), m.group(1), m.group(2))
                   for m in header_re.finditer(content)]

        if not splits:
            return [("", content)]

        sections = []
        for i, (pos, full_title, level, title) in enumerate(splits):
            start = splits[i][0] + len(full_title) + 1  # +1 for newline
            end = splits[i + 1][0] if i + 1 < len(splits) else len(content)
            sections.append((full_title, content[start:end]))

        # 添加第一个标题之前的内容作为序言
        if splits[0][0] > 0:
            preamble = content[:splits[0][0]].strip()
            if preamble:
                sections.insert(0, ("", preamble))

        return sections
