"""
MinerU 双模式文档提取器：将 PDF 解析为结构化 Markdown
- V1: 无鉴权、无配额限制、支持 page_range（每块20页）/ 直接下载 .md
- V4: Bearer Token、批量上传、vlm 模型更高质量（每块100页）/ ZIP解压
- auto: 优先 V4，Token 耗尽或无 Token 时回退 V1
"""
import os
import sys
import time
import tempfile
import zipfile
import requests
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
load_dotenv()

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# ── API 端点 ─────────────────────────────────────
API_V1_PARSE = "https://mineru.net/api/v1/agent/parse"
API_V4_BATCH_UPLOAD = "https://mineru.net/api/v4/file-urls/batch"
API_V4_BATCH_RESULT = "https://mineru.net/api/v4/extract-results/batch"

# 分块参数
MAX_PAGES_V1 = 20   # V1 轻量API单次最大页数
MAX_PAGES_V4 = 100  # V4 每块页数（避免最后一页卡顿）
BATCH_SIZE = 50     # V4 每批最多文件数


class MinerUExtractor:
    """
    MinerU 双模式文档提取器（V1 无鉴权 + V4 Token 鉴权）

    mode="v1"  → 无需要 Token，无配额，支持 page_range
    mode="v4"  → 需 Token，批量上传，vlm 模型
    mode="auto"→ 优先 V4，无 Token/失败时回退 V1

    用法:
        extractor = MinerUExtractor(mode="auto", language="ch")
        result = extractor.extract_file("raw/doc.pdf", "processed_data/")
        stats = extractor.extract_all(pdf_files, "processed_data/")
    """

    def __init__(
        self,
        mode: str = "auto",
        language: str = "ch",
        enable_table: bool = True,
        enable_formula: bool = True,
        is_ocr: bool = False,
        model_version: str = "vlm",
        token: Optional[str] = None,
    ):
        self.mode = mode  # "v1" | "v4" | "auto"
        self.language = language
        self.enable_table = enable_table
        self.enable_formula = enable_formula
        self.is_ocr = is_ocr
        self.model_version = model_version

        self.token = token or os.getenv("MINERU_API_KEY", "")
        if mode == "auto" and self.token:
            self._active_mode = "v4"
        elif mode == "auto":
            self._active_mode = "v1"
        else:
            self._active_mode = mode

        logger.info(f"MinerU 模式: {self._active_mode} (指定: {mode})")

    @property
    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}",
        }

    # ── PDF 分块（>200 页自动拆分）───────────────
    @staticmethod
    def get_page_count(pdf_path: str) -> int:
        """获取 PDF 总页数"""
        try:
            import fitz
            doc = fitz.open(pdf_path)
            count = doc.page_count
            doc.close()
            return count
        except Exception:
            logger.warning(f"无法读取页数: {pdf_path}")
            return 0

    def _split_pdf(self, pdf_path: str, max_pages: int = MAX_PAGES_V4) -> list[tuple[str, str]]:
        """
        将大 PDF 拆分为 ≤max_pages 的临时文件。
        返回 [(chunk_file_path, chunk_label), ...]
        chunk_label 如 "p1-200", "p201-400"
        """
        import fitz
        doc = fitz.open(pdf_path)
        total_pages = doc.page_count
        chunks = []
        chunk_idx = 0
        start = 1
        while start <= total_pages:
            end = min(start + max_pages - 1, total_pages)
            chunk_label = f"p{start}-{end}"
            # 创建临时 PDF
            chunk_doc = fitz.open()
            chunk_doc.insert_pdf(doc, from_page=start - 1, to_page=end - 1)
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".pdf", prefix=f"chunk_{chunk_idx}_")
            os.close(tmp_fd)
            chunk_doc.save(tmp_path)
            chunk_doc.close()
            chunks.append((tmp_path, chunk_label))
            chunk_idx += 1
            start = end + 1
        doc.close()
        logger.info(f"  拆分 {Path(pdf_path).name}: {total_pages} 页 → {len(chunks)} 块")
        return chunks

    # ═══════════════════════════════════════════════
    #  V1 API 方法（无鉴权，支持 page_range）
    # ═══════════════════════════════════════════════
    def _v1_extract_chunk(self, pdf_path: str, page_range: str,
                          timeout: int = 300) -> str | None:
        """
        V1 API 提取指定页码范围。page_range: "1-20", "21-40"
        返回 markdown 文本 或 None
        """
        file_name = Path(pdf_path).name

        # 1. 获取上传 URL（无需鉴权）
        body = {
            "file_name": file_name,
            "language": self.language,
            "enable_table": self.enable_table,
            "enable_formula": self.enable_formula,
            "is_ocr": self.is_ocr,
            "page_range": page_range,
        }
        resp = requests.post(f"{API_V1_PARSE}/file", json=body, timeout=30)
        result = resp.json()
        if isinstance(result, str) or result.get("code") != 0:
            logger.error(f"V1 获取上传URL失败: {result.get('msg') if isinstance(result, dict) else str(result)[:100]}")
            return None
        task_id = result["data"]["task_id"]
        file_url = result["data"]["file_url"]

        # 2. PUT 上传文件
        with open(pdf_path, "rb") as f:
            put_resp = requests.put(file_url, data=f, timeout=300)
        if put_resp.status_code not in (200, 201):
            logger.error(f"V1 上传失败 HTTP {put_resp.status_code}")
            return None

        # 3. 轮询结果
        start = time.time()
        while time.time() - start < timeout:
            resp = requests.get(f"{API_V1_PARSE}/{task_id}", timeout=30)
            data = resp.json().get("data", {})
            state = data.get("state", "unknown")
            elapsed = int(time.time() - start)

            if state == "done":
                md_url = data.get("markdown_url", "")
                if not md_url:
                    return None
                md_resp = requests.get(md_url, timeout=60)
                if md_resp.status_code == 200:
                    logger.info(f"  V1 [{elapsed}s] {page_range} ✓ ({len(md_resp.text)} 字符)")
                    return md_resp.text
                return None

            if state == "failed":
                err = data.get("err_msg", "未知错误")
                logger.error(f"  V1 [{elapsed}s] {page_range} 失败: {err}")
                return None

            time.sleep(3)

        logger.error(f"  V1 {page_range} 超时 ({timeout}s)")
        return None

    def _v1_extract_file(self, pdf_path: str, output_dir: str) -> dict:
        """
        V1 API 提取单个 PDF：自动按 MAX_PAGES_V1 分块请求。
        返回 {"status": "success"|"failed", "output": str, "chars": int}
        """
        data_id = Path(pdf_path).stem.replace(" ", "_")[:128]
        total_pages = MinerUExtractor.get_page_count(pdf_path)
        chunks_needed = (total_pages + MAX_PAGES_V1 - 1) // MAX_PAGES_V1

        if chunks_needed == 1:
            md_content = self._v1_extract_chunk(pdf_path, f"1-{total_pages}")
            if md_content is None:
                return {"status": "failed", "error": "V1 提取失败"}
            out_file = Path(output_dir) / f"{data_id}.md"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(md_content)
            return {"status": "success", "output": str(out_file), "chars": len(md_content)}

        # 多块
        logger.info(f"  V1 分块 {Path(pdf_path).name}: {total_pages} 页 → {chunks_needed} 块")
        all_parts = []
        for i in range(chunks_needed):
            start_page = i * MAX_PAGES_V1 + 1
            end_page = min((i + 1) * MAX_PAGES_V1, total_pages)
            page_range = f"{start_page}-{end_page}"
            part = self._v1_extract_chunk(pdf_path, page_range)
            if part is None:
                logger.error(f"  V1 块 {page_range} 失败")
                continue
            all_parts.append(part)

        if not all_parts:
            return {"status": "failed", "error": "所有 V1 分块失败"}

        combined = "\n\n".join(all_parts)
        out_file = Path(output_dir) / f"{data_id}.md"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(combined)
        logger.info(f"  V1 ✓ {data_id}.md ({len(combined)} 字符, {len(all_parts)}/{chunks_needed} 块)")
        return {"status": "success", "output": str(out_file), "chars": len(combined)}

    def _v1_extract_all(self, pdf_files: list[str], output_dir: str,
                        skip_existing: bool = True) -> dict:
        """V1 API 逐个处理所有文件"""
        stats = {"success": 0, "failed": 0, "skipped": 0, "results": []}
        total = len(pdf_files)

        for i, pdf_path in enumerate(pdf_files, 1):
            name = Path(pdf_path).name
            data_id = Path(pdf_path).stem.replace(" ", "_")[:128]
            out_file = Path(output_dir) / f"{data_id}.md"

            if skip_existing and out_file.exists():
                logger.info(f"V1 [{i}/{total}] {name} → 已存在，跳过")
                stats["skipped"] += 1
                stats["results"].append({"file": pdf_path, "status": "skipped", "output": str(out_file)})
                continue

            logger.info(f"V1 [{i}/{total}] {name}")
            try:
                result = self._v1_extract_file(pdf_path, output_dir)
                result["file"] = pdf_path
                stats["results"].append(result)
                if result["status"] == "success":
                    stats["success"] += 1
                else:
                    stats["failed"] += 1
            except Exception as e:
                logger.error(f"  V1 异常: {e}")
                stats["failed"] += 1
                stats["results"].append({"file": pdf_path, "status": "failed", "error": str(e)})

        return stats

    # ═══════════════════════════════════════════════
    #  V4 API 方法（批量上传 + Token 鉴权）
    # ═══════════════════════════════════════════════
    def _request_upload_urls(self, files: list[dict]) -> dict | None:
        """
        POST /api/v4/file-urls/batch → 获取 batch_id + 签名上传 URL
        files: [{"name": "doc.pdf", "data_id": "unique_id"}, ...]
        返回: {"batch_id": str, "file_urls": [str, ...]} 或 None
        """
        body = {
            "files": files,
            "model_version": self.model_version,
            "enable_formula": self.enable_formula,
            "enable_table": self.enable_table,
            "language": self.language,
        }

        try:
            resp = requests.post(
                API_V4_BATCH_UPLOAD,
                headers=self._headers,
                json=body,
                timeout=30,
            )
            result = resp.json()
            # 防御：某些情况下 resp.json() 可能返回字符串
            if isinstance(result, str):
                logger.error(f"获取上传URL失败(非JSON): {result[:200]}")
                return None
            if result.get("code") != 0:
                logger.error(f"获取上传URL失败: {result.get('msg')}")
                return None
            data = result["data"]
            logger.info(f"  batch_id={data['batch_id']}, {len(data['file_urls'])} 个上传URL")
            return data
        except Exception as e:
            logger.error(f"请求上传URL异常: {e}")
            return None

    def _upload_files(self, file_paths: list[str], file_urls: list[str]) -> list[int]:
        """
        PUT 上传文件到签名 URL。返回成功上传的索引列表。
        """
        ok_indices = []
        for i, (path, url) in enumerate(zip(file_paths, file_urls)):
            try:
                with open(path, "rb") as f:
                    put_resp = requests.put(url, data=f, timeout=300)
                if put_resp.status_code in (200, 201):
                    logger.info(f"  上传成功 [{i + 1}/{len(file_paths)}]: {Path(path).name}")
                    ok_indices.append(i)
                else:
                    logger.error(
                        f"  上传失败 [{i + 1}/{len(file_paths)}]: {Path(path).name} "
                        f"HTTP {put_resp.status_code}"
                    )
            except Exception as e:
                logger.error(f"  上传异常 [{i + 1}/{len(file_paths)}]: {Path(path).name} - {e}")
        return ok_indices

    def _poll_batch(self, batch_id: str, timeout: int = 1800) -> list | None:
        """
        GET /api/v4/extract-results/batch/{batch_id} → 轮询直到全部完成。
        返回 extract_result 列表，或超时返回 None。
        """
        url = f"{API_V4_BATCH_RESULT}/{batch_id}"
        start = time.time()
        poll_interval = 5

        while time.time() - start < timeout:
            try:
                resp = requests.get(url, headers=self._headers, timeout=30)
                result = resp.json()
                if result.get("code") != 0:
                    logger.error(f"查询批次失败: {result.get('msg')}")
                    time.sleep(poll_interval)
                    continue

                data = result.get("data", {})
                extract_results = data.get("extract_result", [])
                elapsed = int(time.time() - start)

                # 统计各状态
                states = {}
                for r in extract_results:
                    s = r.get("state", "unknown")
                    states[s] = states.get(s, 0) + 1

                pending_or_running = (
                    states.get("pending", 0)
                    + states.get("running", 0)
                    + states.get("waiting-file", 0)
                )
                done_count = states.get("done", 0)
                failed_count = states.get("failed", 0)
                total = len(extract_results)

                # 打印页级进度
                progress_parts = []
                for r in extract_results:
                    if r.get("state") == "running":
                        prog = r.get("extract_progress", {})
                        if prog:
                            progress_parts.append(
                                f"{r.get('file_name', '?')}: "
                                f"{prog.get('extracted_pages', 0)}/{prog.get('total_pages', 0)}p"
                            )
                prog_str = " | ".join(progress_parts[:3]) if progress_parts else ""
                if prog_str:
                    prog_str = f" [{prog_str}]"

                logger.info(
                    f"  [{elapsed}s] batch_id={batch_id}: "
                    f"done={done_count}/{total}, running={pending_or_running}, "
                    f"failed={failed_count}{prog_str}"
                )

                if pending_or_running == 0:
                    return extract_results

                # 动态调整轮询间隔
                if done_count > total * 0.7:
                    poll_interval = 3
                time.sleep(poll_interval)

            except Exception as e:
                logger.error(f"轮询异常: {e}")
                time.sleep(poll_interval)

        logger.error(f"批次 {batch_id} 轮询超时 ({timeout}s)")
        return None

    def _download_and_extract(self, full_zip_url: str, output_dir: str,
                              data_id: str) -> str | None:
        """
        下载 ZIP → 解压 full.md → 保存到 output_dir/{data_id}.md
        返回输出文件路径，或 None。
        """
        try:
            # 下载 ZIP
            zip_resp = requests.get(full_zip_url, timeout=120)
            if zip_resp.status_code != 200:
                logger.error(f"  下载 ZIP 失败 HTTP {zip_resp.status_code}: {full_zip_url}")
                return None

            zip_path = Path(output_dir) / f"{data_id}.zip"
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            with open(zip_path, "wb") as f:
                f.write(zip_resp.content)

            # 解压 & 提取 full.md
            with zipfile.ZipFile(zip_path, "r") as zf:
                # 查找 full.md（可能在根目录或子目录）
                md_candidates = [n for n in zf.namelist() if n.endswith("full.md")]
                if not md_candidates:
                    logger.error(f"  ZIP 中未找到 full.md: {zf.namelist()}")
                    zip_path.unlink()
                    return None

                # 优先根目录的 full.md，其次最短路径
                md_name = min(md_candidates, key=lambda n: (n != "full.md", len(n)))
                md_content = zf.read(md_name).decode("utf-8")

            # 保存 Markdown
            out_file = Path(output_dir) / f"{data_id}.md"
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(md_content)

            logger.info(f"  ✓ {data_id}.md ({len(md_content)} 字符), ZIP → {zip_path.name}")
            return str(out_file)

        except Exception as e:
            logger.error(f"  下载/解压异常: {e}")
            return None

    # ── 批量处理核心 ──────────────────────────────
    def _process_batch(self, file_paths: list[str], data_ids: list[str],
                       output_dir: str, batch_idx: int, total_batches: int) -> dict:
        """
        处理一批文件：拆分大文件(>200页) → 获取上传URL → 上传 → 轮询 → 下载 → 合并。
        返回 {"success": int, "failed": int, "results": [...]}
        """
        batch_label = f"[批次 {batch_idx}/{total_batches}]"
        logger.info(f"{batch_label} {len(file_paths)} 个文件")

        # ── 0. 拆分 >200 页的大文件 ──────────────────
        # upload_paths: 实际要上传的文件路径列表
        # upload_ids: 对应的 data_id
        # merge_map: {original_data_id: [chunk_data_id, ...]} 需要合并的映射
        upload_paths = []
        upload_ids = []
        merge_map = {}       # original_data_id → [chunk_data_id, ...]
        chunk_temp_files = []  # 临时分块文件（完成后清理）
        large_files = {}     # data_id → original_path（仅大文件）

        for fp, did in zip(file_paths, data_ids):
            pages = self.get_page_count(fp)
            if pages > MAX_PAGES_V4:
                chunks = self._split_pdf(fp, MAX_PAGES_V4)
                large_files[did] = fp
                chunk_ids = []
                for chunk_path, chunk_label in chunks:
                    chunk_did = f"{did}_{chunk_label}"
                    upload_paths.append(chunk_path)
                    upload_ids.append(chunk_did)
                    chunk_ids.append(chunk_did)
                    chunk_temp_files.append(chunk_path)
                merge_map[did] = chunk_ids
            else:
                upload_paths.append(fp)
                upload_ids.append(did)

        # ── 1. 获取上传 URL ─────────────────────────
        files_meta = [
            {"name": Path(p).name, "data_id": did}
            for p, did in zip(upload_paths, upload_ids)
        ]
        upload_data = self._request_upload_urls(files_meta)
        if not upload_data:
            self._cleanup_chunks(chunk_temp_files)
            return {
                "success": 0, "failed": len(file_paths),
                "results": [
                    {"file": p, "status": "failed", "error": "获取上传URL失败"}
                    for p in file_paths
                ],
            }

        batch_id = upload_data["batch_id"]
        file_urls = upload_data["file_urls"]

        if len(file_urls) != len(upload_paths):
            logger.error(f"  URL 数量 ({len(file_urls)}) ≠ 文件数量 ({len(upload_paths)})")
            self._cleanup_chunks(chunk_temp_files)
            return {
                "success": 0, "failed": len(file_paths),
                "results": [
                    {"file": p, "status": "failed", "error": "URL数量不匹配"}
                    for p in file_paths
                ],
            }

        # ── 2. 上传文件 ─────────────────────────────
        ok_indices = self._upload_files(upload_paths, file_urls)
        if not ok_indices:
            logger.error(f"{batch_label} 全部上传失败")
            self._cleanup_chunks(chunk_temp_files)
            return {
                "success": 0, "failed": len(file_paths),
                "results": [
                    {"file": p, "status": "failed", "error": "上传失败"}
                    for p in file_paths
                ],
            }

        # ── 3. 轮询结果 ─────────────────────────────
        extract_results = self._poll_batch(batch_id)
        self._cleanup_chunks(chunk_temp_files)  # 上传完毕，清理临时文件

        if extract_results is None:
            return {
                "success": 0, "failed": len(file_paths),
                "results": [
                    {"file": p, "status": "failed", "error": "轮询超时"}
                    for p in file_paths
                ],
            }

        # ── 4. 下载 & 提取（按 chunk） ──────────────
        chunk_results = {}  # chunk_data_id → {"status": ..., "output": str|None, "error": str|None}
        for er in extract_results:
            data_id = er.get("data_id", "")
            state = er.get("state", "unknown")

            if state == "done":
                zip_url = er.get("full_zip_url", "")
                if zip_url:
                    out = self._download_and_extract(zip_url, output_dir, data_id)
                    if out:
                        chunk_results[data_id] = {"status": "success", "output": out}
                    else:
                        chunk_results[data_id] = {"status": "failed", "error": "下载/解压失败"}
                else:
                    chunk_results[data_id] = {"status": "failed", "error": "full_zip_url 为空"}
            else:
                err = er.get("err_msg", f"状态={state}")
                logger.error(f"  ✗ {er.get('file_name', data_id)}: {err}")
                chunk_results[data_id] = {"status": "failed", "error": err}

        # ── 5. 合并分块结果 & 构建返回值 ────────────
        results = []
        success = 0
        failed = 0

        for fp, did in zip(file_paths, data_ids):
            if did in merge_map:
                # 大文件：合并所有 chunk
                chunk_ids = merge_map[did]
                chunk_outputs = []
                all_ok = True
                for cid in chunk_ids:
                    cr = chunk_results.get(cid)
                    if cr and cr["status"] == "success":
                        chunk_outputs.append(cr["output"])
                    else:
                        all_ok = False
                        err = cr["error"] if cr else "chunk 结果缺失"
                        logger.error(f"  分块 {cid} 失败: {err}")

                if all_ok and chunk_outputs:
                    # 合并 markdown
                    merged = self._merge_markdown(chunk_outputs)
                    out_file = Path(output_dir) / f"{did}.md"
                    with open(out_file, "w", encoding="utf-8") as f:
                        f.write(merged)
                    logger.info(f"  ✓ {did}.md 合并完成 ({len(merged)} 字符, {len(chunk_outputs)} 块)")
                    success += 1
                    results.append({"file": fp, "status": "success", "output": str(out_file)})
                else:
                    failed += 1
                    results.append({"file": fp, "status": "failed", "error": "部分分块失败"})
            else:
                # 普通文件
                cr = chunk_results.get(did)
                if cr and cr["status"] == "success":
                    success += 1
                    results.append({"file": fp, "status": "success", "output": cr["output"]})
                else:
                    failed += 1
                    results.append({"file": fp, "status": "failed",
                                    "error": cr["error"] if cr else "结果缺失"})

        logger.info(f"{batch_label} 成功 {success}/{len(file_paths)}, 失败 {failed}")
        return {"success": success, "failed": failed, "results": results}

    # ── 辅助方法 ──────────────────────────────────
    @staticmethod
    def _cleanup_chunks(temp_files: list[str]):
        """删除临时分块 PDF 文件"""
        for tf in temp_files:
            try:
                if os.path.exists(tf):
                    os.unlink(tf)
            except Exception:
                pass

    @staticmethod
    def _merge_markdown(md_paths: list[str]) -> str:
        """合并多个 Markdown 文件，用分隔线隔开"""
        parts = []
        for i, path in enumerate(md_paths):
            try:
                content = Path(path).read_text("utf-8")
                if i > 0:
                    parts.append(f"\n\n---\n\n{content}")
                else:
                    parts.append(content)
            except Exception:
                parts.append(f"\n\n> [分块 {i + 1} 读取失败: {path}]")
        return "".join(parts)

    # ── 单文件提取（路由 V1/V4）───────────────────
    def extract_file(self, pdf_path: str, output_dir: str) -> dict:
        """
        提取单个 PDF（根据 mode 路由到 V1 或 V4）。
        返回 {"status": "success"|"failed", "output": str, "chars": int}
        """
        if self._active_mode == "v1":
            return self._v1_extract_file(pdf_path, output_dir)
        else:
            data_id = Path(pdf_path).stem.replace(" ", "_")[:128]
            batch_result = self._process_batch([pdf_path], [data_id], output_dir, 1, 1)
            if batch_result["results"]:
                r = batch_result["results"][0]
                if r["status"] == "success":
                    out_file = r["output"]
                    chars = len(Path(out_file).read_text("utf-8")) if Path(out_file).exists() else 0
                    return {"status": "success", "output": out_file, "chars": chars}
                return {"status": "failed", "error": r.get("error", "未知错误")}
            return {"status": "failed", "error": "无结果"}

    # ── 批量提取 ──────────────────────────────────
    def extract_all(self, pdf_files: list[str], output_dir: str,
                    skip_existing: bool = True) -> dict:
        """
        批量提取所有 PDF 文件（路由 V1 顺序 / V4 批量）。
        """
        if self._active_mode == "v1":
            return self._v1_extract_all(pdf_files, output_dir, skip_existing)

        # V4 模式
        stats = {"success": 0, "failed": 0, "skipped": 0, "results": []}
        pending_files = []
        pending_ids = []
        for pdf_path in pdf_files:
            data_id = Path(pdf_path).stem.replace(" ", "_")[:128]
            out_file = Path(output_dir) / f"{data_id}.md"
            if skip_existing and out_file.exists():
                logger.info(f"[跳过] {Path(pdf_path).name} → 已存在")
                stats["skipped"] += 1
                stats["results"].append({
                    "file": pdf_path, "status": "skipped", "output": str(out_file),
                })
            else:
                pending_files.append(pdf_path)
                pending_ids.append(data_id)

        if not pending_files:
            logger.info("所有文件已处理，无需重复提取")
            return stats

        total_batches = (len(pending_files) + BATCH_SIZE - 1) // BATCH_SIZE
        for batch_idx in range(total_batches):
            start = batch_idx * BATCH_SIZE
            end = min(start + BATCH_SIZE, len(pending_files))
            batch_files = pending_files[start:end]
            batch_ids = pending_ids[start:end]
            logger.info(
                f"\n{'='*50}\n批次 {batch_idx + 1}/{total_batches}: "
                f"{len(batch_files)} 个文件\n{'='*50}"
            )
            batch_result = self._process_batch(
                batch_files, batch_ids, output_dir,
                batch_idx + 1, total_batches,
            )
            stats["success"] += batch_result["success"]
            stats["failed"] += batch_result["failed"]
            stats["results"].extend(batch_result["results"])
            # V4 失败时自动回退到 V1
            if batch_result["failed"] > 0 and self.mode == "auto":
                logger.warning("V4 批次全部失败，回退到 V1 模式")
                self._active_mode = "v1"
                v1_stats = self._v1_extract_all(pending_files[start:], output_dir, skip_existing)
                stats["success"] += v1_stats["success"]
                stats["failed"] = v1_stats["failed"]  # 替换（V4 计数已清）
                stats["skipped"] += v1_stats["skipped"]
                break

        logger.info(
            f"\n{'='*50}\n全部完成: 成功 {stats['success']}, "
            f"失败 {stats['failed']}, 跳过 {stats['skipped']}\n{'='*50}"
        )
        return stats


# ── CLI 入口 ────────────────────────────────────
def run_mineru_extraction(raw_dir: str = "raw", output_base: str = "processed_data",
                          domain: str = None, mode: str = "auto"):
    """对所有 PDF 领域运行 MinerU 提取（V1/V4/auto）"""
    extractor = MinerUExtractor(mode=mode, language="ch", enable_table=True, enable_formula=True)
    raw_path = Path(raw_dir)

    # PDF 领域列表
    pdf_domains = ["financial_contracts", "financial_reports", "insurance", "research"]
    # regulatory 也含 PDF 附件
    extra_pdf_dirs = ["regulatory/attachments"]

    if domain:
        if domain in pdf_domains:
            pdf_domains = [domain]
            extra_pdf_dirs = []
        else:
            pdf_domains = []
            extra_pdf_dirs = []

    all_stats = {}

    # 标准 PDF 领域
    for domain_name in pdf_domains:
        domain_raw = raw_path / domain_name
        if not domain_raw.exists():
            continue

        pdf_files = sorted(set(
            str(p) for p in list(domain_raw.rglob("*.pdf")) + list(domain_raw.rglob("*.PDF"))
        ))
        if not pdf_files:
            logger.info(f"[{domain_name}] 无 PDF，跳过")
            continue

        output_dir = Path(output_base) / domain_name
        logger.info(f"\n{'='*50}\n[{domain_name}] {len(pdf_files)} 个 PDF\n{'='*50}")
        stats = extractor.extract_all(pdf_files, str(output_dir))
        all_stats[domain_name] = stats
        logger.info(
            f"[{domain_name}] 成功 {stats['success']}, "
            f"失败 {stats['failed']}, 跳过 {stats['skipped']}"
        )

    # regulatory 附件
    for extra_dir in extra_pdf_dirs:
        extra_raw = raw_path / extra_dir
        if not extra_raw.exists():
            continue

        pdf_files = sorted(set(
            str(p) for p in list(extra_raw.rglob("*.pdf")) + list(extra_raw.rglob("*.PDF"))
        ))
        if not pdf_files:
            continue

        output_dir = Path(output_base) / extra_dir
        domain_key = extra_dir.replace("/", "_")
        logger.info(f"\n{'='*50}\n[{extra_dir}] {len(pdf_files)} 个 PDF\n{'='*50}")
        stats = extractor.extract_all(pdf_files, str(output_dir))
        all_stats[domain_key] = stats

    total_success = sum(s["success"] for s in all_stats.values())
    total_failed = sum(s["failed"] for s in all_stats.values())
    total_skipped = sum(s.get("skipped", 0) for s in all_stats.values())
    logger.info(
        f"\n{'='*50}\n全部完成: 成功 {total_success}, "
        f"失败 {total_failed}, 跳过 {total_skipped}\n{'='*50}"
    )
    return all_stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="MinerU 文档提取（V1无鉴权 / V4批量 / auto自动回退）"
    )
    ap.add_argument("--domain", type=str, default=None, help="指定领域（如 insurance）")
    ap.add_argument("--mode", type=str, default="auto",
                    choices=["v1", "v4", "auto"],
                    help="v1=无鉴权无配额 / v4=Token批量 / auto=优先V4回退V1")
    ap.add_argument("--raw-dir", type=str, default="raw")
    ap.add_argument("--output", type=str, default="processed_data")
    ap.add_argument(
        "--token", type=str, default=None,
        help="MinerU API Token（也可通过 MINERU_API_KEY 环境变量设置）",
    )
    args = ap.parse_args()

    if args.token:
        os.environ["MINERU_API_KEY"] = args.token

    run_mineru_extraction(args.raw_dir, args.output, args.domain, args.mode)
