"""
预处理统一入口：一键将 raw/ 中所有文档转为结构化 Markdown

用法:
    python -m src.preprocessing.run              # 处理全部 (PDF+HTML+TXT)
    python -m src.preprocessing.run --domain insurance  # 单个领域
    python -m src.preprocessing.run --mode v1    # MinerU V1 模式
    python -m src.preprocessing.run --skip-pdf   # 仅处理 HTML/TXT

处理流程:
  PDF (190) ──→ MinerU 双模式 ──→ processed_data/{domain}/*.md
  HTML (377) ─→ 本地解析+链接保留 → processed_data/regulatory/html/*.md
  TXT (6) ───→ 章节识别 ────────→ processed_data/regulatory/txt/*.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.preprocessing.mineru_extractor import run_mineru_extraction
from src.preprocessing.html_converter import convert_html_batch, convert_txt_batch

logger = setup_logger(__name__)


def run_preprocessing(
    domain: str | None = None,
    mode: str = "auto",
    skip_pdf: bool = False,
    skip_html: bool = False,
    skip_txt: bool = False,
):
    """
    统一预处理入口。

    Parameters
    ----------
    domain : 指定领域（None = 全部）
    mode : MinerU 模式 "v1" | "v4" | "auto"
    skip_pdf : 跳过 PDF 提取
    skip_html : 跳过 HTML 转换
    skip_txt : 跳过 TXT 转换
    """
    config = load_config()
    raw_dir = Path(config["paths"]["raw_data"])
    output_dir = Path(config["paths"]["processed_data"])

    all_stats = {}

    # ── 第一阶段：PDF → MinerU ──────────────────
    if not skip_pdf:
        logger.info("=" * 60)
        logger.info("  Stage 1/3: PDF -> MinerU")
        logger.info("=" * 60)
        pdf_stats = run_mineru_extraction(
            str(raw_dir), str(output_dir), domain, mode
        )
        all_stats.update(pdf_stats)

    # ── 第二阶段：HTML → Markdown ───────────────
    if not skip_html:
        logger.info("=" * 60)
        logger.info("  Stage 2/3: HTML -> Markdown")
        logger.info("=" * 60)
        html_dir = raw_dir / "regulatory" / "html"
        if html_dir.exists():
            out = str(output_dir / "regulatory" / "html")
            stats = convert_html_batch(str(html_dir), out)
            all_stats["regulatory/html"] = stats

    # ── 第三阶段：TXT → Markdown ────────────────
    if not skip_txt:
        logger.info("=" * 60)
        logger.info("  Stage 3/3: TXT -> Markdown")
        logger.info("=" * 60)
        txt_dir = raw_dir / "regulatory" / "txt"
        if txt_dir.exists():
            out = str(output_dir / "regulatory" / "txt")
            stats = convert_txt_batch(str(txt_dir), out)
            all_stats["regulatory/txt"] = stats

    # ── 汇总 ────────────────────────────────────
    _print_summary(all_stats, output_dir)
    return all_stats


def _print_summary(all_stats: dict, output_dir: Path):
    """打印处理汇总"""
    logger.info("")
    logger.info("=" * 60)
    logger.info("  PREPROCESSING COMPLETE")
    logger.info("=" * 60)

    total_success = 0
    total_failed = 0
    total_skipped = 0

    for name, stats in sorted(all_stats.items()):
        s = stats.get("success", 0)
        f = stats.get("failed", 0)
        k = stats.get("skipped", 0)
        total_success += s
        total_failed += f
        total_skipped += k
        logger.info(f"  {name:35s}  +{s:3d}  -{f:3d}  ~{k:3d}")

    logger.info(f"  {'─' * 55}")
    logger.info(
        f"  TOTAL                                "
        f"+{total_success:3d}  -{total_failed:3d}  ~{total_skipped:3d}"
    )

    md_files = list(output_dir.rglob("*.md"))
    total_chars = sum(len(f.read_text("utf-8")) for f in md_files)
    logger.info(
        f"  Output: {len(md_files)} .md files, "
        f"{total_chars:,} chars ({total_chars / 1e6:.1f}M)"
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="预处理统一入口：PDF + HTML + TXT -> 结构化 Markdown"
    )
    ap.add_argument("--domain", type=str, default=None,
                    help="指定领域 (insurance/research/financial_contracts/...)")
    ap.add_argument("--mode", type=str, default="auto",
                    choices=["v1", "v4", "auto"],
                    help="MinerU 模式: v1(无鉴权) | v4(批量Token) | auto(智能回退)")
    ap.add_argument("--skip-pdf", action="store_true", help="跳过 PDF 提取")
    ap.add_argument("--skip-html", action="store_true", help="跳过 HTML 转换")
    ap.add_argument("--skip-txt", action="store_true", help="跳过 TXT 转换")
    args = ap.parse_args()

    run_preprocessing(
        domain=args.domain,
        mode=args.mode,
        skip_pdf=args.skip_pdf,
        skip_html=args.skip_html,
        skip_txt=args.skip_txt,
    )
