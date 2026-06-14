"""
HTML/TXT → Markdown 转换器
- HTML: 从证监会页面提取正文 + 保留 <a> 链接为 [text](url)
- TXT:  识别章节/条款标题，添加 Markdown 层级
"""
import re
from pathlib import Path

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# ── 通用常量 ────────────────────────────────────
FOOTER_TEXTS = {
    "English", "无障碍", "机构概况", "新闻发布", "政务信息", "办事服务",
    "互动交流", "统计信息", "专题专栏", "微博", "中国政府网", "中国投资者网",
    "中国资本市场标准网", "政府网站年度报表", "归档数据", "首页",
    "京ICP备 05035542号", "京公网安备 11040102700080号",
    "联系我们", "法律声明", "【打印】",
}

NAV_TEXTS = {
    "首页", "English", "移动端", "微博", "微信", "无障碍", "当前位置",
    "政府信息公开", "主动公开", "机构概况", "新闻发布", "政务信息",
    "办事服务", "互动交流", "统计信息", "专题专栏",
}

SKIP_URL_PATTERNS = ["javascript:", "#", "weibo.com"]


# ── HTML 转换 ──────────────────────────────────
def convert_html_file(html_path: str, output_dir: str) -> str | None:
    """
    转换单个 HTML 文件为 Markdown。
    返回输出文件路径，或 None。
    """
    src = Path(html_path)
    content = src.read_text("utf-8")

    # 1. 提取标题
    title_match = re.search(r"<title>(.*?)</title>", content, re.DOTALL)
    title = title_match.group(1).strip() if title_match else src.stem
    title = re.sub(r"[_|].*$", "", title).strip()

    # 2. 解析 base path 用于补全相对 URL
    article_url_match = re.search(r"csrc/c\d+/\w+/content\.shtml", content)
    base_path = ""
    if article_url_match:
        parts = article_url_match.group(0).split("/")
        base_path = "https://www.csrc.gov.cn/" + "/".join(parts[:-1])

    # 3. 提取正文区域
    detail_match = re.search(
        r'<div[^>]*class="[^"]*detail-news[^"]*"[^>]*>(.*?)'
        r'(?=<div[^>]*class="[^"]*(?:xxgk|foot|page))',
        content, re.DOTALL,
    )
    body = detail_match.group(1) if detail_match else content

    # 4. 移除脚本/样式
    body = re.sub(r"<script[^>]*>.*?</script>", "", body, flags=re.DOTALL)
    body = re.sub(r"<style[^>]*>.*?</style>", "", body, flags=re.DOTALL)

    # 5. <a> 标签 → Markdown 链接
    def _make_link(href: str, raw_text: str) -> str:
        text = re.sub(r"<[^>]+>", "", raw_text).strip()
        if not text:
            return ""
        if text in FOOTER_TEXTS:
            return ""
        if any(t in text for t in ["京ICP备", "京公网安备"]):
            return ""
        if any(p in href for p in SKIP_URL_PATTERNS):
            return ""
        if href.startswith("/"):
            url = "https://www.csrc.gov.cn" + href
        elif not href.startswith("http"):
            url = (base_path + "/" + href) if base_path else "https://www.csrc.gov.cn/" + href
        else:
            url = href
        return f"\n[{text}]({url})\n"

    body = re.sub(
        r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
        lambda m: _make_link(m.group(1), m.group(2)),
        body, flags=re.DOTALL,
    )

    # 6. 其他 HTML → 文本
    body = re.sub(r"<br\s*/?>", "\n", body)
    body = re.sub(r"</?p[^>]*>", "\n\n", body)
    body = re.sub(r"</?div[^>]*>", "\n", body)
    body = re.sub(r"</?span[^>]*>", "", body)
    body = re.sub(r"</?font[^>]*>", "", body)
    body = re.sub(r"</?(?:table|tr|td|th|tbody|thead)[^>]*>", "\n", body)
    body = re.sub(r"<li[^>]*>", "- ", body)
    body = re.sub(r"</li>", "\n", body)
    body = re.sub(r"<h[1-6][^>]*>(.*?)</h[1-6]>", r"\n## \1\n", body)
    body = re.sub(r"<(?:strong|b)>(.*?)</(?:strong|b)>", r"**\1**", body)
    body = re.sub(r"<[^>]+>", "", body)

    # 7. 实体解码
    for e, c in [
        ("&nbsp;", " "), ("&ensp;", " "), ("&emsp;", " "),
        ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"), ("&quot;", '"'),
    ]:
        body = body.replace(e, c)

    # 8. 清理空白
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)

    # 9. 过滤导航/页脚行
    lines = body.split("\n")
    cleaned = []
    for line in lines:
        s = line.strip()
        if not s:
            cleaned.append("")
            continue
        if s in NAV_TEXTS or s in FOOTER_TEXTS:
            continue
        if len(s) < 3:
            continue
        if any(kw in s for kw in ["alert(", "function ", "var ", "请输入关键字"]):
            continue
        cleaned.append(s)

    md_text = f"# {title}\n\n" + "\n".join(cleaned)
    md_text = re.sub(r"\n{3,}", "\n\n", md_text)

    out = Path(output_dir) / f"{src.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md_text, encoding="utf-8")
    return str(out)


def convert_html_batch(html_dir: str, output_dir: str,
                       skip_existing: bool = True) -> dict:
    """批量转换 HTML 文件"""
    stats = {"success": 0, "failed": 0, "skipped": 0, "results": []}
    files = sorted(Path(html_dir).glob("*.html"))
    total = len(files)

    for f in files:
        out = Path(output_dir) / f"{f.stem}.md"
        if skip_existing and out.exists():
            stats["skipped"] += 1
            continue
        try:
            result = convert_html_file(str(f), output_dir)
            if result:
                stats["success"] += 1
                stats["results"].append(
                    {"file": str(f), "status": "success", "output": result})
            else:
                stats["failed"] += 1
                stats["results"].append(
                    {"file": str(f), "status": "failed"})
        except Exception as e:
            logger.error(f"HTML转换失败 {f.name}: {e}")
            stats["failed"] += 1

    logger.info(
        f"HTML: {stats['success']} ok, {stats['failed']} fail, "
        f"{stats['skipped']} skip / {total}")
    return stats


# ── TXT 转换 ────────────────────────────────────
def convert_txt_file(txt_path: str, output_dir: str) -> str | None:
    """
    转换单个 TXT 文件为 Markdown。
    自动识别：第X章 → ##, 第X节 → ###, 第X条 → **粗体**, 《xxx》→ # 标题
    """
    src = Path(txt_path)
    content = src.read_text("utf-8")
    if content.startswith("﻿"):
        content = content[1:]

    lines = content.split("\n")
    md_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            md_lines.append("")
            continue
        if re.match(r"^第[一二三四五六七八九十百]+章", s):
            md_lines.append(f"## {s}")
        elif re.match(r"^第[一二三四五六七八九十百]+节", s):
            md_lines.append(f"### {s}")
        elif re.match(r"^第[一二三四五六七八九十百]+条", s):
            md_lines.append(f"**{s}**")
        elif s.startswith("《") and "》" in s and len(s) < 80:
            md_lines.append(f"# {s}")
        else:
            md_lines.append(s)

    md_text = "\n".join(md_lines)

    out = Path(output_dir) / f"{src.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md_text, encoding="utf-8")
    return str(out)


def convert_txt_batch(txt_dir: str, output_dir: str,
                      skip_existing: bool = True) -> dict:
    """批量转换 TXT 文件"""
    stats = {"success": 0, "failed": 0, "skipped": 0, "results": []}
    files = sorted(Path(txt_dir).glob("*.txt"))
    total = len(files)

    for f in files:
        out = Path(output_dir) / f"{f.stem}.md"
        if skip_existing and out.exists():
            stats["skipped"] += 1
            continue
        try:
            result = convert_txt_file(str(f), output_dir)
            if result:
                stats["success"] += 1
                stats["results"].append(
                    {"file": str(f), "status": "success", "output": result})
            else:
                stats["failed"] += 1
                stats["results"].append(
                    {"file": str(f), "status": "failed"})
        except Exception as e:
            logger.error(f"TXT转换失败 {f.name}: {e}")
            stats["failed"] += 1

    logger.info(
        f"TXT: {stats['success']} ok, {stats['failed']} fail, "
        f"{stats['skipped']} skip / {total}")
    return stats
