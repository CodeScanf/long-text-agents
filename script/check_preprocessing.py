#!/usr/bin/env python
"""预处理完整性验证: 检查所有 processed_data/*.md 文件质量"""
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def check_all(processed_dir="processed_data"):
    """全量检查，输出报告"""
    base = Path(processed_dir)
    report = defaultdict(list)
    total = 0

    for md_file in sorted(base.rglob("*.md")):
        total += 1
        try:
            content = md_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            report["编码错误"].append(str(md_file))
            continue
        except Exception as e:
            report["读取失败"].append(f"{md_file}: {e}")
            continue

        size = len(content)

        if size == 0:
            report["空文件"].append(str(md_file))
        elif size < 1000:
            report["<1KB 存根"].append(f"{md_file} ({size}B)")

    # ── 报告 ──
    print("=" * 60)
    print("  预处理完整性验证报告")
    print("=" * 60)
    print(f"  文件总数: {total}")

    domains = defaultdict(int)
    for f in base.rglob("*.md"):
        d = f.parent.name if f.parent != base else "root"
        domains[d] += 1
    print(f"  领域分布:")
    for d, n in sorted(domains.items()):
        print(f"    {d}: {n}")

    print(f"\n  问题统计:")
    for category, files in sorted(report.items()):
        print(f"    {category}: {len(files)}")
        for f in files[:5]:
            print(f"      - {f}")
        if len(files) > 5:
            print(f"      ... 共 {len(files)} 个")

    if not report:
        print("  ✅ 未发现问题")

    print("=" * 60)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="预处理完整性检查")
    ap.add_argument("--dir", default="processed_data", help="数据目录")
    args = ap.parse_args()
    check_all(args.dir)
