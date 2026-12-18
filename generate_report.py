#!/usr/bin/env python3
"""把一个起报日已有的结果打包成离线网页：python3 generate_report.py --out-dir daily_out --date 2026-11-13

只读 short/<起报日>/D+1、D+4 与 ultra/<起报日> 里的 report.json，不重跑分析、不重新画图；没有的显示“缺失”。
"""
import argparse
import sys
from datetime import date

from pvcore.html_report import DEFAULT_TEMPLATE, TEMPLATES, build_report


def _day(text):
    try:
        if len(text) == 10:
            return date.fromisoformat(text).isoformat()
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"日期要写成 YYYY-MM-DD，收到 {text!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, type=_day, help="起报日 YYYY-MM-DD")
    ap.add_argument("--out-dir", default="daily_out", help="含 short/ 与 ultra/ 的目录")
    ap.add_argument("--area", default="province_guangxi_solar")
    ap.add_argument("--today", type=_day, default=None, help="按哪天判断目标日是否过完，缺省北京时间当天")
    ap.add_argument("--template", choices=sorted(TEMPLATES), default=DEFAULT_TEMPLATE,
                    help="网页模板：v2 新版（缺省）/ classic 旧版")
    args = ap.parse_args()
    try:
        path = build_report(args.out_dir, args.date, args.area, args.today, template=args.template)
    except (OSError, ValueError) as e:
        print(f"[html] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[html] {path} ({path.stat().st_size / 1024 / 1024:.2f} MiB)，单文件，可离线打开")
    return 0


if __name__ == "__main__":
    sys.exit(main())
