#!/usr/bin/env python3
"""Rebuild the offline HTML from already generated report.json snapshots."""
import argparse
import sys
from datetime import date

from pvcore.html_report import build_report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="daily_out")
    ap.add_argument("--today", default=date.today().isoformat())
    ap.add_argument("--area", default="province_guangxi_solar")
    ap.add_argument("--failure", action="append", default=[])
    ap.add_argument("--exclude", action="append", default=[])
    args = ap.parse_args()
    try:
        path = build_report(args.out_dir, args.today, args.area, args.failure, args.exclude)
    except (OSError, ValueError) as e:
        print(f"[html] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[html] {path} ({path.stat().st_size / 1024 / 1024:.2f} MiB), self-contained / offline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
