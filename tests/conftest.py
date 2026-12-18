"""测试都在 tests/ 下；被测脚本（station_analysis_*.py、generate_report.py、backtest_infer.py、demo/）在仓库根目录，
这里把仓库根目录放进 sys.path，在任何目录运行 pytest 都能 import 到。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
