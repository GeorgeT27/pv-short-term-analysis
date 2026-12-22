"""测试都在 tests/ 下；被测脚本（station_analysis_*.py、generate_report.py、backtest_infer.py、demo/）在仓库根目录，
这里把仓库根目录放进 sys.path，在任何目录运行 pytest 都能 import 到。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def mock_root(tmp_path_factory):
    """演示用的模拟快照，造一次要十几秒，整轮测试共用；只读，用 demo.generate_mock_report.build_page 打包成网页。"""
    from demo.generate_mock_report import write_snapshots
    root = tmp_path_factory.mktemp("mock")
    write_snapshots(root)
    return root


@pytest.fixture(scope="session")
def backtest_page(tmp_path_factory):
    """带回测线的演示网页，整轮测试共用，只读。"""
    from demo.generate_backtest_demo import generate
    return generate(tmp_path_factory.mktemp("backtest"), history_days=2)
