"""pvcore.plots_station：通用 N×2 每站图，缺口断线不填 0，空线 / 空面板不报错。"""
import os

import numpy as np
import pandas as pd

from pvcore.panel_data import build_panels
from pvcore.panels import SHORT_PANELS
from pvcore.plots_station import _on_grid, plot_station

D = pd.Timestamp("2026-11-09")


def _s(start, n, gap=None):
    idx = pd.date_range(start, periods=n, freq="15min")
    s = pd.Series(np.arange(n, dtype=float), index=idx)
    return s.drop(idx[gap]) if gap is not None else s


def test_gap_is_not_filled():
    s = _s(D, 10, gap=slice(3, 5))
    g = _on_grid(s, D, D + pd.Timedelta(minutes=15) * 9)
    assert len(g) == 10 and g.iloc[3:5].isna().all() and g.iloc[5] == 5.0


def test_plot_station_writes_png(tmp_path):
    def fetch(col, side):
        if col.name == "general_TEMP" or (col.role == "truth" and col.source == "covariate_real"):
            return pd.Series(dtype=float)                  # 空线
        if side == "hist":
            return _s(D - pd.Timedelta(days=1), 96, gap=slice(10, 20))
        return _s(D + pd.Timedelta(hours=10, minutes=15), 200)
    models = {"A": _s(D + pd.Timedelta(hours=10, minutes=15), 200), "B": pd.Series(dtype=float)}
    pdat = build_panels(SHORT_PANELS, fetch, models, "A")
    pdat[3].lines = [l for l in pdat[3].lines if False]   # TEMP future 整个面板没有线 -> no data
    out = plot_station("plant_guangfu1358", "test", pdat, str(tmp_path / "x.png"), 1,
                       (D + pd.Timedelta(hours=10, minutes=15), D + pd.Timedelta(days=2)),
                       bands=[(D + pd.Timedelta(days=1), D + pd.Timedelta(days=2))])
    assert out == str(tmp_path / "x.png") and os.path.getsize(out) > 0
