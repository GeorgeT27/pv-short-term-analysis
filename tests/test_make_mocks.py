"""make_mocks.build_mocks：造出与服务器同构的目录树。"""
import os

import numpy as np
import pandas as pd
import pytest

# make_mocks（mock 目录树生成器）不在仓库里：没有它时整个文件跳过，而不是收集报错。
make_mocks = pytest.importorskip("make_mocks")
AREA, build_mocks = make_mocks.AREA, make_mocks.build_mocks
from pvcore.history_raw import latest_date_folder
from pvcore.input_table import col_series, load_input, station_rows


@pytest.fixture(scope="module")
def mocks(tmp_path_factory):
    return build_mocks(str(tmp_path_factory.mktemp("m")), today="2026-11-11", n_stations=2)


def test_build_mocks_tree(mocks):
    tr = mocks["train_root"]
    short_in = os.path.join(tr, "ds_trajectory_input", AREA, "predict_type=short", "date=2026-11-05")
    assert os.listdir(short_in) == ["202611051000_20261105100000.parquet"]
    for sub in ("ds_trajectory_pred_short_station", "ds_trajectory_pred_short_prov"):
        assert os.listdir(os.path.join(tr, sub, AREA, "predict_type=short", "date=2026-11-09"))
    ust = os.path.join(tr, "ds_trajectory_pred_ultra_short_station", AREA, "predict_type=ultra_short",
                       "date=2026-11-09")
    files = os.listdir(ust)
    assert len(files) == 70 and not any(f.startswith("202611091200") for f in files)
    uin = os.path.join(tr, "ds_trajectory_input", AREA, "predict_type=ultra_short", "date=2026-11-09")
    assert len(os.listdir(uin)) == 71
    cov = pd.read_parquet(os.path.join(mocks["covariate_root"], "date=2026-11-08", "old.parquet"))
    assert "province_guangxi_solar" not in set(cov["station"]) and len(cov["GHI_real_future"].iloc[0]) == 480
    assert latest_date_folder(mocks["hist_root"]) == pd.Timestamp("2026-11-10")


def test_mock_input_aggregates(mocks):
    p = os.path.join(mocks["train_root"], "ds_trajectory_input", AREA, "predict_type=short", "date=2026-11-08")
    df = load_input(p)
    rows = station_rows(df, df["station"].iloc[1])
    ghi = col_series(rows, "general_GHI", "hist")
    assert len(ghi) == 672 and np.isfinite(ghi.to_numpy()).all()
    assert "province_guangxi_solar" in set(df["station"])
    first = station_rows(df, df["station"].iloc[0])
    assert col_series(first, "GHI_real", "hist").empty            # 第一个场站 GHI_real 故意全 NaN
