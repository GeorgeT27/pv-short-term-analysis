"""station_analysis_short.py 端到端：在 make_mocks 的目录树上跑子进程。"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

# make_mocks（mock 目录树生成器）不在仓库里：没有它时整个文件跳过，而不是收集报错。
make_mocks = pytest.importorskip("make_mocks")
AREA, build_mocks = make_mocks.AREA, make_mocks.build_mocks

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根目录
M_ST, M_PV = "TransformersAdaptedM1Model_B", "TransformersAdaptedM6Model_B"


@pytest.fixture(scope="module")
def mocks(tmp_path_factory):
    return build_mocks(str(tmp_path_factory.mktemp("m")), today="2026-11-11", n_stations=3)


def _d(m, kind, D):
    return os.path.join(m["train_root"], kind, AREA, "predict_type=short", f"date={D}")


def run(m, D, out, *extra, inp=None):
    cmd = [sys.executable, os.path.join(HERE, "station_analysis_short.py"),
           "--input", inp or _d(m, "ds_trajectory_input", D),
           "--predict", _d(m, "ds_trajectory_pred_short_station", D), _d(m, "ds_trajectory_pred_short_prov", D),
           "--metric-model-station", M_ST, "--metric-model-prov", M_PV,
           "--covariate-real", os.path.join(m["covariate_root"], f"date={D}"),
           "--hist-root", m["hist_root"], "--out-dir", str(out), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    return r


def test_refresh_d1_writes_only_d1(mocks, tmp_path):
    r = run(mocks, "2026-11-08", tmp_path, "--windows", "D+1", "--no-station-plots")
    assert r.returncode == 0, r.stdout + r.stderr
    root = tmp_path / "20261108"
    assert sorted(os.listdir(root)) == ["D+1"]
    pw = pd.read_csv(root / "D+1" / "station_power_rmse.csv")
    assert len(pw) == 3 and set(pw["model"]) == {M_ST}
    assert np.isfinite(pw["power_nrmse"]).all()


def test_refresh_d4_scores_against_latest_folder(mocks, tmp_path):
    r = run(mocks, "2026-11-05", tmp_path, "--windows", "D+4")
    assert r.returncode == 0, r.stdout + r.stderr
    pw = pd.read_csv(tmp_path / "20261105" / "D+4" / "station_power_rmse.csv")
    assert np.isfinite(pw["nanwang_official_power"]).all()
    assert (tmp_path / "20261105" / "D+4" / "station_plant_guangfu1358.png").exists()
    assert (tmp_path / "20261105" / "D+4" / "fleet_overview.png").exists()
    assert "folder=2026-11-10" in r.stdout


def test_new_report_without_truth_draws_prediction_only(mocks, tmp_path):
    r = run(mocks, "2026-11-09", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    for w in ("D+1", "D+4"):
        d = tmp_path / "20261109" / w
        assert (d / "station_plant_guangfu1780.png").exists()
        assert not (d / "station_power_rmse.csv").exists()
    assert "truth not available" in r.stdout


def test_province_goes_to_province_csv(mocks, tmp_path):
    r = run(mocks, "2026-11-08", tmp_path, "--windows", "D+1", "--no-station-plots")
    d = tmp_path / "20261108" / "D+1"
    prov = pd.read_csv(d / "province_power.csv")
    assert list(prov["station"]) == ["province_guangxi_solar"] and prov["model"].iloc[0] == M_PV
    fleet = pd.read_csv(d / "fleet_ranking.csv")
    assert "province_guangxi_solar" not in set(fleet["station"])


def test_missing_capacity_leaves_nrmse_blank(mocks, tmp_path):
    src = _d(mocks, "ds_trajectory_input", "2026-11-08")
    df = pd.read_parquet(os.path.join(src, os.listdir(src)[0]))
    df.loc[df["station"] == "plant_guangfu1780", "cap_power_on_val"] = np.nan
    p = tmp_path / "in.parquet"
    df.to_parquet(p)
    r = run(mocks, "2026-11-08", tmp_path / "o", "--windows", "D+1", "--no-station-plots", inp=str(p))
    assert r.returncode == 0, r.stdout + r.stderr
    pw = pd.read_csv(tmp_path / "o" / "20261108" / "D+1" / "station_power_rmse.csv").set_index("station")
    assert np.isfinite(pw.loc["plant_guangfu1780", "power_rmse"])
    assert np.isnan(pw.loc["plant_guangfu1780", "power_nrmse"])


def test_missing_covariate_and_bad_predict_path_do_not_exit(mocks, tmp_path):
    D = "2026-11-08"
    cmd = [sys.executable, os.path.join(HERE, "station_analysis_short.py"),
           "--input", _d(mocks, "ds_trajectory_input", D),
           "--predict", "/nope2", _d(mocks, "ds_trajectory_pred_short_station", D),
           "--metric-model-station", M_ST, "--covariate-real", "/nope",
           "--hist-root", mocks["hist_root"], "--out-dir", str(tmp_path), "--windows", "D+1"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Traceback" not in r.stdout + r.stderr


def test_missing_input_exits_1(mocks, tmp_path):
    r = run(mocks, "2026-11-08", tmp_path, inp="/nope")
    assert r.returncode == 1


def test_removed_flags_are_gone(mocks, tmp_path):
    r = run(mocks, "2026-11-08", tmp_path, "--counterfactual")
    assert r.returncode == 2
