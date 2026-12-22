"""run_daily.sh + CF_ENABLE=1：回测重推（假 multi_infer，读线上轨迹）-> 短期 / 超短期图与 report.json 带回测线，打分不受影响；
回测失败只记 WARN、退出码仍为 0；线上目录零写入。"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from test_backtest_runner import FAKE_ENGINE, FAKE_MULTI_INFER, FAKE_STORE

ROOT = Path(__file__).resolve().parent.parent
AREA = "province_guangxi_solar"
TODAY = "2026-11-18"                 # short-new 11-16, short-refresh 11-13, ultra 11-17


def write(train, dataset, mode, D, S, rows):
    p = train / dataset / f"area={AREA}" / f"predict_type={mode}" / f"date={D}"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p / f"{S:%Y%m%d%H%M}_x.parquet")


def online_rows(S, n):
    return [dict(station=st, timestamp_win=S, tag="online", cap_power_on_val=100., solargis_nuoya_GHI=[200.] * 96,
                 solargis_nuoya_GHI_predict=[250.] * n, solar_southern_GHI_predict=[100.] * n,
                 gdfs_nuoya_GHI_p1_predict=[-1.] * n, observe_power_repaired=[5.] * 96) for st in ("plant_1", "plant_2")]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("pv-backtest")
    train = base / "train"
    for D in ("2026-11-16", "2026-11-13"):
        S = pd.Timestamp(D) + pd.Timedelta(hours=10)
        write(train, "ds_trajectory_input", "short", D, S, online_rows(S, 480))
        write(train, "ds_trajectory_pred_short_station", "short", D, S,
              [dict(station=st, timestamp_win=S, M=[10.] * 480) for st in ("plant_1", "plant_2")])
    for S in pd.date_range("2026-11-17 02:15", "2026-11-17 03:00", freq="15min"):
        write(train, "ds_trajectory_input", "ultra_short", "2026-11-17", S, online_rows(S, 16))
        write(train, "ds_trajectory_pred_ultra_short_station", "ultra_short", "2026-11-17", S,
              [dict(station=st, timestamp_win=S, M=[10.] * 16) for st in ("plant_1", "plant_2")])
    infer = base / "infer"
    infer.mkdir()
    for name, src in (("multi_infer.py", FAKE_MULTI_INFER), ("fake_store.py", FAKE_STORE), ("fake_engine.py", FAKE_ENGINE)):
        (infer / name).write_text(textwrap.dedent(src), encoding="utf-8")
    return base


def run_daily(base, out, **extra):
    calls = base / f"calls-{out.name}.txt"
    calls.write_text("")
    env = dict(os.environ, TRAIN_ROOT=str(base / "train"), OUT=str(out), PY=sys.executable, TODAY=TODAY,
               METRIC_MODEL_STATION_SHORT="M", METRIC_MODEL_PROV_SHORT="M",
               METRIC_MODEL_STATION_ULTRA="M", METRIC_MODEL_PROV_ULTRA="M",
               PLOT_FIELDS="GHI = solargis_nuoya_GHI", SHORT_EXTRA_ARGS="--no-plots",
               CF_ENABLE="1", CF_PY=sys.executable, CF_INFER_DIR=str(base / "infer"),
               CF_ALGO_HOME=str(base / "prod_home"), CF_JTDATA_HOME=str(base / "prod_jt"),
               CF_SOURCES="solargis ; gdfs", CF_ULTRA_TIMES="02:15..03:00",
               FAKE_CALLS=str(calls))
    env.update(extra)
    env.pop("HIST_ROOT", None)
    r = subprocess.run(["bash", "run_daily.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
    (base / f"run-{out.name}.log").write_text(r.stdout + "\n" + r.stderr)
    return r


def lines_of(report, st, side, row):
    return report["series"][st][side][row]


def test_daily_with_backtest(world):
    out = world / "out"
    r = run_daily(world, out)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "WARN  backtest-short  2026-11-16" in r.stdout          # gdfs 组按设计失败 -> 只告警
    assert "OK    short-new  2026-11-16" in r.stdout and "OK    ultra  2026-11-17" in r.stdout
    assert not (world / "prod_home" / "data").exists() and not (world / "prod_jt" / "data").exists()

    rep = json.loads((out / "short/20261116/D+1/report.json").read_text())
    fut = lines_of(rep, "plant_1", "future", "Power")
    online = [l for l in fut if l.get("variant") == "online"]
    bt = [l for l in fut if l.get("variant") == "backtest"]
    assert [l["name"] for l in online] == ["M"]
    assert {(l["group"], l["name"]) for l in bt} == {(g, m) for g in ("baseline", "solargis_nuoya@future")
                                                    for m in ("M", "observe_power_predict_update")}
    sol = next(l for l in bt if l["group"] == "solargis_nuoya@future" and l["name"] == "M")
    assert {p[1] for p in sol["data"] if p[1] is not None} == {2.5}
    truth = [l for l in fut if l["role"] == "truth"]
    assert truth and "variant" not in truth[0]
    ghi = lines_of(rep, "plant_1", "hist", "GHI")
    assert [(l["name"], l["variant"]) for l in ghi] == [("solargis_nuoya_GHI", "online"), ("solargis_nuoya_GHI", "backtest")]
    assert {p[1] for p in ghi[1]["data"] if p[1] is not None} == {200.0}             # 与线上同一份轨迹
    pw = lines_of(rep, "plant_1", "hist", "Power")
    assert ("observe_power_repaired", "backtest") in [(l["name"], l.get("variant")) for l in pw]
    row = next(x for x in rep["rows"] if x["st"]["id"] == "plant_1")
    assert row["models"] == ["M"] and set(row["by"]) == {"M"}             # 回测线不进打分

    # 历史更新那天：三天前没跑过回测 -> 这次补跑，D+1 / D+4 都有回测线
    for win in ("D+1", "D+4"):
        rep = json.loads((out / f"short/20261113/{win}/report.json").read_text())
        assert any(l.get("variant") == "backtest" for l in lines_of(rep, "plant_1", "future", "Power"))

    ultra = json.loads((out / "ultra/20261117/report.json").read_text())
    fut = lines_of(ultra, "plant_2", "future", "Power")
    assert {l.get("group") for l in fut if l.get("variant") == "backtest"} == {"baseline", "solargis_nuoya@future"}
    assert any(l.get("variant") == "backtest" for l in lines_of(ultra, "plant_2", "future", "GHI"))

    from pvcore.html_report import build_report
    from test_html_report import payload_of
    build_report(out, "2026-11-16", today=TODAY)
    page = payload_of(out / "广西光伏预测_起报20261116.html")
    lines = page["reports"][0]["series"]["plant_1"]["future"]["Power"]
    assert {l.get("group") for l in lines if l.get("variant") == "backtest"} == {"baseline", "solargis_nuoya@future"}

    # 第二天再跑：跑成功的 (起报, 组) 全部跳过；只有 gdfs 组（按设计失败）每次起报重试一次：短期 2 次 + 超短期 4 次
    calls = world / "calls-out.txt"
    r = run_daily(world, out)
    assert r.returncode == 0
    done = calls.read_text().splitlines()
    assert not [c for c in done if c.startswith(("handle", "gfs"))] and done.count("read online") == 6


def test_broken_backtest_never_breaks_the_daily_run(world):
    out = world / "out-broken"
    r = run_daily(world, out, CF_INFER_DIR=str(world / "does-not-exist"))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.count("WARN  backtest-") == 3
    rep = json.loads((out / "short/20261116/D+1/report.json").read_text())
    assert rep["rows"] and not any(l.get("variant") for l in lines_of(rep, "plant_1", "future", "Power"))


def test_empty_ultra_times_backtests_short_only(world):
    out = world / "out-short-only"
    r = run_daily(world, out, CF_ULTRA_TIMES="")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "只回测短期" in r.stdout and "backtest-ultra_short" not in r.stdout.split("汇总")[-1]
    calls = (world / "calls-out-short-only.txt").read_text()
    assert "handle 2026-11-16" in calls and "2026-11-17" not in calls and "gfs" not in calls          # 只重推了短期，超短期起报日没碰
    rep = json.loads((out / "short/20261116/D+1/report.json").read_text())
    assert any(l.get("variant") == "backtest" for l in lines_of(rep, "plant_1", "future", "Power"))
    assert "OK    ultra  2026-11-17" in r.stdout                            # 超短期分析照常
    ultra = json.loads((out / "ultra/20261117/report.json").read_text())
    assert not any(l.get("variant") == "backtest" for l in lines_of(ultra, "plant_2", "future", "Power"))
    assert "没跑回测重推" not in r.stdout                                    # 超短期分析不去找回测产物，也就不告警
