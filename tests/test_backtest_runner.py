"""pvcore.backtest_runner / backtest_infer.py：用一个假的 multi_infer.py（路径写死成线上目录，与真实代码同构）验证
沙箱重定向、按组改规则、每个起报只建一次 input、单组失败隔离、已跑跳过、线上目录零写入。"""
import glob
import json
import os
import textwrap

import pandas as pd
import pytest

from backtest_infer import main
from pvcore.backtest_runner import Summary, expand_report_times

FAKE_STORE = '''
import os
import pandas as pd

def save_ds_table(df, base_path, table_name, area, predict_type, report_time,
                  downcast=True, dtype="float32", round_digits=None, dedup_window="1h", allow_empty=False, logger=None):
    rt, ut = pd.Timestamp(report_time), pd.Timestamp.now()
    d = os.path.join(base_path, table_name, f"area={area}", f"predict_type={predict_type}", f"date={rt:%Y-%m-%d}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{rt:%Y%m%d%H%M}_{ut.floor(dedup_window):%Y%m%d%H%M%S}.parquet")
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(f"save {table_name} {dedup_window}\\n")
    if os.path.exists(path):
        return path
    df = df.copy()
    df["update_time"] = ut
    df.to_parquet(path)
    return path
'''

FAKE_ENGINE = '''
import numpy as np

def aggregate_features(df, rules):
    df = df.copy()
    for r in rules:
        cols = [f["field"] for f in r["input_cols"]["fields"] if f["field"] in df.columns]
        df[r["agg_output_col"]] = [list(np.mean([np.asarray(row[c], float) for c in cols], axis=0)) for _, row in df.iterrows()]
    return df
'''

FAKE_MULTI_INFER = '''
import datetime, glob, logging, os
from pathlib import Path
import pandas as pd
from fake_store import save_ds_table
from fake_engine import aggregate_features

algo_home_path = Path("/home/nfdw/nuoya")
jtdata_home_path = Path("/jtdata/products")
RULES_SHORT = [{"agg_output_col": "general_GHI_predict", "agg_method": "mean", "min_valid": 1,
                "input_cols": {"fields": [{"field": "solar_southern_GHI_predict"}]}}]
RULES_ULTRA = RULES_SHORT
logger = logging.getLogger("fake_multi_infer")


def note(msg):
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(msg + "\\n")


class MultiInfer:
    def __init__(self, report_time, data_path=None, predict_type="short", **kw):
        os.makedirs(str(algo_home_path / "logs"), exist_ok=True)
        logger.addHandler(logging.FileHandler(str(algo_home_path / "logs" / f"multi_infer_{predict_type}.log")))
        self.report_time, self.predict_type = report_time, predict_type
        self.train_data_saved_dir = str(algo_home_path / "data/train")
        self.infer_data_save_dir = str(algo_home_path / "data/infer")
        self.infer_data_save_dir_no_cache = str(algo_home_path / "data/infer_no_cache")
        self.save_path = os.path.join(str(jtdata_home_path / "data/result/nuoya"), predict_type)
        self.areas = ["province_guangxi_solar"]
        note("init")
        self._refresh_time_range()

    def _refresh_time_range(self):
        self.forecast_time = datetime.datetime.strptime(self.report_time, "%Y-%m-%d %H:%M:%S")

    def get_feature_store(self, cur_report_time="", prov="guangxi"):
        note(f"gfs {self.report_time} {prov}")
        t = pd.Timestamp(self.report_time)
        sts = os.environ.get("FAKE_STATIONS", "plant_guangfu_a,province_guangxi_solar").split(",")
        n = 480 if self.predict_type == "short" else 16
        df = pd.DataFrame({"station": sts, "timestamp_win": [t] * len(sts),
                           "cap_power_on_val": [100.0] * len(sts),
                           "solargis_nuoya_GHI": [[400.0] * 96] * len(sts),          # 历史 list，末元素落在起报时刻
                           "observe_power_repaired": [[7.0] * 96] * len(sts),
                           "solar_southern_GHI_predict": [[100.0] * n] * len(sts),
                           "solargis_nuoya_GHI_predict": [[300.0] * n] * len(sts),
                           "gdfs_nuoya_GHI_p1_predict": [[-1.0] * n] * len(sts)})
        save_ds_table(df, base_path=self.train_data_saved_dir, table_name="ds_trajectory_input",
                      area="province_guangxi_solar", predict_type=self.predict_type, report_time=self.report_time)

    def handle(self):
        self._refresh_time_range()
        self.get_feature_store(prov="guangxi")
        rt = pd.Timestamp(self.report_time)
        pat = (f"{self.train_data_saved_dir}/ds_trajectory_input/area=province_guangxi_solar/"
               f"predict_type={self.predict_type}/date={rt:%Y-%m-%d}/{rt:%Y%m%d%H%M}_*.parquet")
        df = pd.read_parquet(sorted(glob.glob(pat))[-1])
        df = aggregate_features(df, RULES_SHORT if self.predict_type == "short" else RULES_ULTRA)
        if any(v[0] < 0 for v in df["general_GHI_predict"]):
            raise ValueError("negative GHI")
        out = df[["station", "timestamp_win"]].copy()
        out["M"] = [[x / 100 for x in v] for v in df["general_GHI_predict"]]
        out["observe_power_predict_update"] = out["M"]
        for kind, sel in (("station", ~out.station.str.contains("province")),
                          ("prov", out.station.str.contains("province"))):
            save_ds_table(out[sel], base_path=self.train_data_saved_dir,
                          table_name=f"ds_trajectory_pred_{self.predict_type}_{kind}", area=self.areas[0],
                          predict_type=self.predict_type, report_time=self.report_time)
        if os.environ.get("FAKE_FAIL_AFTER_SAVE"):
            raise RuntimeError("failed after the station table was saved")
        if os.environ.get("FAKE_LEAK"):
            leak = algo_home_path / "data/train/ds_trajectory_pred_short_station/area=province_guangxi_solar"
            leak = leak / f"predict_type={self.predict_type}" / f"date={rt:%Y-%m-%d}"
            os.makedirs(leak, exist_ok=True)
            out.to_parquet(leak / "leak.parquet")
        os.makedirs(self.save_path, exist_ok=True)
        out.to_parquet(os.path.join(self.save_path, f"hw_nuoya_{rt:%Y%m%d%H%M}.parquet"))
        note(f"handle {self.report_time}")
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    infer = tmp_path / "infer"
    infer.mkdir()
    (infer / "multi_infer.py").write_text(textwrap.dedent(FAKE_MULTI_INFER), encoding="utf-8")
    (infer / "fake_store.py").write_text(textwrap.dedent(FAKE_STORE), encoding="utf-8")
    (infer / "fake_engine.py").write_text(textwrap.dedent(FAKE_ENGINE), encoding="utf-8")
    calls = tmp_path / "calls.txt"
    calls.write_text("")
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    home, jt, out = tmp_path / "prod_home", tmp_path / "prod_jt", tmp_path / "out"

    def run(*extra, sources="solargis ; gdfs"):
        return main(["--out", str(out), "--infer-dir", str(infer), "--algo-home", str(home), "--jtdata-home", str(jt),
                     "--sources", sources, *extra])

    def calls_of(prefix):
        return [line for line in calls.read_text().splitlines() if line.startswith(prefix)]

    return {"run": run, "out": out, "home": home, "jt": jt, "calls": calls_of, "infer": infer}


def preds(out, group, day="2026-12-16", pt="short", kind="station"):
    files = glob.glob(f"{out}/group={group}/ds_trajectory_pred_{pt}_{kind}/area=*/predict_type={pt}/date={day}/*.parquet")
    return pd.concat([pd.read_parquet(f) for f in files]) if files else None


def test_expand_report_times():
    assert expand_report_times(["2026-12-16"], "short") == ["2026-12-16 10:00:00"]
    got = expand_report_times(["2026-12-17 02:15..03:00/15min", "2026-12-17 02:30"], "ultra_short")
    assert got == ["2026-12-17 02:15:00", "2026-12-17 02:30:00", "2026-12-17 02:45:00", "2026-12-17 03:00:00"]
    with pytest.raises(ValueError):
        expand_report_times(["2026-12-17"], "ultra_short")
    with pytest.raises(ValueError):
        expand_report_times(["yesterday"], "short")


def test_groups_run_in_sandbox_with_their_own_rules(env):
    code = env["run"]("--predict-type", "short", "--report-time", "2026-12-16")
    assert code == 1                                            # gdfs 组按设计失败（负 GHI），其余成功
    out = env["out"]
    assert preds(out, "baseline")["M"].iloc[0][0] == pytest.approx(1.0)
    assert preds(out, "solargis_nuoya@future")["M"].iloc[0][0] == pytest.approx(3.0)
    assert preds(out, "solargis_nuoya@future", kind="prov") is not None
    assert preds(out, "gdfs_nuoya@future") is None
    # input 只从 ODS 建一次，三组共用；dedup 改成 1s
    assert env["calls"]("gfs") == ["gfs 2026-12-16 10:00:00 guangxi"]
    assert len(env["calls"]("handle")) == 2 and len(env["calls"]("init")) == 1
    assert all(line.endswith(" 1s") for line in env["calls"]("save"))
    assert glob.glob(f"{out}/input/ds_trajectory_input/area=province_guangxi_solar/predict_type=short/date=2026-12-16/*.parquet")
    assert glob.glob(f"{out}/group=baseline/result/*.parquet") and glob.glob(f"{out}/logs/*.log")
    # 线上目录：data/ 与 result 一个文件都没有
    assert not (env["home"] / "data").exists() and not (env["jt"] / "data").exists()
    meta = json.loads((out / "meta" / "short_20261216.json").read_text(encoding="utf-8"))
    assert meta["area"] == "province_guangxi_solar" and meta["predict_type"] == "short"
    run = meta["runs"]["10:00"]
    assert run["input"] == "ok" and run["baseline"] == "ok" and run["solargis_nuoya@future"] == "ok"
    assert "negative GHI" in run["gdfs_nuoya@future"]
    assert meta["groups"]["solargis_nuoya@future"]["changed"] == {"general_GHI_predict": ["solargis_nuoya_GHI_predict"]}
    assert meta["multi_infer"]["sha1"] and meta["paths"]["out"] == str(out)
    assert "leaked" not in meta


def test_rerun_skips_done_groups_and_force_rebuilds(env):
    env["run"]("--predict-type", "short", "--report-time", "2026-12-16")
    assert env["run"]("--predict-type", "short", "--report-time", "2026-12-16", sources="solargis") == 0
    assert len(env["calls"]("gfs")) == 1 and len(env["calls"]("handle")) == 2       # 都跑过 -> 连 MultiInfer 都不建
    env["run"]("--predict-type", "short", "--report-time", "2026-12-16", sources="solargis@hist")
    assert len(env["calls"]("gfs")) == 1                                              # 新组复用沙箱里的 input
    assert len(env["calls"]("handle")) == 3
    env["run"]("--predict-type", "short", "--report-time", "2026-12-16", "--force", sources="solargis")
    assert len(env["calls"]("gfs")) == 2


def test_ultra_report_time_range_and_meta_per_day(env):
    code = env["run"]("--predict-type", "ultra_short", "--report-time", "2026-12-17 02:15..02:45/15min",
                      "--no-baseline", sources="solargis")
    assert code == 0
    assert env["calls"]("gfs") == [f"gfs 2026-12-17 02:{m}:00 guangxi" for m in ("15", "30", "45")]
    files = glob.glob(f"{env['out']}/group=solargis_nuoya@future/ds_trajectory_pred_ultra_short_station/area=*/"
                      f"predict_type=ultra_short/date=2026-12-17/*.parquet")
    assert sorted(os.path.basename(f)[:12] for f in files) == ["202612170215", "202612170230", "202612170245"]
    meta = json.loads((env["out"] / "meta" / "ultra_short_20261217.json").read_text(encoding="utf-8"))
    assert set(meta["runs"]) == {"02:15", "02:30", "02:45"} and "baseline" not in meta["groups"]


def test_leak_into_online_directory_is_reported(env, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_LEAK", "1")
    env["run"]("--predict-type", "short", "--report-time", "2026-12-16", "--no-baseline", sources="solargis")
    assert "线上目录出现了新写入" in capsys.readouterr().out
    meta = json.loads((env["out"] / "meta" / "short_20261216.json").read_text(encoding="utf-8"))
    assert meta["leaked"] and "leak.parquet" in meta["leaked"][0]


def test_broken_inference_code_only_warns(env, tmp_path, capsys):
    (env["infer"] / "multi_infer.py").write_text("import not_a_real_module_xyz\n")
    assert env["run"]("--predict-type", "short", "--report-time", "2026-12-16") == 2
    assert "加载推理代码失败" in capsys.readouterr().out
    assert main(["--out", str(tmp_path / "o2"), "--predict-type", "short", "--report-time", "2026-12-16",
                 "--sources", "bogus", "--no-baseline", "--infer-dir", str(env["infer"])]) == 2


def test_rules_and_engine_files_are_pluggable(env, tmp_path):
    rules = tmp_path / "my_rules.py"
    rules.write_text('RULES = [{"agg_output_col": "general_GHI_predict", "agg_method": "mean", "min_valid": 1,'
                     ' "input_cols": {"fields": [{"field": "solargis_nuoya_GHI_predict"}]}}]\n')
    engine = tmp_path / "my_engine.py"
    engine.write_text(textwrap.dedent(FAKE_ENGINE).replace("np.mean(", "2 * np.mean("))
    env["run"]("--predict-type", "short", "--report-time", "2026-12-16", "--rules", str(rules),
               "--engine", str(engine), sources="")
    assert preds(env["out"], "baseline")["M"].iloc[0][0] == pytest.approx(6.0)     # 规则选 solargis 300，引擎 ×2


def test_bad_report_time_step_or_huge_range_is_rejected():
    with pytest.raises(ValueError, match="步长"):
        expand_report_times(["2026-12-17 00:00..23:45/0min"], "ultra_short")
    with pytest.raises(ValueError, match="超过"):
        expand_report_times(["2026-01-01 00:00..2026-12-31 23:59/1min"], "ultra_short")


def test_group_that_failed_after_saving_is_rerun(env, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_AFTER_SAVE", "1")
    assert env["run"]("--predict-type", "short", "--report-time", "2026-12-16", "--no-baseline", sources="solargis") == 1
    assert preds(env["out"], "solargis_nuoya@future") is not None                    # 场站表写了，但这次算失败
    monkeypatch.delenv("FAKE_FAIL_AFTER_SAVE")
    assert env["run"]("--predict-type", "short", "--report-time", "2026-12-16", "--no-baseline", sources="solargis") == 0
    assert len(env["calls"]("handle")) == 1                                           # 第二次真的重跑了


def test_out_inside_production_dir_is_refused(env):
    code = main(["--out", str(env["home"] / "data" / "bt"), "--infer-dir", str(env["infer"]),
                 "--algo-home", str(env["home"]), "--jtdata-home", str(env["jt"]),
                 "--predict-type", "short", "--report-time", "2026-12-16", "--sources", "solargis"])
    assert code == 2 and env["calls"]("init") == []
    assert not (env["home"] / "data" / "bt").exists()


def test_corrupt_meta_is_backed_up_not_silently_lost(env, capsys):
    meta = env["out"] / "meta" / "short_20261216.json"
    meta.parent.mkdir(parents=True)
    meta.write_text("{broken", encoding="utf-8")
    assert env["run"]("--predict-type", "short", "--report-time", "2026-12-16", "--no-baseline", sources="solargis") == 0
    assert "meta 读不了" in capsys.readouterr().out
    assert (meta.parent / "short_20261216.json.bak").read_text(encoding="utf-8") == "{broken"
    assert json.loads(meta.read_text(encoding="utf-8"))["runs"]["10:00"]["solargis_nuoya@future"] == "ok"


def test_exit_code_distinguishes_config_problems_from_failed_runs():
    assert Summary(errors=["bad"]).exit_code == 2
    assert Summary(errors=["bad group"], failed=[("t", "g", "x")]).exit_code == 1
    assert Summary(ok=[("t", "g")]).exit_code == 0
