"""pvcore.backtest_runner / backtest_infer.py：用一个假的 multi_infer.py（路径写死成线上目录，与真实代码同构）验证
沙箱重定向、只读线上第一份轨迹（不重新取数）、按组改规则、气象源检查、单组失败隔离、已跑跳过、线上目录零写入。"""
import glob
import json
import os
import sys
import textwrap
from pathlib import Path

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
        self.logger = logger
        note("init")
        self._refresh_time_range()

    def _refresh_time_range(self):
        self.forecast_time = datetime.datetime.strptime(self.report_time, "%Y-%m-%d %H:%M:%S")

    def get_feature_store(self, cur_report_time="", prov="guangxi"):
        note(f"gfs {self.report_time}")
        raise AssertionError("回测不应该重新取数")

    def handle(self):
        self._refresh_time_range()
        self.get_feature_store(prov="guangxi")
        rt = pd.Timestamp(self.report_time)
        pat = (f"{self.train_data_saved_dir}/ds_trajectory_input/area=province_guangxi_solar/"
               f"predict_type={self.predict_type}/date={rt:%Y-%m-%d}/{rt:%Y%m%d%H%M}_*.parquet")
        df = pd.read_parquet(sorted(glob.glob(pat))[-1])
        note(f"read {df['tag'].iloc[0]}")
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


AREA = "province_guangxi_solar"


def write_trajectory(train, S, pt="short", written="000000", tag="first", stations=("plant_guangfu_a", AREA), **columns):
    """在线上轨迹目录写一份 <起报>_<写入时刻>.parquet；columns 覆盖 / 追加列，值为 None 表示没有这一列。"""
    S = pd.Timestamp(S)
    n, k = 480 if pt == "short" else 16, len(stations)
    data = {"station": list(stations), "timestamp_win": [S] * k, "tag": [tag] * k, "cap_power_on_val": [100.0] * k,
            "solargis_nuoya_GHI": [[400.0] * 96] * k, "observe_power_repaired": [[7.0] * 96] * k,
            "solar_southern_GHI_predict": [[100.0] * n] * k, "solargis_nuoya_GHI_predict": [[300.0] * n] * k,
            "gdfs_nuoya_GHI_p1_predict": [[-1.0] * n] * k, **columns}
    d = Path(train) / "ds_trajectory_input" / f"area={AREA}" / f"predict_type={pt}" / f"date={S:%Y-%m-%d}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{S:%Y%m%d%H%M}_{S:%Y%m%d}{written}.parquet"
    pd.DataFrame({c: v for c, v in data.items() if v is not None}).to_parquet(path)
    return path


def tree(root):
    return {str(p): p.stat().st_mtime_ns for p in Path(root).rglob("*") if p.is_file()}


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
    train = home / "data" / "train"
    write_trajectory(train, "2026-12-16 10:00")
    for m in (15, 30, 45):
        write_trajectory(train, f"2026-12-17 02:{m}", "ultra_short")

    def run(*extra, sources="solargis ; gdfs"):
        return main(["--out", str(out), "--infer-dir", str(infer), "--algo-home", str(home), "--jtdata-home", str(jt),
                     "--sources", sources, *extra])

    def calls_of(prefix):
        return [line for line in calls.read_text().splitlines() if line.startswith(prefix)]

    return {"run": run, "out": out, "home": home, "jt": jt, "calls": calls_of, "infer": infer, "train": train}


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
    before = tree(env["home"])
    code = env["run"]("--predict-type", "short", "--report-time", "2026-12-16")
    assert code == 1                                            # gdfs 组按设计失败（负 GHI），其余成功
    out = env["out"]
    assert preds(out, "baseline")["M"].iloc[0][0] == pytest.approx(1.0)
    assert preds(out, "solargis_nuoya@future")["M"].iloc[0][0] == pytest.approx(3.0)
    assert preds(out, "solargis_nuoya@future", kind="prov") is not None
    assert preds(out, "gdfs_nuoya@future") is None
    assert env["calls"]("gfs") == []                             # 不重新取数；三组共用线上那份轨迹；dedup 改成 1s
    assert len(env["calls"]("handle")) == 2 and len(env["calls"]("init")) == 1
    assert all(line.endswith(" 1s") for line in env["calls"]("save"))
    assert glob.glob(f"{out}/input/ds_trajectory_input/area=province_guangxi_solar/predict_type=short/date=2026-12-16/*.parquet")
    assert glob.glob(f"{out}/group=baseline/result/*.parquet") and glob.glob(f"{out}/logs/*.log")
    assert tree(env["home"]) == before and not (env["jt"] / "data").exists()      # 线上目录没有任何变化
    meta = json.loads((out / "meta" / "short_20261216.json").read_text(encoding="utf-8"))
    assert meta["area"] == "province_guangxi_solar" and meta["predict_type"] == "short"
    run = meta["runs"]["10:00"]
    assert run["input"] == "ok" and run["input_file"] == "202612161000_20261216000000.parquet" and run["baseline"] == "ok" and run["solargis_nuoya@future"] == "ok"
    assert "negative GHI" in run["gdfs_nuoya@future"]
    assert meta["groups"]["solargis_nuoya@future"]["changed"] == {"general_GHI_predict": ["solargis_nuoya_GHI_predict"]}
    assert meta["multi_infer"]["sha1"] and meta["paths"]["out"] == str(out)
    assert "leaked" not in meta


def test_rerun_skips_done_groups_and_force_reruns(env):
    args = ("--predict-type", "short", "--report-time", "2026-12-16")
    env["run"](*args)
    assert env["run"](*args, sources="solargis") == 0
    assert len(env["calls"]("handle")) == 2 and len(env["calls"]("init")) == 1       # 都跑过 -> 连 MultiInfer 都不建
    env["run"](*args, "--force", sources="solargis")
    assert len(env["calls"]("handle")) == 4


def test_ultra_report_time_range_and_meta_per_day(env, capsys):
    code = env["run"]("--predict-type", "ultra_short", "--report-time", "2026-12-17 02:15..02:45/15min",
                      "--no-baseline", sources="solargis")
    assert code == 0
    files = glob.glob(f"{env['out']}/group=solargis_nuoya@future/ds_trajectory_pred_ultra_short_station/area=*/"
                      f"predict_type=ultra_short/date=2026-12-17/*.parquet")
    assert sorted(os.path.basename(f)[:12] for f in files) == ["202612170215", "202612170230", "202612170245"]
    meta = json.loads((env["out"] / "meta" / "ultra_short_20261217.json").read_text(encoding="utf-8"))
    assert set(meta["runs"]) == {"02:15", "02:30", "02:45"} and "baseline" not in meta["groups"]
    screen = capsys.readouterr().out                                                    # 屏幕只列一次，之后说"相同"
    assert screen.count("<- solargis_nuoya_GHI_predict") == 1 and screen.count("气象源检查与上次起报相同") == 2
    log = next((env["out"] / "logs").glob("*.log")).read_text(encoding="utf-8")
    assert log.count("<- solargis_nuoya_GHI_predict") == 3                              # 日志文件每次都全


# ------------------------------------------------------------------ 轨迹：取线上第一份
SHORT = ("--predict-type", "short", "--report-time", "2026-12-16")


def run_meta(env):
    return json.loads((env["out"] / "meta" / "short_20261216.json").read_text(encoding="utf-8"))["runs"]["10:00"]


def test_first_trajectory_of_that_issue_is_used(env):
    write_trajectory(env["train"], "2026-12-16 10:00", written="180000", tag="refreshed", solargis_nuoya_GHI_predict=[[900.0] * 480] * 2)
    write_trajectory(env["train"], "2026-12-16 08:00", tag="other issue")            # 同一天更早的另一次起报
    assert env["run"](*SHORT, sources="solargis") == 0
    assert set(env["calls"]("read")) == {"read first"}
    assert preds(env["out"], "solargis_nuoya@future")["M"].iloc[0][0] == pytest.approx(3.0)


def test_train_root_option(env, tmp_path):
    write_trajectory(tmp_path / "other", "2026-12-16 10:00", tag="other root")
    assert env["run"](*SHORT, "--train-root", str(tmp_path / "other"), sources="") == 0
    assert env["calls"]("read") == ["read other root"]
    assert main(["--out", str(tmp_path / "other" / "bt"), "--infer-dir", str(env["infer"]), "--train-root", str(tmp_path / "other"),
                 *SHORT, "--sources", "solargis"]) == 2                                 # 沙箱不许放进轨迹目录


def test_missing_trajectory_fails_that_issue_only(env, capsys):
    code = env["run"]("--predict-type", "short", "--report-time", "2026-12-15", "2026-12-16", sources="solargis")
    out = capsys.readouterr().out
    assert code == 1 and "202612151000_*.parquet" in out and "线上轨迹用不了" in out
    assert run_meta(env)["baseline"] == "ok"


def test_results_of_the_old_refetch_version_are_rerun(env):
    """旧版把重新取数的 input 放进沙箱（写入时刻更晚）、meta 没记 input_file：要自动重跑，且旧 input 不能再被 handle 读到。"""
    write_trajectory(env["out"] / "input", "2026-12-16 10:00", written="230000", tag="refetched")
    assert env["run"](*SHORT, sources="solargis") == 0
    meta = env["out"] / "meta" / "short_20261216.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    del data["runs"]["10:00"]["input_file"]
    meta.write_text(json.dumps(data), encoding="utf-8")
    assert env["run"](*SHORT, sources="solargis") == 0
    assert len(env["calls"]("handle")) == 4 and set(env["calls"]("read")) == {"read first"}
    assert len(list((env["out"] / "input").rglob("*.parquet"))) == 1


def test_results_are_kept_after_online_trajectory_is_cleaned_up(env):
    assert env["run"](*SHORT, sources="") == 0
    for f in env["train"].rglob("*.parquet"):
        f.unlink()
    assert env["run"](*SHORT, sources="solargis") == 0                                 # baseline 沿用，新组用沙箱里的副本
    assert len(env["calls"]("handle")) == 2 and run_meta(env)["solargis_nuoya@future"] == "ok"


def test_earlier_trajectory_drops_other_groups_results(env):
    from pvcore.backtest import ok_groups
    assert env["run"](*SHORT, sources="solargis") == 0
    first = next(env["train"].rglob("202612161000_*.parquet"))
    write_trajectory(env["train"], "2026-12-16 10:00", written="120000", tag="refreshed")
    first.unlink()                                                                      # 线上只剩刷新过的：继续用沙箱里真正的第一份
    assert env["run"](*SHORT, sources="solargis") == 0 and len(env["calls"]("handle")) == 2
    write_trajectory(env["train"], "2026-12-15 10:00").rename(first.with_name("202612161000_20261215230000.parquet"))   # 出现更早的一份
    assert env["run"](*SHORT, sources="") == 0                                          # 只要 baseline
    meta = json.loads((env["out"] / "meta" / "short_20261216.json").read_text(encoding="utf-8"))
    assert ok_groups(meta, ["10:00"]) == ["baseline"]                                   # 原轨迹推的 solargis 不再混着画


# ------------------------------------------------------------------ 气象源检查
def test_source_check_goes_to_screen_log_and_meta(env, capsys):
    assert env["run"](*SHORT, sources="solargis") == 0
    screen = capsys.readouterr().out
    log = next((env["out"] / "logs").glob("*.log")).read_text(encoding="utf-8")
    for text in (screen, log):
        assert "===== 组 solargis_nuoya@future，起报 2026-12-16 10:00:00 =====" in text
        assert "general_GHI_predict: 2/2 站完整，480 点，均值 300.0" in text
        assert "<- solargis_nuoya_GHI_predict: 2/2 站完整" in text and "能正常推理的站: 2/2" in text
    assert run_meta(env)["checks"]["solargis_nuoya@future"]["usable"] == 2


def test_missing_source_column_fails_before_inference(env, capsys):
    """轨迹里没有 EC：以前静默走兜底、各组结果一样，现在该组失败并写明缺哪个字段。"""
    assert env["run"](*SHORT, sources="ec") == 1
    assert "ec_nuoya_GHI_p1_predict" in run_meta(env)["ec_nuoya@future"] and run_meta(env)["baseline"] == "ok"
    assert preds(env["out"], "ec_nuoya@future") is None
    assert "组 ec_nuoya@future 失败" in capsys.readouterr().out


@pytest.mark.parametrize("cell, text", [(None, "全空"), ([1.0] * 300 + [float("nan")] * 180, "0/2 站完整，最少 300/480 点")])
def test_source_without_a_complete_station_fails(env, tmp_path, capsys, cell, text):
    write_trajectory(env["train"], "2026-12-16 10:00", solargis_nuoya_GHI_predict=[cell] * 2)
    engine = tmp_path / "passthrough_engine.py"                                          # 单源直通；假引擎不处理全空列
    engine.write_text("def aggregate_features(df, rules):\n"
                      "    return df.assign(general_GHI_predict=df[rules[0]['input_cols']['fields'][0]['field']])\n")
    assert env["run"](*SHORT, "--no-baseline", "--engine", str(engine), sources="solargis") == 1
    assert f"<- solargis_nuoya_GHI_predict: {text}" in capsys.readouterr().out
    status = run_meta(env)["solargis_nuoya@future"]
    assert "没有一个站" in status and "solargis_nuoya_GHI_predict" in status


@pytest.mark.parametrize("ec", [None, [[float("nan")] * 480] * 2, [[1.0] * 479 + [float("nan")]] * 2])
def test_multi_source_group_does_not_run_on_the_remaining_source(env, ec):
    """ec 缺列 / 全空 / 每站都有缺口：不能只用 solargis 顶替还标成两个源。"""
    write_trajectory(env["train"], "2026-12-16 10:00", ec_nuoya_GHI_p1_predict=ec)
    assert env["run"](*SHORT, sources="ec,solargis") == 1
    status = run_meta(env)["ec_nuoya+solargis_nuoya@future"]
    assert "ec_nuoya_GHI_p1_predict" in status and "solargis" not in status
    assert run_meta(env)["baseline"] == "ok"


@pytest.mark.parametrize("bad, code", [("[True, True]", 1), ("[True, False]", 0)])
def test_production_format_check_is_respected(env, capsys, bad, code):
    """线上的格式检查还会查长度：全判异常 -> 该组失败；部分 -> 告警。"""
    p = env["infer"] / "multi_infer.py"
    src = p.read_text(encoding="utf-8")
    call = "df = aggregate_features(df, RULES_SHORT if"
    line = next(x for x in src.splitlines() if call in x)
    pad = line[:len(line) - len(line.lstrip())]
    src = src.replace(line, f"{line}\n{pad}check_ds_format_abnormal(df)")
    src += f"\n\ndef check_ds_format_abnormal(df):\n    return df.assign(is_abnormal={bad})\n"
    p.write_text(src, encoding="utf-8")
    assert env["run"](*SHORT, "--no-baseline", sources="solargis") == code
    assert ("全判为异常" if code else "判 1/2 站异常") in capsys.readouterr().out


def test_format_check_does_not_hide_unused_rules(env):
    """handle() 没用换进去的规则、又调了格式检查：要说清原因，不能是 KeyError: 'checks'。"""
    p = env["infer"] / "multi_infer.py"
    src = p.read_text(encoding="utf-8")
    line = next(x for x in src.splitlines() if "df = aggregate_features(df, RULES_SHORT if" in x)
    pad = line[:len(line) - len(line.lstrip())]
    src = src.replace(line, f"{pad}df = aggregate_features(df, [dict(r, x=1) for r in RULES_SHORT])\n{pad}check_ds_format_abnormal(df)")
    p.write_text(src + "\n\ndef check_ds_format_abnormal(df):\n    return df.assign(is_abnormal=False)\n", encoding="utf-8")
    assert env["run"](*SHORT, sources="") == 1
    assert "换气象没有生效" in run_meta(env)["baseline"]


def test_local_multi_infer_with_everything_else_from_algo_home(env, tmp_path):
    """只有 multi_infer.py 在单独目录，规则 / 引擎 / 编排都在 algo home；编排源码里写死的路径也要替换。"""
    alone = tmp_path / "alone"
    alone.mkdir()
    (env["infer"] / "multi_infer.py").rename(alone / "multi_infer.py")
    for f in env["infer"].glob("*.py"):
        f.rename(env["home"] / f.name)
    (env["home"] / "orchestration_inference_plan.py").write_text('HOME = "/home/nfdw/nuoya"\n', encoding="utf-8")
    for name in ("fake_store", "fake_engine", "orchestration_inference_plan"):
        sys.modules.pop(name, None)
    assert env["run"](*SHORT, "--infer-dir", str(alone), sources="solargis") == 0
    assert sys.modules["orchestration_inference_plan"].HOME == str(env["home"])
    assert sys.modules["fake_engine"].__file__ == str(env["home"] / "fake_engine.py")


def test_bundled_multi_infer_is_the_default(monkeypatch, tmp_path):
    """下载仓库就能跑：不设 CF_INFER_DIR 时用自带的 nuoya_infer/multi_infer.py，里面有 runner 要用的名字。"""
    import backtest_infer
    seen = {}

    def fake_run(cfg):
        seen["cfg"] = cfg
        raise RuntimeError("到此为止")
    monkeypatch.setattr(backtest_infer, "run", fake_run)
    monkeypatch.delenv("CF_INFER_DIR", raising=False)
    try:
        backtest_infer.main(["--out", str(tmp_path), *SHORT, "--sources", "ec"])
    except RuntimeError:
        pass
    path = Path(seen["cfg"].infer_dir) / "multi_infer.py"
    assert path == Path(backtest_infer.__file__).resolve().parent / "nuoya_infer" / "multi_infer.py"
    assert seen["cfg"].algo_home == "/home/nfdw/nuoya"
    src = path.read_text(encoding="utf-8")
    for name in ("class MultiInfer", "def handle(self", "RULES as RULES_SHORT", "RULES as RULES_ULTRA",
                 "aggregate_features(df, RULES_SHORT)", "aggregate_features(df, RULES_ULTRA)", "check_ds_format_abnormal("):
        assert name in src, name


def test_train_root_inside_sandbox_is_refused(env):
    f = write_trajectory(env["out"] / "input", "2026-12-16 10:00")
    assert env["run"](*SHORT, "--train-root", str(env["out"] / "input"), sources="") == 2 and f.exists()


def test_multi_level_rules_and_empty_fields():
    from pvcore.backtest_input import missing_sources, require_columns
    rule = lambda out, *f: {"agg_output_col": out, "input_cols": {"fields": [{"field": x} for x in f]}}
    rules = [rule("ss", "ss_p1"), rule("blend", "ss"), rule("general_GHI", "blend"), rule("general_TEMP")]
    assert missing_sources(["ss_p1"], rules) == {}
    require_columns(["ss_p1"], rules, {"general_GHI"})
    assert missing_sources(["x"], rules) == {"general_GHI": ["blend"]}


def test_partly_missing_source_only_warns(env, capsys):
    gap = [300.0] * 479 + [float("nan")]
    write_trajectory(env["train"], "2026-12-16 10:00", solargis_nuoya_GHI_predict=[[300.0] * 480, gap])
    assert env["run"](*SHORT, sources="solargis") == 0
    assert "能正常推理的站: 1/2；[warn] 其余 1 站会走不看气象的兜底模型" in capsys.readouterr().out


def test_rules_not_used_by_handle_is_a_failure(env, capsys):
    """线上 handle() 聚合用了别的变量名：换规则不生效，不能记成 ok。"""
    p = env["infer"] / "multi_infer.py"
    src = p.read_text(encoding="utf-8")
    p.write_text(src.replace("RULES_ULTRA = RULES_SHORT", "RULES_ULTRA = RULES_SHORT\nRULES_NEW = [dict(r) for r in RULES_SHORT]")
                 .replace("df = aggregate_features(df, RULES_SHORT if", "df = aggregate_features(df, RULES_NEW if"), encoding="utf-8")
    assert env["run"](*SHORT, "--no-baseline", sources="solargis") == 1
    assert "换气象没有生效" in run_meta(env)["solargis_nuoya@future"]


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


def test_killed_midway_keeps_finished_groups(env, monkeypatch):
    """第二组跑到一半进程被杀（超时）：第一组已经记进 meta，重跑时跳过它、只补第二组，两组都能画。"""
    import pvcore.backtest_runner as runner
    from pvcore.backtest import ok_groups
    args = ("--predict-type", "short", "--report-time", "2026-12-16")
    real, calls = runner.load_multi_infer, []

    def load_and_die(cfg):
        mi = real(cfg)
        handle = mi.MultiInfer.handle

        def dying(self):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt                                                # 不被 CATCH 接住，等同被杀
            handle(self)

        mi.MultiInfer.handle = dying
        return mi

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(runner, "load_multi_infer", load_and_die)
        env["run"](*args, sources="solargis")
    path = env["out"] / "meta" / "short_20261216.json"
    assert json.loads(path.read_text(encoding="utf-8"))["runs"]["10:00"]["baseline"] == "ok"
    assert env["run"](*args, sources="solargis") == 0
    assert len(env["calls"]("handle")) == 2                                           # baseline 没有重跑
    assert ok_groups(json.loads(path.read_text(encoding="utf-8")), ["10:00"]) == ["baseline", "solargis_nuoya@future"]


def test_prediction_without_meta_record_is_rerun(env):
    """只有预测文件、meta 没有记录（分析侧不会画）：不能当成已完成。"""
    args = ("--predict-type", "short", "--report-time", "2026-12-16", "--no-baseline")
    assert env["run"](*args, sources="solargis") == 0
    (env["out"] / "meta" / "short_20261216.json").unlink()
    assert env["run"](*args, sources="solargis") == 0
    assert len(env["calls"]("handle")) == 2


def test_skipped_group_keeps_the_rules_it_was_run_with(env, tmp_path, capsys):
    """换了规则文件但没加 --force：跳过的组仍是旧规则的预测，meta 不能改记成新规则，并要提示。"""
    args = ("--predict-type", "short", "--report-time", "2026-12-16")
    rules = tmp_path / "new_rules.py"
    rules.write_text('RULES = [{"agg_output_col": "general_GHI_predict", "agg_method": "mean", "min_valid": 1,'
                     ' "input_cols": {"fields": [{"field": "gdfs_nuoya_GHI_p1_predict"}]}}]\n')

    def baseline_fields():
        meta = json.loads((env["out"] / "meta" / "short_20261216.json").read_text(encoding="utf-8"))
        return meta["groups"]["baseline"]["rules"][0]["input_cols"]["fields"]

    assert env["run"](*args, sources="") == 0
    assert "规则和上次不同" not in capsys.readouterr().out
    env["run"](*args, "--rules", str(rules), sources="solargis")
    assert baseline_fields() == [{"field": "solar_southern_GHI_predict"}]
    assert "组 baseline 的规则和上次不同" in capsys.readouterr().out
    env["run"](*args, "--rules", str(rules), "--force", sources="")
    assert baseline_fields() == [{"field": "gdfs_nuoya_GHI_p1_predict"}]
    assert "规则和上次不同" not in capsys.readouterr().out                       # 全部重推了，没有旧结果留下
