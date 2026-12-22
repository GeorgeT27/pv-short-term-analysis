"""回测重推 runner：在模型环境里调用线上 multi_infer.py，按气象源组重推，所有写出都进沙箱目录。

输入是线上当时存下的轨迹（ds_trajectory_input，每次起报取第一份），不重新取数：handle() 里的 get_feature_store() 换成空操作。
所以各组之间、各组与线上之间只差气象聚合规则；baseline（规则原样）应与线上预测基本重合。
每组推理时检查：规则真的被 handle() 用上了、所选气象源在轨迹里且没有缺口；有问题该组记失败，不会静默走兜底模型。

由 backtest_infer.py 调用。线上代码只用到这几个名字，替换 multi_infer.py / 规则文件 / 聚合引擎后不用改这里：
  multi_infer.MultiInfer(report_time=..., predict_type=...)、.handle()、.get_feature_store()、
  ._refresh_time_range()（有就调）、.areas、模块全局 RULES_SHORT / RULES_ULTRA / aggregate_features / save_ds_table；
  规则文件的 RULES；引擎文件的 aggregate_features。

沙箱（--out 下）：
  input/ds_trajectory_input/area=…/predict_type=…/date=…/<起报>_<写入时刻>.parquet   线上第一份轨迹的副本，各组共用
  group=<组>/ds_trajectory_pred_<type>_{station,prov,abnormal}/…               各组重推结果（与线上 ds 同格式）
  group=<组>/result/                                                         multi_infer 的上报格式结果（仅留档）
  meta/<type>_<YYYYMMDD>.json                                                组定义、实际规则、每次起报的轨迹文件、每组状态与气象源检查、路径
  logs/                                                                      multi_infer 的日志（每组开头有一行标题，后面是气象源检查）
防线：实例的输出路径全部改到沙箱；save_ds_table 包一层，不论 multi_infer 传什么 base_path 都写沙箱；
跑完对比线上分区目录，发现新文件立即 [warn]。任何一次起报 / 一组失败只 [warn]，其余照跑。
"""
from __future__ import annotations

import contextlib
import datetime as dt
import glob
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import logging
import os
import re
import sys
import tempfile
import traceback
from dataclasses import dataclass, field

from .backtest_input import (INPUT_TABLE, SourceError, check_sources, input_dir, input_files, place_input, report_lines,
                             require_columns, require_complete)
from .backtest_rules import BASELINE_GROUP, build_group_rules, parse_sources, target_rules

DEFAULT_ALGO_HOME = "/home/nfdw/nuoya"
DEFAULT_JTDATA_HOME = "/jtdata/products"
PREDICT_TYPES = ("short", "ultra_short")
RULES_ATTR = {"short": "RULES_SHORT", "ultra_short": "RULES_ULTRA"}
SHORT_ISSUE = "10:00"
FMT = "%Y-%m-%d %H:%M:%S"
MAX_REPORT_TIMES = 5000                                 # 防止写错范围（如 /1min 跨很多天）展开出海量起报
CATCH = (Exception, SystemExit)                         # multi_infer 内部 sys.exit 也只算该次失败


@dataclass
class Config:
    out: str
    predict_type: str
    report_times: list
    sources: str = ""
    scope: str = "future"
    baseline: bool = True
    infer_dir: str = DEFAULT_ALGO_HOME
    algo_home: str = DEFAULT_ALGO_HOME
    jtdata_home: str = DEFAULT_JTDATA_HOME
    train_root: str | None = None                       # 线上轨迹根目录；None = <algo_home>/data/train
    log_dir: str | None = None
    rules: str | None = None
    engine: str | None = None
    force: bool = False

    @property
    def online_root(self) -> str:
        return os.path.abspath(self.train_root or os.path.join(self.algo_home, "data", "train"))


@dataclass
class Summary:
    ok: list = field(default_factory=list)           # [(起报, 组)]
    skipped: list = field(default_factory=list)
    failed: list = field(default_factory=list)       # [(起报, 组, 原因)]
    errors: list = field(default_factory=list)       # 配置 / 导入层面的问题

    @property
    def exit_code(self) -> int:
        if self.errors and not (self.ok or self.skipped or self.failed):
            return 2                                     # 配置 / 加载问题，什么都没跑
        return 1 if self.failed or self.errors else 0


def log(msg: str):
    print(f"[backtest] {msg}", flush=True)


# ------------------------------------------------------------------ 起报时刻
_TIME = r"\d{1,2}:\d{2}(?::\d{2})?"
_ITEM = re.compile(rf"(\d{{4}}-\d{{2}}-\d{{2}})(?:[ T]({_TIME}))?"
                   rf"(?:\.\.(?:(\d{{4}}-\d{{2}}-\d{{2}})[ T])?({_TIME}))?(?:/(\d+)min)?")


def _at(day: str, hm: str) -> dt.datetime:
    hm = hm if hm.count(":") == 2 else hm + ":00"
    return dt.datetime.strptime(f"{day} {hm}", FMT)


def expand_report_times(items, predict_type: str) -> list[str]:
    """'2026-12-16'（短期 = 10:00）/ '2026-12-16 10:00' / '2026-12-17 00:00..23:45/15min' -> 升序去重的 'Y-m-d H:M:S'。"""
    out = set()
    for item in items or []:
        for piece in str(item).split(","):
            piece = piece.strip()
            if not piece:
                continue
            m = _ITEM.fullmatch(piece)
            if not m:
                raise ValueError(f"起报时刻写法不对：{piece!r}（例：2026-12-16 10:00 或 2026-12-17 00:00..23:45/15min）")
            day, t0, day1, t1, step = m.groups()
            if t0 is None:
                if predict_type != "short" or t1:
                    raise ValueError(f"{piece!r}：超短期 / 范围要写具体时刻")
                t0 = SHORT_ISSUE
            a = _at(day, t0)
            b = _at(day1 or day, t1) if t1 else a
            if b < a:
                raise ValueError(f"{piece!r}：结束早于开始")
            minutes = int(step) if step else 15
            if minutes < 1:
                raise ValueError(f"{piece!r}：步长至少 1min")
            delta = dt.timedelta(minutes=minutes)
            while a <= b:
                out.add(a)
                if len(out) > MAX_REPORT_TIMES:
                    raise ValueError(f"起报时刻超过 {MAX_REPORT_TIMES} 个，请检查范围 / 步长：{piece!r}")
                a += delta
    return [t.strftime(FMT) for t in sorted(out)]


# ------------------------------------------------------------------ 加载线上代码
class _RewritingLoader(importlib.abc.SourceLoader):
    """按路径加载源码，加载前做前缀替换；不实现 path_stats -> 不读写 .pyc，替换总会生效。"""

    def __init__(self, path: str, replace: dict):
        self.path, self.replace = path, replace

    def get_filename(self, fullname):
        return self.path

    def get_data(self, path):
        with open(path, "rb") as f:
            data = f.read()
        if path == self.path and self.replace:
            text = data.decode("utf-8")
            for old, new in self.replace.items():
                text = text.replace(old, new)
            data = text.encode("utf-8")
        return data


def load_file_module(name: str, path: str, replace: dict | None = None):
    """按文件路径加载模块并登记到 sys.modules[name]；replace 给出时先在源码里替换线上代码里写死的 home 路径。"""
    path = os.path.abspath(path)
    rep = {old: new for old, new in (replace or {}).items() if new and old != new}
    spec = importlib.util.spec_from_file_location(name, path, loader=_RewritingLoader(path, rep))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _path_replacements(cfg: Config) -> dict:
    return {DEFAULT_ALGO_HOME: os.path.abspath(cfg.algo_home).rstrip("/"),
            DEFAULT_JTDATA_HOME: os.path.abspath(cfg.jtdata_home).rstrip("/")}


def load_multi_infer(cfg: Config):
    """把推理目录与 algo home 的依赖目录放到 sys.path 最前，再按路径加载 multi_infer.py。
    algo home / jtdata home 与线上缺省不同时，multi_infer.py 与 orchestration_inference_plan.py 源码里的这两个前缀一并替换。"""
    home = os.path.abspath(cfg.algo_home)
    infer = os.path.abspath(cfg.infer_dir)
    deps = [infer, home, os.path.join(home, "algo/nuoya_algo"), os.path.join(home, "algo/nuoya_algo/ensemble_model"),
            os.path.join(home, "algo/nuoya_algo/individual_models_deploy"),
            os.path.join(home, "algo/nuoya_algo/individual_models_deploy/ultra_province")]
    for p in reversed(deps):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    rep = _path_replacements(cfg)
    orch = next((p for p in (os.path.join(d, "orchestration_inference_plan.py") for d in (infer, home)) if os.path.isfile(p)), "")
    if any(k != v for k, v in rep.items()) and orch:
        load_file_module("orchestration_inference_plan", orch, rep)
    return load_file_module("multi_infer", os.path.join(infer, "multi_infer.py"), rep)


def _file_info(path: str | None) -> dict | None:
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        digest = hashlib.sha1(f.read()).hexdigest()
    return {"path": os.path.abspath(path), "sha1": digest,
            "mtime": dt.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")}


# ------------------------------------------------------------------ 沙箱
@contextlib.contextmanager
def redirect_file_logs(log_dir: str):
    """MultiInfer.__init__ 把日志文件写到写死的 algo home/logs；这里让 FileHandler 落到 log_dir。"""
    os.makedirs(log_dir, exist_ok=True)
    orig = logging.FileHandler

    class _Handler(orig):
        def __init__(self, filename, *a, **k):
            super().__init__(os.path.join(log_dir, os.path.basename(str(filename))), *a, **k)

    logging.FileHandler = _Handler
    try:
        yield
    finally:
        logging.FileHandler = orig


SANDBOX_ATTRS = {"train_data_saved_dir": "input", "infer_data_save_dir": "infer",
                 "infer_data_save_dir_no_cache": "infer_no_cache"}


def sandbox_instance(inst, root: str, cfg: Config) -> list[str]:
    """改写实例的输出目录；返回仍指向线上数据 / 结果目录、但本函数不认识的属性（新版本 multi_infer 可能新增）。"""
    for attr, sub in SANDBOX_ATTRS.items():
        setattr(inst, attr, os.path.join(root, sub))
    inst.save_path = os.path.join(root, "_unrouted", "result")
    rep = _path_replacements(cfg)
    danger = (os.path.join(rep[DEFAULT_ALGO_HOME], "data"), os.path.join(rep[DEFAULT_JTDATA_HOME], "data", "result"))
    return [k for k, v in vars(inst).items()
            if isinstance(v, (str, os.PathLike)) and k not in SANDBOX_ATTRS and k != "save_path"
            and any(os.path.abspath(os.fspath(v)).startswith(d) for d in danger)]


def install_save_router(mi, state: dict):
    """替换 multi_infer 命名空间里的 save_ds_table：input 表写 state['input_root']，其余写 state['group_root']。
    dedup_window 改成 1s：线上 1h 去重会让同一小时内的重跑静默跳过。"""
    orig = mi.save_ds_table
    sig = inspect.signature(orig)

    def routed(*a, **k):
        b = sig.bind(*a, **k)
        table = b.arguments.get("table_name")
        b.arguments["base_path"] = state["input_root"] if table == INPUT_TABLE else (
            state.get("group_root") or os.path.join(state["root"], "_unrouted"))
        if "dedup_window" in sig.parameters:
            b.arguments["dedup_window"] = "1s"
        return orig(*b.args, **b.kwargs)

    mi.save_ds_table = routed
    return orig


def _watch_patterns(cfg: Config, day: str) -> list[str]:
    rep = _path_replacements(cfg)
    pt = cfg.predict_type
    roots = dict.fromkeys([os.path.join(rep[DEFAULT_ALGO_HOME], "data", "train"), cfg.online_root])
    return [*(os.path.join(root, "*", "area=*", f"predict_type={pt}", f"date={day}") for root in roots),
            os.path.join(rep[DEFAULT_JTDATA_HOME], "data", "result", "nuoya", pt)]


def snapshot_files(patterns) -> dict:
    out = {}
    for pat in patterns:
        for d in glob.glob(pat):
            try:
                for f in os.listdir(d):
                    p = os.path.join(d, f)
                    out[p] = os.path.getmtime(p)
            except OSError:
                continue
    return out


def log_both(inst, msg: str, screen: bool = True):
    """打到屏幕，同时写进 multi_infer 的日志文件（只写文件，不经它的屏幕输出，免得重复）。"""
    if screen:
        log(msg)
    logger = getattr(inst, "logger", None)
    for h in getattr(logger, "handlers", None) or []:
        if isinstance(h, logging.FileHandler):
            h.handle(logging.LogRecord("backtest", logging.INFO, __file__, 0, f"[backtest] {msg}", None, None))


def install_rules_probe(mi, aggregate, state: dict):
    """替换 multi_infer 命名空间里的 aggregate_features：结果不变，只在它用本组规则聚合时检查气象源。
    state["rules"] = 本组规则，state["chosen"] = 换过气象的目标列，state["on_check"](检查结果) 负责记录；
    state["used"] 说明 handle() 真的用上了本组规则。
    multi_infer 若有 check_ds_format_abnormal（判哪些站改走兜底模型，还会查序列长度）也包一层，记下它判的站数。"""

    def probed(df, rules, *a, **k):
        if state.get("rules") is None or rules != state["rules"]:
            return aggregate(df, rules, *a, **k)
        state["used"] = True
        columns = list(df.columns)
        require_columns(columns, rules, state["chosen"])
        out = aggregate(df, rules, *a, **k)
        report = check_sources(columns, out, rules)
        state["on_check"](report)
        require_complete(report, state["chosen"])
        return out

    mi.aggregate_features = probed
    screen = getattr(mi, "check_ds_format_abnormal", None)
    if not callable(screen):
        return

    def screened(*a, **k):
        out = screen(*a, **k)
        if state.get("rules") is not None and state["used"] and "is_abnormal" in out:
            bad, total = int(out["is_abnormal"].sum()), len(out)
            if total and bad == total:
                raise SourceError(f"线上的格式检查把 {total} 个站全判为异常（多半是序列长度不对，看上面每列的点数）")
            state["on_abnormal"](bad, total)
        return out

    mi.check_ds_format_abnormal = screened


# ------------------------------------------------------------------ 产物发现 / meta
def ds_files(root: str, table: str, pt: str, day: str, rt: dt.datetime, group: str | None = None) -> list[str]:
    base = os.path.join(root, f"group={group}") if group else os.path.join(root, "input")
    return glob.glob(os.path.join(base, table, "area=*", f"predict_type={pt}", f"date={day}", f"{rt:%Y%m%d%H%M}_*.parquet"))


def meta_path(root: str, pt: str, day: str) -> str:
    return os.path.join(root, "meta", f"{pt}_{day.replace('-', '')}.json")


def load_meta(path: str) -> dict:
    """读 meta；文件坏了先留一份 .bak 再从空开始（只告警），不存在就是空。"""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        raise ValueError("顶层不是对象")
    except (OSError, ValueError) as e:
        log(f"[warn] meta 读不了（{_short_error(e)}）-> 备份为 .bak，从空开始记录")
        with contextlib.suppress(OSError):
            os.replace(path, path + ".bak")
        return {}


def write_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".meta-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_meta(path: str, data: dict):
    """写 meta 失败（磁盘满、无权限）只告警：推理结果已经在沙箱里了。"""
    try:
        write_json(path, data)
    except OSError as e:
        log(f"[warn] 写 meta 失败 {path}: {_short_error(e)}")


def _short_error(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:500]


def production_dirs(cfg: Config) -> list[str]:
    """线上目录：沙箱（--out / --log-dir）不许放在这些目录里面。"""
    rep = _path_replacements(cfg)
    return [os.path.join(rep[DEFAULT_ALGO_HOME], "data"), os.path.join(rep[DEFAULT_ALGO_HOME], "checkpoints"),
            rep[DEFAULT_JTDATA_HOME], cfg.online_root]


def _inside(path: str, parent: str) -> bool:
    path, parent = os.path.realpath(path), os.path.realpath(parent)
    return path == parent or path.startswith(parent.rstrip(os.sep) + os.sep)


# ------------------------------------------------------------------ 主流程
def run(cfg: Config) -> Summary:
    s = Summary()
    for name, path in (("--out", cfg.out), ("--log-dir", cfg.log_dir)):
        bad = [d for d in production_dirs(cfg) if path and _inside(path, d)]
        if bad:
            s.errors.append(f"{name} {path} 在线上目录 {bad[0]} 里面，拒绝运行（请换一个沙箱目录）")
            return s
    if _inside(cfg.online_root, cfg.out):
        s.errors.append(f"--train-root {cfg.online_root} 在沙箱 --out 里面，拒绝运行（沙箱里的文件会被清理）")
        return s
    if cfg.predict_type not in PREDICT_TYPES:
        s.errors.append(f"--predict-type 应为 {PREDICT_TYPES}，收到 {cfg.predict_type!r}")
        return s
    groups, errs = parse_sources(cfg.sources, cfg.scope)
    for e in errs:
        log(f"[warn] {e} -> 该组跳过")
    s.errors += errs
    groups = ([BASELINE_GROUP] if cfg.baseline else []) + groups
    if not groups:
        s.errors.append("没有可跑的组（--sources 为空且 --no-baseline）")
        return s
    try:
        times = [dt.datetime.strptime(t, FMT) for t in expand_report_times(cfg.report_times, cfg.predict_type)]
    except ValueError as e:
        s.errors.append(str(e))
        return s
    if not times:
        s.errors.append("没有起报时刻（--report-time）")
        return s
    root = os.path.abspath(cfg.out)
    pt = cfg.predict_type

    metas = {}

    def done(rt, g):
        """有该组的场站预测，meta 里该次明确记了 ok，而且用的就是线上现在的第一份轨迹。写完场站表后才失败、或中途被杀
        没来得及记 meta 的都要重跑：分析侧只画 meta 记了 ok 的组，把它们当成已完成就永远不会画出来。"""
        day = f"{rt:%Y-%m-%d}"
        if not ds_files(root, f"ds_trajectory_pred_{pt}_station", pt, day, rt, g.id):
            return False
        if day not in metas:
            metas[day] = load_meta(meta_path(root, pt, day))
        rec = (metas[day].get("runs") or {}).get(f"{rt:%H:%M}", {})
        if rec.get(g.id) != "ok" or not rec.get("input_file"):          # 没记轨迹文件 = 旧版重新取数跑出来的
            return False
        online = input_files(cfg.online_root, metas[day].get("area") or "*", pt, rt)
        return not online or os.path.basename(online[0]) >= rec["input_file"]      # 线上清掉了旧的那份 -> 沿用结果

    def pending(rt):
        return [g for g in groups if cfg.force or not done(rt, g)]

    todo = [(rt, pending(rt)) for rt in times]
    for rt, need in todo:
        s.skipped += [(rt.strftime(FMT), g.id) for g in groups if g not in need]
    todo = [(rt, need) for rt, need in todo if need]
    if s.skipped:
        log(f"{len(s.skipped)} (起报, 组) 已有结果 -> 跳过（换过规则 / 引擎请加 --force 重跑）")
    if not todo:
        log("全部已有结果，不用推理")
        return s

    try:
        mi = load_multi_infer(cfg)
        rules_attr = RULES_ATTR[pt]
        if cfg.rules:
            template = list(load_file_module("_backtest_rules_file", cfg.rules).RULES)
        else:
            template = list(getattr(mi, rules_attr))
        engine_fn = load_file_module("_backtest_engine_file", cfg.engine).aggregate_features if cfg.engine else None
        orig_rules, orig_agg, orig_save = getattr(mi, rules_attr), mi.aggregate_features, None
    except CATCH as e:                                                  # noqa: BLE001 —— 导入失败只告警，交给调用方
        log(f"[warn] 加载推理代码失败 -> 不做回测重推: {_short_error(e)}")
        traceback.print_exc()
        s.errors.append(f"load: {_short_error(e)}")
        return s

    built = {}
    for g in groups:
        gr = build_group_rules(template, g)
        for note in gr.notes:
            log(f"[warn] 组 {g.id}: {note}")
        built[g.id] = gr

    log_dir = cfg.log_dir or os.path.join(root, "logs")
    state = {"root": root, "input_root": os.path.join(root, "input"), "group_root": None}
    info = {"multi_infer": _file_info(os.path.join(cfg.infer_dir, "multi_infer.py")),
            "rules_file": _file_info(cfg.rules) or f"multi_infer.{rules_attr}",
            "engine_file": _file_info(cfg.engine) or "multi_infer.aggregate_features",
            "paths": {"infer_dir": os.path.abspath(cfg.infer_dir), "algo_home": os.path.abspath(cfg.algo_home),
                      "jtdata_home": os.path.abspath(cfg.jtdata_home), "train_root": cfg.online_root,
                      "out": root, "log_dir": os.path.abspath(log_dir)}}
    try:
        with redirect_file_logs(log_dir):
            inst = mi.MultiInfer(report_time=todo[0][0].strftime(FMT), predict_type=pt)
        unknown = sandbox_instance(inst, root, cfg)
        if unknown:
            log(f"[warn] multi_infer 实例里还有指向线上目录的属性 {unknown}：未改写，"
                "若它们是输出路径请更新 backtest_runner.SANDBOX_ATTRS")
        orig_save = install_save_router(mi, state)
        install_rules_probe(mi, engine_fn or orig_agg, state)
        area = str((getattr(inst, "areas", None) or ["province_guangxi_solar"])[0])
        inst.get_feature_store = lambda *a, **k: None          # 不重新取数：轨迹已经放进沙箱
    except CATCH as e:                                                  # noqa: BLE001
        log(f"[warn] 初始化 MultiInfer 失败 -> 不做回测重推: {_short_error(e)}")
        traceback.print_exc()
        s.errors.append(f"init: {_short_error(e)}")
        _restore(mi, rules_attr, orig_rules, orig_agg, orig_save)
        return s

    try:
        for day in sorted({f"{rt:%Y-%m-%d}" for rt, _ in todo}):
            try:
                _run_day(mi, inst, cfg, root, day, [(rt, need) for rt, need in todo if f"{rt:%Y-%m-%d}" == day],
                         groups, built, state, rules_attr, area, info, s)
            except CATCH as e:                                          # noqa: BLE001 —— 兜底：这一天剩下的不跑，其余天照跑
                log(f"[warn] {day} 回测中断: {_short_error(e)}")
                traceback.print_exc()
                s.errors.append(f"{day}: {_short_error(e)}")
    finally:
        _restore(mi, rules_attr, orig_rules, orig_agg, orig_save)
    log(f"完成：成功 {len(s.ok)}，跳过 {len(s.skipped)}，失败 {len(s.failed)}")
    return s


def _restore(mi, rules_attr, rules, agg, save):
    setattr(mi, rules_attr, rules)
    mi.aggregate_features = agg
    if save is not None:
        mi.save_ds_table = save


def _record_group(gdefs: dict, runs: dict, gr, redo: set):
    """记下该组实际用的规则（分析侧照它重新聚合 general_*）。redo = 这次要跑的起报；
    一次都不跑的组保留原记录：已有预测是按原规则推的。"""
    g, rules = gr.group, target_rules(gr.rules)
    old = gdefs.get(g.id)
    changed = old and json.dumps(old.get("rules"), sort_keys=True) != json.dumps(rules, sort_keys=True, default=str)
    if changed and any(r.get(g.id) == "ok" for t, r in runs.items() if t not in redo):
        log(f"[warn] 组 {g.id} 的规则和上次不同，已有结果是按旧规则推的 -> 要统一请加 --force 重跑")
    if redo or not old:
        gdefs[g.id] = {"sources": list(g.sources), "scope": g.scope, "notes": gr.notes, "changed": gr.changed, "rules": rules}


def _prepare_input(cfg: Config, sandbox: str, area: str, rt, rec: dict) -> str:
    """把线上这次起报的第一份轨迹放进沙箱，返回文件名。线上清掉了第一份、但沙箱里还留着时接着用。"""
    pt = cfg.predict_type
    online = input_files(cfg.online_root, area, pt, rt)
    kept = [os.path.basename(f) for f in input_files(sandbox, area, pt, rt)]
    if rec.get("input_file") and kept == [rec["input_file"]] and (not online or kept[0] < os.path.basename(online[0])):
        log(f"  线上第一份轨迹已被清理 -> 用沙箱里上次的副本 {kept[0]}")
        return kept[0]
    if online:
        log(f"  轨迹: {online[0]}" + (f"（共 {len(online)} 份，取第一份）" if len(online) > 1 else ""))
        return os.path.basename(place_input(online[0], sandbox, area, pt, rt))
    raise FileNotFoundError(f"{input_dir(cfg.online_root, area, pt, f'{rt:%Y-%m-%d}')} 里没有 {rt:%Y%m%d%H%M}_*.parquet")


def _infer_group(mi, inst, state: dict, rules_attr: str, gr, groot: str, gid: str, t: str, rec: dict):
    """换上本组规则跑一次 handle()；没用上本组规则、或气象源缺失都抛异常。"""
    def on_check(report):
        rec.setdefault("checks", {})[gid] = report
        lines = report_lines(report)
        same = [line.split("，均值")[0] for line in lines]               # 超短期一天几十次起报：情况没变就不在屏幕上重复
        shown = state.setdefault("shown", {}).get(gid) != same
        state["shown"][gid] = same
        if not shown:
            log("    气象源检查与上次起报相同")
        for line in lines:
            log_both(inst, f"    {line}", screen=shown)

    def on_abnormal(bad, total):
        rec["checks"][gid]["abnormal"] = bad
        if bad != total - rec["checks"][gid]["usable"]:                 # 与上面的统计不同 = 还有长度不对的站
            log_both(inst, f"    [warn] 线上的格式检查判 {bad}/{total} 站异常（多半是序列长度不对）-> 它们走兜底模型")

    log_both(inst, f"  ===== 组 {gid}，起报 {t} =====")
    rec.get("checks", {}).pop(gid, None)
    setattr(mi, rules_attr, gr.rules)
    state.update(group_root=groot, rules=gr.rules, chosen=set(gr.changed), used=False,
                 on_check=on_check, on_abnormal=on_abnormal)
    try:
        inst.handle()
        if not state["used"]:
            raise RuntimeError(f"handle() 没有用 multi_infer.{rules_attr} 调用 multi_infer.aggregate_features，"
                               "换气象没有生效；请核对 multi_infer.py 里聚合用的变量名")
    finally:
        state.update(group_root=None, rules=None)


def _run_day(mi, inst, cfg, root, day, todo, groups, built, state, rules_attr, area, info, s):
    pt = cfg.predict_type
    mpath = meta_path(root, pt, day)
    meta = load_meta(mpath)
    meta.pop("leaked", None)                             # 只记本次跑出来的
    meta.update({"schema": 1, "predict_type": pt, "date": day, "area": area, **info,
                 "group_order": list(dict.fromkeys([g.id for g in groups] + list(meta.get("group_order", []))))})
    gdefs = meta.setdefault("groups", {})
    runs = meta.setdefault("runs", {})
    for g in groups:
        _record_group(gdefs, runs, built[g.id], {f"{rt:%H:%M}" for rt, need in todo if g in need})
    watch = _watch_patterns(cfg, day)
    before = snapshot_files(watch)
    for rt, need in todo:
        t = rt.strftime(FMT)
        key = f"{rt:%H:%M}"
        rec = runs.setdefault(key, {})
        log(f"{pt} 起报 {t}: 组 {[g.id for g in need]}")
        try:
            inst.report_time = t
            if hasattr(inst, "_refresh_time_range"):
                inst._refresh_time_range()
        except CATCH as e:                                              # noqa: BLE001
            log(f"  [warn] 设置起报时刻失败 -> 该起报全部组跳过: {_short_error(e)}")
            for g in need:
                rec[g.id] = f"report_time: {_short_error(e)}"
                s.failed.append((t, g.id, f"report_time: {_short_error(e)}"))
            save_meta(mpath, meta)
            continue
        try:
            name = _prepare_input(cfg, state["input_root"], area, rt, rec)
        except CATCH as e:                                              # noqa: BLE001
            if not rec.get("input_file"):                               # 旧版重新取数推的结果：不能再画
                rec.clear()
            rec["input"] = _short_error(e)
            log(f"  [warn] 线上轨迹用不了 -> 该起报全部组跳过: {_short_error(e)}")
            for g in need:
                rec[g.id] = "input failed"
                s.failed.append((t, g.id, f"input: {_short_error(e)}"))
            save_meta(mpath, meta)
            continue
        if rec.get("input_file") != name:                               # 换了轨迹：其他组的旧结果不能再混着画
            rec.clear()
        rec.update({"input": "ok", "input_file": name})
        for g in need:
            groot = os.path.join(root, f"group={g.id}")
            inst.save_path = os.path.join(groot, "result")
            try:
                _infer_group(mi, inst, state, rules_attr, built[g.id], groot, g.id, t, rec)
                rec[g.id] = "ok"
                s.ok.append((t, g.id))
                log(f"  组 {g.id}: ok")
            except CATCH as e:                                          # noqa: BLE001 —— 单组失败不影响其余组
                rec[g.id] = _short_error(e)
                s.failed.append((t, g.id, _short_error(e)))
                log_both(inst, f"  [warn] 组 {g.id} 失败 -> 跳过: {_short_error(e)}")
                if not isinstance(e, SourceError):
                    traceback.print_exc()
            meta["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
            save_meta(mpath, meta)                                      # 每组记一次：超时被杀也不丢已跑完的组
    after = snapshot_files(watch)
    leaked = sorted(p for p, m in after.items() if before.get(p) != m)
    if leaked:
        log(f"[warn] 线上目录出现了新写入（应全部在沙箱里；若同时有线上任务在写同一天的分区，可能是它们）: {leaked[:10]}")
        meta["leaked"] = leaked
        save_meta(mpath, meta)
