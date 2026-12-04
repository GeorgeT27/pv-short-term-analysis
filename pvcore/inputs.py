"""命令行 spec 与 info.csv 的解析，外加按模板正反解析站点列名。

load_station_info 原先在短期与超短期两个脚本里各有一份逐字相同的拷贝，现在只此一处。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .timeseries import series_from_lists

DEFAULT_FEATURE_PAIRS = [("GHI_SOLARGIS_predict", "GHI_real_future", "GHI")]


def parse_feature_pairs(spec):
    if not spec:
        return list(DEFAULT_FEATURE_PAIRS)
    out = []
    for item in spec.split(","):
        parts = [p.strip() for p in item.split(":")]
        if len(parts) == 2:
            parts.append(parts[0])
        if len(parts) != 3 or not all(parts[:2]):
            raise SystemExit(f"--feature-pairs item format should be pred:true[:label], got '{item}'")
        out.append(tuple(parts))
    return out


def parse_capacity(spec):
    if not spec:
        return {}
    out = {}
    for item in spec.split(","):
        k, _, v = item.partition(":")
        out[k.strip()] = float(v)
    return out


LAT_NAMES = ("LATITUDE", "LAT")            # info.csv 里纬度/经度列的常见拼法，大小写不敏感
LON_NAMES = ("LONGITUDE", "LON", "LNG", "LONG")


def load_station_info(path, station_col, stations):
    """info_csv -> {str(station): {"gccap": float|None, "city": str|None, "lat": float|None, "lon": float|None}}.
    Capacity column: GCCAPCITY or GCCAPACITY (case-insensitive). Join column: station_col when present,
    otherwise auto-detected as the info_csv column whose values (str-compared) match the most stations;
    zero matches anywhere -> SystemExit. city 与 LATITUDE/LONGITUDE 列都可选（都是大小写不敏感匹配）：
    没有经纬度只是让 --cf-kt-scale 无法开工，其余功能照跑。"""
    df = pd.read_csv(path)
    cap_col = next((c for c in df.columns if str(c).upper() in ("GCCAPCITY", "GCCAPACITY")), None)
    if cap_col is None:
        raise SystemExit(f"--info-csv has no GCCAPCITY/GCCAPACITY column; actual columns: {list(df.columns)[:30]}")
    city_col = next((c for c in df.columns if str(c).lower() == "city"), None)
    lat_col = next((c for c in df.columns if str(c).upper() in LAT_NAMES), None)
    lon_col = next((c for c in df.columns if str(c).upper() in LON_NAMES), None)
    want = {str(s) for s in stations}
    if station_col in df.columns:
        join_col = station_col
    else:
        join_col, hits = None, 0
        for c in df.columns:
            n = int(df[c].astype(str).isin(want).sum())
            if n > hits:
                join_col, hits = c, n
        if join_col is None:
            raise SystemExit(f"--info-csv: no column matches any station value (stations look like "
                             f"{sorted(want)[:3]}; columns: {list(df.columns)[:30]})")
        print(f"  [info-csv] join column auto-detected: '{join_col}' (matches {hits}/{len(want)} stations); "
              f"capacity column: '{cap_col}'")
    def _num(r, c):
        if c is None or pd.isna(r[c]):
            return None
        try:
            return float(r[c])
        except (TypeError, ValueError):     # 经纬度列里混进 '' / 'N/A' 之类：当没有，别让整表读不进来
            return None

    out = {}
    for _, r in df.iterrows():
        v = r[cap_col]
        out[str(r[join_col])] = {
            "gccap": float(v) if pd.notna(v) else None,
            "city": str(r[city_col]) if city_col is not None and pd.notna(r[city_col]) else None,
            "lat": _num(r, lat_col), "lon": _num(r, lon_col)}
    return out


def resolve_pred_col(st, pred, template):
    """站点 -> 预测表列名 template.format(station=st)；列不存在返回 None（调用方 warn + skip）。"""
    col = template.format(station=st)
    return col if col in pred.columns else None


def stations_from_columns(cols, template: str, skip=("dtime",)) -> list:
    """按模板反解列名里的站名；template 需含 {station} 占位。"""
    pre, _, suf = template.partition("{station}")
    out = []
    for c in cols:
        c = str(c)
        if c in skip:
            continue
        if c.startswith(pre) and c.endswith(suf) and len(c) > len(pre) + len(suf):
            out.append(c[len(pre):len(c) - len(suf)] if suf else c[len(pre):])
    return out


# ---------------------------------------------------------------- ds 格式 predict 表
METRIC_MODEL_DEFAULT = "TransformersAdaptedM1Model"   # 算 CSV 指标的模型列；placeholder，用户定了再改这里或传 --metric-model


def _is_list_cell(v) -> bool:
    return v is not None and np.ndim(v) > 0


def ds_model_columns(df, station_col, win_col) -> list:
    """ds 表里的模型列 = 除 station / timestamp_win 外、至少有一个单元格是 list 的列，按表里顺序。"""
    out = []
    for c in df.columns:
        if c in (station_col, win_col):
            continue
        if any(_is_list_cell(v) for v in df[c]):
            out.append(str(c))
    return out


def _resolve_predict_file(path) -> str:
    """文件原样返回；目录则取里面按名排序最后一个 .parquet（线上 .../date=D/ 下一次运行一个文件，
    multi_infer 也是 sorted(glob)[-1] 取法）并播报。目录不能整个交给 read_parquet：那会把几次运行的
    同站行当一个数据集读进来、再被 groupby 悄悄平均掉。"""
    if os.path.isdir(path):
        files = sorted(f for f in os.listdir(path) if f.endswith(".parquet"))
        if not files:
            raise SystemExit(f"--predict directory {path} holds no .parquet file")
        print(f"  [predict] {path}: {len(files)} parquet file(s), using the latest: {files[-1]}")
        return os.path.join(path, files[-1])
    return path


def load_ds_predict(paths, args, report_day, step):
    """ds 格式预测表（一份或多份）-> (frames, models, metric_model)。

    表：每行一个 (站, timestamp_win)，模型列每格是长 480 的 list，第 k 个元素落在 timestamp_win + step x (k+1)
    （与 input 表正向列同构，所以直接用 series_from_lists 摊平）。
    paths 可以是一条路径或多条（站级一份、省级一份，同格式；省级那份只有 station=province_xxx 一行，
    模型列也和站级不一样）：行拼起来，模型列取并集（先见先排）。每条路径是文件或目录（目录取最新一个）。
    一个站只能来自一个文件，两个文件都有 -> SystemExit（不平均，不取先后）。
    frames = {模型: DataFrame(index=dtime, columns=args.pred_col_template.format(station=站))}，
    frames[m].attrs["stations"] = 该模型所在文件里的站集合 —— 只有这些站缺点才叫缺（文件里本来就没这列的站不是）。
    主模型的帧就顶在现有 `pred` 的位置，下游指标 / 复现闸 / 反事实一行不改，其余模型只画线。
    主模型列不在某个文件里 -> 那个文件的站照画、不打分，开工时播报一次并列出每个文件都有的列。
    只收 timestamp_win 落在 report_day 的行（其余行忽略并告警 —— 相邻起报日重叠时段若混进来会被 groupby 平均掉）。
    模型列 / --pred-models / --metric-model 对不上 -> SystemExit 并列出表里实际有哪些。"""
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    dfs, per_file = [], []                      # per_file = [(path, 该文件的模型列, 该文件的站集合)]
    seen = {}                                   # (站, 起报时刻) -> 来自哪个文件
    for p in paths:
        p = _resolve_predict_file(p)
        df = pd.read_parquet(p)
        missing = [c for c in (args.station_col, args.win_col) if c not in df.columns]
        if missing:
            raise SystemExit(f"predict table {p} missing column(s) {missing}; actual columns: {list(df.columns)[:30]}")
        df[args.win_col] = pd.to_datetime(df[args.win_col])
        fm = ds_model_columns(df, args.station_col, args.win_col)
        if not fm:
            raise SystemExit(f"predict table {p} has no model column (a list-valued column other than "
                             f"'{args.station_col}' / '{args.win_col}'); columns: {list(df.columns)[:30]}")
        print(f"  [predict] {p}: {len(df)} row(s), model columns {fm}")
        dup = [(str(st), seen[(str(st), w)]) for st, w in zip(df[args.station_col], df[args.win_col])
               if (str(st), w) in seen]
        if dup:
            names = sorted({d[0] for d in dup})
            raise SystemExit(f"station(s) {names[:10]} appear in more than one predict file ({dup[0][1]} and {p}); "
                             f"each station must come from exactly one file")
        seen.update({(str(st), w): p for st, w in zip(df[args.station_col], df[args.win_col])})
        per_file.append((p, fm, {str(st) for st in df[args.station_col]}))
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
    models = []
    for _, fm, _ in per_file:
        models += [m for m in fm if m not in models]
    if getattr(args, "pred_models", None):
        wanted = [m.strip() for m in args.pred_models.split(",") if m.strip()]
        bad = [m for m in wanted if m not in models]
        if bad:
            raise SystemExit(f"--pred-models {bad} not in the predict table(s); model columns there: {models}")
        models = wanted
    metric = args.metric_model
    if metric not in models:
        raise SystemExit(f"--metric-model '{metric}' is not among the model columns to plot {models} "
                         f"(set --metric-model / --pred-models so the metric model is in the plotted set)")
    cover = {m: set() for m in models}          # 模型 -> 它所在文件里的站
    for _, fm, sts in per_file:
        for m in fm:
            if m in cover:
                cover[m] |= sts
    if len(per_file) > 1:
        common = [m for m in models if all(m in fm for _, fm, _ in per_file)]
        for p, fm, sts in per_file:
            if metric not in fm:
                print(f"  [predict] metric model '{metric}' is not in {p} -> its {len(sts)} station(s) "
                      f"{sorted(sts)[:10]}{' ...' if len(sts) > 10 else ''} are drawn but not scored "
                      f"(columns every file has: {common})")

    day = pd.Timestamp(report_day).normalize()
    on_day = df[args.win_col].dt.normalize() == day
    if (~on_day).any():
        print(f"  [predict] {int((~on_day).sum())} row(s) whose {args.win_col} is not on {day:%Y-%m-%d} "
              f"ignored (only the report-day 起报 is used)")
    df = df[on_day]

    frames = {}
    for m in models:
        cols, empty = {}, []
        for st, g in df.groupby(args.station_col, sort=False):
            if str(st) not in cover[m]:         # 这个站的文件里就没有这个模型列：不是缺点，静默
                continue
            s = series_from_lists(g[args.win_col].to_numpy(), g[m].to_numpy(), step)
            if s.empty:
                empty.append(str(st))
                continue
            cols[args.pred_col_template.format(station=st)] = s
        if empty:
            print(f"  [predict] model '{m}': no finite point for station(s) {empty[:10]}"
                  f"{' ...' if len(empty) > 10 else ''} -> no line / no score for them")
        f = pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()
        f.index.name = args.dtime_col
        f.attrs["stations"] = set(cover[m])
        frames[m] = f
    return frames, models, metric
