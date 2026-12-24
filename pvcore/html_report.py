"""Build a single, offline HTML file. Standard library only; never downloads."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .report_analytics import build_analytics, target

ASSETS = Path(__file__).resolve().parent / "assets"
HISTORY_DAYS = 14                                  # 逐日趋势最多画几个起报日（含所选当天）
SNAPSHOTS = (("short", "D+1"), ("short", "D+4"), ("ultra", ""))      # 一个起报日的三份结果
REMOVED_LINES = {"GHI_real", "GHI_real_future"}    # 已下线的曲线；旧快照里还带着，不再展示
ECHARTS_SHA256 = "42f8329d989b6f6539dd2b15bbdf0d82025762ac112fbb60dc57b27d7bcf3946"


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _numbers(values):
    if not isinstance(values, list):
        raise ValueError("expected numeric array")
    return [v if _number(v) else None for v in values]


def _losses(values):
    return [v if _number(v) and v >= 0 else None for v in values]


def _hourly_loss(row):
    """打分模型每小时占全天失分的比例（24 个数，网页“失分时段”用）。没有逐点失分 -> None；全天没有失分 -> 全 0。"""
    loss = row["by"].get(row["metric"], {}).get("loss")
    if not loss or len(loss) != len(row["grid"]) or all(v is None for v in loss):
        return None
    hours = [0.0] * 24
    for t, v in zip(row["grid"], loss):
        hours[int(t // 3600000) % 24] += v or 0
    total = sum(hours)
    return [round(v / total, 4) for v in hours] if total else hours


def _station_row(row):
    """Validate structural fields; absent numeric observations stay null."""
    if (not isinstance(row, dict) or not isinstance(row.get("st"), dict)
            or not isinstance(row["st"].get("id"), str) or not row["st"]["id"]
            or not all(isinstance(row.get(k), list) for k in ("models", "grid", "P", "flags", "status"))
            or not isinstance(row.get("by"), dict)):
        raise ValueError("invalid station row")
    if not all(_number(t) for t in row["grid"]) or len(row["grid"]) != len(row["P"]):
        raise ValueError("invalid station time grid")
    row["P"] = _numbers(row["P"])
    row["st"]["kind"] = "prov" if row["st"].get("kind") == "prov" else "st"
    for k in ("cap", "lat", "lon"):
        if not _number(row["st"].get(k)):
            row["st"][k] = None
    for m in row["models"]:
        if not isinstance(m, str) or not isinstance(row["by"].get(m), dict):
            raise ValueError("invalid model record")
        score = row["by"][m]
        score["pred"] = _numbers(score.get("pred"))
        if len(score["pred"]) != len(row["grid"]):
            raise ValueError("prediction length differs from grid")
        for k in ("acc", "nrmse", "bias", "rmse"):
            if not _number(score.get(k)):
                score[k] = None
        score["loss"] = _losses(score["loss"]) if isinstance(score.get("loss"), list) else None
        score["leadLoss"] = ([_losses(part) if isinstance(part, list) else [] for part in score["leadLoss"]]
                             if isinstance(score.get("leadLoss"), list) else None)
        for field in ("n", "leadN", "leadTotal", "rmseN"):
            if not _number(score.get(field)) or score[field] < 0:
                score[field] = 0
        score["leadAcc"] = _numbers(score["leadAcc"]) if isinstance(score.get("leadAcc"), list) else None
        score["leads"] = [_numbers(v) for v in score["leads"]] if isinstance(score.get("leads"), list) else None
    for k in ("acc", "nrmse", "bias"):
        if not _number(row.get(k)):
            row[k] = None
    for k in ("hourlyAcc", "decayAcc"):
        row[k] = _numbers(row[k]) if isinstance(row.get(k), list) else None
    if not isinstance(row.get("metric"), str):
        row["metric"] = None
    if len(row["status"]) != 2 or row["status"][0] not in ("good", "warn", "bad", "none"):
        row["status"] = ["none", "无法打分"]
    row["truthCount"] = sum(v is not None for v in row["P"])
    row["hasTruth"] = row["truthCount"] > 0
    return row


def _station_series(value):
    """A missing panel/line is local to that chart, never the whole HTML."""
    value = value if isinstance(value, dict) else {}
    result = {k: v for k, v in value.items() if k == "Ih" and _number(v)}
    result["fg"] = [v for v in value.get("fg", []) if _number(v)] if isinstance(value.get("fg"), list) else []
    for side in ("hist", "future"):
        result[side] = {}
        panels = value.get(side)
        for name, lines in (panels.items() if isinstance(panels, dict) else []):
            result[side][name] = []
            for line in lines if isinstance(lines, list) else []:
                if (not isinstance(line, dict) or not isinstance(line.get("name"), str)
                        or not isinstance(line.get("data"), list) or line["name"] in REMOVED_LINES):
                    continue
                points = [[p[0], p[1] if _number(p[1]) else None] for p in line["data"]
                          if isinstance(p, list) and len(p) == 2 and _number(p[0])]
                item = {"name": line["name"], "role": line.get("role"), "data": points}
                for key in ("variant", "group"):                # 回测重推线：online / backtest 与气象源组
                    if isinstance(line.get(key), str):
                        item[key] = line[key]
                result[side][name].append(item)
    return result


def _drop_input_backtest(report):
    """单个气象源的回测线和线上那条是同一份气象，新版网页不画，也就不打包（功率历史面板的保留）。旧版网页有开关，不删。"""
    for series in report["series"].values():
        for side in ("hist", "future"):
            for name, lines in series[side].items():
                if name != "Power":
                    series[side][name] = [x for x in lines if x.get("variant") != "backtest" or x.get("group")]


def _ms(day):
    return int(datetime.combine(day, datetime.min.time(), timezone.utc).timestamp() * 1000)


def collect_reports(out_dir, issue_date, today, warnings=None):
    """一个起报日在文件夹里已有的结果（短期 D+1 / D+4、超短期），只读 report.json，不读图片、不重算。
    没有的就不返回，页面显示“缺失”。目标日必须早于 today：13 号起报的 D+4 是 17 号，18 号起才有；
    残留的提前生成的结果一律当作没有。"""
    root, day = Path(out_dir), date.fromisoformat(issue_date)
    today_ms = _ms(date.fromisoformat(today))
    reports = []
    for folder, window in SNAPSHOTS:
        path = root / folder / f"{day:%Y%m%d}" / window / "report.json"
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("schema") != 1
                    or data.get("mode") not in ("short", "ultra")
                    or not isinstance(data.get("rows"), list) or not isinstance(data.get("series"), dict)
                    or not isinstance(data.get("D"), (int, float)) or not math.isfinite(data["D"])
                    or data.get("win") not in (1, 4)):
                raise ValueError("invalid report schema")
            if data["D"] != _ms(day):
                raise ValueError("起报日与文件夹日期不一致")
            if target(data) >= today_ms:
                print(f"[html] {rel}: 目标日未过完，不展示")
                continue
            rows, series, station_warnings = [], {}, []
            for i, row in enumerate(data["rows"]):
                try:
                    row = _station_row(row)
                    st = row["st"]["id"]
                    series[st] = _station_series(data["series"].get(st))
                    rows.append(row)
                except (ValueError, TypeError, KeyError) as e:
                    message = f"{rel}: 跳过不可用站点记录 #{i + 1}: {e}"
                    print(f"[html] [warn] {message}")
                    station_warnings.append(message)
            data["rows"], data["series"] = rows, series
            data["errors"] = (data.get("errors") if isinstance(data.get("errors"), list) else []) + station_warnings
            data["metric"] = data.get("metric") if isinstance(data.get("metric"), dict) else {}
            for k in ("st", "prov"):
                if not isinstance(data["metric"].get(k), str):
                    data["metric"][k] = None
            cov = data.get("coverage")
            if (not isinstance(cov, dict) or not isinstance(cov.get("issues"), list)
                    or not all(_number(t) for t in cov["issues"]) or not isinstance(cov.get("rows"), list)):
                cov = {"issues": [], "rows": []}
            cov["rows"] = [r for r in cov["rows"] if isinstance(r, dict)
                           and isinstance(r.get("st"), dict) and r["st"].get("id") in series
                           and isinstance(r.get("ok"), list) and len(r["ok"]) == len(cov["issues"])]
            data["coverage"] = cov
            for k, default in (("issueStart", "02:15"), ("issueEnd", "19:45")):
                if not isinstance(data.get(k), str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", data[k]):
                    data[k] = default
            reports.append(data)
        except (OSError, ValueError, TypeError) as e:
            message = f"跳过不可用快照 {rel}: {e}"
            print(f"[html] [warn] {message}")
            if warnings is not None:
                warnings.append(message)
    return reports


def _history(report):
    """趋势只要每站准确率，不带曲线，网页才不会随天数变大。"""
    return {"mode": report["mode"], "D": report["D"], "win": report["win"],
            "rows": [{"st": {"id": r["st"]["id"], "kind": r["st"]["kind"]}, "acc": r["acc"]} for r in report["rows"]]}


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


TEMPLATES = {"v2": "report_v2.html",              # 新版（黄色日程条，自绘 SVG，不需要 ECharts）
             "classic": "report.html"}             # 旧版（ECharts）
DEFAULT_TEMPLATE = "v2"


def build_report(out_dir, issue_date, area="province_guangxi_solar", today=None, notes=(), template=DEFAULT_TEMPLATE):
    """把 issue_date 这一个起报日打包成单文件网页。today 缺省北京时间当天；template 见 TEMPLATES。"""
    if template not in TEMPLATES:
        raise ValueError(f"网页模板只有 {list(TEMPLATES)}，收到 {template!r}")
    today = today or datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    day, warnings = date.fromisoformat(issue_date), []
    reports = collect_reports(out_dir, issue_date, today, warnings)
    if not reports:
        raise ValueError(f"起报日 {issue_date} 在 {out_dir} 下没有可用结果" + "".join(f"；{w}" for w in warnings))
    have = {(r["mode"], r["win"]) for r in reports}
    print(f"[html] 起报日 {issue_date}：" + "，".join(
        f"{name}：{'有' if k in have else '缺失'}" for name, k in
        (("短期 D+1", ("short", 1)), ("中期 D+4", ("short", 4)), ("超短期", ("ultra", 1)))))
    # 往前 13 天：趋势、较前一日、7 日稳定性；往后 3 天：D+4 与 3 天后起报的 D+1 预测的是同一天。
    nearby = {n: collect_reports(out_dir, (day + timedelta(days=n)).isoformat(), today, warnings)
              for n in range(1 - HISTORY_DAYS, 4) if n}
    nearby[0] = reports
    analytics = build_analytics([r for n in sorted(nearby) for r in nearby[n]])
    for row in (row for r in reports for row in r["rows"]):
        row["hourlyLoss"] = _hourly_loss(row)
        for score in row["by"].values():           # 逐点损失只供统计用，不进网页
            score.pop("loss", None)
            score.pop("leadLoss", None)
    history = [_history(r) for n in sorted(nearby) if n <= 0 for r in nearby[n]]
    classic = template == "classic"
    if not classic:
        for r in reports:
            _drop_input_backtest(r)
    js = model = ""
    if classic:
        raw = (ASSETS / "echarts-5.5.0.min.js").read_bytes()
        if hashlib.sha256(raw).hexdigest() != ECHARTS_SHA256:
            raise ValueError("ECharts 5.5.0 SHA256 mismatch; restore the bundled asset")
        js = raw.decode("utf-8")
        if re.search(r"</script", js, re.I):
            raise ValueError("ECharts asset contains an unsafe script closing tag")
        model = (ASSETS / "report-model.js").read_text(encoding="utf-8")
        if re.search(r"</script", model, re.I):
            raise ValueError("Report model contains an unsafe script closing tag")
    payload = {"schema": 1, "date": issue_date, "today": today, "area": area, "reports": reports, "history": history,
               "analytics": {k: v for k, v in analytics.items() if k.split("|")[1] == str(_ms(day))},
               "notes": list(notes) + warnings}
    data = json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for src, replacement in (("<", r"\u003c"), (">", r"\u003e"), ("&", r"\u0026"),
                             (" ", r"\u2028"), (" ", r"\u2029")):
        data = data.replace(src, replacement)
    replacements = {"<!-- REPORT_DATA -->": f'<script id="pv-data" type="application/json">{data}</script>'}
    if classic:
        replacements.update({"<!-- ECHARTS_INLINE -->": f'<script id="echarts-5.5.0">\n{js}\n</script>',
                             "<!-- REPORT_MODEL -->": f'<script id="pv-model">\n{model}\n</script>'})
    template = (ASSETS / TEMPLATES[template]).read_text(encoding="utf-8")
    for marker in replacements:
        if template.count(marker) != 1:
            raise ValueError(f"Template marker missing or duplicated: {marker}")
    # Single pass: input data cannot accidentally become a template instruction.
    html = re.sub('|'.join(map(re.escape, replacements)), lambda m: replacements[m[0]], template)
    root = Path(out_dir)
    path = root / f"广西光伏预测_起报{day:%Y%m%d}.html"
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".html-report-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(html)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path
