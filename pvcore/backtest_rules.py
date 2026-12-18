"""回测重推的气象源组：解析 --sources，把线上规则里 general_GHI / general_TEMP（及 _predict）的输入字段换成选中的源。

只用标准库，模型环境与分析环境都能导入。规则文件格式与线上一致（RULES 列表，每条有 agg_output_col、input_cols.fields），
本模块只改这四条目标规则的 fields，其余规则（含聚合方法、min_valid）原样保留。

写法：--sources "solargis@future ; ec,gdfs@hist ; solar_southern,solar_southern_v2@both"
  ;  分组，每组一次重推；组内逗号分隔多个源，按规则原方法聚合（v5_1g 是 mean）。
  @  替换范围：hist 换 general_GHI / general_TEMP，future 换 *_predict，both 两个都换；不写用 default_scope。
某个变量在组里所有源都没有字段（如只选 solar_southern_v1_2，它没有 TEMP）-> 该变量保留线上规则原字段，并记一条说明。
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

# 源名 -> {变量: 历史字段}；预测字段 = 历史字段 + "_predict"。新增源在这里加一行。
SOURCES: dict[str, dict[str, str]] = {
    "solar_southern": {"GHI": "solar_southern_GHI", "TEMP": "solar_southern_TEMP"},
    "solar_southern_v1_2": {"GHI": "solar_southern_v1_2_GHI"},
    "solar_southern_v2": {"GHI": "solar_southern_v2_GHI", "TEMP": "solar_southern_v2_TEMP"},
    "solargis_nuoya": {"GHI": "solargis_nuoya_GHI", "TEMP": "solargis_nuoya_TEMP"},
    "ec_nuoya": {"GHI": "ec_nuoya_GHI_p1", "TEMP": "ec_nuoya_TEMP_p1"},
    "gdfs_nuoya": {"GHI": "gdfs_nuoya_GHI_p1", "TEMP": "gdfs_nuoya_TEMP_p1"},
}
ALIASES = {"solargis": "solargis_nuoya", "ec": "ec_nuoya", "gdfs": "gdfs_nuoya"}
TARGETS = {"GHI": "general_GHI", "TEMP": "general_TEMP"}
SCOPES = ("hist", "future", "both")
BASELINE = "baseline"


@dataclass(frozen=True)
class Group:
    id: str
    sources: tuple = ()
    scope: str | None = None                    # None = baseline（规则原样）

    @property
    def is_baseline(self) -> bool:
        return not self.sources


BASELINE_GROUP = Group(BASELINE)


@dataclass
class GroupRules:
    group: Group
    rules: list
    notes: list = field(default_factory=list)   # 回退、缺规则等说明，写进日志和 meta.json
    changed: dict = field(default_factory=dict)  # {目标列: 新字段列表}


def parse_sources(spec: str | None, default_scope: str = "future") -> tuple[list[Group], list[str]]:
    """-> (组列表, 错误列表)。写错的组只进错误列表，其余组照常返回；重复的组只留一个。"""
    if default_scope not in SCOPES:
        return [], [f"缺省范围应为 {'/'.join(SCOPES)}，收到 {default_scope!r}"]
    groups, errors = [], []
    text = (spec or "").replace("；", ";").replace("，", ",")
    for part in re.split(r"[;\n]", text):
        part = part.split("#", 1)[0].strip()
        if not part:
            continue
        names, at, scope = part.partition("@")
        scope = scope.strip().lower() if at else default_scope
        if scope not in SCOPES:
            errors.append(f"组 {part!r}：范围应为 {'/'.join(SCOPES)}，收到 {scope!r}")
            continue
        srcs, bad = [], []
        for n in (x.strip().lower() for x in names.split(",")):
            if not n:
                continue
            n = ALIASES.get(n, n)
            (srcs if n in SOURCES else bad).append(n)
        if bad or not srcs:
            errors.append(f"组 {part!r}：未知气象源 {bad or '(空)'}，可选 {sorted(SOURCES)}（简写 {sorted(ALIASES)}）")
            continue
        srcs = tuple(dict.fromkeys(srcs))
        g = Group(f"{'+'.join(srcs)}@{scope}", srcs, scope)
        if (frozenset(srcs), scope) not in {(frozenset(x.sources), x.scope) for x in groups}:   # ec,gdfs 与 gdfs,ec 是同一组
            groups.append(g)
    return groups, errors


def _sides(scope: str) -> tuple[str, ...]:
    return {"hist": ("",), "future": ("_predict",), "both": ("", "_predict")}[scope]


def build_group_rules(template: list, group: Group) -> GroupRules:
    """深拷贝 template，按组改目标规则的 fields。baseline 原样返回拷贝。"""
    rules = copy.deepcopy(list(template))
    out = GroupRules(group, rules)
    if group.is_baseline:
        return out
    by_col = {r.get("agg_output_col"): r for r in rules if isinstance(r, dict)}
    for var, target in TARGETS.items():
        for suffix in _sides(group.scope):
            col = target + suffix
            rule = by_col.get(col)
            if rule is None:
                out.notes.append(f"{col}: 规则文件里没有这条规则，未替换")
                continue
            fields = [SOURCES[s][var] + suffix for s in group.sources if var in SOURCES[s]]
            if not fields:
                kept = [f.get("field") for f in rule.get("input_cols", {}).get("fields", [])]
                out.notes.append(f"{col}: {'+'.join(group.sources)} 都没有 {var}，回退线上字段 {kept}")
                continue
            rule.setdefault("input_cols", {})["fields"] = [{"field": f} for f in fields]
            out.changed[col] = fields
    return out


def target_rules(rules: list) -> list:
    """只取四条目标规则（写 meta.json 用，整份规则太长）。"""
    names = {t + s for t in TARGETS.values() for s in ("", "_predict")}
    return [r for r in rules if isinstance(r, dict) and r.get("agg_output_col") in names]
