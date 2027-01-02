# -*- coding: utf-8 -*-
"""preset 的负载点（point）拆分：**一个 point = 一份可部署 recipe**。

上游一个 `preset.json` 里可能有多个 point（页面上第二排按钮，如
`135K with PCP16 Prefill` / `135K with eager PCP16 Prefill (4K inputs)` /
`1M with DCP16 Prefill and DCP8 Decode`），每个 point 的 argv / env / 拓扑都不同。
KV Navigator 一条 recipe 只读 `default_point`，所以落盘时按 point 拆目录：

- default point 用裸 preset 名：`ascend_a3_w8a8c8_pd`
- 其它 point 用 `<preset>__<point>`：`ascend_a3_w8a8c8_pd__long_context`
  （该副本只改 `default_point`，其余字段与上游一致）
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

POINT_SEP = "__"
SSD_SUFFIX = "_ssd"


def dir_for(name: str, point: str) -> str:
    """point 副本目录名：ssd 用 `_ssd`（与 `_dram` 并列的层级后缀），其它用 `__<point>`。"""
    if point == "ssd":
        if name.endswith("_dram"):
            return name[: -len("_dram")] + SSD_SUFFIX
        return name + SSD_SUFFIX
    return "%s%s%s" % (name, POINT_SEP, point)


def points_of(preset: Dict[str, Any]) -> List[str]:
    return [str(k) for k in (preset.get("points") or {})]


def resolve_default(preset: Dict[str, Any]) -> Optional[str]:
    """与 `recipe_io._pick_point` 同口径：default_point → default → standard → 第一个。"""
    pts = points_of(preset)
    if not pts:
        return None
    key = preset.get("default_point")
    if key in pts:
        return str(key)
    for k in ("default", "standard"):
        if k in pts:
            return k
    return pts[0]


def point_of_dir(dir_name: str) -> Optional[str]:
    """`<preset>__<point>` 或 `<preset>_ssd` → point；裸 preset 名返回 None。"""
    name = dir_name or ""
    if name.endswith(SSD_SUFFIX):
        return "ssd"
    if POINT_SEP not in name:
        return None
    return name.rsplit(POINT_SEP, 1)[1] or None


def pin_point(preset: Dict[str, Any], point: str) -> Dict[str, Any]:
    """复制一份并把 default_point 固定到该 point（只动这一个字段）。"""
    out = copy.deepcopy(preset)
    out["default_point"] = point
    return out


def is_pooled(preset: Dict[str, Any]) -> bool:
    """任一 point 带 pd_launch.backend 即视为池化 recipe。"""
    for pt in (preset.get("points") or {}).values():
        if isinstance(pt, dict) and (pt.get("pd_launch") or {}).get("backend"):
            return True
    return False


def split_preset(preset: Dict[str, Any], name: str) -> List[Tuple[str, Dict[str, Any]]]:
    """[(目录名, preset)]：裸名给 default point，其余 point 各一份。

    池化 recipe 的裸名带 `_dram`（与 `_ssd` 并列），无池不加后缀。
    """
    if is_pooled(preset) and not name.endswith(("_dram", "_ssd")):
        name = name + "_dram"
    pts = points_of(preset)
    if len(pts) <= 1:
        return [(name, preset)]
    default = resolve_default(preset)
    out: List[Tuple[str, Dict[str, Any]]] = [(name, preset)]
    for point in pts:
        if point == default:
            continue
        out.append((dir_for(name, point), pin_point(preset, point)))
    return out
