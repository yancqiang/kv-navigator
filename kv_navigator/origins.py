# -*- coding: utf-8 -*-
"""参数来源（origin）追踪：每个 (flag, env, JSON 叶子) 必须有且只有一个来源。

键格式：
- instances.<i>.argv:<flag>
- instances.<i>.env:<KEY>
- instances.<i>.json:<flag>:<path>

来源格式：
- template:<recipe_id>
- rule:<rule_id>
- user
- policy:<file>
- derived / default

没有 origin 的参数不允许出现在最终配置（`check_origins` 返回缺失键，validate_plan 记为 BLOCK）。
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional, Tuple

JSON_FLAGS = ("--compilation-config", "--speculative-config", "--additional-config",
              "--attention-config", "--kernel-config", "--eplb-config",
              "--override-generation-config")
ORIGIN_PREFIXES = ("template:", "rule:", "policy:", "user", "derived", "default")


def _json_leaves(obj: Any, prefix: str = "") -> Iterator[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _json_leaves(v, prefix + str(k) + ".")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _json_leaves(v, prefix + str(i) + ".")
    else:
        yield prefix[:-1]


def _json_of(argv: List[str], flag: str) -> Optional[Any]:
    for idx, a in enumerate(argv):
        if a == flag and idx + 1 < len(argv):
            try:
                return json.loads(argv[idx + 1])
            except (ValueError, TypeError):
                return None
        if isinstance(a, str) and a.startswith(flag + "="):
            try:
                return json.loads(a.split("=", 1)[1])
            except (ValueError, TypeError):
                return None
    return None


def inst_param_key(index: int, kind: str, name: str, path: str = "") -> str:
    if kind == "json":
        return "instances.%d.json:%s:%s" % (index, name, path)
    return "instances.%d.%s:%s" % (index, kind, name)


def iter_instance_params(plan: Dict[str, Any]) -> Iterator[Tuple[str, str, Any]]:
    """(key, kind, value)：kind = argv | env | json。"""
    for i, inst in enumerate(plan.get("instances") or []):
        argv = inst.get("argv") or []
        seen = set()
        for idx, a in enumerate(argv):
            if not isinstance(a, str) or not a.startswith("--"):
                continue
            flag = a.split("=")[0]
            if flag in seen:
                continue
            seen.add(flag)
            if flag in JSON_FLAGS:
                obj = _json_of(argv, flag)
                if obj is not None:
                    for path in _json_leaves(obj):
                        yield inst_param_key(i, "json", flag, path), "json", obj
            value = None
            if "=" in a:
                value = a.split("=", 1)[1]
            elif idx + 1 < len(argv) and not argv[idx + 1].startswith("--"):
                value = argv[idx + 1]
            yield inst_param_key(i, "argv", flag), "argv", value
        for k, v in (inst.get("env") or {}).items():
            yield inst_param_key(i, "env", str(k)), "env", v


def param_keys(plan: Dict[str, Any]) -> List[str]:
    return [k for k, _, _ in iter_instance_params(plan)]


def set_origin(plan: Dict[str, Any], key: str, origin: str) -> None:
    meta = plan.setdefault("metadata", {})
    meta.setdefault("origins", {})[key] = origin


def set_instance_origin(plan: Dict[str, Any], index: int, kind: str, name: str,
                        origin: str, path: str = "") -> None:
    set_origin(plan, inst_param_key(index, kind, name, path), origin)


def get_origin(plan: Dict[str, Any], key: str) -> Optional[str]:
    return ((plan.get("metadata") or {}).get("origins") or {}).get(key)


def check_origins(plan: Dict[str, Any]) -> List[str]:
    """返回缺失/非法 origin 的参数键；legacy plan（没有 origins）返回空。"""
    origins = (plan.get("metadata") or {}).get("origins")
    if origins is None:
        return []
    bad: List[str] = []
    for key in param_keys(plan):
        origin = origins.get(key)
        if not origin:
            bad.append(key)
            continue
        if not str(origin).startswith(ORIGIN_PREFIXES):
            bad.append("%s(非法 origin=%s)" % (key, origin))
    return bad


def backfill_missing(plan: Dict[str, Any], origin: str) -> int:
    """给缺失 origin 的参数补一个来源（只在新流水线生效）。

    用于 tuning/raw_args 之后：这些参数由用户显式写入，来源记 user。
    legacy plan（没有 origins 段）不补，保持原行为。
    """
    if (plan.get("metadata") or {}).get("origins") is None:
        return 0
    origins = plan["metadata"]["origins"]
    n = 0
    for key in param_keys(plan):
        if key not in origins:
            origins[key] = origin
            n += 1
    return n


def copy_origins(src: Dict[str, Any], dst: Dict[str, Any]) -> None:
    """模板应用时把来源一起带过去（只复制 origins 段）。"""
    dst.setdefault("metadata", {})["origins"] = dict(
        (src.get("metadata") or {}).get("origins") or {})
