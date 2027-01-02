# -*- coding: utf-8 -*-
"""旧规则资产注册表（只读）：624 条旧分析的逐条归属。

由 `tools/import_legacy_rules.py` 生成到 `rules/legacy/*.yaml`。
它不直接执行；`kernel.rules_inventory()` 和 `tools/check_rule_coverage.py` 用它做覆盖门禁。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

SCHEMA = "kv-legacy-rules/1"


def data_dir() -> Path:
    return Path(__file__).with_name("legacy")


@lru_cache(maxsize=1)
def load() -> Dict[str, Any]:
    out: Dict[str, Any] = {"schema": SCHEMA, "entries": []}
    d = data_dir()
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.yaml")):
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 - 坏注册表不拖垮内核
            continue
        for e in doc.get("entries") or []:
            e = dict(e)
            e.setdefault("_file", p.name)
            out["entries"].append(e)
    return out


def entries() -> List[Dict[str, Any]]:
    return list(load().get("entries") or [])


def by_id(entry_id: str) -> Dict[str, Any]:
    return next((e for e in entries() if e.get("id") == entry_id), {})


def summary() -> Dict[str, Any]:
    from collections import Counter
    es = entries()
    return {
        "total": len(es),
        "by_source": dict(Counter(e.get("source") for e in es)),
        "by_target": dict(Counter(e.get("target") for e in es)),
        "by_status": dict(Counter(e.get("status") for e in es)),
        "by_owner_kind": dict(Counter(str(e.get("owner") or "").split(":", 1)[0] for e in es)),
    }


def reload() -> None:
    load.cache_clear()
