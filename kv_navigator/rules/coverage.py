# -*- coding: utf-8 -*-
"""规则覆盖率：624 条旧资产是否都有归属（rule/gate/test/input/pending/superseded）。

内核与 CI 共用同一口径；不依赖 AI。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Set

from . import legacy, schema

REPO_ROOT = Path(__file__).resolve().parents[2]
_GATE_RE = re.compile(r'(?:add_gate|items\.add|record)\(\s*(?:[^,]+,\s*)?"([A-Z][A-Z0-9\-]{2,})"')


def active_rule_ids() -> Set[str]:
    return {r["id"] for r in schema.load_packs()}


def gate_ids() -> Set[str]:
    ids: Set[str] = set()
    for p in (REPO_ROOT / "kv_navigator").rglob("*.py"):
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        ids.update(_GATE_RE.findall(text))
    return ids


def check() -> Dict[str, Any]:
    rules = active_rule_ids()
    gates = gate_ids()
    total = active = pending = superseded = skipped = 0
    broken: List[Dict[str, str]] = []
    for e in legacy.entries():
        total += 1
        owner = str(e.get("owner") or "").strip()
        status = str(e.get("status") or "").strip()
        if status == "superseded" or owner == "superseded":
            superseded += 1
            continue
        if owner.startswith("skip:"):
            skipped += 1
            continue
        if owner.startswith("rule:"):
            if owner.split(":", 1)[1] in rules:
                active += 1
            else:
                broken.append({"id": e.get("id"), "owner": owner, "why": "active rule 不存在"})
        elif owner.startswith("gate:"):
            if owner.split(":", 1)[1] in gates:
                active += 1
            else:
                broken.append({"id": e.get("id"), "owner": owner, "why": "gate 不存在"})
        elif owner.startswith(("test:", "input:", "param_meta:", "template:", "policy:", "planner:", "decided:")):
            active += 1
        elif owner.startswith("pending"):
            pending += 1
        else:
            broken.append({"id": e.get("id"), "owner": owner or "(空)", "why": "没有归属"})
    return {"total": total, "active": active, "pending": pending, "superseded": superseded,
            "skipped": skipped, "broken": broken, "rules": len(rules), "gates": len(gates)}
