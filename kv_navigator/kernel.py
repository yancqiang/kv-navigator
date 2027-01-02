# -*- coding: utf-8 -*-
"""KV Navigator 内核：代码可访问的规则入口（离线、确定性、不依赖 AI）。

- generate(raw)       输入 → plan（模板 + 生成规则 + 修复环 + 门禁）
- audit_plan(plan)    生成前审计（规则 check + 既有 gates + origin 覆盖）
- audit_bundle(dir)   生成后脚本审计（static_gate）
- explain(plan)       模板/借用链/origin/修复日志/门禁
- rules_inventory()   规则清单与旧资产覆盖率

CLI、UI、CI 都只调这里；规则是数据，引擎是通用求值器，没有 AI 参与正式取值。
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import contract, origins, planner
from .rules import coverage, engine, legacy, plan_audit, schema


def generate(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    return planner.build_plan(raw)


def audit_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """生成前审计：不改原 plan；在副本上跑 check 规则，并汇总既有 gate 与 origin 缺口。"""
    probe = copy.deepcopy(plan)
    probe["gates"] = []
    result = engine.run(probe, apply=False, layers=("invariant",))
    fresh = [g for g in probe.get("gates") or [] if g.get("level") in ("PASS", "RISK", "BLOCK")]
    existing = [g for g in plan.get("gates") or [] if g.get("level") in ("RISK", "BLOCK")]
    missing = origins.check_origins(plan)
    pf = plan_audit.audit(plan)
    from .rules import startup_audit, topo_audit
    topo = topo_audit.audit(plan)
    startup = startup_audit.audit(plan)
    findings = list(pf["findings"]) + list(topo.get("findings") or []) + list(startup.get("findings") or [])
    ok = (not any(g.get("level") == "BLOCK" for g in fresh + existing)
          and not missing and pf["ok"] and topo.get("ok", True) and startup.get("ok", True))
    return {"ok": ok, "fresh": fresh, "existing": existing,
            "origins_missing": missing, "applied": result.get("applied") or [],
            "conflicts": result.get("conflicts") or [],
            "plan_findings": findings, "plan_by_rule": pf["by_rule"],
            "topo_audit": topo, "startup_audit": startup}


def audit_bundle(bundle_dir: str | Path, plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from .render import acceptance_audit, envcheck_audit, pool_audit, script_audit, static_gate
    from .rules import startup_audit
    target = Path(bundle_dir)
    deploy = target / "02_deploy"
    # 固定审计 02_deploy（不受根 manifest 是否存在影响）；脚本审计仍看整个 bundle
    base = static_gate.run(deploy if deploy.is_dir() else target, plan)
    extra = script_audit.audit(target)
    pool = pool_audit.audit(target)
    plan2 = plan
    if plan2 is None:
        pj = deploy / "plan.json"
        if pj.is_file():
            try:
                plan2 = json.loads(pj.read_text(encoding="utf-8"))
            except ValueError:
                plan2 = None
    startup = startup_audit.audit(plan2 or {}, str(target))
    envchk = envcheck_audit.audit(target, plan2)
    accept = acceptance_audit.audit(target, plan2)
    findings = (list(extra.get("findings") or []) + list(pool.get("findings") or [])
                + list(startup.get("findings") or [])
                + list(envchk.get("findings") or []) + list(accept.get("findings") or []))
    # 规则级别必须保留：RISK 只进报告，BLOCK 才拦生成（S38 等规则自己已标 RISK）
    blocks = [f for f in findings if str(f.get("level") or "").upper() == "BLOCK"]
    risks = [f for f in findings if str(f.get("level") or "").upper() != "BLOCK"]
    if blocks:
        base.setdefault("failures", []).extend(
            "audit:%s:%s" % (f.get("rule"), f.get("msg")) for f in blocks)
    if risks:
        base.setdefault("warnings", []).extend(
            "audit:%s:%s" % (f.get("rule"), f.get("msg")) for f in risks)
    base["script_audit"] = extra
    base["pool_audit"] = pool
    base["startup_audit"] = startup
    base["envcheck_audit"] = envchk
    base["acceptance_audit"] = accept

    def _ok(mod: Dict[str, Any]) -> bool:
        fs = mod.get("findings") or []
        return not any(str(f.get("level") or "").upper() == "BLOCK" for f in fs)

    base["ok"] = (bool(base.get("ok")) and _ok(extra) and _ok(pool) and _ok(startup)
                  and _ok(envchk) and _ok(accept))
    return base


def explain(plan: Dict[str, Any]) -> Dict[str, Any]:
    meta = plan.get("metadata") or {}
    origins_map = meta.get("origins") or {}
    by_prefix: Dict[str, int] = {}
    for v in origins_map.values():
        p = str(v).split(":", 1)[0]
        by_prefix[p] = by_prefix.get(p, 0) + 1
    return {
        "capability_tier": meta.get("capability_tier"),
        "template": meta.get("template"),
        "recipe": meta.get("recipe"),
        "repair_log": meta.get("repair_log") or [],
        "origins": {"total": len(origins_map), "by_prefix": by_prefix},
        "gates": [{"id": g.get("id"), "level": g.get("level"), "msg": g.get("msg")}
                  for g in plan.get("gates") or [] if g.get("level") in ("RISK", "BLOCK")],
    }


def rules_inventory() -> Dict[str, Any]:
    active = schema.load_packs()
    return {
        "active": {"total": len(active),
                   "by_layer": dict(Counter(r["layer"] for r in active)),
                   "by_action": dict(Counter(r["action"]["type"] for r in active))},
        "legacy": legacy.summary(),
        "coverage": coverage.check(),
    }
