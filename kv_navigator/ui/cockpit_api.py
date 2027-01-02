# -*- coding: utf-8 -*-
"""驾驶舱数据层（R22–R26）：S3 环境检查 / S4 部署 / S5 验收 的就绪度视图。

只做"能不能跑、缺什么"的判定，不代替执行：
- 产物就绪：plan 是否已生成、三件套是否已产出；
- 门禁：BLOCK 一律不可执行；RISK 需二次确认；
- 执行：S3/S4/S5 都需要**用户在本会话明确上机授权**，未授权时返回 `blocked`（不伪装成已跑）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

STAGES = [
    {"id": "S3", "name": "环境检查", "script": "01_envcheck.sh",
     "artifacts": ["01_envcheck.sh"], "needs_auth": True},
    {"id": "S4", "name": "部署", "script": "03_deploy.sh",
     "artifacts": ["02_preflight.sh", "03_deploy.sh", "04_pool.sh"], "needs_auth": True},
    {"id": "S5", "name": "验收 W0–W5", "script": "05_acceptance.sh",
     "artifacts": ["05_acceptance.sh"], "needs_auth": True},
]


def _gates(plan: Optional[Dict[str, Any]]) -> Dict[str, int]:
    out = {"PASS": 0, "RISK": 0, "BLOCK": 0}
    for g in (plan or {}).get("gates") or []:
        level = str(g.get("level") or "")
        if level in out:
            out[level] += 1
    return out


def _bundle_files(bundle_dir: Optional[str]) -> List[str]:
    if not bundle_dir:
        return []
    p = Path(bundle_dir)
    if not p.is_dir():
        return []
    return sorted(x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file())


def stages(plan: Optional[Dict[str, Any]], bundle_dir: Optional[str] = None,
           runs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """返回三阶段就绪度。`runs` 形如 {stage_id: {state, started_at, note}}。"""
    files = set(_bundle_files(bundle_dir))
    gates = _gates(plan)
    rows = []
    for st in STAGES:
        missing = [a for a in st["artifacts"] if a not in files]
        run = (runs or {}).get(st["id"]) or {}
        if not plan:
            state = "no-plan"
        elif gates["BLOCK"]:
            state = "blocked-by-gate"
        elif missing:
            state = "missing-artifacts"
        elif run.get("state"):
            state = str(run["state"])
        else:
            state = "ready-needs-auth" if st["needs_auth"] else "ready"
        rows.append({
            "id": st["id"], "name": st["name"], "script": st["script"],
            "state": state, "missing": missing,
            "run": run or None,
            "needs_auth": st["needs_auth"],
        })
    return {
        "ok": True,
        "has_plan": bool(plan),
        "gates": gates,
        "bundle_dir": bundle_dir or "",
        "bundle_files": len(files),
        "stages": rows,
        "note": ("S3/S4/S5 的执行需要用户在本会话明确上机授权；未授权时只显示就绪度，不发起远端操作。"
                 if any(r["needs_auth"] for r in rows) else ""),
    }


def run_stage(stage_id: str, authorized: bool) -> Dict[str, Any]:
    """执行入口：未授权一律拒绝（不静默、不伪装）。"""
    if stage_id not in {s["id"] for s in STAGES}:
        return {"ok": False, "error": "未知阶段: %s" % stage_id}
    if not authorized:
        return {"ok": False, "blocked": "需要用户在本会话明确上机授权（未授权不发起远端操作）",
                "stage": stage_id}
    return {"ok": False, "blocked": "执行后端未接入（需真机环境与镜像）", "stage": stage_id}
