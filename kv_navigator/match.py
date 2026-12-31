# -*- coding: utf-8 -*-
"""recipe 候选的唯一过滤/排序实现（catalog 与 planner 共用同一套口径）。

- `eligible`：基础硬条件（family/model/base/series/机型/每台卡数）通过；
- `direct_usable`：在 eligible 之上，台数/部署形态也与当前输入一致，可直接“选用此配方”；
- `backend` 永不硬过滤（只加分），避免用户选了 MemCache 就看不到 Mooncake 配方；
- 台数对候选列表只排序，对 direct_usable 才硬；不静默加减服务器。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _eq(a, b):
    return str(a or "").lower() == str(b or "").lower()


def evaluate(doc: Optional[Dict[str, Any]], *, family: Optional[str] = None,
             model: Optional[str] = None, base: Optional[str] = None,
             series: Optional[str] = None, nodes: Optional[int] = None,
             backend: Optional[str] = None, deploy: Optional[str] = None,
             machine_model: Optional[str] = None, cards_per_node: Optional[int] = None,
             limit: int = 80) -> Dict[str, Any]:
    if not doc:
        return {"ok": False, "error": "recipe catalog 不可用", "candidates": [],
                "counts": {"total": 0, "eligible": 0, "direct": 0}}
    rows: List[Dict[str, Any]] = []
    for fam in doc.get("families") or []:
        if family and not _eq(fam.get("key"), family) and not _eq(fam.get("label"), family):
            continue
        for m in fam.get("models") or []:
            if model and not _eq(m.get("key"), model) and not _eq(m.get("label"), model):
                continue
            for q in m.get("quants") or []:
                if base and not _eq(q.get("base"), base):
                    continue
                for rec in q.get("recipes") or []:
                    reasons: List[Dict[str, str]] = []
                    eligible = True
                    if series and not _eq(rec.get("series"), series):
                        eligible = False
                        reasons.append({"code": "series", "msg": "需要 %s，当前 %s" % (rec.get("series"), series)})
                    if cards_per_node and int(rec.get("need_npus") or 0) > int(cards_per_node):
                        eligible = False
                        reasons.append({"code": "need_npus", "msg": "每台需要 %s 卡，你填了 %s 卡" % (
                            rec.get("need_npus"), cards_per_node)})
                    if machine_model and rec.get("machine_model") and not _eq(rec.get("machine_model"), machine_model):
                        eligible = False
                        reasons.append({"code": "machine_model", "msg": "配方机型 %s，当前 %s" % (
                            rec.get("machine_model"), machine_model)})
                    direct = eligible
                    if nodes is not None and int(rec.get("nodes") or 0) != int(nodes):
                        direct = False
                        reasons.append({"code": "need_nodes", "msg": "需要 %s 台，你填了 %s 台" % (
                            rec.get("nodes"), nodes)})
                    if deploy and not _eq(rec.get("deploy"), deploy):
                        direct = False
                        reasons.append({"code": "need_deploy", "msg": "部署形态 %s，当前 %s" % (
                            rec.get("deploy"), deploy)})
                    if not eligible:
                        direct = False
                    score = 0
                    score += 8
                    if nodes is not None and int(rec.get("nodes") or 0) == int(nodes):
                        score += 5
                    if deploy and _eq(rec.get("deploy"), deploy):
                        score += 3
                    if backend and _eq(rec.get("backend"), backend):
                        score += 2
                    if rec.get("pooled"):
                        score += 2
                    if series and _eq(rec.get("series"), series):
                        score += 1
                    row = dict(rec)
                    row.update({
                        "family": fam.get("key"), "model_key": m.get("key"),
                        "quant_key": q.get("key"), "quant_base": q.get("base"),
                        "canonical_model_string": m.get("canonical_model_string"),
                        "eligible": eligible, "direct_usable": direct,
                        "reasons": reasons, "score": score,
                    })
                    rows.append(row)
    rows.sort(key=lambda r: (0 if r["direct_usable"] else 1,
                             0 if r["eligible"] else 1,
                             -int(r.get("score") or 0),
                             abs(int(r.get("nodes") or 0) - int(nodes)) if nodes is not None else 0,
                             str(r.get("recipe_id") or "")))
    total = len(rows)
    eligible_n = sum(1 for r in rows if r["eligible"])
    direct_n = sum(1 for r in rows if r["direct_usable"])
    return {"ok": True, "query": {"family": family, "model": model, "base": base,
                                  "series": series, "nodes": nodes, "backend": backend,
                                  "deploy": deploy, "machine_model": machine_model,
                                  "cards_per_node": cards_per_node},
            "counts": {"total": total, "eligible": eligible_n, "direct": direct_n},
            "candidates": rows[:max(1, min(int(limit or 80), 200))]}
