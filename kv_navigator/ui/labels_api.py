# -*- coding: utf-8 -*-
"""标签浏览 / 匹配 / 对拍 / 应用的接口层（供 UI 调用）。

只读：标签来自 `ci/03_候选`（银）与 `ci/04_验收`（金），本模块不写它们。
对拍会临时发射一棵用例树到系统临时目录，比较完即删。
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..labels import contract as C
from ..labels import match as M
from ..recipe_case import case_ir, emit_case

_INDEX: Optional[M.LabelIndex] = None


def index() -> M.LabelIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = M.LabelIndex()
    return _INDEX


def reload() -> M.LabelIndex:
    global _INDEX
    _INDEX = None
    return index()


def _resolve(label_id: str) -> Path:
    """`silver:A3_recipes/...` / `gold:<model>/<recipe>` → 用例目录。"""
    grade, _, rel = str(label_id).partition(":")
    base = C.acceptance_root() if grade == "gold" else C.candidate_root()
    return base / rel


def list_labels(qs: Dict[str, List[str]]) -> Dict[str, Any]:
    def one(name: str, default: str = "") -> str:
        return str((qs.get(name) or [default])[0] or default)

    gen = one("generation")
    model = one("model")
    pool = one("pool")
    deploy = one("deploy")
    grade = one("grade")
    q = one("q").lower()
    limit = min(max(int(one("limit", "200") or 200), 1), 1000)
    rows = []
    for label in index().labels:
        v = label["vector"]
        if gen and v.get("generation") != gen:
            continue
        if model and model.lower() not in str(v.get("model") or "").lower():
            continue
        if pool and v.get("pool") != pool:
            continue
        if deploy and v.get("deploy") != deploy:
            continue
        if grade and label["grade"] != grade:
            continue
        if q and q not in label["label_id"].lower():
            continue
        rows.append({
            "label_id": label["label_id"],
            "grade": label["grade"],
            "path": label["source"]["path"],
            "generation": v.get("generation"),
            "model": v.get("model"),
            "recipe": v.get("recipe"),
            "pool": v.get("pool"),
            "deploy": v.get("deploy"),
            "level": v.get("level"),
            "nodes": v.get("nodes"),
            "image": v.get("image"),
            "vector_hash": label["vector_hash"],
        })
    return {"ok": True, "total": len(rows), "limit": limit, "labels": rows[:limit]}


def label_detail(label_id: str) -> Dict[str, Any]:
    d = _resolve(label_id)
    if not d.is_dir():
        return {"ok": False, "error": "标签目录不存在: %s" % label_id}
    rel = d.relative_to(C.acceptance_root() if label_id.startswith("gold:") else C.candidate_root())
    grade = "gold" if label_id.startswith("gold:") else "silver"
    label = C.label_of(d, grade=grade, rel=rel)
    label["files"] = sorted(C.tree_hashes(d))
    label["freshness"] = C.freshness(d)
    label["delta"] = C.read_delta(d)
    return {"ok": True, "label": label}


def nearest(qs: Dict[str, List[str]]) -> Dict[str, Any]:
    def one(name: str, default: str = "") -> str:
        return str((qs.get(name) or [default])[0] or default)

    def num(name: str, default: int = 0) -> int:
        try:
            return int(one(name, str(default)) or default)
        except ValueError:
            return default

    vector = {
        "generation": one("generation"),
        "model": one("model"),
        "recipe": one("recipe"),
        "pool": one("pool"),
        "deploy": one("deploy", "pd"),
        "level": num("level", 2),
        "nodes": num("nodes", 0),
        "nodes_p": num("nodes_p", 0),
        "nodes_d": num("nodes_d", 0),
        "image": one("image"),
        "connector": one("connector"),
        "p": {"tp": num("p_tp", 0), "dp": num("p_dp", 0), "pp": num("p_pp", 0), "pcp": num("p_pcp", 0)},
        "d": {"tp": num("d_tp", 0), "dp": num("d_dp", 0), "pp": num("d_pp", 0), "pcp": num("d_pcp", 0)},
    }
    res = index().match(vector, top_k=min(max(num("top_k", 5), 1), 20))
    return {"ok": True, "input_vector": vector, **res}


def diff_label(label_id: str, compat: str = "") -> Dict[str, Any]:
    """重新发射该标签的用例树并与标签对拍（归因到 upstream/generator）。"""
    d = _resolve(label_id)
    if not d.is_dir():
        return {"ok": False, "error": "标签目录不存在: %s" % label_id}
    rel = d.relative_to(C.candidate_root()) if label_id.startswith("silver:") else d.relative_to(C.acceptance_root())
    delta = C.read_delta(d)
    base, pool = str(delta.get("derived_from") or ""), str(delta.get("pool") or "")
    if not base or not pool:
        return {"ok": False, "error": "该标签没有 _delta.derived_from/pool，无法发射"}
    gen = Path(rel).parts[0].replace("_recipes", "")
    ir = case_ir(gen, base, pool)
    tmp = Path(tempfile.mkdtemp(prefix="kvn_uidiff_"))
    try:
        res = emit_case(ir, tmp, compat=tuple(x for x in compat.split(",") if x))
        cmp = C.compare_cases(Path(res["case_dir"]), d)
        files = []
        base_dir = C.repo_root() / "recipes" / gen / Path(base)
        for item in cmp["diffs"]:
            path = item["path"]
            if path.startswith("semantic:"):
                attr = "semantic"
            elif path.startswith("missing-"):
                attr = path.split(":", 1)[0]
            else:
                attr = "upstream" if (base_dir / path).is_file() else "generator"
            files.append({"path": path, "code": item["code"], "attribution": attr,
                          "detail": item.get("detail", "")})
        return {"ok": True, "label_id": label_id, "ir": ir, "level": cmp["level"],
                "files_left": cmp["files_left"], "files_right": cmp["files_right"],
                "diffs": files,
                "by_attribution": _count(files, "attribution")}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _count(rows: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        out[str(r.get(key))] = out.get(str(r.get(key)), 0) + 1
    return out


def apply_label(label_id: str) -> Dict[str, Any]:
    """把标签转成表单建议值（标签优先模式的"套用"）。"""
    detail = label_detail(label_id)
    if not detail.get("ok"):
        return detail
    label = detail["label"]
    v = label["vector"]
    nodes_p, nodes_d = int(v.get("nodes_p") or 0), int(v.get("nodes_d") or 0)
    total = int(v.get("nodes") or 0) or (nodes_p + nodes_d)
    return {
        "ok": True,
        "label_id": label_id,
        "input": {
            "server_type": v.get("generation"),
            "model": v.get("model"),
            "deploy_mode": v.get("deploy"),
            "backend": v.get("pool"),
            "level": v.get("level"),
            "image": v.get("image"),
            "nic": v.get("iface"),
            "nodes": ["192.0.2.%d" % (10 + i) for i in range(max(1, total))],
            "pd_nodes": ({"p": ["192.0.2.%d" % (10 + i) for i in range(nodes_p)],
                          "d": ["192.0.2.%d" % (10 + nodes_p + i) for i in range(nodes_d)]}
                         if v.get("deploy") == "pd" and nodes_p and nodes_d else None),
            "recipe_id": C.base_recipe_of(_resolve(label_id)),
            "weight_path": v.get("model_path") or ("/models/%s" % v.get("model")),
        },
        "expected": {"p": v.get("p"), "d": v.get("d"), "nodes": total},
        "warnings": ([] if C.base_recipe_of(_resolve(label_id)) else
                     ["该标签没有 derived_from，无法作为官方配置套用"]),
    }


def stats() -> Dict[str, Any]:
    idx = index()
    labels = idx.labels
    by_gen: Dict[str, int] = {}
    by_pool: Dict[str, int] = {}
    for label in labels:
        by_gen[label["identity"]["generation"]] = by_gen.get(label["identity"]["generation"], 0) + 1
        by_pool[label["identity"]["pool"]] = by_pool.get(label["identity"]["pool"], 0) + 1
    return {"ok": True, "total": len(labels), "by_generation": by_gen, "by_pool": by_pool,
            "gold": len(C.iter_acceptance_dirs()), "unique_vectors": len({l["vector_hash"] for l in labels})}
