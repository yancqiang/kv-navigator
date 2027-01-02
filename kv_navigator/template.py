# -*- coding: utf-8 -*-
"""分侧模板选型与 P/D 兼容性（只读注册表，不改 plan）。

选型顺序：
1. 精确键 (代次, 模型, 形态, 侧)；
2. 借用键（注册表 borrows，指向同模型其它形态）；
3. 同族同代同形态；
4. 同代同形态（最后兜底，距离最大）。

P/D 允许来自不同 recipe，但必须过 7 条兼容性检查；不通过返回 issues，由 planner 记 BLOCK。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from . import knowledge_base as kb
from . import template_registry as reg

SIDES = ("P", "D", "S")
SIDE_ROLE = {"P": "prefill", "D": "decode", "S": "single"}


@dataclass
class Selection:
    side: str
    template: Dict[str, Any]
    confidence: str          # exact | borrow | family | gen
    distance: float
    shape: str
    alternatives: List[Dict[str, Any]]
    reason: str = ""

    def summary(self) -> Dict[str, Any]:
        k = self.template.get("key") or {}
        return {"side": self.side, "shape": self.shape, "confidence": self.confidence,
                "distance": round(self.distance, 3), "reason": self.reason,
                "template": {"gen": k.get("gen"), "model": k.get("model"),
                             "shape": k.get("shape"), "side": k.get("side")},
                "source_recipe": self.template.get("source_recipe"),
                "verified": self.template.get("verified"),
                "alternatives": [{"model": (a.get("key") or {}).get("model"),
                                  "shape": (a.get("key") or {}).get("shape"),
                                  "source_recipe": a.get("source_recipe"),
                                  "distance": round(d, 3)} for a, d in self.alternatives]}


def shape_key(plan: Dict[str, Any]) -> str:
    plat = plan.get("platform") or {}
    if (plat.get("shape") or "colocated") == "pd":
        pd = plat.get("pd_nodes") or {}
        return "%dP%dD" % (len(pd.get("p") or []), len(pd.get("d") or []))
    n = int(plat.get("nodes") or 1)
    return "COLOC-1N" if n == 1 else "COLOC-%dN" % n


def _model_dir(model: str, gen: str, side: str) -> Optional[str]:
    """用户模型名 → recipe 目录名：先精确，再去量化/版本后缀，再同族。"""
    dirs = sorted({k[1] for k in reg.serve_keys() if k[0] == gen and k[3] == side})
    if not dirs:
        return None
    if model in dirs:
        return model
    core = kb.norm_model_core(model)
    for m in dirs:
        if kb.norm_model_core(m) == core:
            return m
    fam = kb.family_of(model)
    for m in dirs:
        if fam and kb.family_of(m) == fam:
            return m
    return None


def _node_distance(t: Dict[str, Any], target_nodes: int) -> int:
    return abs(int(t.get("nodes") or 0) - int(target_nodes or 0))


def _candidates(gen: str, model_dir: str, shape: str, side: str,
                target_nodes: int, exclude: Optional[str] = None) -> List[Tuple[Dict[str, Any], str, float]]:
    out: List[Tuple[Dict[str, Any], str, float]] = []

    def ok(t):
        return t and str(t.get("source_recipe") or "") != str(exclude or "")

    exact = reg.serve_template(gen, model_dir, shape, side)
    if ok(exact):
        out.append((exact, "exact", 0.0))
    borrow = reg.borrow_template(gen, model_dir, shape, side)
    if borrow:
        k = borrow.get("borrow_from") or {}
        t = reg.serve_template(k.get("gen"), k.get("model"), k.get("shape"), k.get("side"))
        if ok(t):
            out.append((t, "borrow", 0.2))
    # 同模型其它形态
    for (g, m, s, sd) in reg.serve_keys():
        if (g, m, sd) != (gen, model_dir, side) or s == shape:
            continue
        t = reg.serve_template(g, m, s, sd)
        if ok(t):
            out.append((t, "borrow", 0.3 + 0.01 * _node_distance(t, target_nodes)))
    # 同族同代同形态
    fam = kb.family_of(model_dir)
    if fam:
        for (g, m, s, sd) in reg.serve_keys():
            if (g, sd) != (gen, side) or m == model_dir:
                continue
            if kb.family_of(m) == fam:
                t = reg.serve_template(g, m, s, sd)
                if ok(t) and (not target_nodes or int(t.get("nodes") or 0) <= int(target_nodes)):
                    out.append((t, "family", 0.4 + 0.01 * _node_distance(t, target_nodes)))
    # 模板节点数不能多于用户该侧台数（多出来的无法收缩，会 TOPO-NODES）；
    # 少台数的模板可以由修复环向上复制，优先选。
    if target_nodes:
        smaller = [x for x in out if int((x[0].get("nodes") or 0)) <= int(target_nodes)]
        if smaller:
            return smaller
    return out


def select(plan: Dict[str, Any], model: str, side: str,
           quant_tag: Optional[str] = None, exclude: Optional[str] = None) -> Optional[Selection]:
    gen = str((plan.get("platform") or {}).get("server_type") or "")
    shape = shape_key(plan)
    model_dir = _model_dir(model, gen, side)
    if not model_dir:
        return None
    target_nodes = (len((plan.get("platform") or {}).get("pd_nodes", {}).get("p" if side == "P" else "d") or [])
                    if (plan.get("platform") or {}).get("shape") == "pd" else int((plan.get("platform") or {}).get("nodes") or 1))
    cands = _candidates(gen, model_dir, shape, side, target_nodes, exclude=exclude)
    if not cands:
        return None
    # 同键只保留距离最小的一条；按距离、完整度、recipe_id 排序
    uniq: Dict[str, Tuple[Dict[str, Any], str, float]] = {}
    for t, conf, dist in cands:
        rid = str(t.get("source_recipe") or "")
        cur = uniq.get(rid)
        if cur is None or dist < cur[2]:
            uniq[rid] = (t, conf, dist)
    def _rank(x):
        t, _, d = x
        qd = 0.3 if (quant_tag and t.get("quant_base")
                     and str(t["quant_base"]) != str(quant_tag)) else 0.0
        return (d + qd, -(int((t.get("completeness") or {}).get("score") or 0)),
                str(t.get("source_recipe") or ""))

    ranked = sorted(uniq.values(), key=_rank)
    best, conf, dist = ranked[0]
    if quant_tag:
        base = best.get("quant_base")
        if base and str(base) != str(quant_tag):
            dist += 0.3
    target_nodes = (len((plan.get("platform") or {}).get("pd_nodes", {}).get("p" if side == "P" else "d") or [])
                    if (plan.get("platform") or {}).get("shape") == "pd" else int((plan.get("platform") or {}).get("nodes") or 1))
    dist += 0.01 * _node_distance(best, target_nodes)
    alts = [(t, d) for t, _, d in ranked[1:4]]
    return Selection(side=side, template=best, confidence=conf, distance=dist, shape=shape,
                     alternatives=alts, reason="%s/%s" % (conf, best.get("source_recipe")))


def select_all(plan: Dict[str, Any], model: str, quant_tag: Optional[str] = None,
               exclude: Optional[str] = None) -> Dict[str, Selection]:
    shape = shape_key(plan)
    sides = ("P", "D") if (plan.get("platform") or {}).get("shape") == "pd" else ("S",)
    out: Dict[str, Selection] = {}
    for side in sides:
        sel = select(plan, model, side, quant_tag, exclude=exclude)
        if sel:
            out[side] = sel
    return out


# ------------------------------------------------------------------ compatibility
def _version_tuple(v: str) -> Tuple[int, ...]:
    import re
    nums = re.findall(r"\d+", v or "")
    return tuple(int(x) for x in nums[:4]) if nums else (0,)


def compatible(sels: Dict[str, Selection]) -> List[Dict[str, str]]:
    """P/D 兼容性：返回 issues（level + msg），由 planner 记 BLOCK/RISK。"""
    issues: List[Dict[str, str]] = []
    if not sels:
        return [{"level": "BLOCK", "msg": "没有可用模板"}]
    gens = {str((s.template.get("key") or {}).get("gen")) for s in sels.values()}
    if len(gens) > 1:
        issues.append({"level": "BLOCK", "msg": "P/D 模板代次不一致: %s" % ",".join(sorted(gens))})
    models = {str((s.template.get("key") or {}).get("model")) for s in sels.values()}
    fams = {kb.family_of(m) for m in models}
    if len(fams) > 1:
        issues.append({"level": "BLOCK", "msg": "P/D 模板模型族不一致: %s" % ",".join(sorted(str(f) for f in fams))})
    versions = {str(s.template.get("engine_version") or "") for s in sels.values()}
    versions.discard("")
    if len(versions) > 1:
        newest = max(versions, key=_version_tuple)
        issues.append({"level": "RISK", "msg": "P/D 模板引擎版本不一致（%s），按较新者 %s 生成"
                       % (",".join(sorted(versions)), newest)})
    for s in sels.values():
        if not s.template.get("verified"):
            issues.append({"level": "RISK", "msg": "%s 侧模板未验证（%s）"
                           % (s.side, s.template.get("source_recipe"))})
    return issues


def primary_recipe(sels: Dict[str, Selection]) -> Optional[Any]:
    """合并成一个 Recipe（供 planner 复用 _instances_from_recipe）：P+D 来自不同 recipe 时拼接实例。"""
    if "S" in sels:
        recipe, _ = reg.resolve_side(sels["S"].template)
        return recipe
    p = reg.resolve_side(sels["P"].template) if "P" in sels else (None, [])
    d = reg.resolve_side(sels["D"].template) if "D" in sels else (None, [])
    p_recipe, p_insts = p
    d_recipe, d_insts = d
    if p_recipe is None and d_recipe is None:
        return None
    base = p_recipe or d_recipe
    router = (p_recipe.router if p_recipe and p_recipe.router else
              (d_recipe.router if d_recipe else None))
    instances = list(p_insts) + list(d_insts)
    image = base.image or ""
    for r in (p_recipe, d_recipe):
        if r and r.image and _version_tuple(r.image) > _version_tuple(image):
            image = r.image
    return replace(base, instances=instances, router=router, image=image)


def annotate(plan: Dict[str, Any], sels: Dict[str, Selection]) -> None:
    """把模板/借用链写进 plan，并按侧标注实例来源。"""
    plan.setdefault("metadata", {})["template"] = {
        "mode": "per-side",
        "selections": {k: v.summary() for k, v in sels.items()},
        "compatibility": compatible(sels),
    }
    for inst in plan.get("instances") or []:
        side = {"prefill": "P", "decode": "D", "single": "S"}.get(inst.get("role"))
        sel = sels.get(side) if side else None
        if sel:
            inst["template"] = {"key": dict(sel.template.get("key") or {}),
                                "source_recipe": sel.template.get("source_recipe"),
                                "confidence": sel.confidence}


def apply_origins(plan: Dict[str, Any], sels: Dict[str, Selection]) -> None:
    """给模板带来的每个参数写 origin=template:<recipe_id>。"""
    from . import origins
    for i, inst in enumerate(plan.get("instances") or []):
        side = {"prefill": "P", "decode": "D", "single": "S"}.get(inst.get("role"))
        sel = sels.get(side) if side else None
        if not sel:
            continue
        origin = "template:%s" % sel.template.get("source_recipe")
        for key, kind, _ in origins.iter_instance_params({"instances": [inst]}):
            key = key.replace("instances.0.", "instances.%d." % i)
            origins.set_origin(plan, key, origin)


def copy_selection(sel: Selection) -> Selection:
    return replace(sel, template=copy.deepcopy(sel.template))
