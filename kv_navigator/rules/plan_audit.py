# -*- coding: utf-8 -*-
"""生成前 plan 级审计（19 号/24 号里不属于脚本语法、但会改坏配置的规则）。

- R23 同值调优不应被记成“用户修改”（from == to）；
- R25 官方 recipe 的 env 不应被 policy 默认值覆盖；
- R27 D 侧拓扑乘积不计 DCP（npus 应等于 tp×dp×pp）；
- R28 多机单引擎（nnodes>1）允许 PP 与 PCP 同时 >1（不报）。

入口：`kernel.audit_plan(plan)` 在副本上跑规则 check，并合并本模块结果。
"""
from __future__ import annotations

from typing import Any, Dict, List

from .. import knowledge_base as kb

# 池/节点相关 env 由 policy 在渲染期注入，官方值不要求逐字一致
_POOL_ENV = {
    "MOONCAKE_CONFIG_PATH", "MMC_LOCAL_CONFIG_PATH", "MC_STORE_CLUSTER_ID",
    "LD_LIBRARY_PATH", "PYTHONPATH", "HCCL_IF_IP", "VLLM_HOST_IP",
    "GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME",
    "ASCEND_RT_VISIBLE_DEVICES",
}


def _finding(rule: str, level: str, msg: str, inst: str = "") -> Dict[str, str]:
    return {"rule": rule, "level": level, "msg": msg, "inst": inst}


def _r23(plan: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    for d in (plan.get("diff") or {}).get("user") or []:
        if d.get("from") == d.get("to"):
            out.append(_finding("R23", "RISK",
                                "同值调优被记为用户修改：%s（%s）" % (d.get("key"), d.get("instance")),
                                str(d.get("instance") or "")))
    return out


def _r25(plan: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    recipes = {r.recipe_id: r for r in kb.load_recipes()}
    origins = (plan.get("metadata") or {}).get("origins") or {}
    for idx, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        rid = (inst.get("template") or {}).get("source_recipe") or inst.get("recipe_id")
        recipe = recipes.get(rid)
        if recipe is None:
            continue
        role = inst.get("role")
        src = next((i for i in recipe.instances if i.role == role), None)
        if src is None:
            continue
        for key, value in (inst.get("env") or {}).items():
            if key in _POOL_ENV or key not in (src.env or {}):
                continue
            if str(value) == str(src.env[key]):
                continue
            origin = str(origins.get("instances.%d.env:%s" % (idx, key)) or "")
            if origin.startswith("policy:"):
                out.append(_finding("R25", "RISK",
                                    "官方 env 被策略覆盖：%s=%s（官方 %s）" % (key, value, src.env[key]),
                                    str(inst.get("name") or "")))
    return out


def _r27(plan: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    for inst in plan.get("instances") or []:
        if inst.get("role") != "decode":
            continue
        argv = inst.get("argv") or []

        def flag(name: str) -> int:
            if name in argv:
                i = argv.index(name)
                if i + 1 < len(argv):
                    try:
                        return int(argv[i + 1])
                    except (TypeError, ValueError):
                        return 1
            return 1

        dcp = flag("--decode-context-parallel-size")
        if dcp <= 1:
            continue
        topo = inst.get("topology") or {}
        product = int(topo.get("tp", 1)) * int(topo.get("dp", 1)) * int(topo.get("pp", 1))
        npus = int(inst.get("npus") or 0)
        if npus and product and npus != product:
            out.append(_finding("R27", "RISK",
                                "D 侧 npus=%d 与 tp×dp×pp=%d 不一致（乘积不应含 DCP=%d）"
                                % (npus, product, dcp), str(inst.get("name") or "")))
    return out


def _r28(plan: Dict[str, Any]) -> List[Dict[str, str]]:
    """多机单引擎允许 PP 与 PCP 同时 >1；这里只做正向确认，不产生 finding。"""
    return []


def _r35(plan: Dict[str, Any]) -> List[Dict[str, str]]:
    """S2-09：量化 all-reduce 用 mxfp8 时必须 A5，且 TP ∈ {1,2,4,8}。"""
    out = []
    gen = str((plan.get("platform") or {}).get("server_type") or "")
    for inst in plan.get("instances") or []:
        argv = inst.get("argv") or []
        raw = None
        if "--additional-config" in argv:
            i = argv.index("--additional-config")
            if i + 1 < len(argv):
                raw = argv[i + 1]
        if not raw:
            continue
        try:
            import json
            obj = json.loads(raw)
        except (ValueError, TypeError):
            continue
        qd = ((obj.get("quantized_all_reduce_config") or {}).get("quant_dtype")
              if isinstance(obj, dict) else None)
        if qd != "mxfp8":
            continue
        tp = int((inst.get("topology") or {}).get("tp") or 1)
        if gen != "A5":
            out.append(_finding("R35", "BLOCK", "mxfp8 量化只支持 A5（S2-09）", str(inst.get("name") or "")))
        if tp not in (1, 2, 4, 8):
            out.append(_finding("R35", "BLOCK", "mxfp8 的 TP=%d 不在 1/2/4/8（S2-09）" % tp,
                                str(inst.get("name") or "")))
    return out


def _r40(plan: Dict[str, Any]) -> List[Dict[str, str]]:
    """S2-10：mc2_comm_alg=hierarchy 不能与 enable_fused_mc2 同用。"""
    out = []
    for inst in plan.get("instances") or []:
        argv = inst.get("argv") or []
        raw = None
        if "--additional-config" in argv:
            i = argv.index("--additional-config")
            if i + 1 < len(argv):
                raw = argv[i + 1]
        if not raw:
            continue
        try:
            import json
            obj = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, dict) or obj.get("mc2_comm_alg") != "hierarchy":
            continue
        fm = obj.get("enable_fused_mc2")
        if fm not in (0, None, False):
            out.append(_finding("R40", "BLOCK",
                                "mc2_comm_alg=hierarchy 不能与 enable_fused_mc2 同用（S2-10）",
                                str(inst.get("name") or "")))
    return out


def audit(plan: Dict[str, Any]) -> Dict[str, Any]:
    findings = _r23(plan) + _r25(plan) + _r27(plan) + _r28(plan) + _r35(plan) + _r40(plan)
    by_rule: Dict[str, int] = {}
    for f in findings:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    return {"ok": not findings, "findings": findings, "by_rule": by_rule}
