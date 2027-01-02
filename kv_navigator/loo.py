# -*- coding: utf-8 -*-
"""Leave-one-out 自恢复：隐藏一条 recipe，用剩余语料重建，再与官方逐参数比对。

指标：
- flag F1：argv 的 (flag, value) 集合（剔除端口/主机/权重等样板参数，JSON 规范化排序）；
- env F1：env 的 (key, value) 集合（剔除 IFNAME/IP/端口段等按节点变化的键）；
- A 类 F1：只看内核参数（图模式/投机/EP/additional/kv dtype/block size 等）。

这是离线、确定性、零成本的客观质量分；真机 A/B 另做。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from . import knowledge_base as kb

VOLATILE_FLAGS = {
    "--model", "--port", "--host", "--served-model-name", "--data-parallel-address",
    "--data-parallel-rpc-port", "--data-parallel-start-rank", "--node-rank", "--nnodes",
    "--master-addr", "--master-port", "--headless", "--api-server-count",
    "--data-parallel-supervisor-port", "--kv-port", "--lookup-port", "--lookup-rpc-port",
    "--kv-transfer-config",
}
VOLATILE_ENV = {
    "VLLM_HOST_IP", "HCCL_IF_IP", "GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "ASCEND_RT_VISIBLE_DEVICES", "PYTHONPATH",
    "LD_LIBRARY_PATH", "IP_ADDRESS", "NETWORK_CARD_NAME", "MOONCAKE_CONFIG_PATH",
    "MMC_LOCAL_CONFIG_PATH", "MC_STORE_CLUSTER_ID", "HCCL_IF_BASE_PORT",
    "HCCL_NPU_SOCKET_PORT_RANGE", "HCCL_HOST_SOCKET_PORT_RANGE",
    "MF_CONFIG_STORE_PORT_START", "MF_CONFIG_STORE_PORT_END", "TMPDIR",
    "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "ASCEND_CACHE_PATH", "ASCEND_WORK_PATH",
    "MODELSCOPE_CACHE", "PROMETHEUS_MULTIPROC_DIR", "ASCEND_PROCESS_LOG_PATH",
}
A_CLASS_FLAGS = {
    "--compilation-config", "--speculative-config", "--additional-config", "--attention-config",
    "--engram-config", "--kv-cache-dtype", "--block-size", "--enable-prefix-caching",
    "--no-enable-prefix-caching", "--enable-expert-parallel", "--eplb-config", "--enable-eplb",
    "--use-replayssm", "--enable-chunked-prefill", "--async-scheduling",
}
JSON_FLAGS = {"--compilation-config", "--speculative-config", "--additional-config",
              "--attention-config", "--engram-config", "--eplb-config",
              "--override-generation-config", "--kernel-config"}


def flag_map(argv: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for i, a in enumerate(argv or []):
        if not isinstance(a, str) or not a.startswith("--"):
            continue
        flag = a.split("=")[0]
        if flag in VOLATILE_FLAGS:
            continue
        if "=" in a:
            v = a.split("=", 1)[1]
        elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            v = argv[i + 1]
        else:
            v = "<on>"
        if flag in JSON_FLAGS:
            try:
                v = json.dumps(json.loads(v), sort_keys=True, ensure_ascii=False)
            except (ValueError, TypeError):
                pass
        out[flag] = v
    return out


def env_map(env: Dict[str, Any]) -> Dict[str, str]:
    return {str(k): str(v) for k, v in (env or {}).items() if str(k) not in VOLATILE_ENV}


def compare_maps(hidden: Dict[str, str], generated: Dict[str, str]) -> Tuple[float, float, float]:
    if not hidden and not generated:
        return 1.0, 1.0, 1.0
    matched = sum(1 for k in set(hidden) | set(generated) if hidden.get(k) == generated.get(k))
    p = matched / len(generated) if generated else 0.0
    r = matched / len(hidden) if hidden else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def compare_plan(recipe: Any, plan: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for side, role in (("P", "prefill"), ("D", "decode"), ("S", "single")):
        hidden = [i for i in recipe.instances if i.role == role]
        if not hidden:
            continue
        gen = [i for i in plan.get("instances") or [] if i.get("role") == role]
        hm, gm = flag_map(hidden[0].argv), flag_map(gen[0].get("argv") if gen else [])
        he, ge = env_map(hidden[0].env), env_map(gen[0].get("env") if gen else {})
        _, _, ff = compare_maps(hm, gm)
        _, _, ef = compare_maps(he, ge)
        ah = {k: v for k, v in hm.items() if k in A_CLASS_FLAGS}
        ag = {k: v for k, v in gm.items() if k in A_CLASS_FLAGS}
        _, _, af = compare_maps(ah, ag)
        out[side] = {
            "flag_f1": ff, "env_f1": ef, "a_class_f1": af,
            "hidden_flags": len(hm), "generated_flags": len(gm),
            "missing": sorted(set(hm) - set(gm)),
            "extra": sorted(set(gm) - set(hm)),
        }
    return out


def run_case(recipe: Any, backend: str = "memcache") -> Dict[str, Any]:
    from . import planner
    from .selfcheck import _raw_for_recipe
    raw = _raw_for_recipe(recipe, backend)
    raw["exclude_recipe_id"] = recipe.recipe_id
    # 不补 quant_tag / machine_model：硬过滤会改变孪生选择，LOO 实测反而降 F1
    plan, errs = planner.build_plan(raw)
    if errs or not plan:
        return {"recipe": recipe.recipe_id, "ok": False, "errors": errs or ["plan 为空"]}
    meta = plan.get("metadata") or {}
    return {"recipe": recipe.recipe_id, "ok": True, "metrics": compare_plan(recipe, plan),
            "template": meta.get("template"),
            "gates": [{"id": g["id"], "level": g["level"]} for g in plan.get("gates") or []
                      if g["level"] in ("RISK", "BLOCK")]}


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [x for x in results if x.get("ok")]
    total_sides = sum(len(x["metrics"]) for x in ok)

    def avg(key: str) -> float:
        if not total_sides:
            return 0.0
        return round(sum(x["metrics"][s][key] for x in ok for s in x["metrics"]) / total_sides, 4)

    by_gen: Dict[str, List[float]] = {}
    for x in ok:
        gen = (x["template"] or {}).get("selections", {}).get("P", {}).get("template", {}).get("gen") \
            or (x["template"] or {}).get("selections", {}).get("S", {}).get("template", {}).get("gen") or "?"
        by_gen.setdefault(gen, []).append(avg_of_case(x))
    return {
        "cases": len(results), "ok": len(ok), "failed": len(results) - len(ok),
        "sides": total_sides,
        "avg_flag_f1": avg("flag_f1"), "avg_env_f1": avg("env_f1"), "avg_a_class_f1": avg("a_class_f1"),
        "pass_rate_f1_80": round(sum(1 for x in ok if avg_of_case(x) >= 0.8) / max(1, len(ok)), 4),
        "by_gen": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_gen.items())},
    }


def avg_of_case(case: Dict[str, Any]) -> float:
    vals = [m["flag_f1"] for m in case.get("metrics", {}).values()]
    return sum(vals) / len(vals) if vals else 0.0


def run_all(backend: str = "memcache", limit: Optional[int] = None,
            recipes: Optional[List[Any]] = None) -> Dict[str, Any]:
    rs = recipes if recipes is not None else kb.load_recipes()
    if limit:
        rs = rs[:int(limit)]
    results = []
    for r in rs:
        try:
            results.append(run_case(r, backend))
        except Exception as exc:  # noqa: BLE001 - 单条失败不拖垮全量
            results.append({"recipe": r.recipe_id, "ok": False, "errors": [str(exc)]})
    return {"summary": aggregate(results), "results": results}
