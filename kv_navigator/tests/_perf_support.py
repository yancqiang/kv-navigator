# -*- coding: utf-8 -*-
"""性能高级参数内核测试的公共辅助（不是测试文件）。

用例来源：00_设计/参数分析/22_性能高级参数三方案_三轮优化定稿_20261226.md 第 3 轮 d 节、e 节，第 2 轮 3.1 节。
规格与代码不一致处，以 runs/perf_kernel_part1_20261226.md、runs/perf_kernel_part2_20261226.md 记录的出入为准。
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from kv_navigator import knowledge_base as kb, param_meta, planner
from kv_navigator.render import deploy
from kv_navigator.selfcheck import _raw_for_recipe

RECIPES: Dict[str, Any] = {r.recipe_id: r for r in kb.load_recipes()}
ALL_IDS: List[str] = sorted(RECIPES)

# 基础输入：按官方配置构造，A5 的带机型
A3_PD = "DeepSeek-V4-Flash/ascend_a3_w8a8_pd"            # A3，P、D 都是 多端口模式（P: TP4×DP4，D: TP1×DP16），带 router
GLM_A3 = "GLM5.3/ascend_a3_w8a8c8_memcache_dram"              # A3，P 多机单引擎（PP2×PCP16，2 台），D 外部负载均衡（16 进程）
DSV41_A5 = "DeepSeek-V4.1-Flash/ascend_950dt_memcache_pcp8_dram"   # A5，P 内部负载均衡 PCP8，D 多端口 DP8，已池化
KIMI_A5 = "Kimi-K3.1-Pro/ascend_a5_mxfp_4p4d"            # A5，P 多机单引擎 4 台（TP1×PP4×PCP8），D 外部负载均衡，带块数覆盖和交错粒度
QWEN_A2 = "Qwen3.8-27B/ascend_910b_python"               # A2，单机 TP2
DSV4PRO_A2 = "DeepSeek-V4-Pro/ascend_pd_a2"              # A2，P、D 都是外部负载均衡
GLM_A3_COLO = "GLM5.3/ascend_a3_w8a8c8_colocated"        # A3，两台合并部署，每台 4 份 DP，第二台带起始 rank 4

OLD_IMAGE_A3 = "quay.io/ascend/vllm-ascend:v0.23.0-910c"
NEWER_IMAGE = "quay.io/ascend/vllm-ascend:v0.99.0-910b"

# 内核新增的生成时检查：官方配置不改任何值时，这些编号不应出现拦截级
KERNEL_BLOCK_IDS = frozenset({
    "LINK-TOPO-ENGINE", "LINK-TOPO-PROC", "LINK-DP-SPLIT", "LINK-DP-PROCS", "LINK-DEVICES", "LINK-DECL",
    "RAW-FORBIDDEN", "RAW-TOPO", "RAW-DUP", "RAW-MISSING", "NO-TARGET", "TUNE-APPLY", "NO-MODEL-FACTS",
    "PARAM-CONFLICT", "POOL-CP", "POOL-BACKEND", "POOL-SSD-PATH", "KV-ROLE", "KV-BACKEND", "KV-ENGINE-ID",
    "PARAM-ABSENT", "PORT-DUP", "HW-DTYPE", "HW-DTYPE-HIF8",
})

_PLANS: Dict[str, Tuple[Any, List[str]]] = {}


def raw_for(rid: str, backend: str = "memcache") -> Dict[str, Any]:
    """某条官方配置对应的基础输入（与 selfcheck 同一口径）。"""
    r = RECIPES[rid]
    raw = _raw_for_recipe(r, backend)
    mm = planner.machine_model_of_recipe(r)
    if mm:
        raw["machine_model"] = mm
    return raw


def build(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    return planner.build_plan(raw)


def plan_for(rid: str, backend: str = "memcache", **extra: Any) -> Tuple[Dict[str, Any], List[str]]:
    """只填基础信息（可追加字段）生成方案。tuning=… 写调优参数，raw_args=… 写逃生口。"""
    raw = raw_for(rid, backend)
    raw.update(extra)
    return build(raw)


def base_plan(rid: str, backend: str = "memcache") -> Tuple[Dict[str, Any], List[str]]:
    """模块内复用的"只填基础信息"方案。

    缓存里保留一份原始计划，每次返回深拷贝：调用方（含跨文件用例改 argv/写坏 JSON 测门禁）
    就地修改不会污染后续用例（2026-12-26 修：render 测试先跑会改掉缓存，导致 planner 用例假失败）。
    """
    key = f"{rid}|{backend}"
    if key not in _PLANS:
        _PLANS[key] = plan_for(rid, backend)
    return copy.deepcopy(_PLANS[key])


def side(plan: Dict[str, Any], role: str) -> List[Dict[str, Any]]:
    return [i for i in plan["instances"] if i.get("role") == role]


def inst(plan: Dict[str, Any], role: str, n: int = 0) -> Dict[str, Any]:
    return side(plan, role)[n]


def flag(argv: Sequence[Any], name: str) -> Optional[str]:
    return planner._argv_flag(list(argv), name)


def flag_int(argv: Sequence[Any], name: str, default: Optional[int] = None) -> Optional[int]:
    return planner._flag_int(list(argv), name, default)


def json_arg(argv: Sequence[Any], name: str) -> Any:
    return planner._json_arg(list(argv), name)


def gates(plan: Dict[str, Any], *ids: str) -> List[Dict[str, Any]]:
    """按编号取检查结果，-RECIPE 后缀的降级提示一并取出。"""
    want = set(ids) | {i + "-RECIPE" for i in ids}
    return [g for g in plan.get("gates", []) if g.get("id") in want]


def levels(plan: Dict[str, Any], *ids: str) -> set:
    return {g["level"] for g in gates(plan, *ids)}


def gate_msgs(plan: Dict[str, Any], *ids: str) -> List[str]:
    return [g.get("msg", "") for g in gates(plan, *ids)]


def kernel_blocks(plan: Dict[str, Any]) -> List[str]:
    return sorted({g["id"] for g in plan.get("gates", []) if g.get("level") == "BLOCK" and g["id"] in KERNEL_BLOCK_IDS})


def rules_of(plan: Dict[str, Any], *ids: str) -> set:
    return {r for g in gates(plan, *ids) for r in (g.get("rules") or [])}


def effective_kv(plan: Dict[str, Any], instance: Dict[str, Any]) -> Dict[str, Any]:
    """实例套上池化连接器之后的 --kv-transfer-config（与渲染器同一个函数）。"""
    return deploy.build_kv_transfer(plan, deploy.load_policy(plan), instance)[0]


def sub_connectors(plan: Dict[str, Any], instance: Dict[str, Any]) -> List[Dict[str, Any]]:
    outer = effective_kv(plan, instance)
    return [c for c in (outer.get("kv_connector_extra_config") or {}).get("connectors") or [] if isinstance(c, dict)]


def store_extra(plan: Dict[str, Any], role: str, n: int = 0) -> Dict[str, Any]:
    """该角色第一个实例套上池化后的池连接器（AscendStoreConnector）配置。"""
    for c in sub_connectors(plan, inst(plan, role, n)):
        if c.get("kv_connector") in ("AscendStoreConnector", "AscendMemConnector"):
            return c.get("kv_connector_extra_config") or {}
    return {}


def decl(plan: Dict[str, Any], role: str, n: int = 0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """该角色实例里第一个带拓扑声明的子连接器的 prefill 段、decode 段。"""
    for c in sub_connectors(plan, inst(plan, role, n)):
        extra = c.get("kv_connector_extra_config") or {}
        if isinstance(extra.get("prefill"), dict) and isinstance(extra.get("decode"), dict):
            return extra["prefill"], extra["decode"]
    raise AssertionError(f"{role} 实例的连接器里没有 prefill / decode 两段拓扑声明")


def all_decls_equal(plan: Dict[str, Any]) -> bool:
    """P、D 两侧所有进程里的两段拓扑声明逐项相等。"""
    seen = set()
    for i in plan["instances"]:
        if i.get("role") not in ("prefill", "decode"):
            continue
        for c in sub_connectors(plan, i):
            extra = c.get("kv_connector_extra_config") or {}
            if isinstance(extra.get("prefill"), dict):
                seen.add((c.get("kv_connector"), json.dumps(extra["prefill"], sort_keys=True),
                          json.dumps(extra.get("decode"), sort_keys=True)))
    return len(seen) == 1


def router_list(plan: Dict[str, Any], name: str) -> List[str]:
    """router 启动命令里某个列表参数的取值。"""
    argv = (plan.get("router") or {}).get("argv") or []
    if name not in argv:
        return []
    out: List[str] = []
    for token in argv[argv.index(name) + 1:]:
        if str(token).startswith("--"):
            break
        out.append(str(token))
    return out


def http_ports(instance: Dict[str, Any]) -> List[int]:
    return planner._http_ports_of(instance)


def user_diff(plan: Dict[str, Any], key: Optional[str] = None) -> List[Dict[str, Any]]:
    return [d for d in plan["diff"]["user"] if key is None or d["key"] == key]


def auto_diff(plan: Dict[str, Any], key: Optional[str] = None) -> List[Dict[str, Any]]:
    return [d for d in plan["diff"]["auto"] if key is None or d["key"] == key]


def edited_value(plan: Dict[str, Any], key: str) -> Any:
    """调优后某个参数在方案里的取值（P、D 分填的给 {"p": …, "d": …}）。"""
    return planner._param_values(plan).get(key)
