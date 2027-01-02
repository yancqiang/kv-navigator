# -*- coding: utf-8 -*-
"""规则引擎：匹配 → 执行 → 记来源 → 报冲突（确定性，无 AI）。

设计约束：
- 规则是数据；引擎只认 9 类 category 和 5 种 action；
- 固定顺序执行；两条规则写同一参数且值不同 → RULE-CONFLICT BLOCK；
- 每次写入都记 origin；check 类规则只读，不改 plan；
- `apply=False` 只跑 check（供修复环做“先看问题再动手”）。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .. import contract, knowledge_base as kb, origins
from . import schema

ROLE_OF_SIDE = {"P": ("prefill",), "D": ("decode",), "S": ("single",), "all": ("prefill", "decode", "single")}


# ------------------------------------------------------------------ context
def _is_moe(model: str) -> bool:
    fam = kb.family_of(model)
    low = (model or "").lower()
    if fam in ("deepseek", "glm", "kimi"):
        return True
    return any(k in low for k in ("moe", "-next", "a3b", "a22b", "a17b"))


def build_ctx(plan: Dict[str, Any]) -> Dict[str, Any]:
    plat = plan.get("platform") or {}
    model = (plan.get("model") or {}).get("name") or ""
    gen = str(plat.get("server_type") or "")
    hw = contract.HARDWARE.get(gen) or {}
    cards = int(plat.get("cards_per_node") or contract.DEFAULTS["cards_per_node"])
    npus = cards * int(hw.get("logical_npus_per_node") or 8) // int(hw.get("physical_cards_per_node") or 8)
    facts = {}
    try:
        from .. import param_meta
        facts = (param_meta.load_model_facts().get("models") or {})
    except Exception:  # noqa: BLE001
        facts = {}
    f = next((v for k, v in facts.items() if k and k.lower() in model.lower()), {}) or {}
    return {
        "gen": gen, "model": model, "family": (plan.get("model") or {}).get("family") or kb.family_of(model),
        "shape": plat.get("shape") or "colocated", "backend": (plan.get("kv_backend") or {}).get("type"),
        "level": int((plan.get("kv_backend") or {}).get("level") or 2), "nodes": int(plat.get("nodes") or 1),
        "cards_per_node": cards, "npus_per_node": npus,
        "scene": (plan.get("workload") or {}).get("scene"),
        "tier": (plan.get("metadata") or {}).get("capability_tier") or "standard",
        "is_moe": bool(f.get("is_moe")) or _is_moe(model),
        "is_mla": bool(f.get("is_mla")),
        "is_ssm": bool(f.get("is_mamba")) or any(k in model.lower() for k in ("mamba", "ssm")),
        "is_multimodal": bool(f.get("is_multimodal")) or any(k in model.lower() for k in ("-vl", "vision", "omni")),
    }


# ------------------------------------------------------------------ matcher
def _eq(actual: Any, want: Any) -> bool:
    if isinstance(want, (list, tuple, set)):
        return any(_eq(actual, w) for w in want)
    if isinstance(want, bool):
        return bool(actual) is want
    return str(actual).lower() == str(want).lower()


def matches(when: Optional[Dict[str, Any]], ctx: Dict[str, Any], plan: Dict[str, Any]) -> bool:
    if not when:
        return True
    if "any" in when and not any(matches(w, ctx, plan) for w in (when["any"] or [])):
        return False
    if "all" in when and not all(matches(w, ctx, plan) for w in (when["all"] or [])):
        return False
    for key, want in when.items():
        if key in ("any", "all"):
            continue
        if key == "has_flag":
            flags = {a.split("=")[0] for inst in plan.get("instances") or []
                     for a in (inst.get("argv") or []) if isinstance(a, str) and a.startswith("--")}
            if not all(f in flags for f in (want if isinstance(want, list) else [want])):
                return False
            continue
        if key == "missing_flag":
            flags = {a.split("=")[0] for inst in plan.get("instances") or []
                     for a in (inst.get("argv") or []) if isinstance(a, str) and a.startswith("--")}
            if any(f in flags for f in (want if isinstance(want, list) else [want])):
                return False
            continue
        if key == "has_env":
            envs = {k for inst in plan.get("instances") or [] for k in (inst.get("env") or {})}
            if not all(e in envs for e in (want if isinstance(want, list) else [want])):
                return False
            continue
        if key == "nodes_gte":
            if int(ctx.get("nodes") or 0) < int(want):
                return False
            continue
        if key == "nodes_lte":
            if int(ctx.get("nodes") or 0) > int(want):
                return False
            continue
        if not _eq(ctx.get(key), want):
            return False
    return True


# ------------------------------------------------------------------ helpers
def _flag_value(argv: List[str], flag: str) -> Optional[str]:
    for i, a in enumerate(argv):
        if a == flag:
            return argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "<on>"
        if isinstance(a, str) and a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _set_flag(argv: List[str], flag: str, value: Any) -> List[str]:
    out = list(argv)
    has_val = value is not None and value is not True
    text = str(value) if has_val else None
    for i, a in enumerate(out):
        if a == flag:
            if has_val:
                if i + 1 < len(out) and not out[i + 1].startswith("--"):
                    out[i + 1] = text
                else:
                    out.insert(i + 1, text)
            elif i + 1 < len(out) and not out[i + 1].startswith("--") and flag not in origins.JSON_FLAGS:
                out.pop(i + 1)
            return out
        if isinstance(a, str) and a.startswith(flag + "="):
            out[i] = flag + "=" + text if has_val else flag
            return out
    if has_val:
        out += [flag, text]
    else:
        out.append(flag)
    return out


def _drop_flag(argv: List[str], flag: str) -> List[str]:
    """删 flag；只有下一个 token 不是另一个 flag 时才当作“带值”一起删。

    裸开关（如 --enable-expert-parallel）后面跟的是下一个 flag，不能误删。
    """
    out: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == flag:
            i += 2 if i + 1 < len(argv) and not str(argv[i + 1]).startswith("--") else 1
            continue
        if isinstance(a, str) and a.startswith(flag + "="):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def _geo(inst: Dict[str, Any]) -> Dict[str, int]:
    t = inst.get("topology") or {}
    argv = inst.get("argv") or []
    def flag(name):
        v = _flag_value(argv, name)
        try:
            return int(v) if v and v != "<on>" else 1
        except ValueError:
            return 1
    return {
        "tp": int(t.get("tp") or flag("--tensor-parallel-size")),
        "dp": int(t.get("dp") or flag("--data-parallel-size-local") or flag("--data-parallel-size")),
        "pp": int(t.get("pp") or flag("--pipeline-parallel-size")),
        "pcp": int(t.get("pcp") or flag("--prefill-context-parallel-size")),
        "nnodes": int(t.get("nnodes") or flag("--nnodes")),
    }


def _live_instances(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [i for i in (plan.get("instances") or []) if i.get("role") != "capacity-only"]


def _targets(plan: Dict[str, Any], target: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    roles = ROLE_OF_SIDE.get(str(target.get("role") or "all"), ROLE_OF_SIDE["all"])
    return [(i, inst) for i, inst in enumerate(plan.get("instances") or []) if inst.get("role") in roles]


# ------------------------------------------------------------------ checks
def _chk_topology_product(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        g = _geo(inst)
        product = g["tp"] * g["dp"] * g["pp"] * g["pcp"]
        if g["nnodes"] > 1 and product % g["nnodes"] == 0:
            product //= g["nnodes"]
        npus = int(inst.get("npus") or 0)
        if npus and product != npus:
            bad.append("%s: TP×DP×PP×PCP=%d ≠ NPU=%d" % (inst.get("name"), product, npus))
    return bad


def _chk_pp_pcp(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        g = _geo(inst)
        # 多机单引擎（nnodes>1）允许 PP 跨节点 + PCP 节点内并行（官方 Kimi 配方即如此）
        if g["pp"] > 1 and g["pcp"] > 1 and g["nnodes"] <= 1:
            bad.append("%s: PP=%d 与 PCP=%d 同时 >1" % (inst.get("name"), g["pp"], g["pcp"]))
    return bad


def _chk_hosts_disjoint(plan, ctx, rule):
    p = {(i.get("host") or "") for i in plan.get("instances") or [] if i.get("role") == "prefill"}
    d = {(i.get("host") or "") for i in plan.get("instances") or [] if i.get("role") == "decode"}
    return ["P/D 主机重叠: %s" % ", ".join(sorted(p & d))] if p & d else []


def _chk_ports_unique(plan, ctx, rule):
    seen: Dict[Tuple[str, Any], str] = {}
    bad = []
    for inst in _live_instances(plan):
        port = inst.get("port")
        if port is None:
            continue
        key = (str(inst.get("host") or ""), port)
        if key in seen and seen[key] != inst.get("name"):
            bad.append("%s 与 %s 在 %s 上端口 %s 重复" % (seen[key], inst.get("name"), key[0], port))
        seen[key] = str(inst.get("name"))
    return bad


def _chk_pool_capacity(plan, ctx, rule):
    kv = plan.get("kv_backend") or {}
    nodes = int((plan.get("platform") or {}).get("nodes") or 1)
    per = int(kv.get("per_node_dram_gib") or 0)
    total = int(kv.get("total_dram_gib") or 0)
    return [] if total == per * nodes else ["池容量 %d ≠ %d×%d" % (total, per, nodes)]


def _chk_level3_ssd(plan, ctx, rule):
    kv = plan.get("kv_backend") or {}
    ssd = (plan.get("infra") or {}).get("ssd") or {}
    if int(kv.get("level") or 2) == 3 and int(ssd.get("disks_per_server") or 0) == 0:
        return ["level=3 但没有 SSD 盘数"]
    return []


def _chk_engine_id(plan, ctx, rule):
    backend = (plan.get("kv_backend") or {}).get("type")
    bad = []
    for inst in _live_instances(plan):
        eid = inst.get("engine_id")
        if eid is None:
            bad.append("%s: engine_id 为空" % inst.get("name"))
            continue
        if backend == "memcache":
            want = "0" if inst.get("role") in ("prefill", "single") else "1"
            if str(eid) != want:
                bad.append("%s: engine_id=%s，MemCache 口径应为 %s" % (inst.get("name"), eid, want))
    return bad


def _chk_kv_role(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        kvb = inst.get("kv_before")
        if not isinstance(kvb, dict) or not kvb:
            continue
        want = {"prefill": "kv_producer", "decode": "kv_consumer"}.get(inst.get("role"))
        if not want:
            continue
        subs = [kvb] + [c for c in (kvb.get("kv_connector_extra_config") or {}).get("connectors") or []
                        if isinstance(c, dict)]
        for c in subs:
            if c.get("kv_role") and c.get("kv_role") != want:
                bad.append("%s: kv_role=%s，应为 %s" % (inst.get("name"), c.get("kv_role"), want))
                break
    return bad


def _chk_a2_nic(plan, ctx, rule):
    if ctx.get("gen") != "A2":
        return []
    nic = ((plan.get("infra") or {}).get("nic") or {}).get("name")
    return [] if str(nic or "").strip() else ["A2 走 RoCE，业务网卡名必填"]


def _chk_machine_model(plan, ctx, rule):
    if ctx.get("gen") != "A5":
        return []
    mm = (plan.get("platform") or {}).get("machine_model")
    return [] if mm else ["A5 必须填机型（官方配置靠机型区分启动参数）"]


def _chk_compilation_eager(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        argv = inst.get("argv") or []
        if (_flag_value(argv, "--compilation-config") not in (None, "<on>")
                and _flag_value(argv, "--enforce-eager") == "<on>"):
            bad.append("%s: --compilation-config 与 --enforce-eager 同时出现（C09）" % inst.get("name"))
    return bad


def _chk_a2_fabric(plan, ctx, rule):
    if ctx.get("gen") != "A2":
        return []
    bad = []
    for inst in _live_instances(plan):
        if str((inst.get("env") or {}).get("ASCEND_ENABLE_USE_FABRIC_MEM") or "") == "1":
            bad.append("%s: A2 不支持 fabric mem（MX06）" % inst.get("name"))
    return bad


def _chk_external_lb_moe(plan, ctx, rule):
    if ctx.get("is_moe"):
        return []
    bad = []
    for inst in _live_instances(plan):
        if _flag_value(inst.get("argv") or [], "--data-parallel-rank") not in (None, "<on>"):
            bad.append("%s: 外部 LB（--data-parallel-rank）只支持 MoE（S2-03）" % inst.get("name"))
    return bad


def _chk_external_lb_dp(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        argv = inst.get("argv") or []
        if _flag_value(argv, "--data-parallel-external-lb") is None:
            continue
        dp = int((inst.get("topology") or {}).get("dp") or 1)
        if dp <= 1:
            bad.append("%s: 外部 LB 要求 DP>1（S2-04）" % inst.get("name"))
    return bad


def _chk_pd_tp_divisible(plan, ctx, rule):
    if ctx.get("is_mla"):
        return []
    # 官方配置原样（未改拓扑）不判：官方 recipe 本身就是可用性证据
    if not (plan.get("metadata") or {}).get("topology_modified"):
        return []
    p = [i for i in _live_instances(plan) if i.get("role") == "prefill"]
    d = [i for i in _live_instances(plan) if i.get("role") == "decode"]
    if not p or not d:
        return []
    ptp, dtp = _geo(p[0])["tp"], _geo(d[0])["tp"]
    if dtp and (ptp % dtp != 0 or ptp < dtp):
        return ["P TP=%d 不能被 D TP=%d 整除或小于 D（S2-07）" % (ptp, dtp)]
    return []


def _facts_of(plan: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .. import param_meta
        facts = param_meta.load_model_facts().get("models") or {}
        model = str((plan.get("model") or {}).get("name") or "")
        for name, f in facts.items():
            if name and name.lower() in model.lower():
                return f or {}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _chk_kv_heads_tp(plan, ctx, rule):
    f = _facts_of(plan)
    kv = f.get("num_kv_heads")
    if not kv or f.get("is_mla") is not False:
        return []          # MLA 或未知：不判（避免把 1 个 KV 头当普通 GQA）
    bad = []
    for inst in _live_instances(plan):
        tp = _geo(inst)["tp"]
        if tp and int(kv) % tp != 0:
            bad.append("%s: KV 头数 %s 不能被 TP=%d 整除（C02）" % (inst.get("name"), kv, tp))
    return bad


CHECKS = {
    "topology_product": _chk_topology_product,
    "kv_heads_tp": _chk_kv_heads_tp,
    "pp_pcp_exclusive": _chk_pp_pcp,
    "hosts_disjoint": _chk_hosts_disjoint,
    "ports_unique": _chk_ports_unique,
    "pool_capacity": _chk_pool_capacity,
    "level3_ssd": _chk_level3_ssd,
    "engine_id": _chk_engine_id,
    "kv_role": _chk_kv_role,
    "a2_nic": _chk_a2_nic,
    "machine_model": _chk_machine_model,
    "compilation_eager_exclusive": _chk_compilation_eager,
    "a2_fabric_env": _chk_a2_fabric,
    "external_lb_moe": _chk_external_lb_moe,
    "external_lb_dp": _chk_external_lb_dp,
    "pd_tp_divisible": _chk_pd_tp_divisible,
}


def _chk_tp_within_cards(plan, ctx, rule):
    cap = int(ctx.get("npus_per_node") or 8)
    bad = []
    for inst in _live_instances(plan):
        tp = _geo(inst)["tp"]
        if tp > cap:
            bad.append("%s: TP=%d > 每台 NPU=%d（C23）" % (inst.get("name"), tp, cap))
    return bad


def _chk_short_ctx_no_long_parallel(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        argv = inst.get("argv") or []
        raw = _flag_value(argv, "--max-model-len")
        try:
            mml = int(raw) if raw and raw != "<on>" else 0
        except (TypeError, ValueError):
            mml = 0
        if not mml or mml > 32768:
            continue
        g = _geo(inst)
        if g["pcp"] > 1:
            bad.append("%s: max-model-len=%d 却开了 PCP=%d（C19）" % (inst.get("name"), mml, g["pcp"]))
        if _flag_value(argv, "--decode-context-parallel-size") not in (None, "<on>"):
            bad.append("%s: max-model-len=%d 却开了 DCP（C19）" % (inst.get("name"), mml))
    return bad


def _chk_pd_transfer_both_sides(plan, ctx, rule):
    if (plan.get("platform") or {}).get("shape") != "pd":
        return []
    if not (plan.get("metadata") or {}).get("recipe"):
        return []          # 合成 plan（无 recipe 上下文）不做此项
    bad = []
    for role, label in (("prefill", "P"), ("decode", "D")):
        insts = [i for i in _live_instances(plan) if i.get("role") == role]
        if insts and not isinstance(insts[0].get("kv_before"), dict):
            bad.append("%s 侧没有 --kv-transfer-config（C16）" % label)
    return bad


def _chk_no_rdma_on_ascend(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        blob = " ".join(str(v) for v in (inst.get("env") or {}).values()).lower()
        if "rdma" in blob and "ascend" not in blob:
            bad.append("%s: 昇腾环境出现 rdma 协议配置（C29）" % inst.get("name"))
    return bad


def _chk_hugepage_no_hccs(plan, ctx, rule):
    bad = []
    for inst in _live_instances(plan):
        env = inst.get("env") or {}
        if str(env.get("MC_STORE_USE_HUGEPAGE") or "") == "1":
            if "hccs:device" in str(env.get("ASCEND_GLOBAL_RESOURCE_CONFIG") or ""):
                bad.append("%s: host 大页与 hccs:device 不能同时配置（MX05）" % inst.get("name"))
    return bad


CHECKS.update({
    "tp_within_cards": _chk_tp_within_cards,
    "short_ctx_no_long_parallel": _chk_short_ctx_no_long_parallel,
    "pd_transfer_both_sides": _chk_pd_transfer_both_sides,
    "no_rdma_on_ascend": _chk_no_rdma_on_ascend,
    "hugepage_no_hccs": _chk_hugepage_no_hccs,
})


# ------------------------------------------------------------------ actions
def _tier_value(param: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
    """偏好规则的三档取值：high / standard / low；没有 tiers 时用 value。"""
    tiers = param.get("tiers") or {}
    if tiers:
        tier = str(ctx.get("tier") or "standard")
        return tiers.get(tier, tiers.get("standard"))
    return param.get("value")


def _json_of(argv: List[str], flag: str) -> Optional[Any]:
    for idx, a in enumerate(argv):
        if a == flag and idx + 1 < len(argv):
            try:
                return json.loads(argv[idx + 1])
            except (ValueError, TypeError):
                return None
        if isinstance(a, str) and a.startswith(flag + "="):
            try:
                return json.loads(a.split("=", 1)[1])
            except (ValueError, TypeError):
                return None
    return None


def _set_json_leaf(obj: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = obj
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _apply_set(plan, ctx, rule, writes):
    act = rule["action"]
    param = act.get("param") or {}
    kind, name, value = param.get("kind") or "flag", param.get("name"), _tier_value(param, ctx)
    if value == "__drop__":
        return _apply_drop(plan, ctx, rule, writes)
    origin = "rule:%s" % rule["id"]
    only_missing = bool(act.get("only_if_missing"))
    only_exists = bool(act.get("only_if_exists"))
    applied = []
    for i, inst in _targets(plan, act.get("target") or {}):
        if only_missing:
            if kind == "flag" and _flag_value(inst.get("argv") or [], name) is not None:
                continue
            if kind == "env" and name in (inst.get("env") or {}):
                continue
        if only_exists:
            if kind == "flag" and _flag_value(inst.get("argv") or [], name) is None:
                continue
            if kind == "env" and name not in (inst.get("env") or {}):
                continue
        if kind == "flag":
            inst["argv"] = _set_flag(list(inst.get("argv") or []), name, value)
            origins.set_instance_origin(plan, i, "argv", name, origin)
            applied.append(origins.inst_param_key(i, "argv", name))
        elif kind == "env":
            inst.setdefault("env", {})[name] = "" if value is None else str(value)
            origins.set_instance_origin(plan, i, "env", name, origin)
            applied.append(origins.inst_param_key(i, "env", name))
        elif kind == "field":
            contract.set_value(plan, name, value, "derived", note="规则 %s" % rule["id"], origin=origin)
            applied.append(name)
    for key in applied:
        prev = writes.get(key)
        if prev and str(prev[0]) != str(value):
            return [("RULE-CONFLICT", "规则 %s 与 %s 对 %s 写入不同值（%r vs %r）"
                     % (rule["id"], prev[1], key, value, prev[0]))], applied
        writes[key] = (value, rule["id"])
    return [], applied


def _apply_drop(plan, ctx, rule, writes):
    act = rule["action"]
    param = act.get("param") or {}
    kind, name = param.get("kind") or "flag", param.get("name")
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in _targets(plan, act.get("target") or {}):
        if kind == "flag":
            if name in [a.split("=")[0] for a in (inst.get("argv") or [])]:
                inst["argv"] = _drop_flag(list(inst.get("argv") or []), name)
                origins.set_instance_origin(plan, i, "argv", name, origin)
                applied.append(origins.inst_param_key(i, "argv", name))
        elif kind == "env":
            if name in (inst.get("env") or {}):
                inst["env"].pop(name, None)
                origins.set_instance_origin(plan, i, "env", name, origin)
                applied.append(origins.inst_param_key(i, "env", name))
    return [], applied


def _apply_json_set(plan, ctx, rule, writes):
    """JSON 参数只改一个叶子，保留模板里的其它键（避免整体覆盖丢配置）。"""
    act = rule["action"]
    param = act.get("param") or {}
    flag, path = param.get("name"), param.get("path")
    value = _tier_value(param, ctx)
    if value == "__drop__":
        return _apply_drop(plan, ctx, rule, writes)
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in _targets(plan, act.get("target") or {}):
        argv = list(inst.get("argv") or [])
        cur = _json_of(argv, flag)
        if cur is None:
            if act.get("only_if_exists"):
                continue
            cur = {}
        if not isinstance(cur, dict):
            continue
        _set_json_leaf(cur, path, value)
        argv = _set_flag(argv, flag, json.dumps(cur, ensure_ascii=False, separators=(",", ":")))
        inst["argv"] = argv
        origins.set_instance_origin(plan, i, "json", flag, origin, path)
        applied.append(origins.inst_param_key(i, "json", flag, path))
    return [], applied


def _apply_scale(plan, ctx, rule, writes):
    """数值参数按比例缩放（只缩放已存在的值；带上下限）。"""
    act = rule["action"]
    param = act.get("param") or {}
    flag = param.get("name")
    factor = float(_tier_value(param, ctx) or 1.0)
    lo, hi = param.get("min"), param.get("max")
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in _targets(plan, act.get("target") or {}):
        cur = _flag_value(inst.get("argv") or [], flag)
        if cur in (None, "<on>"):
            continue
        try:
            new = int(round(float(cur) * factor))
        except (TypeError, ValueError):
            continue
        if lo is not None:
            new = max(int(lo), new)
        if hi is not None:
            new = min(int(hi), new)
        if str(new) == str(cur):
            continue
        inst["argv"] = _set_flag(list(inst.get("argv") or []), flag, str(new))
        origins.set_instance_origin(plan, i, "argv", flag, origin)
        applied.append(origins.inst_param_key(i, "argv", flag))
    return [], applied


# ---- 策略型重算：补缺失参数（不覆盖模板/用户已有值） ------------------------
_ENV_SKIP = {"MOONCAKE_CONFIG_PATH", "MMC_LOCAL_CONFIG_PATH", "MC_STORE_CLUSTER_ID",
             "LD_LIBRARY_PATH", "PYTHONPATH", "ASCEND_RT_VISIBLE_DEVICES"}
_ENV_PLACEHOLDER = {"${IFACE_NAME}", "${NODE_IP}", "${VISIBLE_DEVICES}"}


def _rc_env_skeleton(plan, ctx, rule):
    """按 (代次, 台数) 的 env 骨架补缺失键；占位符交给网络规则按实例填。"""
    from .. import template_registry as reg
    t = reg.nearest_env(str(ctx.get("gen") or ""), int(ctx.get("nodes") or 1))
    if not t:
        return []
    origin = "template:env:%s:%d" % (ctx.get("gen"), int(ctx.get("nodes") or 1))
    applied = []
    for i, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        env = inst.setdefault("env", {})
        for k, v in (t.get("env") or {}).items():
            if k in _ENV_SKIP or k in env or v in _ENV_PLACEHOLDER:
                continue
            env[k] = v
            origins.set_instance_origin(plan, i, "env", k, origin)
            applied.append(origins.inst_param_key(i, "env", k))
    return applied


def _rc_ifname(plan, ctx, rule):
    nic = str(((plan.get("infra") or {}).get("nic") or {}).get("name") or "").strip()
    if not nic:
        return []
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        env = inst.setdefault("env", {})
        for k in ("GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
            if k in env:
                continue
            env[k] = nic
            origins.set_instance_origin(plan, i, "env", k, origin)
            applied.append(origins.inst_param_key(i, "env", k))
    return applied


def _rc_node_ip(plan, ctx, rule):
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        host = str(inst.get("host") or "").strip()
        if not host:
            continue
        env = inst.setdefault("env", {})
        for k in ("VLLM_HOST_IP", "HCCL_IF_IP"):
            if k in env:
                continue
            env[k] = host
            origins.set_instance_origin(plan, i, "env", k, origin)
            applied.append(origins.inst_param_key(i, "env", k))
    return applied


def _rc_scene_lengths(plan, ctx, rule):
    scene = (plan.get("workload") or {}).get("scene") or "chat"
    prof = (kb.load_scenes() or {}).get(scene) or contract.SCENES.get("chat") or {}
    mml = int(prof.get("max_seq_len") or 32768)
    seqs = int((plan.get("workload") or {}).get("concurrency_normal")
               or prof.get("concurrency_normal") or 8)
    mnbt = 8192 if mml <= 65536 else (16384 if mml <= 131072 else 32768)
    values = {"--max-model-len": str(mml), "--max-num-seqs": str(seqs),
              "--max-num-batched-tokens": str(mnbt)}
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        argv = list(inst.get("argv") or [])
        for flag, value in values.items():
            if _flag_value(argv, flag) is not None:
                continue
            argv = _set_flag(argv, flag, value)
            origins.set_instance_origin(plan, i, "argv", flag, origin)
            applied.append(origins.inst_param_key(i, "argv", flag))
        inst["argv"] = argv
    return applied


def _rc_family_parsers(plan, ctx, rule):
    """族/版本默认：补齐缺失的 reasoning/tool parser、auto-tool-choice、seed。"""
    model = str((plan.get("model") or {}).get("name") or "")
    low = model.lower()
    fam = str(ctx.get("family") or "")
    if "v4.1" in low or "v41" in low:
        rp = "deepseek_v41"
    elif "v4" in low:
        rp = "deepseek_v4"
    elif fam == "kimi":
        rp = "kimi_k3" if "k3" in low else "kimi_k2"
    elif fam == "glm":
        rp = "glm47"
    elif fam == "minimax":
        rp = "minimax_m3" if "m3" in low else "minimax_m2"
    elif fam == "qwen":
        rp = "qwen4" if "qwen4" in low else "qwen3"
    elif "hy4" in low:
        rp = "hy_v4"
    elif "mistral" in low:
        rp = "mistral"
    elif "step" in low:
        rp = "step5"
    else:
        return []
    origin = "rule:%s" % rule["id"]
    applied = []
    for i, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        argv = list(inst.get("argv") or [])
        for flag in ("--reasoning-parser", "--tool-call-parser"):
            if _flag_value(argv, flag) is None:
                argv = _set_flag(argv, flag, rp)
                origins.set_instance_origin(plan, i, "argv", flag, origin)
                applied.append(origins.inst_param_key(i, "argv", flag))
        if _flag_value(argv, "--enable-auto-tool-choice") is None:
            argv = _set_flag(argv, "--enable-auto-tool-choice", None)
            origins.set_instance_origin(plan, i, "argv", "--enable-auto-tool-choice", origin)
            applied.append(origins.inst_param_key(i, "argv", "--enable-auto-tool-choice"))
        if _flag_value(argv, "--seed") is None:
            argv = _set_flag(argv, "--seed", "1024")
            origins.set_instance_origin(plan, i, "argv", "--seed", origin)
            applied.append(origins.inst_param_key(i, "argv", "--seed"))
        inst["argv"] = argv
    return applied


RECOMPUTE = {
    "env_skeleton": _rc_env_skeleton,
    "family_parsers": _rc_family_parsers,
    "ifname": _rc_ifname,
    "node_ip": _rc_node_ip,
    "scene_lengths": _rc_scene_lengths,
}


def run(plan: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None, apply: bool = True,
        packs: Optional[str] = None, exclude: Optional[set] = None,
        layers: Optional[set] = None) -> Dict[str, Any]:
    ctx = ctx or build_ctx(plan)
    writes: Dict[str, Tuple[Any, str]] = {}
    result = {"gates": [], "applied": [], "conflicts": [], "skipped": []}
    for rule in schema.iter_rules(packs):
        if exclude and rule["id"] in exclude:
            result["skipped"].append(rule["id"])
            continue
        if layers and rule.get("layer") not in layers:
            result["skipped"].append(rule["id"])
            continue
        # standard 档保持模板原值；high/low 才应用偏好规则（同场景三档备选）
        if (rule.get("layer") == "preference" and str(ctx.get("tier") or "standard") == "standard"
                and not rule.get("apply_on_standard")):
            result["skipped"].append(rule["id"])
            continue
        if not matches(rule.get("when"), ctx, plan):
            result["skipped"].append(rule["id"])
            continue
        act = rule.get("action") or {}
        atype = act.get("type")
        if atype == "check":
            fn = CHECKS.get(str(act.get("check") or rule["id"]))
            if fn is None:
                result["gates"].append({"id": rule["id"], "level": "RISK",
                                        "msg": "未实现的检查 %r" % act.get("check"),
                                        "source": "rule", "rules": [rule["id"]]})
                continue
            bad = fn(plan, ctx, rule)
            if bad:
                gate = dict(rule.get("gate") or {})
                gate.update({"id": rule["id"], "level": gate.get("level") or "BLOCK",
                             "msg": (gate.get("msg") or rule["id"]) + "：" + "；".join(bad),
                             "source": "rule", "rules": [rule["id"]]})
                result["gates"].append(gate)
            continue
        if not apply:
            result["skipped"].append(rule["id"])
            continue
        if atype in ("set", "replace"):
            conflicts, applied = _apply_set(plan, ctx, rule, writes)
            result["applied"] += applied
            for cid, msg in conflicts:
                result["conflicts"].append({"id": cid, "msg": msg, "rules": [rule["id"]]})
        elif atype == "json_set":
            conflicts, applied = _apply_json_set(plan, ctx, rule, writes)
            result["applied"] += applied
            for cid, msg in conflicts:
                result["conflicts"].append({"id": cid, "msg": msg, "rules": [rule["id"]]})
        elif atype == "scale":
            conflicts, applied = _apply_scale(plan, ctx, rule, writes)
            result["applied"] += applied
            for cid, msg in conflicts:
                result["conflicts"].append({"id": cid, "msg": msg, "rules": [rule["id"]]})
        elif atype == "drop":
            _, applied = _apply_drop(plan, ctx, rule, writes)
            result["applied"] += applied
        elif atype == "recompute":
            fn = RECOMPUTE.get(str(act.get("recompute") or ""))
            if fn is None:
                result["gates"].append({"id": rule["id"], "level": "RISK",
                                        "msg": "未实现的重算 %r" % act.get("recompute"),
                                        "source": "rule", "rules": [rule["id"]]})
            else:
                result["applied"] += fn(plan, ctx, rule) or []
    for c in result["conflicts"]:
        contract.add_gate(plan, "RULE-CONFLICT", "BLOCK", c["msg"], "rule", rules=c["rules"])
    for g in result["gates"]:
        if g["level"] in ("PASS", "RISK", "BLOCK"):
            contract.add_gate(plan, g["id"], g["level"], g["msg"], g.get("source") or "rule",
                              keys=g.get("keys"), rules=g.get("rules"))
    return result
