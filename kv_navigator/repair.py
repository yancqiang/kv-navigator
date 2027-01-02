# -*- coding: utf-8 -*-
"""生成后修复环：结构问题 → 自动修 → 再检查，直到通过或明确不可修复。

可修：拓扑乘积、PP/PCP 互斥、端口重复、engine_id、kv_role、池容量。
不可修（必须显式报告）：P/D 主机重叠、level=3 无 SSD、A2 无网卡、A5 无机型、规则冲突。

收敛保证：默认最多 5 轮（KVN_MAX_REPAIR 可配）；状态哈希查环；BLOCK 数必须严格下降。
每次修复写 plan.metadata.repair_log（门禁 id / before / after / 轮次）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from . import contract, origins

MAX_REPAIR_DEFAULT = 5


def _flag(argv: List[str], flag: str) -> Optional[str]:
    for i, a in enumerate(argv):
        if a == flag:
            return argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "<on>"
        if isinstance(a, str) and a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _set_flag(argv: List[str], flag: str, value: Optional[str]) -> List[str]:
    out = list(argv)
    for i, a in enumerate(out):
        if a == flag:
            if value is None:
                if i + 1 < len(out) and not out[i + 1].startswith("--"):
                    out.pop(i + 1)
                out.pop(i)
            elif i + 1 < len(out) and not out[i + 1].startswith("--"):
                out[i + 1] = value
            else:
                out.insert(i + 1, value)
            return out
        if isinstance(a, str) and a.startswith(flag + "="):
            out[i] = flag + "=" + value if value is not None else flag
            return out
    if value is not None:
        out += [flag, value]
    return out


def _geo(inst: Dict[str, Any]) -> Dict[str, int]:
    t = inst.get("topology") or {}
    argv = inst.get("argv") or []
    def f(name, default=1):
        v = _flag(argv, name)
        try:
            return int(v) if v and v != "<on>" else int(t.get(name) or default)
        except (ValueError, TypeError):
            return int(t.get(name) or default)
    return {"tp": int(t.get("tp") or f("--tensor-parallel-size")),
            "dp": int(t.get("dp") or f("--data-parallel-size-local") or f("--data-parallel-size")),
            "pp": int(t.get("pp") or f("--pipeline-parallel-size")),
            "pcp": int(t.get("pcp") or f("--prefill-context-parallel-size")),
            "nnodes": int(t.get("nnodes") or f("--nnodes"))}


def _live(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [i for i in plan.get("instances") or [] if i.get("role") != "capacity-only"]


def _side_hosts(plan: Dict[str, Any], role: str) -> List[str]:
    plat = plan.get("platform") or {}
    if (plat.get("shape") or "colocated") == "pd":
        pd = plat.get("pd_nodes") or {}
        return [str(h) for h in (pd.get("p") if role == "prefill" else pd.get("d")) or []]
    return [str(h) for h in plat.get("hosts") or []]


def _divisors(n: int) -> List[int]:
    n = max(1, int(n))
    return [d for d in range(1, n + 1) if n % d == 0]


def _layers(plan: Dict[str, Any]) -> Optional[int]:
    try:
        from . import param_meta
        facts = param_meta.load_model_facts().get("models") or {}
        model = (plan.get("model") or {}).get("name") or ""
        for name, f in facts.items():
            if name and name.lower() in model.lower() and (f or {}).get("num_hidden_layers"):
                return int(f["num_hidden_layers"])
    except Exception:  # noqa: BLE001
        pass
    return None


def solve_topology(npus: int, side: str, current: Dict[str, int],
                   layers: Optional[int] = None) -> Optional[Tuple[int, int, int, int]]:
    """在 (TP, PP, PCP, DP) 里找可行组合：乘积 = NPU，PP/PCP 互斥，PP 整除层数。"""
    npus = int(npus or 0)
    if npus <= 0:
        return None
    nnodes = max(1, int(current.get("nnodes") or 1))
    target = npus * nnodes          # 多机单引擎：乘积是全局 rank 数，除以 nnodes 才是每节点
    pp_opts = _divisors(layers) if layers else sorted({1, int(current.get("pp") or 1)})
    best = None
    for tp in _divisors(target):
        for pp in pp_opts:
            if target % (tp * pp):
                continue
            for pcp in (1, 2, 4, 8):
                if pcp > 1 and pp > 1 and nnodes <= 1:
                    continue
                rest = target // (tp * pp * pcp)
                if rest <= 0 or tp * pp * pcp * rest != target:
                    continue
                dp = rest
                # 尽量保留模板原值，再按侧偏好
                score = 0.0
                score -= abs(tp - int(current.get("tp") or 1))
                score -= abs(pp - int(current.get("pp") or 1)) * 2
                score -= abs(pcp - int(current.get("pcp") or 1))
                score -= abs(dp - int(current.get("dp") or 1))
                if side == "P":
                    score += min(tp, 8) * 0.2 + pcp * 0.3
                else:
                    score += min(dp, 16) * 0.2 + tp * 0.1
                cand = (score, tp, dp, pp, pcp)
                if best is None or cand > best:
                    best = cand
    return (best[1], best[2], best[3], best[4]) if best else None


def _write_geo(plan: Dict[str, Any], index: int, inst: Dict[str, Any],
               tp: int, dp: int, pp: int, pcp: int, origin: str) -> None:
    argv = list(inst.get("argv") or [])
    argv = _set_flag(argv, "--tensor-parallel-size", str(tp))
    origins.set_instance_origin(plan, index, "argv", "--tensor-parallel-size", origin)
    argv = _set_flag(argv, "--data-parallel-size-local", str(dp) if dp > 1 else None)
    origins.set_instance_origin(plan, index, "argv", "--data-parallel-size-local", origin)
    argv = _set_flag(argv, "--pipeline-parallel-size", str(pp) if pp > 1 else None)
    origins.set_instance_origin(plan, index, "argv", "--pipeline-parallel-size", origin)
    argv = _set_flag(argv, "--prefill-context-parallel-size", str(pcp) if pcp > 1 else None)
    origins.set_instance_origin(plan, index, "argv", "--prefill-context-parallel-size", origin)
    inst["argv"] = argv
    topo = dict(inst.get("topology") or {})
    topo.update({"tp": tp, "dp": dp, "pp": pp, "pcp": pcp})
    topo.setdefault("nnodes", 1)
    inst["topology"] = topo
    product = tp * dp * pp * pcp
    nnodes = max(1, int(topo.get("nnodes") or 1))
    inst["npus"] = product // nnodes if nnodes > 1 and product % nnodes == 0 else product


# ------------------------------------------------------------------ issues
def structural_issues(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    live = _live(plan)
    for i, inst in enumerate(plan.get("instances") or []):
        if inst.get("role") == "capacity-only":
            continue
        g = _geo(inst)
        product = g["tp"] * g["dp"] * g["pp"] * g["pcp"]
        if g["nnodes"] > 1 and product % g["nnodes"] == 0:
            product //= g["nnodes"]
        npus = int(inst.get("npus") or 0)
        if npus and product != npus:
            out.append({"id": "TOPO-PRODUCT", "index": i, "inst": inst.get("name"),
                        "msg": "%s: 乘积 %d ≠ NPU %d" % (inst.get("name"), product, npus),
                        "repairable": True})
        if g["pp"] > 1 and g["pcp"] > 1 and g["nnodes"] <= 1:
            out.append({"id": "PP-PCP", "index": i, "inst": inst.get("name"),
                        "msg": "%s: PP=%d 与 PCP=%d 互斥" % (inst.get("name"), g["pp"], g["pcp"]),
                        "repairable": True})
    p = {str(i.get("host") or "") for i in live if i.get("role") == "prefill"}
    d = {str(i.get("host") or "") for i in live if i.get("role") == "decode"}
    if p & d:
        out.append({"id": "HOSTS-DISJOINT", "msg": "P/D 主机重叠: %s" % ", ".join(sorted(p & d)),
                    "repairable": False})
    seen: Dict[Tuple[str, Any], str] = {}
    for inst in live:
        key = (str(inst.get("host") or ""), inst.get("port"))
        if key in seen and seen[key] != inst.get("name"):
            out.append({"id": "PORT-DUP", "inst": inst.get("name"),
                        "msg": "%s 与 %s 端口 %s 重复" % (seen[key], inst.get("name"), key[1]),
                        "repairable": True})
        seen[key] = str(inst.get("name"))
    backend = (plan.get("kv_backend") or {}).get("type")
    if backend == "memcache":
        for inst in live:
            want = "0" if inst.get("role") in ("prefill", "single") else "1"
            if str(inst.get("engine_id")) != want:
                out.append({"id": "ENGINE-ID", "inst": inst.get("name"),
                            "msg": "%s: engine_id=%s，应为 %s" % (inst.get("name"), inst.get("engine_id"), want),
                            "repairable": True})
    for inst in live:
        kvb = inst.get("kv_before")
        if not isinstance(kvb, dict) or not kvb:
            continue
        want = {"prefill": "kv_producer", "decode": "kv_consumer"}.get(inst.get("role"))
        if not want:
            continue
        subs = [kvb] + [c for c in (kvb.get("kv_connector_extra_config") or {}).get("connectors") or []
                        if isinstance(c, dict)]
        if any(c.get("kv_role") and c.get("kv_role") != want for c in subs):
            out.append({"id": "KV-ROLE", "inst": inst.get("name"),
                        "msg": "%s: kv_role 应为 %s" % (inst.get("name"), want), "repairable": True})
    # 节点覆盖：模板少台数 → 复制（M-NODES）；模板多台数 → 裁剪（NODES-TRIM）
    plat = plan.get("platform") or {}
    if (plat.get("shape") or "colocated") == "pd":
        pd = plat.get("pd_nodes") or {}
        side_map = (("prefill", [str(h) for h in (pd.get("p") or [])]),
                    ("decode", [str(h) for h in (pd.get("d") or [])]))
    else:
        side_map = (("single", [str(h) for h in plat.get("hosts") or []]),)
    for role, hosts in side_map:
        live_role = [i for i in live if i.get("role") == role]
        live_hosts = {str(i.get("host") or "") for i in live_role}
        missing = [h for h in hosts if h not in live_hosts]
        if missing:
            out.append({"id": "NODES-COVERAGE", "role": role, "hosts": missing,
                        "msg": "%s 侧缺 %d 台实例" % (role, len(missing)), "repairable": True})
        if len(live_role) > len(hosts):
            out.append({"id": "NODES-TRIM", "role": role, "excess": len(live_role) - len(hosts),
                        "msg": "%s 侧实例 %d > 用户台数 %d" % (role, len(live_role), len(hosts)),
                        "repairable": True})
    kv = plan.get("kv_backend") or {}
    nodes = int((plan.get("platform") or {}).get("nodes") or 1)
    if int(kv.get("total_dram_gib") or 0) != int(kv.get("per_node_dram_gib") or 0) * nodes:
        out.append({"id": "POOL-CAPACITY", "msg": "池容量与每台×台数不一致", "repairable": True})
    if int(kv.get("level") or 2) == 3 and int(((plan.get("infra") or {}).get("ssd") or {}).get("disks_per_server") or 0) == 0:
        out.append({"id": "LEVEL3-SSD", "msg": "level=3 但没有 SSD", "repairable": False})
    return out


# ------------------------------------------------------------------ repairs
def _repair_one(plan: Dict[str, Any], issue: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    iid = issue["id"]
    inst = issue.get("inst")
    if iid in ("TOPO-PRODUCT", "PP-PCP"):
        idx = issue["index"]
        inst_obj = plan["instances"][idx]
        g = _geo(inst_obj)
        side = "P" if inst_obj.get("role") == "prefill" else ("D" if inst_obj.get("role") == "decode" else "S")
        sol = solve_topology(int(inst_obj.get("npus") or 0), side, g, _layers(plan))
        if sol is None:
            return None
        before = dict(g)
        _write_geo(plan, idx, inst_obj, *sol, origin="rule:REPAIR-TOPO")
        return {"id": iid, "inst": inst, "before": before,
                "after": {"tp": sol[0], "dp": sol[1], "pp": sol[2], "pcp": sol[3]}}
    if iid == "NODES-TRIM":
        role = issue["role"]
        hosts = _side_hosts(plan, role)
        live_role = [i for i in _live(plan) if i.get("role") == role]
        keep, seen, drop = [], set(), []
        for inst in live_role:
            h = str(inst.get("host") or "")
            if len(keep) < len(hosts) and h not in seen:
                keep.append(inst)
                seen.add(h)
            else:
                drop.append(inst)
        if not drop:
            return None
        drop_ids = {id(i) for i in drop}
        plan["instances"] = [i for i in plan["instances"] if id(i) not in drop_ids]
        local = _flag(keep[0].get("argv") or [], "--data-parallel-size-local") if keep else None
        if local:
            total = int(local) * len(hosts)
            for inst in keep:
                if _flag(inst.get("argv") or [], "--data-parallel-size") is not None:
                    inst["argv"] = _set_flag(list(inst.get("argv") or []),
                                             "--data-parallel-size", str(total))
        plan["gates"] = [g for g in plan.get("gates") or [] if g.get("id") != "TOPO-NODES"]
        return {"id": iid, "role": role, "after": "trimmed %d" % len(drop)}
    if iid == "NODES-COVERAGE":
        role = issue["role"]
        live_role = [i for i in _live(plan) if i.get("role") == role]
        if not live_role:
            return None
        base = live_role[0]
        hosts = [str(h) for h in (plan.get("platform") or {}).get("hosts") or []]
        pd = (plan.get("platform") or {}).get("pd_nodes") or {}
        if role == "prefill":
            side_hosts = [str(h) for h in (pd.get("p") or [])]
        elif role == "decode":
            side_hosts = [str(h) for h in (pd.get("d") or [])]
        else:
            side_hosts = hosts
        backend = (plan.get("kv_backend") or {}).get("type")
        max_eid = max([int(i["engine_id"]) for i in plan["instances"]
                       if str(i.get("engine_id") or "").isdigit()] or [-1])
        max_grp = max([int(i.get("engine_group") if i.get("engine_group") is not None else -1)
                       for i in plan["instances"]] or [-1])
        added = []
        for host in issue["hosts"]:
            clone = copy.deepcopy(base)
            node = hosts.index(host) if host in hosts else len(plan["instances"])
            idx = len(plan["instances"])
            clone["host"] = host
            clone["node"] = node
            clone["name"] = "%s%d" % (role[0], sum(1 for i in plan["instances"] if i.get("role") == role))
            clone["port"] = int(base.get("port") or 8000) + len(added)
            argv = list(clone.get("argv") or [])
            if backend == "memcache":
                clone["engine_id"] = "0" if role in ("prefill", "single") else "1"
            else:
                # 多机单引擎/外部 LB 组：同一引擎共用 engine_id；独立实例才新开
                same_engine = (_flag(argv, "--nnodes") not in (None, "1")
                               or _flag(argv, "--data-parallel-rank") is not None)
                if same_engine:
                    clone["engine_id"] = base.get("engine_id")
                    clone["engine_group"] = base.get("engine_group")
                else:
                    max_eid += 1
                    max_grp += 1
                    clone["engine_id"] = str(max_eid)
                    clone["engine_group"] = max_grp
            side_index = side_hosts.index(host) if host in side_hosts else node
            local = _flag(argv, "--data-parallel-size-local")
            if local:
                # 多节点 DP：起始 rank = 侧内节点序号 × 每节点份数（base 可能没有该 flag）
                start = side_index * int(local)
                argv = _set_flag(argv, "--data-parallel-start-rank", str(start) if start else None)
            elif _flag(argv, "--node-rank") is not None:
                argv = _set_flag(argv, "--node-rank", str(side_index))
            clone["argv"] = argv
            plan["instances"].append(clone)
            for key, _, _ in origins.iter_instance_params({"instances": [clone]}):
                origins.set_origin(plan, key.replace("instances.0.", "instances.%d." % idx),
                                   "rule:REPAIR-NODES")
            added.append(host)
        # 全局 DP 总数随节点数更新（local × 侧内节点数）
        local = _flag(base.get("argv") or [], "--data-parallel-size-local")
        if local and side_hosts:
            total = int(local) * len(side_hosts)
            for inst_obj in [i for i in _live(plan) if i.get("role") == role]:
                if _flag(inst_obj.get("argv") or [], "--data-parallel-size") is not None:
                    inst_obj["argv"] = _set_flag(list(inst_obj.get("argv") or []),
                                                 "--data-parallel-size", str(total))
        drop = set(added)
        plan["instances"] = [i for i in plan["instances"]
                             if not (i.get("role") == "capacity-only" and str(i.get("host")) in drop)]
        # 已把这些主机补成 live 实例，之前“只作为容量节点”的提示不再成立
        plan["gates"] = [g for g in plan.get("gates") or [] if g.get("id") != "EXTRA-NODES"]
        return {"id": iid, "role": role, "after": added}
    if iid == "PORT-DUP":
        used = set()
        for idx, inst_obj in enumerate(plan.get("instances") or []):
            if inst_obj.get("role") == "capacity-only":
                continue
            port = int(inst_obj.get("port") or 8000)
            while (str(inst_obj.get("host") or ""), port) in used:
                port += 1
            if port != inst_obj.get("port"):
                inst_obj["port"] = port
                inst_obj["argv"] = _set_flag(list(inst_obj.get("argv") or []), "--port", str(port))
                origins.set_instance_origin(plan, idx, "argv", "--port", "rule:REPAIR-PORT")
            used.add((str(inst_obj.get("host") or ""), port))
        return {"id": iid, "inst": inst, "after": "ports reassigned"}
    if iid == "ENGINE-ID":
        for inst_obj in _live(plan):
            inst_obj["engine_id"] = "0" if inst_obj.get("role") in ("prefill", "single") else "1"
        return {"id": iid, "inst": inst, "after": "engine_id reassigned"}
    if iid == "KV-ROLE":
        for inst_obj in _live(plan):
            kvb = inst_obj.get("kv_before")
            if not isinstance(kvb, dict) or not kvb:
                continue
            want = {"prefill": "kv_producer", "decode": "kv_consumer"}.get(inst_obj.get("role"))
            if not want:
                continue
            subs = [kvb] + [c for c in (kvb.get("kv_connector_extra_config") or {}).get("connectors") or []
                            if isinstance(c, dict)]
            for c in subs:
                if c.get("kv_role"):
                    c["kv_role"] = want
        return {"id": iid, "inst": inst, "after": "kv_role reassigned"}
    if iid == "POOL-CAPACITY":
        kv = plan["kv_backend"]
        nodes = int((plan.get("platform") or {}).get("nodes") or 1)
        kv["total_dram_gib"] = int(kv.get("per_node_dram_gib") or 0) * nodes
        return {"id": iid, "after": kv["total_dram_gib"]}
    return None


def _state_hash(plan: Dict[str, Any]) -> str:
    blob = {
        "instances": [{"argv": i.get("argv"), "env": i.get("env"), "topology": i.get("topology"),
                       "npus": i.get("npus"), "port": i.get("port"), "engine_id": i.get("engine_id"),
                       "kv_before": i.get("kv_before")} for i in plan.get("instances") or []],
        "kv": plan.get("kv_backend"),
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def run(plan: Dict[str, Any], max_iter: Optional[int] = None) -> Dict[str, Any]:
    max_iter = int(max_iter or os.environ.get("KVN_MAX_REPAIR") or MAX_REPAIR_DEFAULT)
    log: List[Dict[str, Any]] = []
    # 已有 BLOCK（TOPO-NODES / RULE-CONFLICT / LEVEL3-SSD 等）时不做“局部美化”：
    # 保留原始拦截证据。模板路径的台数不匹配不产生 TOPO-NODES，由 NODES-TRIM/COVERAGE 处理。
    if any(g.get("level") == "BLOCK" for g in plan.get("gates") or []):
        plan.setdefault("metadata", {})["repair_log"] = []
        return {"status": "BLOCKED", "iterations": 0, "log": []}
    seen = set()
    for it in range(1, max_iter + 1):
        issues = structural_issues(plan)
        if not issues:
            plan.setdefault("metadata", {})["repair_log"] = log
            if log:
                contract.add_gate(plan, "REPAIR", "PASS",
                                  "修复环完成：%d 轮，修复 %d 处" % (it - 1, len(log)), "repair")
            return {"status": "PASS", "iterations": it - 1, "log": log}
        h = _state_hash(plan)
        if h in seen:
            plan.setdefault("metadata", {})["repair_log"] = log
            contract.add_gate(plan, "REPAIR-CYCLE", "BLOCK", "修复环出现循环状态，停止", "repair")
            return {"status": "CYCLE", "iterations": it - 1, "log": log}
        seen.add(h)
        unrepairable = [i for i in issues if not i.get("repairable")]
        if unrepairable:
            plan.setdefault("metadata", {})["repair_log"] = log
            contract.add_gate(plan, "REPAIR-UNREPAIRABLE", "BLOCK",
                              "不可自动修复：" + "；".join(i["msg"] for i in unrepairable), "repair")
            return {"status": "UNREPAIRABLE", "iterations": it - 1, "log": log}
        n_before = len(issues)
        for issue in issues:
            entry = _repair_one(plan, issue)
            if entry:
                entry["iteration"] = it
                log.append(entry)
        n_after = len(structural_issues(plan))
        if n_after >= n_before:
            plan.setdefault("metadata", {})["repair_log"] = log
            contract.add_gate(plan, "REPAIR-STALLED", "BLOCK",
                              "修复环未取得进展（%d → %d），停止" % (n_before, n_after), "repair")
            return {"status": "STALLED", "iterations": it, "log": log}
    plan.setdefault("metadata", {})["repair_log"] = log
    contract.add_gate(plan, "REPAIR-MAX", "RISK",
                      "修复环达到最大轮次 %d，仍有问题未消除" % max_iter, "repair")
    return {"status": "MAX_ITER", "iterations": max_iter, "log": log}
