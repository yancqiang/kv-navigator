# -*- coding: utf-8 -*-
"""拓扑 / 并行 / 模型 / 量化 / 图 / 投机 / 长度类旧审计规则的可执行检查（T01 起）。

来源：`rules/legacy/mutex.yaml` 中 status=pending_review、category!=pool 的条目。
每条 T 规则只做“plan 上可判定”的检查，证据见 `audit/agent_topo_mapping.yaml`：

- 硬约束（乘积 / 整除 / 互斥 / 拓扑一致性）报 BLOCK；
- 需要模型事实（层数 / KV 头数 / 专家数 / 上限）但 model_facts 未知的，记入 skipped，不猜；
- 官方 recipe 原样（`metadata.topology_modified` 为空且无用户调优）时，BLOCK 一律降为 RISK，
  只提示不拦截（`ok` 只统计 BLOCK）。

入口：`audit(plan) -> {"ok", "findings": [{rule, level, msg, inst}], "by_rule", "skipped"}`。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml

from .. import param_meta

# ------------------------------------------------------------------ 规则元数据
# 旧规则 → T 编号（实现）；未列出的候选旧规则在 mapping 里以 skip+reason 记录。
LEGACY_TO_RULE: Dict[str, str] = {
    "PD03": "T01",  # 两侧 prefill/decode 拓扑声明完整且逐项相等
    "PD11": "T02",  # 同引擎 block_size / 交错粒度一致
    "MX19": "T03",  # 按层传输时 PCP、DCP 至多一个 > 1
    "MX12": "T04",  # HiSparse 拒绝 DCP>1；Pull 要求 D PCP=1
    "MX18": "T05",  # layerwise DCP 不支持 prefix_match_unit
    "RQ24": "T06",  # PP 层分片数量 = pp_size 且覆盖模型全部层
    "RQ23": "T07",  # put_step = tp//num_kv_heads（MLA 取 tp）>= DCP
    "C24": "T08",   # num_experts % EP == 0
    "C03": "T09",   # 主精度与索引精度同档
    "C41": "T10",   # --use-replayssm 需开启投机
    "C07": "T11",   # 交错粒度 ∈ {block, 2*block}
    "MX08": "T12",  # D 侧 save_decode_cache 与 layerwise 互斥
    "MX34": "T13",  # 连接器需在该引擎版本已注册
    "C15": "T14",   # 连接器设置 → kv_role 合法
    "C45": "T15",   # P producer / D consumer
    "PD02": "T16",  # 同引擎 engine_id 一致、P/D 不同
    "C18": "T17",   # 查不到实现的键名不得出现
    "RQ31": "T18",  # 跨节点 master 不得为 127.0.0.1
    "PD13": "T19",  # Layerwise HiSparse Push：两端 TP 相等、PP=PCP=DCP=1
}

RULE_TITLE: Dict[str, str] = {
    "T01": "两侧 prefill/decode 拓扑声明完整且逐项相等",
    "T02": "同一引擎 block_size / cp 交错粒度一致",
    "T03": "按层传输时 PCP、DCP 至多一个大于 1",
    "T04": "HiSparse 拒绝 DCP>1；HiSparse Pull 要求 D PCP=1",
    "T05": "layerwise DCP 不支持 prefix_match_unit",
    "T06": "PP 层分片数量等于 pp_size 且覆盖模型全部层",
    "T07": "put_step = tp//num_kv_heads（MLA 取 tp）不小于 DCP",
    "T08": "专家数可被 EP（=TP）整除",
    "T09": "主精度与索引精度同档",
    "T10": "开启 --use-replayssm 必须同时开启投机",
    "T11": "交错粒度是块大小的 1 倍或 2 倍",
    "T12": "D 侧 save_decode_cache 不支持 layerwise 传输",
    "T13": "连接器名必须是该引擎版本已注册的",
    "T14": "连接器设置时 kv_role 必须合法",
    "T15": "P 侧 kv_producer、D 侧 kv_consumer",
    "T16": "同一引擎 engine_id 一致，P 组与 D 组取不同值",
    "T17": "查不到实现的键名不得出现",
    "T18": "跨节点 master 地址不得为 127.0.0.1",
    "T19": "Layerwise HiSparse Push 要求两端 TP 相等、PP=PCP=DCP=1",
}

RULE_LEVEL: Dict[str, str] = {
    "T01": "BLOCK", "T02": "BLOCK", "T03": "BLOCK", "T04": "BLOCK", "T05": "BLOCK",
    "T06": "BLOCK", "T07": "BLOCK", "T08": "BLOCK", "T09": "RISK", "T10": "RISK",
    "T11": "RISK", "T12": "BLOCK", "T13": "BLOCK", "T14": "RISK", "T15": "RISK",
    "T16": "BLOCK", "T17": "RISK", "T18": "BLOCK", "T19": "BLOCK",
}

LEGAL_KV_ROLES = ("kv_producer", "kv_consumer", "kv_both")
STORE_CONNECTORS = ("AscendStoreConnector", "AscendMemConnector")
# C18：实现里查不到、不得使用的键名
FORBIDDEN_KEYS = ("promotion_on_hit", "max_concurrency", "offload_cap_ratio")
# 主精度 / 索引精度“档”（与 planner._DTYPE_TIERS 同口径；档位定义不明确，故只提示）
DTYPE_TIERS = (
    ("bfloat16", "bf16", "auto", "float16", "fp16"),
    ("int8", "uint8"),
    ("fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "hif8"),
)
# ------------------------------------------------------------------ 小工具
def _finding(rule: str, level: str, msg: str, inst: str = "") -> Dict[str, str]:
    return {"rule": rule, "level": level, "msg": msg, "inst": inst}


def _truthy(value: Any) -> bool:
    return value in (True, 1, "true", "True", "1")


def _argv_flag(argv: List[str], name: str) -> Optional[str]:
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


def _flag_int(argv: List[str], name: str, default: Optional[int] = None) -> Optional[int]:
    value = _argv_flag(argv, name)
    if value is None:
        return default
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _json_arg(argv: List[str], name: str) -> Any:
    value = _argv_flag(argv, name)
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _walk_leaves(obj: Any, prefix: str, acc: Dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _walk_leaves(value, f"{prefix}{key}.", acc)
    elif isinstance(obj, list):
        for n, value in enumerate(obj):
            _walk_leaves(value, f"{prefix}{n}.", acc)
    else:
        acc[prefix[:-1]] = obj


def _leaf_keys(obj: Any) -> Set[str]:
    acc: Dict[str, Any] = {}
    _walk_leaves(obj, "", acc)
    return {k.rsplit(".", 1)[-1] for k in acc}


def _geo(inst: Dict[str, Any]) -> Dict[str, int]:
    """一个进程的并行度：优先 topology，缺失时回退启动命令。"""
    topo = inst.get("topology") or {}
    argv = inst.get("argv") or []

    def pick(key: str, flag: str) -> int:
        value = topo.get(key)
        if value is None:
            value = _flag_int(argv, flag, None)
        try:
            return int(value) if value is not None else 1
        except (TypeError, ValueError):
            return 1

    return {
        "tp": pick("tp", "--tensor-parallel-size"),
        "dp": pick("dp", "--data-parallel-size"),
        "pp": pick("pp", "--pipeline-parallel-size"),
        "pcp": pick("pcp", "--prefill-context-parallel-size"),
        "dcp": pick("dcp", "--decode-context-parallel-size"),
    }


def _instances(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [i for i in (plan.get("instances") or []) if i.get("role") != "capacity-only"]


def _kv(inst: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """实例的 --kv-transfer-config（JSON），没有则 None。"""
    obj = _json_arg(inst.get("argv") or [], "--kv-transfer-config")
    return obj if isinstance(obj, dict) else None


def _subs(kv: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not kv:
        return []
    raw = (kv.get("kv_connector_extra_config") or {}).get("connectors") or []
    return [c for c in raw if isinstance(c, dict)]


def _conn_names(kv: Optional[Dict[str, Any]]) -> List[str]:
    if not kv:
        return []
    names = []
    top = kv.get("kv_connector")
    if top and top != "MultiConnector":      # MultiConnector 是包装器，子连接器逐个检查
        names.append(str(top))
    names.extend(str(c.get("kv_connector")) for c in _subs(kv) if c.get("kv_connector"))
    return names


def _mooncake_decl(kv: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """P2P 声明（prefill / decode）：取 MultiConnector 内或顶层的 Mooncake* 连接器。

    连接器存在但完全没有 extra_config 时返回 None（视为“未写声明”，不当作不完整）。
    """
    if not kv:
        return None
    holders = _subs(kv) or [kv]
    for c in holders:
        if str(c.get("kv_connector") or "").startswith("Mooncake"):
            extra = c.get("kv_connector_extra_config")
            return extra if isinstance(extra, dict) and extra else None
    return None


def _store_extras(plan: Dict[str, Any], inst: Dict[str, Any]) -> List[Dict[str, Any]]:
    """一个实例上所有 store 连接器的 extra_config；无 --kv-transfer-config 时回退 plan 注入值。"""
    kv = _kv(inst)
    if kv:
        out: List[Dict[str, Any]] = []
        if str(kv.get("kv_connector") or "") in STORE_CONNECTORS:
            out.append(kv.get("kv_connector_extra_config") or {})
        for c in _subs(kv):
            if str(c.get("kv_connector") or "") in STORE_CONNECTORS:
                out.append(c.get("kv_connector_extra_config") or {})
        return out
    conn = plan.get("kv_backend", {}).get("connector") or {}
    role = inst.get("role")
    sides = ("p", "d") if role == "single" else (("d",) if role == "decode" else ("p",))
    return [(conn.get(s) or {}).get("kv_connector_extra_config") or {} for s in sides if conn.get(s)]


def _is_layerwise(plan: Dict[str, Any], inst: Dict[str, Any]) -> bool:
    kv = _kv(inst)
    if kv:
        for c in [kv] + _subs(kv):
            if _truthy((c.get("kv_connector_extra_config") or {}).get("use_layerwise")):
                return True
        return False
    return any(_truthy(ex.get("use_layerwise")) for ex in _store_extras(plan, inst))


def _has_hisparse(inst: Dict[str, Any]) -> bool:
    kv = _kv(inst)
    return any(str(c.get("kv_connector") or "") == "HiSparseConnector" for c in _subs(kv))


def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _facts_for(plan: Dict[str, Any]) -> Dict[str, Any]:
    """按模型名匹配 model_facts；最长键优先，避免 Kimi-K3 命中 Kimi-K3.1-Pro。"""
    try:
        models = (param_meta.load_model_facts().get("models") or {})
    except Exception:  # noqa: BLE001 - 事实表坏了不拖垮审计
        return {}
    name = _norm((plan.get("model") or {}).get("name"))
    hits = [(len(_norm(k)), v) for k, v in models.items() if _norm(k) and _norm(k) in name]
    return max(hits, key=lambda x: x[0])[1] if hits else {}


def _engine_version(plan: Dict[str, Any]) -> str:
    return str((plan.get("model") or {}).get("engine_version") or "")


def _official_as_is(plan: Dict[str, Any]) -> bool:
    meta = plan.get("metadata") or {}
    diff = plan.get("diff") or {}
    return not meta.get("topology_modified") and not (diff.get("user") or [])


def _connector_registry() -> Dict[str, Set[str]]:
    path = Path(__file__).resolve().parents[1] / "data" / "connector_registry.yaml"
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[str, Set[str]] = {}
    for version, names in (doc.get("versions") or {}).items():
        out[str(version)] = {str(n) for n in (names or [])}
    return out


def _dtype_tier(value: Any) -> Optional[int]:
    low = str(value).lower()
    for idx, values in enumerate(DTYPE_TIERS):
        if low in values:
            return idx
    return None


def _sides(plan: Dict[str, Any], role: str) -> List[Dict[str, Any]]:
    return [i for i in _instances(plan) if i.get("role") == role]


# ------------------------------------------------------------------ 各条规则
def _t01_decl_equal(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """PD03：两侧都写完整的 prefill 与 decode 拓扑声明，且逐项相等。

    两侧都没写声明（如 memcache 孪生 recipe 的 P2P 子连接器）时跳过，不算不完整。
    """
    full: List[tuple] = []
    partial: List[str] = []
    missing: List[str] = []
    for inst in _instances(plan):
        kv = _kv(inst)
        if not kv:
            continue
        name = str(inst.get("name") or "")
        decl = _mooncake_decl(kv)
        has_p = isinstance((decl or {}).get("prefill"), dict)
        has_d = isinstance((decl or {}).get("decode"), dict)
        if has_p and has_d:
            full.append((name, decl))
        elif has_p or has_d:
            partial.append(name)
        else:
            missing.append(name)
    if partial:
        return [_finding("T01", "BLOCK",
                         "拓扑声明只写了一半（prefill/decode 缺一项，PD03）：%s" % ", ".join(partial),
                         partial[0])]
    if not full:
        skipped["T01"] = "无 Mooncake prefill/decode 拓扑声明（两侧均未写）"
        return []
    if missing:
        return [_finding("T01", "BLOCK",
                         "P/D 拓扑声明部分缺失（PD03）：%s 未写声明" % ", ".join(missing),
                         missing[0])]
    values = {json.dumps([decl.get("prefill"), decl.get("decode")], sort_keys=True) for _, decl in full}
    if len(values) > 1:
        return [_finding("T01", "BLOCK",
                         "P/D 两侧 prefill/decode 拓扑声明不一致（PD03）：%s"
                         % ", ".join(name for name, _ in full), full[0][0])]
    return []


def _t02_block_size(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """PD11：block_size 全引擎一致；cp 交错粒度在 P 组 / D 组各自一致。

    交错粒度是每侧引擎自己的布局，P 与 D 可以不同（官方 Kimi-K3.1-Pro A5：P=128、D=512）。
    """
    out: List[Dict[str, str]] = []
    for flag, label, per_role in (("--block-size", "block_size", False),
                                  ("--cp-kv-cache-interleave-size", "cp_kv_cache_interleave_size", True)):
        groups: Dict[str, List[tuple]] = {}
        for inst in _instances(plan):
            value = _flag_int(inst.get("argv") or [], flag, None)
            if value is None:
                continue
            key = str(inst.get("role")) if per_role else "all"
            groups.setdefault(key, []).append((str(inst.get("name") or ""), value))
        for values in groups.values():
            if len(values) < 2 or len({v for _, v in values}) == 1:
                continue
            out.append(_finding("T02", "BLOCK",
                                "同一引擎各 rank 的 %s 不一致（PD11）：%s"
                                % (label, ", ".join("%s=%s" % (n, v) for n, v in values)), values[0][0]))
    if not out:
        skipped.setdefault("T02", "可核的 block_size/交错粒度不足 2 个实例")
    return out


def _t03_layerwise_cp(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """MX19：block-key layerwise 只支持 PCP 或 DCP 之一，不可同时 > 1。"""
    out = []
    any_lw = False
    for inst in _instances(plan):
        if not _is_layerwise(plan, inst):
            continue
        any_lw = True
        g = _geo(inst)
        if g["pcp"] > 1 and g["dcp"] > 1:
            out.append(_finding("T03", "BLOCK",
                                "按层传输时 PCP=%d 与 DCP=%d 同时大于 1（MX19）" % (g["pcp"], g["dcp"]),
                                str(inst.get("name") or "")))
    if not any_lw:
        skipped["T03"] = "无按层传输（use_layerwise）实例"
    return out


def _t04_hisparse_cp(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """MX12：HiSparse 显式拒绝 DCP>1；HiSparse Pull 还要求 D PCP=1。"""
    out = []
    any_hisp = False
    for inst in _instances(plan):
        if not _has_hisparse(inst):
            continue
        any_hisp = True
        g = _geo(inst)
        if g["dcp"] > 1:
            out.append(_finding("T04", "BLOCK", "HiSparse 下 DCP=%d 必须为 1（MX12）" % g["dcp"],
                                str(inst.get("name") or "")))
        if inst.get("role") == "decode" and g["pcp"] > 1:
            out.append(_finding("T04", "BLOCK", "HiSparse Pull 要求 D 侧 PCP=1（现为 %d，MX12）" % g["pcp"],
                                str(inst.get("name") or "")))
    if not any_hisp:
        skipped["T04"] = "无 HiSparseConnector 实例"
    return out


def _t05_layerwise_prefix_unit(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """MX18：layerwise DCP 不支持 prefix_match_unit。"""
    out = []
    any_lw = False
    for inst in _instances(plan):
        if not _is_layerwise(plan, inst):
            continue
        any_lw = True
        g = _geo(inst)
        argv = inst.get("argv") or []
        has_unit = any("prefix_match_unit" in a or "prefix-match-unit" in a for a in argv)
        if not has_unit:
            for flag in ("--additional-config", "--kv-transfer-config"):
                obj = _json_arg(argv, flag)
                if obj is not None and "prefix_match_unit" in _leaf_keys(obj):
                    has_unit = True
        if g["dcp"] > 1 and has_unit:
            out.append(_finding("T05", "BLOCK",
                                "按层传输且 DCP=%d 时不支持 prefix_match_unit（MX18）" % g["dcp"],
                                str(inst.get("name") or "")))
    if not any_lw:
        skipped["T05"] = "无按层传输（use_layerwise）实例"
    return out


def _t06_pp_partition(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """RQ24：PP 层分片数量 = pp_size，总和 = 模型层数，且每段非空。"""
    facts = _facts_for(plan)
    layers = facts.get("num_hidden_layers")
    if not layers:
        skipped["T06"] = "模型层数未知（model_facts 无 num_hidden_layers）"
        return []
    out = []
    checked = False
    for inst in _instances(plan):
        role = inst.get("role")
        if role not in ("prefill", "decode"):
            continue
        decl = _mooncake_decl(_kv(inst)) or {}
        # 分片声明只描述本侧：P 侧看 prefill，D 侧看 decode
        side = decl.get(role) if isinstance(decl.get(role), dict) else {}
        raw = side.get("pp_layer_partition") or decl.get("pp_layer_partition")
        if not raw:
            continue
        checked = True
        parts = [int(x) for x in str(raw).replace(" ", "").split(",") if x.strip().isdigit()]
        g = _geo(inst)
        if len(parts) != g["pp"] or any(p <= 0 for p in parts) or sum(parts) != int(layers):
            out.append(_finding("T06", "BLOCK",
                                "PP 层分片 %r 未覆盖模型 %d 层或数量不等于 pp_size=%d（RQ24）"
                                % (raw, int(layers), g["pp"]), str(inst.get("name") or "")))
    if not checked:
        skipped["T06"] = "无显式 pp_layer_partition"
    return out


def _t07_put_step(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """RQ23：put_step = tp//num_kv_heads（MLA 取 tp），必须不小于 DCP。"""
    facts = _facts_for(plan)
    kv_heads = facts.get("num_kv_heads")
    is_mla = facts.get("is_mla")
    if kv_heads is None and is_mla is None:
        skipped["T07"] = "KV 头数 / 是否 MLA 未知（model_facts）"
        return []
    out = []
    for inst in _instances(plan):
        g = _geo(inst)
        if g["dcp"] <= 1:
            continue
        tp = g["tp"]
        if is_mla:
            put_step = tp
        else:
            put_step = tp // max(1, int(kv_heads or 1))
        if put_step < g["dcp"]:
            out.append(_finding("T07", "BLOCK",
                                "put_step=%d 小于 DCP=%d（RQ23）" % (put_step, g["dcp"]),
                                str(inst.get("name") or "")))
    return out


def _t08_expert_divisible(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C24：num_experts 可被 EP（=TP）整除。"""
    facts = _facts_for(plan)
    experts = facts.get("num_experts")
    if not experts:
        skipped["T08"] = "专家数未知（model_facts 无 num_experts）"
        return []
    out = []
    for inst in _instances(plan):
        argv = inst.get("argv") or []
        if "--enable-expert-parallel" not in argv:
            continue
        ep = _geo(inst)["tp"]
        if ep > 0 and int(experts) % ep != 0:
            out.append(_finding("T08", "BLOCK",
                                "num_experts=%d 不能被 EP(TP)=%d 整除（C24）" % (int(experts), ep),
                                str(inst.get("name") or "")))
    return out


def _t09_dtype_tier(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C03：主精度与索引精度同档（auto/未写时跳过；档位定义不明确，只提示）。"""
    out = []
    seen = False
    for inst in _instances(plan):
        argv = inst.get("argv") or []
        kvd = _argv_flag(argv, "--kv-cache-dtype")
        if not kvd or str(kvd).lower() == "auto":
            continue
        idx = None
        cfg = _json_arg(argv, "--attention-config")
        if isinstance(cfg, dict):
            idx = cfg.get("indexer_kv_dtype")
        if idx is None:
            idx = _argv_flag(argv, "--attention_config.indexer_kv_dtype")
        if not idx:
            continue
        seen = True
        t1, t2 = _dtype_tier(kvd), _dtype_tier(idx)
        if t1 is not None and t2 is not None and t1 != t2:
            out.append(_finding("T09", "RISK",
                                "主精度 %s 与索引精度 %s 不属于同一档（C03）" % (kvd, idx),
                                str(inst.get("name") or "")))
    if not seen:
        skipped["T09"] = "无显式 kv-cache-dtype + indexer_kv_dtype 组合"
    return out


def _t10_replayssm(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C41：--use-replayssm 开启时必须有投机配置。"""
    out = []
    seen = False
    for inst in _instances(plan):
        argv = inst.get("argv") or []
        if "--use-replayssm" not in argv:
            continue
        seen = True
        if "--speculative-config" not in argv:
            out.append(_finding("T10", "RISK", "开启 --use-replayssm 但没有投机配置（C41）",
                                str(inst.get("name") or "")))
    if not seen:
        skipped["T10"] = "未使用 --use-replayssm"
    return out


def _t11_interleave(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C07：cp_kv_cache_interleave_size ∈ {block_size, 2*block_size}。

    该口径按 2 的幂块大小成立（vLLM 默认 128/256）。官方 Kimi-K3.1-Pro A5 用
    block=1536、interleave=128/512（非 2 的幂块），超出规则证据范围，跳过不猜。
    """
    out = []
    seen = False
    for inst in _instances(plan):
        argv = inst.get("argv") or []
        block = _flag_int(argv, "--block-size", None)
        inter = _flag_int(argv, "--cp-kv-cache-interleave-size", None)
        if block is None or inter is None or block <= 0:
            continue
        if block & (block - 1):          # 非 2 的幂：C07 口径不适用
            continue
        seen = True
        if inter not in (block, 2 * block):
            out.append(_finding("T11", "RISK",
                                "交错粒度 %d 不是块大小 %d 的 1 倍或 2 倍（C07）" % (inter, block),
                                str(inst.get("name") or "")))
    if not seen:
        skipped["T11"] = "无可核的 2 的幂块大小 + 交错粒度组合"
    return out


def _t12_save_decode_layerwise(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """MX08：D 侧 save_decode_cache 不支持 layerwise（除非同时 consumer_is_to_put）。"""
    out = []
    seen = False
    for inst in _instances(plan):
        if inst.get("role") not in ("decode", "single"):
            continue
        for ex in _store_extras(plan, inst):
            if not _truthy(ex.get("save_decode_cache")):
                continue
            seen = True
            if _truthy(ex.get("use_layerwise")) and not _truthy(ex.get("consumer_is_to_put")):
                out.append(_finding("T12", "BLOCK",
                                    "D 侧 save_decode_cache 与 layerwise 传输同时开启（MX08）",
                                    str(inst.get("name") or "")))
    if not seen:
        skipped["T12"] = "D 侧未开启 save_decode_cache"
    return out


def _t13_connector_registry(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """MX34：连接器名必须是该引擎版本已注册的（版本不在注册表则不拦）。"""
    version = _engine_version(plan)
    registry = _connector_registry()
    if version not in registry:
        skipped["T13"] = "引擎版本 %r 不在连接器注册表" % version
        return []
    allowed = registry[version]
    out = []
    seen = False
    for inst in _instances(plan):
        kv = _kv(inst)
        if not kv:
            continue
        seen = True
        for name in _conn_names(kv):
            if name not in allowed:
                out.append(_finding("T13", "BLOCK",
                                    "连接器 %s 未在 %s 注册（MX34）" % (name, version),
                                    str(inst.get("name") or "")))
    if not seen:
        skipped["T13"] = "plan 无 --kv-transfer-config（连接器由渲染期注入）"
    return out


def _t14_role_valid(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C15：设置 kv_connector 时 kv_role 必须是 kv_producer/kv_consumer/kv_both。"""
    out = []
    seen = False
    for inst in _instances(plan):
        kv = _kv(inst)
        if not kv:
            continue
        seen = True
        holders = [kv] + _subs(kv)
        for c in holders:
            role = c.get("kv_role")
            if role is not None and str(role) not in LEGAL_KV_ROLES:
                out.append(_finding("T14", "RISK",
                                    "kv_role=%r 不合法（C15）" % role, str(inst.get("name") or "")))
    if not seen:
        skipped["T14"] = "plan 无 --kv-transfer-config"
    return out


def _t15_side_role(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C45：P 侧 kv_producer、D 侧 kv_consumer（kv_both 两边都允许）。"""
    out = []
    seen = False
    for inst in _instances(plan):
        kv = _kv(inst)
        if not kv:
            continue
        role = inst.get("role")
        kv_role = str(kv.get("kv_role") or "")
        if role == "prefill":
            seen = True
            if kv_role not in ("kv_producer", "kv_both"):
                out.append(_finding("T15", "RISK",
                                    "P 侧 kv_role=%r 应为 kv_producer（C45）" % kv_role,
                                    str(inst.get("name") or "")))
        elif role == "decode":
            seen = True
            if kv_role not in ("kv_consumer", "kv_both"):
                out.append(_finding("T15", "RISK",
                                    "D 侧 kv_role=%r 应为 kv_consumer（C45）" % kv_role,
                                    str(inst.get("name") or "")))
    if not seen:
        skipped["T15"] = "无 P/D 分离实例的 --kv-transfer-config"
    return out


def _t16_engine_id(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """PD02：同一引擎（plan 的 engine_group）worker 的 engine_id 一致；P 组与 D 组取不同值。

    多个 P 节点可以是多个独立引擎（如 GLM-5.4 950DT p0/p1 各自 engine_id），
    所以按 engine_group 分组，而不是把所有 prefill 当成一个引擎。
    """
    groups: Dict[str, List[tuple]] = {}
    side_ids: Dict[str, Set[str]] = {"prefill": set(), "decode": set()}
    for inst in _instances(plan):
        kv = _kv(inst)
        if not kv:
            continue
        eid = kv.get("engine_id")
        if eid is None or eid == "":
            continue
        role = inst.get("role")
        group = inst.get("engine_group")
        key = str(group) if group is not None else str(role)
        groups.setdefault(key, []).append((str(inst.get("name") or ""), str(eid)))
        if role in side_ids:
            side_ids[role].add(str(eid))
    if not groups:
        skipped["T16"] = "plan 无显式 engine_id"
        return []
    out = []
    for values in groups.values():
        if len({eid for _, eid in values}) > 1:
            out.append(_finding("T16", "BLOCK",
                                "同一引擎 engine_id 不一致（PD02）：%s"
                                % ", ".join("%s=%s" % (n, e) for n, e in values), values[0][0]))
    overlap = side_ids["prefill"] & side_ids["decode"]
    if overlap:
        out.append(_finding("T16", "BLOCK",
                            "P 组与 D 组 engine_id 相同（PD02）：%s" % ", ".join(sorted(overlap))))
    return out


def _t17_forbidden_keys(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """C18：promotion_on_hit / max_concurrency / offload_cap_ratio 不得出现。"""
    out = []
    seen = False
    for inst in _instances(plan):
        argv = inst.get("argv") or []
        for flag in ("--additional-config", "--kv-transfer-config"):
            obj = _json_arg(argv, flag)
            if obj is None:
                continue
            seen = True
            for key in _leaf_keys(obj) & set(FORBIDDEN_KEYS):
                out.append(_finding("T17", "RISK",
                                    "使用了查不到实现的键 %s（C18）" % key, str(inst.get("name") or "")))
    if not seen:
        skipped["T17"] = "plan 无 additional-config / kv-transfer-config"
    return out


def _t18_master_addr(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """RQ31：跨节点 master 不得用 127.0.0.1（默认不可达）。"""
    master = str((plan.get("kv_backend") or {}).get("master_addr") or "")
    platform = plan.get("platform") or {}
    nodes = int(platform.get("nodes") or 1)
    multi = nodes > 1 or platform.get("shape") == "pd"
    if not master:
        skipped["T18"] = "plan 无 master_addr"
        return []
    if multi and ("127.0.0.1" in master or "localhost" in master):
        return [_finding("T18", "BLOCK",
                         "跨节点 master 地址为 %s，对端不可达（RQ31）" % master)]
    return []


def _t19_hisparse_push(plan: Dict[str, Any], skipped: Dict[str, str]) -> List[Dict[str, str]]:
    """PD13：Layerwise HiSparse Push 要求两端 TP 相等、PP=PCP=DCP=1。"""
    pushes = [i for i in _instances(plan) if i.get("role") == "prefill"
              and _has_hisparse(i) and _is_layerwise(plan, i)]
    if not pushes:
        skipped["T19"] = "无 P 侧 Layerwise HiSparse Push 实例"
        return []
    out = []
    for inst in pushes:
        g = _geo(inst)
        if g["pp"] != 1 or g["pcp"] != 1 or g["dcp"] != 1:
            out.append(_finding("T19", "BLOCK",
                                "Layerwise HiSparse Push 要求 PP=PCP=DCP=1（现为 %d/%d/%d，PD13）"
                                % (g["pp"], g["pcp"], g["dcp"]), str(inst.get("name") or "")))
    p_tp = {_geo(i)["tp"] for i in _sides(plan, "prefill")}
    d_tp = {_geo(i)["tp"] for i in _sides(plan, "decode")}
    if p_tp and d_tp and p_tp != d_tp:
        out.append(_finding("T19", "BLOCK",
                            "Layerwise HiSparse Push 要求两端 TP 相等（P %s / D %s，PD13）"
                            % (sorted(p_tp), sorted(d_tp)), str(pushes[0].get("name") or "")))
    return out


_CHECKS = (
    _t01_decl_equal, _t02_block_size, _t03_layerwise_cp, _t04_hisparse_cp,
    _t05_layerwise_prefix_unit, _t06_pp_partition, _t07_put_step, _t08_expert_divisible,
    _t09_dtype_tier, _t10_replayssm, _t11_interleave, _t12_save_decode_layerwise,
    _t13_connector_registry, _t14_role_valid, _t15_side_role, _t16_engine_id,
    _t17_forbidden_keys, _t18_master_addr, _t19_hisparse_push,
)


def audit(plan: Dict[str, Any]) -> Dict[str, Any]:
    """对 plan 跑拓扑/模型/量化类检查；返回 ok / findings / by_rule / skipped。"""
    skipped_map: Dict[str, str] = {}
    findings: List[Dict[str, str]] = []
    for check in _CHECKS:
        findings.extend(check(plan, skipped_map))

    if _official_as_is(plan):
        for f in findings:
            if f["level"] == "BLOCK":
                f["level"] = "RISK"
                f["msg"] = f["msg"] + "（官方配置原样，只提示不拦截）"

    by_rule: Dict[str, int] = {}
    for f in findings:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    skipped = [{"rule": rule, "reason": reason} for rule, reason in sorted(skipped_map.items())]
    return {
        "ok": not any(f["level"] == "BLOCK" for f in findings),
        "findings": findings,
        "by_rule": by_rule,
        "skipped": skipped,
    }
