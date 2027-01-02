# -*- coding: utf-8 -*-
"""输入 / plan 契约。

原则：必填 ≠ 必问。用户只填他本来就知道的事；其余字段由工具给默认或推导，
plan 里每个值都带 source（user|user-raw|recipe|docs|case|kb|derived|default）。

2026-12-26 性能高级参数内核第一段（00_设计/参数分析/22 号）：
- 新增 tuning（已登记参数的结构化取值）、raw_args（未登记参数的原始命令行）、machine_model、cards_per_node；
- 来源增加 user-raw，排在 user 之后、recipe 之前；
- topology_override、quantization 下线：旧输入带着时不再记为"用户"设置，由 planner 给"未生效"提示。
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from . import origins, param_meta

TOOL_VERSION = "1.0.0"
PLAN_SCHEMA_VERSION = "1.0"

SOURCES = ("user", "user-raw", "recipe", "docs", "case", "kb", "derived", "default")

# 硬件事实：A3 单机 8 物理卡 = 16 逻辑 NPU；"每卡配额"按逻辑 NPU 计。
HARDWARE: Dict[str, Dict[str, Any]] = {
    "A2": {"physical_cards_per_node": 8, "logical_npus_per_node": 8, "default_host_mem_gb": 1024,
           "fabric_env": False, "memcache_protocol": "device_rdma", "hugepages": "2MB"},
    "A3": {"physical_cards_per_node": 8, "logical_npus_per_node": 16, "default_host_mem_gb": 2048,
           "fabric_env": True, "memcache_protocol": "device_sdma", "hugepages": None},
    "A5": {"physical_cards_per_node": 8, "logical_npus_per_node": 8, "default_host_mem_gb": 2048,
           "fabric_env": True, "memcache_protocol": "device_urma", "hugepages": None},
}

SERIES_OF_DIR = {"910b": "A2", "a2": "A2", "910c": "A3", "a3": "A3", "950": "A5", "a5": "A5"}

# 业务场景画像（来自 V4.0 scenes.json；data-prep 产出 kb/scenes.yaml 后以文件为准）。
SCENES: Dict[str, Dict[str, Any]] = {
    "coding": {"name": "AI Coding", "input_len_p90": 6000, "input_len_max": 9000,
               "output_len_p90": 2000, "output_len_max": 2000, "concurrency_normal": 4,
               "concurrency_peak": 4, "opt": "TPOT", "reuse_pct": 60, "max_seq_len": 43000},
    "agent": {"name": "智能体", "input_len_p90": 16000, "input_len_max": 32000,
              "output_len_p90": 1000, "output_len_max": 1000, "concurrency_normal": 8,
              "concurrency_peak": 8, "opt": "均衡", "reuse_pct": 40, "max_seq_len": 130000},
    "chat": {"name": "对话", "input_len_p90": 3000, "input_len_max": 4000,
             "output_len_p90": 500, "output_len_max": 500, "concurrency_normal": 8,
             "concurrency_peak": 8, "opt": "TTFT", "reuse_pct": 10, "max_seq_len": 8192},
    "rag": {"name": "RAG/文档问答", "input_len_p90": 12000, "input_len_max": 42000,
            "output_len_p90": 500, "output_len_max": 500, "concurrency_normal": 4,
            "concurrency_peak": 4, "opt": "均衡", "reuse_pct": 30, "max_seq_len": 43000},
}

DEFAULT_SLA_MS = {"ttft_p90": 3000, "tpot_p90": 50}

# 机型：仅 A5 出现（7 对官方配置的启动参数完全相同，只能靠机型和每台卡数区分，22 号 §2.1）
MACHINE_MODELS = param_meta.MACHINE_MODELS
# 已下线的输入字段：旧输入带着时不生效，生成方案时给提示（22 号 §2.6、第 1.3 节 E5）
DEPRECATED_FIELDS = ("topology_override", "quantization")

# 用户必填（他本来就知道的）
REQUIRED_INPUT = ("server_type", "nodes", "model", "scene", "weight_path", "deploy_mode")

# 特定条件下必填（D-06）：条件成立时缺值按必填报错；条件不成立时可用默认/推导。
#   nic        : A2（RoCE）时必填（D-09）
#   image      : A2/A5 必填（D-07）；A3 显示已测锚点可改
#   pd_nodes   : deploy_mode == "pd"（PD 分离）时 P、D 节点列表必填
#   bench_host : 生成验收脚本时必填（压测机 IP）；plan 阶段缺值记 RISK 门禁（BENCH-HOST）
CONDITIONAL_REQUIRED = ("nic", "image", "pd_nodes", "bench_host")

DEPLOY_MODES = ("pd", "colocated")
_DEPLOY_ALIAS = {
    "pd": "pd", "pd分离": "pd", "pd 分离": "pd", "分离": "pd", "disaggregated": "pd",
    "pd_disagg": "pd", "prefill_decode": "pd", "pd_cluster": "pd",
    "colocated": "colocated", "合并部署": "colocated", "合并": "colocated", "merged": "colocated",
    "single_node": "colocated", "multi_node": "colocated", "merged_deployment": "colocated",
}

DEFAULTS: Dict[str, Any] = {
    "engine": "vLLM",
    "backend": "memcache",
    "mode": "standalone",
    "level": 2,
    "per_npu_dram_gb": 40,
    "master_ha": True,
    "image": None,
    # 机型（仅 A5）与每台分给这个引擎的物理卡数（22 号 §2.1；核对时换算成 NPU 数）
    "machine_model": None,
    "cards_per_node": 8,
    "nic": None,
    "memory_per_server_gb": None,
    "ssd": {"disks_per_server": 0, "capacity_tb_each": None, "media": "nvme", "exclusive": True},
    "tier": "standard",
    # D-03：KV 租约时长默认 60000ms（放高级区可改）
    "kv_lease_ttl": 60000,
    # D-08：目标并发默认按场景（SCENES.concurrency_peak），高级区可改
    "concurrency": None,
    "bench_host": None,
}

V1_TESTED_IMAGE = "v0.34.0rc1"
V1_BASE_IMAGE_TAG = "v0.34.0rc1"


class ContractError(ValueError):
    pass


def hw_cards(series: str) -> int:
    return int(HARDWARE[series]["physical_cards_per_node"])


def _family_of(model: str) -> Optional[str]:
    """模型族；kb 依赖本模块，这里延迟导入避免循环。"""
    from . import knowledge_base as kb
    return kb.family_of(model)


def series_of(server_type: str) -> str:
    s = (server_type or "").strip().upper()
    if s in HARDWARE:
        return s
    low = (server_type or "").lower()
    for key, series in SERIES_OF_DIR.items():
        if key in low:
            return series
    raise ContractError(f"无法识别服务器代次: {server_type!r}（期望 A2/A3/A5）")


def norm_deploy_mode(value: Any) -> str:
    s = str(value or "").strip().lower()
    if s in _DEPLOY_ALIAS:
        return _DEPLOY_ALIAS[s]
    raise ContractError(f"无法识别部署形态: {value!r}（期望 PD 分离 / 合并部署）")


def _host_list(value: Any) -> List[str]:
    """逗号/换行分隔的字符串或列表 → 去空白的 host 列表。"""
    if value in (None, ""):
        return []
    if isinstance(value, str):
        parts = value.replace("\r", "\n").replace("，", ",").replace(";", "\n").split()
        return [p.strip().strip(",") for p in parts if p.strip().strip(",")]
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for v in value:
            out.extend(_host_list(v))
        return out
    raise ContractError(f"无法解析节点列表: {value!r}")


def _norm_scene(scene: str) -> str:
    s = (scene or "").strip().lower()
    alias = {"ai coding": "coding", "coding": "coding", "代码": "coding",
             "agent": "agent", "智能体": "agent", "agents": "agent",
             "chat": "chat", "对话": "chat", "聊天": "chat",
             "rag": "rag", "知识库": "rag", "文档问答": "rag"}
    if s in SCENES:
        return s
    if s in alias:
        return alias[s]
    for key in SCENES:
        if key in s or SCENES[key]["name"].lower() in s:
            return key
    return "chat"


def normalize_input(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]]]:
    """把用户原始输入补全成规范化输入；返回 (input, resolved)。

    resolved[field] = {"value": v, "source": s}
    """
    if not isinstance(raw, dict):
        raise ContractError("输入必须是对象")
    missing = [k for k in REQUIRED_INPUT if raw.get(k) in (None, "", [], {})]
    if missing:
        raise ContractError(f"缺少必填项: {missing}（代次、服务器列表/IP、模型、使用场景）")

    resolved: Dict[str, Dict[str, str]] = {}
    out: Dict[str, Any] = {}

    def put(field: str, value: Any, source: str) -> None:
        cur = out
        parts = field.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
        resolved[field] = {"value": value, "source": source}

    st = str(raw["server_type"]).strip().upper()
    series = series_of(st)
    put("server_type", series, "user")
    if st != series:
        resolved["server_type"]["user_value"] = st

    nodes_raw = raw["nodes"]
    if isinstance(nodes_raw, (str, dict)):
        nodes_raw = [nodes_raw]
    nodes = []
    for i, n in enumerate(nodes_raw):
        if isinstance(n, str):
            n = {"host": n.strip()}
        host = str(n.get("host") or n.get("ip") or "").strip()
        if not host:
            raise ContractError(f"第 {i + 1} 台服务器缺少 IP")
        nodes.append({"host": host, "memory_gb": n.get("memory_gb")})
    if not nodes:
        raise ContractError("至少需要一台服务器")
    put("nodes", nodes, "user")

    model = str(raw["model"]).strip()
    if not model:
        raise ContractError("模型不能为空")
    put("model", model, "user")

    weight_path = str(raw["weight_path"]).strip()
    if not weight_path:
        raise ContractError("权重路径不能为空")
    put("weight_path", weight_path, "user")

    deploy_mode = norm_deploy_mode(raw["deploy_mode"])
    put("deploy_mode", deploy_mode, "user")

    # PD 分离时 P、D 节点列表必填（D-06 / D-05：只开放每节点 DP 数，DP 总数自动补全）
    if "pd_nodes" in raw or "p_nodes" in raw or "d_nodes" in raw:
        pd_in = raw.get("pd_nodes") or {}
        p_list = _host_list(raw.get("p_nodes") if raw.get("p_nodes") is not None else pd_in.get("p"))
        d_list = _host_list(raw.get("d_nodes") if raw.get("d_nodes") is not None else pd_in.get("d"))
    else:
        p_list, d_list = [], []
    if deploy_mode == "pd":
        if p_list and d_list:
            known = [n["host"] for n in nodes]
            unknown = [h for h in p_list + d_list if h not in known]
            if unknown:
                raise ContractError(f"P/D 节点列表里有不在服务器列表里的主机: {unknown}")
            overlap = [h for h in p_list if h in d_list]
            if overlap:
                raise ContractError(f"同一主机同时出现在 P、D 列表里（PD 分离不应混布）: {overlap}")
            put("pd_nodes", {"p": p_list, "d": d_list}, "user")
        elif p_list or d_list:
            raise ContractError("P、D 节点列表要填就两边都填；两边都留空则自动按同族 recipe 的 P/D 台数拆分服务器列表")
        else:
            # P/D 列表留空：planner 按同族 recipe 的 P/D 台数自动拆分（定案建议 5a/5b：预填、可改）
            put("pd_nodes", {"p": [], "d": []}, "auto")
    else:
        put("pd_nodes", {"p": [], "d": []}, "default")

    scene = _norm_scene(str(raw["scene"]))
    resolved["scene"] = {"value": scene, "source": "user"}
    if scene != str(raw["scene"]).strip().lower():
        resolved["scene"]["user_value"] = str(raw["scene"])
    out["scene"] = scene

    # 业务选择：默认可改
    for key in ("engine", "backend", "mode", "level", "per_npu_dram_gb", "master_ha",
                "image", "nic", "tier", "kv_lease_ttl", "concurrency",
                "bench_host"):
        if raw.get(key) not in (None, ""):
            put(key, raw[key], "user")
        else:
            put(key, DEFAULTS[key], "default")

    # 验收深度：quick / standard / full（沿用 acceptance.tier，不改语义）
    tier = str(out.get("tier") or "standard").strip().lower()
    if tier not in ("quick", "standard", "full"):
        raise ContractError(f"tier（验收深度）只支持 quick / standard / full: {out.get('tier')!r}")
    out["tier"] = tier
    if "tier" in resolved:
        resolved["tier"]["value"] = tier

    # 能力档：high / standard / low（standard 保持模板原值；high/low 应用偏好规则）
    cap = str(raw.get("capability_tier") or "standard").strip().lower()
    if cap not in ("high", "standard", "low"):
        raise ContractError(f"capability_tier 只支持 high / standard / low: {raw.get('capability_tier')!r}")
    put("capability_tier", cap, "user" if raw.get("capability_tier") else "default")

    # 在并列候选里点选的官方配置（多条完全同分时界面让用户选，24 号比对第 7 项）
    put("recipe_id", str(raw.get("recipe_id") or "").strip() or None,
        "user" if str(raw.get("recipe_id") or "").strip() else "default")
    # 验证用：排除某条 recipe（leave-one-out 自恢复），不参与匹配与模板选型
    put("exclude_recipe_id", str(raw.get("exclude_recipe_id") or "").strip() or None,
        "user" if str(raw.get("exclude_recipe_id") or "").strip() else "default")
    # 验证用：强制走最小推导路径（用于量化“模板 vs 最小可跑”的差距）
    put("force_derived", bool(raw.get("force_derived")),
        "user" if raw.get("force_derived") else "default")
    # 验证用：关闭修复环（对抗用例要看到原始 PORT-DUP 等拦截）
    put("disable_repair", bool(raw.get("disable_repair")),
        "user" if raw.get("disable_repair") else "default")
    # 验证用：关闭模板路径（对抗用例要看到原始 recipe 拓扑与拦截）
    put("disable_template", bool(raw.get("disable_template")),
        "user" if raw.get("disable_template") else "default")

    # 特定条件下必填（D-06）：条件成立而缺值 → 拦截
    cond_missing: List[str] = []
    if series == "A2" and not str(out.get("nic") or "").strip():
        cond_missing.append("nic（A2 走 RoCE，业务网卡名必填，D-09）")
    if series in ("A2", "A5") and not str(out.get("image") or "").strip():
        cond_missing.append("image（A2/A5 推理镜像必填，D-07）")
    # pd_nodes 不再条件必填：留空时按同族 recipe 自动拆分（2026-12-25 用户定案：不想填两遍 IP）
    if cond_missing:
        raise ContractError("特定条件下必填项缺失: " + "；".join(cond_missing))

    if out["backend"] not in ("memcache", "mooncake"):
        raise ContractError("backend 只支持 memcache / mooncake")
    if out["mode"] != "standalone":
        raise ContractError("V1 只支持 standalone")
    if int(out["level"]) not in (2, 3):
        raise ContractError("level 只支持 2（HBM+DRAM）/ 3（+SSD）")

    mem = raw.get("memory_per_server_gb")
    hw = HARDWARE[series]
    put("memory_per_server_gb", int(mem) if mem else hw["default_host_mem_gb"],
        "user" if mem else "default")
    per_node = {}
    for i, n in enumerate(nodes):
        v = n.get("memory_gb")
        per_node[n["host"]] = int(v) if v else int(out["memory_per_server_gb"])
    put("memory_per_node_gb", per_node, "derived")

    ssd_in = raw.get("ssd") or {}
    disks = int(ssd_in.get("disks_per_server") or 0)
    cap = ssd_in.get("capacity_tb_each")
    ssd = {
        "disks_per_server": disks,
        "capacity_tb_each": float(cap) if cap else DEFAULTS["ssd"]["capacity_tb_each"],
        "media": ssd_in.get("media") or DEFAULTS["ssd"]["media"],
        "exclusive": bool(ssd_in.get("exclusive", DEFAULTS["ssd"]["exclusive"])),
    }
    # K1：SSD 落盘路径（P/D 侧，定案建议 INP-019/021）透传——此前被丢弃导致
    # level=3 时 envcheck 拿不到 path/devices 必然 SpecError（生成失败的根因之一）。
    for _pk in ("path_p", "path_d"):
        _pv = str(ssd_in.get(_pk) or "").strip()
        if _pv:
            ssd[_pk] = _pv
    src = "user" if ssd_in else "default"
    put("ssd", ssd, src)
    if int(out["level"]) == 3 and disks == 0:
        resolved.setdefault("_warnings", {})
        resolved["_warnings"]["ssd"] = {"value": "level=3 但未填 SSD", "source": "derived"}

    sla_in = raw.get("sla") or {}
    sla = {"ttft_p90": int(sla_in.get("ttft_p90") or DEFAULT_SLA_MS["ttft_p90"]),
           "tpot_p90": int(sla_in.get("tpot_p90") or DEFAULT_SLA_MS["tpot_p90"])}
    put("sla", sla, "user" if sla_in else "default")

    # 机型：只在 A5 出现；其它代次带着该字段按输入错误处理
    mm = str(raw.get("machine_model") or "").strip().upper()
    if mm:
        if series != "A5":
            raise ContractError(f"机型只在服务器代次为 A5 时填写（当前 {series}）")
        if mm not in MACHINE_MODELS:
            raise ContractError(f"无法识别机型: {raw.get('machine_model')!r}（期望 {'/'.join(MACHINE_MODELS)}）")
        put("machine_model", mm, "user")
    else:
        put("machine_model", DEFAULTS["machine_model"], "default")
    # 每台卡数：按物理卡填写（1–8，默认 8），指每台分给这个引擎的卡数
    cpn = raw.get("cards_per_node")
    if cpn in (None, ""):
        put("cards_per_node", DEFAULTS["cards_per_node"], "default")
    else:
        try:
            cpn_i = int(cpn)
        except (TypeError, ValueError):
            raise ContractError(f"每台卡数应为 1–8 的整数: {cpn!r}")
        if not 1 <= cpn_i <= hw_cards(series):
            raise ContractError(f"每台卡数应在 1–{hw_cards(series)} 之间: {cpn_i}")
        put("cards_per_node", cpn_i, "user")
    # 结构化调优参数：按参数定义表校验类型和取值范围（22 号 §2.3）
    ctx = {"framework": param_meta.norm_framework(out["engine"]), "generation": series,
           "model_family": _family_of(model), "pool_backend": out["backend"]}
    tuning, t_issues = param_meta.validate_tuning(raw.get("tuning"), ctx)
    if t_issues:
        raise ContractError("调优参数不合法: " + "；".join(i["msg"] for i in t_issues))
    put("tuning", tuning, "user" if tuning else "default")
    # 原始命令行参数（逃生口）：这里只做结构校验，禁改名单等拦截在 planner 里做
    raw_args, r_issues = param_meta.normalize_raw_args(raw.get("raw_args"))
    if r_issues:
        raise ContractError("raw_args 不合法: " + "；".join(i["msg"] for i in r_issues))
    put("raw_args", raw_args, "user-raw" if raw_args else "default")
    # 界面三级选择的“基础量化档”（只做筛选/校验；不复活已下线的 quantization，也不写 argv）
    quant_tag = str(raw.get("quant_tag") or "").strip()
    put("quant_tag", quant_tag or None, "user" if quant_tag else "default")
    # 已下线字段：不记为"用户"设置，只原样留给 planner 提示"本次未生效"
    deprecated = {k: raw[k] for k in DEPRECATED_FIELDS if raw.get(k) not in (None, "", [], {})}
    put("deprecated", deprecated, "derived")
    put("cluster", str(raw.get("cluster") or f"kv-navigator-{series.lower()}-{len(nodes)}n"),
        "user" if raw.get("cluster") else "default")
    return out, resolved


def scene_profile(scene: str) -> Dict[str, Any]:
    return copy.deepcopy(SCENES[_norm_scene(scene)])


def new_plan(inp: Dict[str, Any]) -> Dict[str, Any]:
    """由规范化输入生成 plan 骨架（推导部分由 planner 填）。"""
    series = inp["server_type"]
    hw = HARDWARE[series]
    return {
        "schema": {"version": PLAN_SCHEMA_VERSION},
        "tool_version": TOOL_VERSION,
        "cluster": {"name": inp["cluster"]},
        "refs": {
            "kb_version": None, "rules_version": None, "templates_version": None,
            "version_matrix_version": "version-matrix/1.0", "assets_hash": None,
            "param_meta_version": param_meta.PARAM_META_VERSION,
        },
        "platform": {
            "server_type": series,
            "physical_cards_per_node": hw["physical_cards_per_node"],
            "logical_npus_per_node": hw["logical_npus_per_node"],
            "nodes": len(inp["nodes"]),
            "shape": inp.get("deploy_mode", "colocated"),
            "pd_nodes": dict(inp.get("pd_nodes") or {"p": [], "d": []}),
            # 每台卡数按物理卡填写；核对时换算成 NPU 数（A3 每卡 2 个 NPU，22 号第 1.3 节 E3）
            "machine_model": inp.get("machine_model"),
            "cards_per_node": int(inp.get("cards_per_node") or DEFAULTS["cards_per_node"]),
        },
        "model": {
            "name": inp["model"], "family": None, "inference_engine": inp["engine"],
            "weight_path": inp["weight_path"],
            "inference_image": None, "quantization": None, "engine_version": None,
        },
        "kv_backend": {
            "type": inp["backend"], "mode": inp["mode"], "level": int(inp["level"]),
            "per_npu_dram_gb": int(inp["per_npu_dram_gb"]),
            "per_node_dram_gib": int(inp["per_npu_dram_gb"]) * hw["logical_npus_per_node"],
            "per_node_ssd_gib": 0,
            "total_dram_gib": int(inp["per_npu_dram_gb"]) * hw["logical_npus_per_node"] * len(inp["nodes"]),
            "master_ha": bool(inp["master_ha"]),
            "kv_lease_ttl": int(inp.get("kv_lease_ttl") or DEFAULTS["kv_lease_ttl"]),
            "tested_image": V1_TESTED_IMAGE,
        },
        "infra": {
            "memory": {"per_server_gb": inp["memory_per_server_gb"], "per_node_gb": inp["memory_per_node_gb"]},
            "ssd": dict(inp["ssd"], enabled=int(inp["level"]) == 3),
            "nic": {"name": inp.get("nic")},
        },
        "instances": [],
        "workload": {},
        "acceptance": {"targets": [], "sla": dict(inp["sla"]), "tier": inp.get("tier", "standard"),
                       "bench_host": inp.get("bench_host") or None},
        "pool_policy_ref": "pool_policy.json",
        "param_liveness": [],
        "gates": [],
        "metadata": {"resolved": {}, "recipe": {"selected": None, "hits": []}, "decisions": [],
                     "capability_tier": inp.get("capability_tier") or "standard"},
    }


def set_value(plan: Dict[str, Any], field: str, value: Any, source: str,
              note: str = "", evidence: Any = None, origin: Optional[str] = None) -> None:
    """写 plan 字段并登记来源；已由更高优先级来源写入的不覆盖。

    origin 是参数级来源（template:<recipe> / rule:<id> / user / policy:<file>），
    与 source（优先级链）分开：source 决定谁覆盖谁，origin 决定“这个值从哪来”。
    """
    if source not in SOURCES:
        raise ContractError(f"未知 source: {source}")
    cur = plan
    parts = field.split(".")
    for p in parts[:-1]:
        if not p.isdigit():
            cur = cur.setdefault(p, {})
        else:
            cur = cur[int(p)]
    last = parts[-1]
    existing = plan["metadata"]["resolved"].get(field)
    if existing is not None and SOURCES.index(existing["source"]) < SOURCES.index(source):
        plan["metadata"]["decisions"].append(
            {"field": field, "kept": existing["value"], "kept_source": existing["source"],
             "rejected": value, "rejected_source": source})
        return
    if last.isdigit():
        cur[int(last)] = value
    else:
        cur[last] = value
    plan["metadata"]["resolved"][field] = {"value": value, "source": source}
    if origin:
        plan["metadata"]["resolved"][field]["origin"] = origin
    if note:
        plan["metadata"]["resolved"][field]["note"] = note
    if evidence is not None:
        plan["metadata"]["resolved"][field]["evidence"] = evidence


def add_gate(plan: Dict[str, Any], gid: str, level: str, msg: str, source: str = "derived",
             keys: Optional[List[str]] = None, rules: Optional[List[str]] = None) -> None:
    """记一条检查结果。keys 是"相关参数"（N09：界面按它定位到出问题的字段），rules 是规则编号。"""
    if level not in ("PASS", "RISK", "BLOCK"):
        raise ContractError(f"非法门禁级别: {level}")
    g = {"id": gid, "level": level, "msg": msg, "source": source}
    if keys:
        g["keys"] = list(keys)
    if rules:
        g["rules"] = list(rules)
    plan["gates"].append(g)


def validate_plan(plan: Dict[str, Any]) -> List[str]:
    """结构校验：必填段齐全 + 关键值域 + 每个推导值有 source。"""
    errs: List[str] = []
    for sec in ("schema", "tool_version", "cluster", "refs", "platform", "model", "kv_backend",
                "infra", "instances", "workload", "acceptance", "gates", "metadata"):
        if sec not in plan:
            errs.append(f"缺少段: {sec}")
    if errs:
        return errs
    if not plan["instances"]:
        errs.append("instances 为空")
    kv = plan["kv_backend"]
    if kv["mode"] != "standalone":
        errs.append("V1 只支持 standalone")
    if kv["type"] not in ("memcache", "mooncake"):
        errs.append(f"未知后端: {kv['type']}")
    expect = kv["per_node_dram_gib"] * plan["platform"]["nodes"]
    if kv["total_dram_gib"] != expect:
        errs.append(f"total_dram_gib {kv['total_dram_gib']} != per_node {kv['per_node_dram_gib']} × nodes {plan['platform']['nodes']}")
    node_host: Dict[Any, str] = {}
    for i in plan["instances"]:
        if node_host.setdefault(i.get("node"), i.get("host")) != i.get("host"):
            errs.append(f"节点 {i.get('node')} 映射到多个 host")
    for inst in plan["instances"]:
        for key in ("role", "name", "node", "host"):
            if key not in inst:
                errs.append(f"实例 {inst.get('name')} 缺字段 {key}")
        if inst.get("role") != "capacity-only":
            for key in ("port", "engine_id"):
                if inst.get(key) in (None, ""):
                    errs.append(f"实例 {inst.get('name')} 缺字段 {key}")
    # engine_id：Mooncake 按引擎唯一（S3-07：同一引擎的多个进程必须同 engine_id——
    # 多机单引擎 / 外部 LB 组是一个引擎；不同引擎不得共用）；MemCache 按 R5 实测口径——
    # P 节点全 0、D 节点全 1（跨机同一实例共用）
    live = [i for i in plan["instances"] if i.get("engine_id") is not None]
    if kv["type"] == "memcache":
        for i in live:
            want = "0" if i["role"] in ("prefill", "single") else "1"
            if i["engine_id"] != want:
                errs.append(f"实例 {i.get('name')} engine_id={i['engine_id']}，MemCache 口径应为 {want}")
    else:
        by_group: Dict[Any, str] = {}
        by_engine: Dict[str, Any] = {}
        for i in live:
            grp = i.get("engine_group", id(i))
            if grp in by_group and by_group[grp] != i["engine_id"]:
                errs.append(f"引擎 {grp} 的 engine_id 不一致: {by_group[grp]} / {i['engine_id']}（S3-07）")
            by_group[grp] = i["engine_id"]
            if i["engine_id"] in by_engine and by_engine[i["engine_id"]] != grp:
                errs.append(f"engine_id {i['engine_id']} 被多个引擎共用: "
                            f"{by_engine[i['engine_id']]} / {grp}（全局唯一口径）")
            by_engine[i["engine_id"]] = grp
    for field, rec in plan["metadata"]["resolved"].items():
        if field.startswith("_"):
            continue
        if rec.get("source") not in SOURCES:
            errs.append(f"{field} 的 source 非法: {rec.get('source')}")
    # 参数级 origin 覆盖校验：只有新流水线（带 metadata.origins）才强制，legacy plan 不报错
    for key in origins.check_origins(plan):
        errs.append(f"参数缺少/非法 origin: {key}")
    for g in plan["gates"]:
        if g["level"] not in ("PASS", "RISK", "BLOCK"):
            errs.append(f"门禁 {g.get('id')} 级别非法")
    return errs


def plan_summary(plan: Dict[str, Any]) -> str:
    kv = plan["kv_backend"]
    gates = [g for g in plan["gates"] if g["level"] in ("RISK", "BLOCK")]
    return (f"{plan['model']['name']} @ {plan['platform']['server_type']} × {plan['platform']['nodes']} 台 | "
            f"{kv['type']} {kv['mode']} L{kv['level']} | 池 {kv['total_dram_gib']}GiB "
            f"({kv['per_node_dram_gib']}GiB/台) | 实例 {len(plan['instances'])} | "
            f"门禁 BLOCK={sum(1 for g in gates if g['level']=='BLOCK')} "
            f"RISK={sum(1 for g in gates if g['level']=='RISK')}")


def dump_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


_IP = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")


def is_ip(host: str) -> bool:
    return bool(_IP.match(host or ""))
