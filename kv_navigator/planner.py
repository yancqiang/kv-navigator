# -*- coding: utf-8 -*-
"""内核：输入 → Recipe 匹配 → 合并 → 推导 → 参数存活检查 → 门禁 → plan。

全部确定性；每个值带 source；AI 不参与。
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import catalog, contract, knowledge_base as kb, origins, param_meta
from . import repair as repair_loop
from . import template as tpl
from . import template_registry
from .rules import engine as rule_engine
from .recipe_io import Recipe
from .recipe_schema import kv_transfer_of

_VERSION_TAG = re.compile(r"(v\d+\.\d+\.\d+(?:rc\d+)?(?:\.post\d+)?)")
_DEFAULT_PORT = 8000

# 已由 planner 现有门禁覆盖的规则：模板路径先不重复跑（P4 修复环再统一口径）
_RULE_COVERED = {"I-TOPO-01", "I-TOPO-02", "I-HOST-01", "I-PORT-01", "I-POOL-01",
                 "I-POOL-02", "I-ENGINE-01", "I-KV-01", "I-NET-01", "I-GEN-01"}


def _argv_flag(argv: List[str], flag: str) -> Optional[str]:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if isinstance(a, str) and a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def engine_version_of(image: str) -> str:
    if not image:
        return contract.V1_BASE_IMAGE_TAG
    m = _VERSION_TAG.search(image)
    if m:
        return _matrix_version(m.group(1))
    if "v0.34" in image or "v0.32" in image:
        return _matrix_version(image)
    if "nightly" in image or "rc" in image or "-main" in image:
        return contract.V1_BASE_IMAGE_TAG   # 新于 0.34 的 nightly：按 0.34 口径检查并标注
    return contract.V1_BASE_IMAGE_TAG


def _matrix_version(tag: str) -> str:
    """把镜像 tag 归一到版本矩阵的列：v0.30.0rc2→v0.30.0、v0.23.0.post1→v0.23.0、v0.32.0rc-a5→v0.32.0rc1。"""
    t = tag.lower()
    for base in ("v0.34.0rc1", "v0.32.0", "v0.30.0", "v0.23.0"):
        if t.startswith(base):
            return {"v0.32.0": "v0.32.0rc1"}.get(base, base)
    return contract.V1_BASE_IMAGE_TAG


def _model_leaf(name: str) -> str:
    """权重名末段（去空格/引号，小写）：判同一份权重，避免 w8a8 权重命中 bf16 示例配方。"""
    return str(name or "").strip().strip("'\"").rstrip("/").split("/")[-1].lower()


def _match_recipe(recipes: List[Recipe], plan: Dict[str, Any], model: str, nodes: int) -> Tuple[Optional[Recipe], List[Dict[str, Any]]]:
    """确定性打分：模型 +8/+4/+2、同系列（硬过滤）、部署形态（硬过滤）、台数 +5/+1、
    同后端已池化 recipe +2（P2 修复：加池用户优先匹配已池化基线；原先给未池化 +1 惩罚了已池化）。

    部署形态是用户输入（deploy_mode）：PD 分离只匹配 pd recipe，合并部署只匹配 single/multi_node。
    台数按 recipe 的节点数（去重）比较，不按实例数（脚本型 recipe 按进程展开后一节点多个实例）。
    """
    nm = kb.norm_model_core(model)
    fam = kb.family_of(model)
    nl = _model_leaf(model)
    shape = plan["platform"].get("shape") or "colocated"
    backend = plan["kv_backend"]["type"]
    # 机型与每台卡数是硬条件（22 号 §4.3 命中规则）：填了机型就必须相等；
    # 官方配置每台需要的 NPU 数不得超过用户给的每台 NPU 数，相等者优先（区分启动参数完全相同的配置对）
    machine_model = plan["platform"].get("machine_model")
    npus_per_node = _npus_per_node(plan)
    quant_tag = str((plan.get("model") or {}).get("quant_tag") or "").strip()
    qindex = catalog.recipe_index() if quant_tag else {}
    scored = []
    for r in recipes:
        if r.series != plan["platform"]["server_type"] or not r.instances:
            continue
        if quant_tag:
            base = (qindex.get(r.recipe_id) or {}).get("quant_base")
            if base and base != quant_tag:
                continue
        if machine_model and machine_model_of_recipe(r) != machine_model:
            continue
        if _recipe_need_npus(r) > npus_per_node:
            continue
        # 部署形态硬过滤：用户要 PD 分离就只看 pd recipe；要合并部署就只看 single/multi_node
        if (r.deploy == "pd") != (shape == "pd"):
            continue
        rm = kb.norm_model_core(r.model)
        s = 0
        if rm and rm == nm:
            s += 8           # 同一模型（忽略量化后缀）
        elif rm and nm in rm:
            s += 2           # recipe 是更具体的变体（GLM-5.3 → GLM-5.3-Flash）：不抢位
        elif rm and rm in nm:
            s += 4           # 用户写了更具体的名字（含量化后缀）
        elif fam and fam in (r.model or "").lower():
            s += 2
        else:
            continue
        need = len({i.node for i in r.instances})
        if need == nodes:
            s += 5
        elif r.deploy == "pd" and nodes >= 2 or r.deploy != "pd" and nodes >= 1:
            s += 1
        # P2 修复（对拍根因：43 个样本命中同族未池化孪生 recipe）：
        # 工具始终加池 → 同后端的已池化 recipe 是更好的基线（池连接器参数有 recipe 证据）；
        # 未池化 recipe 不加分不扣分，池后端不同的已池化 recipe 不加分（避免跨后端抢位）。
        if r.has_pool and r.pool_backend in (None, backend):
            s += 2
        # 量化口径：用户模型名带 w8a8/w4a8 时，同量化 recipe 优先（避免 w8a8 权重命中 bf16 示例配方）
        if nl and nl == _model_leaf(r.model):
            s += 3          # 同一份权重（末段完全相同）优先
        if r.deploy == "pd" and nodes >= 2:
            s += 1          # 并列时优先 PD（B2 规则：≥2 台默认 PD）
        scored.append((s, r))
    need_eq = {id(r): _recipe_need_npus(r) == npus_per_node for _, r in scored}
    scored.sort(key=lambda x: (-x[0], 0 if need_eq[id(x[1])] else 1, x[1].recipe_id))
    hits = [{"recipe_id": r.recipe_id, "score": s, "deploy": r.deploy, "image": r.image,
             "instances": len(r.instances), "already_pooled": r.has_pool} for s, r in scored[:5]]
    if scored and scored[0][0] >= 7:
        return scored[0][1], hits
    return None, hits


def _select_templates(plan: Dict[str, Any], inp: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """未命中官方 recipe 时，按 P/D 分侧选模板；注册表缺失则返回 None（回退旧推导）。"""
    if template_registry.registry() is None:
        return None
    try:
        sels = tpl.select_all(plan, inp["model"], inp.get("quant_tag"),
                              exclude=inp.get("exclude_recipe_id"))
    except Exception as exc:  # noqa: BLE001 - 模板坏了不拖垮生成，回退旧路径
        contract.add_gate(plan, "TEMPLATE-ERROR", "RISK", "模板选型失败：%s" % exc, "template")
        return None
    if not sels:
        return None
    for issue in tpl.compatible(sels):
        contract.add_gate(plan, "TEMPLATE-COMPAT", issue["level"], issue["msg"], "template")
    return sels


def _recipe_shape(recipe: Recipe) -> str:
    p = len({i.node for i in recipe.instances if i.role == "prefill"})
    d = len({i.node for i in recipe.instances if i.role == "decode"})
    if recipe.deploy == "pd":
        return "%dP%dD" % (p, d)
    n = len({i.node for i in recipe.instances if i.role == "single"})
    return "COLOC-1N" if n <= 1 else "COLOC-%dN" % n


def _template_hits(sels: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"side": s.side, "template": dict(s.template.get("key") or {}),
             "source_recipe": s.template.get("source_recipe"),
             "confidence": s.confidence, "distance": round(s.distance, 3)}
            for s in sels.values()]


def _hosts_of_recipe_instance(plan: Dict[str, Any], recipe: Recipe, inst: Any,
                              hosts: List[str]) -> Optional[str]:
    """recipe 实例节点 → 用户主机。

    - 合并部署：实例节点号直接映射到服务器列表（多机单引擎 node0..nodeN）。
    - PD 分离：P 侧实例按 P 列表顺序映射，D 侧实例按 D 列表顺序映射（recipe 的 D 节点号带 P 偏移）。
    返回 None 表示用户给的对应侧节点数不够（记 BLOCK）。
    """
    pd_nodes = plan["platform"].get("pd_nodes") or {"p": [], "d": []}
    if plan["platform"].get("shape") == "pd" and recipe.deploy == "pd":
        if inst.role == "decode":
            d_list = pd_nodes["d"]
            # D 实例的 node 号从 P 侧实例数起偏移；取 recipe 内 D 侧最小 node 作为 0 点
            d_min = min((x.node for x in recipe.instances if x.role == "decode"), default=0)
            idx = inst.node - d_min
            return d_list[idx] if 0 <= idx < len(d_list) else None
        p_list = pd_nodes["p"]
        return p_list[inst.node] if 0 <= inst.node < len(p_list) else None
    return hosts[inst.node] if 0 <= inst.node < len(hosts) else None


# 出现率>80%的必需参数（从 88 条 recipe 的 330 个进程统计得出），用于极简 recipe 补齐
_ESSENTIAL_FLAGS = {
    "--max-model-len": None,       # 公式 F05：按场景 P90 长度
    "--max-num-seqs": None,        # 公式 F04：按场景并发
    "--max-num-batched-tokens": None,  # 公式 F06：按长度档
    "--gpu-memory-utilization": "0.90",
    "--served-model-name": None,   # 从模型名提取
    "--port": None,                # 已有默认
    "--host": "0.0.0.0",
}


def _supplement_essential(plan: Dict[str, Any], argv: List[str], role: str) -> List[str]:
    """极简 recipe（如 core_python 只有 7 个参数）缺必需参数时，从规则库补齐。
    只在确实缺必需参数（出现率>80%）时才补；已经完整的 recipe 不动。"""
    existing = set(a for a in argv if a.startswith("--"))
    # 缺哪些必需参数
    missing = {f for f in _ESSENTIAL_FLAGS if f not in existing}
    if not missing:
        return argv  # 已经有全部必需参数，不补

    model = plan.get("model", {}).get("name") or plan.get("model", {}).get("weight_path") or ""
    served = model.split("/")[-1] if "/" in model else model
    scene_key = plan.get("workload", {}).get("scene") or "chat"
    prof = contract.SCENES.get(scene_key) or contract.SCENES["chat"]
    mml = int(prof.get("max_seq_len") or 32768)
    seqs = int(plan.get("workload", {}).get("concurrency_normal") or prof.get("concurrency_normal") or 8)
    if mml <= 32768:
        mnbt = 8192
    elif mml <= 65536:
        mnbt = 8192
    elif mml <= 131072:
        mnbt = 16384
    else:
        mnbt = 32768

    _VALUE_MAP = {
        "--gpu-memory-utilization": "0.90",
        "--host": "0.0.0.0",
        "--max-model-len": str(mml),
        "--max-num-seqs": str(seqs),
        "--max-num-batched-tokens": str(mnbt),
        "--served-model-name": served,
    }
    extra = []
    for flag in _ESSENTIAL_FLAGS:
        if flag in missing and flag in _VALUE_MAP:
            extra += [flag, _VALUE_MAP[flag]]
    if extra:
        contract.add_gate(plan, "RECIPE-SUPPLEMENT", "RISK",
                          f"命中的 recipe 参数不足（{len(existing)} 个），已从规则库补齐 {len(extra)//2} 个必需参数："
                          + ", ".join(extra[::2]), "derived")
        # 插到 --tensor-parallel-size 之前（如果有），否则追加到末尾
    tp_idx = next((i for i, a in enumerate(argv) if a == "--tensor-parallel-size"), len(argv))
    # 找到 --tensor-parallel-size 前一个位置（通常是最后一个非拓扑参数）
    if tp_idx < len(argv):
        return argv[:tp_idx] + extra + argv[tp_idx:]
    return argv + extra


def _instances_from_recipe(plan: Dict[str, Any], recipe: Recipe, hosts: List[str]) -> None:
    nodes = len(hosts)
    pd_nodes = plan["platform"].get("pd_nodes") or {"p": [], "d": []}
    if plan["platform"].get("shape") == "pd" and recipe.deploy == "pd":
        need_p = len({i.node for i in recipe.instances if i.role == "prefill"})
        need_d = len({i.node for i in recipe.instances if i.role == "decode"})
        lack = []
        if need_p > len(pd_nodes["p"]):
            lack.append(f"P 侧需要 {need_p} 台，用户给了 {len(pd_nodes['p'])} 台")
        if need_d > len(pd_nodes["d"]):
            lack.append(f"D 侧需要 {need_d} 台，用户给了 {len(pd_nodes['d'])} 台")
        if lack and not plan.get("metadata", {}).get("_template_mode"):
            contract.add_gate(plan, "TOPO-NODES", "BLOCK",
                              f"recipe {recipe.recipe_id} " + "；".join(lack), "derived")
    elif len({i.node for i in recipe.instances}) > nodes and not plan.get("metadata", {}).get("_template_mode"):
        # 节点数按去重后的 recipe 节点数比较（脚本型 recipe 按进程展开后一节点多个实例）
        contract.add_gate(plan, "TOPO-NODES", "BLOCK",
                          f"recipe {recipe.recipe_id} 需要 {len({i.node for i in recipe.instances})} 个节点实例，"
                          f"用户只给了 {nodes} 台", "derived")
    backend = plan["kv_backend"]["type"]
    weight_path = plan["model"].get("weight_path")
    # engine_id：Mooncake 按引擎编号（S3-07：一个引擎的多个进程必须同 engine_id——
    # 外部 LB 组（role+dp地址+rpc端口）是一个引擎、多机单引擎（--nnodes>1）是一个引擎，
    # 其余每实例一个引擎），组序即 engine_id；MemCache 维持 R5 口径 P=0 / D=1。
    def _engine_key(inst: Any) -> Any:
        argv = inst.argv or []
        addr = str(_argv_flag(argv, "--data-parallel-address") or "")
        rpc = _flag_int(argv, "--data-parallel-rpc-port", 0)
        dp = _flag_int(argv, "--data-parallel-size", 1) or 1
        # 多机单引擎（同一 dp 地址 + rpc，head + worker）是一个引擎；
        # 不能只看 --data-parallel-rank（head 节点通常没有这个 flag）。
        if addr and dp > 1:
            # rpc 可能不写（派生路径）；同一 dp 地址 + dp>1 仍是同一个多机引擎
            return ("dp", inst.role, addr, str(rpc))
        if "--data-parallel-rank" in argv or "--data-parallel-external-lb" in argv:
            return ("dp", inst.role, addr, str(rpc))
        if (_flag_int(argv, "--nnodes", 1) or 1) > 1:
            return ("multi", inst.role, str(_argv_flag(argv, "--master-addr") or ""))
        return ("inst", id(inst))

    engine_id_of: Dict[int, str] = {}
    engine_group_of: Dict[int, int] = {}
    group_order: Dict[Any, int] = {}
    for inst in recipe.instances:
        key = _engine_key(inst)
        if key not in group_order:
            group_order[key] = len(group_order)
        engine_group_of[id(inst)] = group_order[key]
        if backend == "mooncake":
            engine_id_of[id(inst)] = str(group_order[key])
    seen_hosts: set = set()
    # 多机单引擎（node0/node1…）是同一个引擎的多个节点：每节点 NPU 数 = ranks ÷ 节点数。
    # argv 带 --nnodes 的（core_python 等）：ranks 已按 nnodes 折算，不重复除。
    single_group = [i for i in recipe.instances if i.role == "single"]

    def _per_node_npus(inst: Any) -> int:
        # recipe 的每节点脚本本身已是本节点 ranks（如 --data-parallel-size-local 8），
        # 不能再按*实例数*除一次（否则 4 节点 × 8 卡会被算成 2 NPU/台）。
        # 只有真正的多机单引擎（argv --nnodes>1）才需要把总 ranks 折算到每节点。
        if int((inst.topology or {}).get("nnodes") or 1) > 1:
            return inst.ranks
        if len(single_group) > 1 and (_flag_int(list(inst.argv or []), "--nnodes", 1) or 1) > 1:
            return max(1, inst.ranks // len(single_group))
        return inst.ranks

    per_node_npus = {id(i): _per_node_npus(i) for i in single_group}
    host_by_node: Dict[int, str] = {}
    for i, inst in enumerate(recipe.instances):
        host = _hosts_of_recipe_instance(plan, recipe, inst, hosts)
        if host is None:
            # 对应侧节点不够：钳到最后一个可用主机，TOPO-NODES 已 BLOCK
            side = pd_nodes["d"] if inst.role == "decode" else pd_nodes["p"]
            host = (side or hosts or ["127.0.0.1"])[-1]
        # 节点号按用户主机列表重排（hosts 下标即节点号；同一主机上的多个实例共用节点号）
        node = hosts.index(host) if host in hosts else inst.node
        argv = list(inst.argv)
        # weight_path 写入启动脚本的 --model 位置（vllm serve <model> → <weight_path>）
        if weight_path and len(argv) >= 3 and argv[0] == "vllm" and argv[1] == "serve":
            argv[2] = weight_path
        port_s = _argv_flag(argv, "--port")
        port = int(port_s) if port_s and port_s.isdigit() else _DEFAULT_PORT
        if backend == "memcache":
            engine_id = "0" if inst.role in ("prefill", "single") else "1"
        else:
            engine_id = engine_id_of.get(id(inst), str(i))
        # recipe 匹配路径：recipe 自己的参数是能跑的权威配置，不改。
        # 补齐只在推导路径（没命中 recipe）做。
        plan["instances"].append({
            "role": inst.role, "name": inst.name, "node": node, "host": host, "port": port,
            "engine_id": engine_id, "engine_group": engine_group_of.get(id(inst)),
            "npus": per_node_npus.get(id(inst), inst.ranks),
            "topology": dict(inst.topology), "recipe_id": recipe.recipe_id,
            "source": "recipe",
            "argv": argv, "docker_argv": list(inst.docker_argv), "env": dict(inst.env),
            "kv_before": kv_transfer_of(argv),
        })
        seen_hosts.add(host)
        if inst.node not in host_by_node:
            host_by_node[inst.node] = host
    # recipe 自带 router：原样保留进 plan（渲染器 plan.router 优先，其次才按实例推导）
    if recipe.router is not None and recipe.router.argv:
        plan["router"] = {"argv": list(recipe.router.argv), "source": recipe.recipe_id}
    # 多出的节点：只贡献容量的 holder/Provider 节点，不起 vLLM
    covered = set(seen_hosts)
    for node, host in enumerate(hosts):
        if host not in covered:
            plan["instances"].append({
                "role": "capacity-only", "name": f"N{node}", "node": node, "host": host,
                "port": None, "engine_id": None, "npus": 0, "topology": {}, "recipe_id": None,
                "source": "derived", "argv": [], "docker_argv": [], "env": {}, "kv_before": None,
            })
            contract.add_gate(plan, "EXTRA-NODES", "RISK",
                              f"第 {node + 1} 台未在 recipe 拓扑内，只作为容量节点（holder/Provider）", "derived")
            covered.add(host)


def _is_moe_model(model: str) -> bool:
    """是否 MoE（决定能不能开 --enable-expert-parallel）。

    证据：88 条官方配置里 Qwen3.8-27B（dense）全部不带 EP，而 DeepSeek/GLM/Kimi 与
    Qwen*Flash-Next / Qwen4-35B-A3B（MoE）带 EP。推导路径对 dense 模型开 EP 会被 vLLM 直接拒：
    `Number of experts in the model must be greater than 0 when expert parallelism is enabled`
    （2026-12-26 真机 J21 实测）。
    """
    low = (model or "").lower()
    fam = kb.family_of(model)
    if fam in ("deepseek", "glm", "kimi"):
        return True
    if any(k in low for k in ("moe", "-next", "a3b", "a22b", "a17b")):
        return True
    rec = (param_meta.load_model_facts().get("models") or {})
    for name, facts in rec.items():
        if name and name.lower() in low and (facts or {}).get("is_moe"):
            return True
    return False


def _instances_derived(plan: Dict[str, Any], hosts: List[str], model: str) -> None:
    """L3 推导（规则驱动合成）：没有命中 recipe 时，用规则库合成完整可跑的配置。

    从规则库（88 条 recipe 的频率统计 + 公式 + 场景画像）合成：
    - 模型族专属参数（reasoning-parser / tool-call-parser / speculative-config / additional-config）
    - 场景参数（max-model-len / max-num-seqs / max-num-batched-tokens 按公式计算）
    - 通用参数（gpu-memory-utilization / served-model-name / quantization / port）
    - 环境变量（PYTORCH_NPU_ALLOC_CONF / HCCL_BUFFSIZE / VLLM_USE_MODELSCOPE 等）

    合并部署：所有节点跑同一个引擎的命令。
    PD 分离：按 P、D 节点列表各起一个实例。
    """
    hw = contract.HARDWARE[plan["platform"]["server_type"]]
    # 必须按用户填的每台卡数换算逻辑 NPU（原先直接取整机逻辑 NPU：用户填 1 张卡也会生成 TP=8）
    n = _npus_per_node(plan) or hw["logical_npus_per_node"]
    backend = plan["kv_backend"]["type"]
    pd_nodes = plan["platform"].get("pd_nodes") or {"p": [], "d": []}
    weight_path = plan["model"].get("weight_path") or model
    fam = kb.family_of(model) or "other"

    # ---- 场景画像 → 长度与并发 ----
    scene_key = plan.get("workload", {}).get("scene") or "chat"
    prof = contract.SCENES.get(scene_key) or contract.SCENES["chat"]
    max_model_len = int(prof.get("max_seq_len") or 32768)
    max_num_seqs = int(plan.get("workload", {}).get("concurrency_normal") or prof.get("concurrency_normal") or 8)

    # ---- 公式 F06：批内 token 预算按长度档 ----
    if max_model_len <= 32768:
        mnbt = 8192
    elif max_model_len <= 65536:
        mnbt = 8192
    elif max_model_len <= 131072:
        mnbt = 16384
    else:
        mnbt = 32768

    # ---- 模型族专属参数（从 88 条 recipe 频率统计取最高频值） ----
    fam_args: Dict[str, Any] = {}
    fam_env: Dict[str, str] = {
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_BUFFSIZE": "1024",
        "VLLM_USE_MODELSCOPE": "True",
        "VLLM_USE_RUST_FRONTEND": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "TASK_QUEUE_ENABLE": "1",
        "OMP_NUM_THREADS": "10",
        "PYTHONHASHSEED": "0",
    }
    if fam == "deepseek":
        fam_args = {"reasoning_parser": "deepseek_v41", "tool_call_parser": "deepseek_v41",
                    "speculative_config": '{"num_speculative_tokens":5,"method":"dspark"}',
                    "enable_expert_parallel": True, "quantization": "ascend"}
        fam_env["HCCL_BUFFSIZE"] = "1024"
    elif fam == "glm":
        fam_args = {"reasoning_parser": "glm47", "tool_call_parser": "glm47",
                    "speculative_config": '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}',
                    "enable_expert_parallel": True, "quantization": "ascend",
                    "additional_config": '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'}
    elif fam == "kimi":
        fam_args = {"reasoning_parser": "kimi_k3", "tool_call_parser": "kimi_k3",
                    "enable_expert_parallel": True, "quantization": "ascend"}
        fam_env["HCCL_BUFFSIZE"] = "800"
    elif fam == "qwen":
        fam_args = {"reasoning_parser": "qwen3", "tool_call_parser": "qwen3_xml",
                    "speculative_config": '{"method":"mtp","num_speculative_tokens":3}',
                    "enable_expert_parallel": True, "quantization": "ascend",
                    "additional_config": '{"enable_cpu_binding":true}'}
        fam_env["OMP_NUM_THREADS"] = "1"
    else:
        fam_args = {"quantization": "ascend"}
    if not _is_moe_model(model):
        fam_args.pop("enable_expert_parallel", None)   # dense 模型开 EP 会被 vLLM 拒绝启动

    # ---- 通用参数（>80% 出现率） ----
    served_name = model.split("/")[-1] if "/" in model else model
    base = ["vllm", "serve", weight_path,
            "--trust-remote-code",
            "--host", "0.0.0.0",
            "--port", str(_DEFAULT_PORT),
            "--served-model-name", served_name,
            "--gpu-memory-utilization", "0.90",
            "--max-model-len", str(max_model_len),
            "--max-num-seqs", str(max_num_seqs),
            "--max-num-batched-tokens", str(mnbt),
            ]
    # 模型族参数：布尔开关必须是裸 flag（vLLM 的 store_true 不接值，写成 `--flag True` 会
    # 被 argparse 当未知位置参数直接退出——2026-12-26 真机前审核发现）
    for flag, val in fam_args.items():
        f = f"--{flag.replace('_', '-')}"
        if val is True:
            base.append(f)
        elif val is False or val is None:
            continue
        else:
            base += [f, str(val)]
    if fam_args.get("tool_call_parser"):
        base += ["--enable-auto-tool-choice"]

    def inst(role, name, node, host, eid, npus, extra, topo):
        argv = base + extra
        plan["instances"].append({
            "role": role, "name": name, "node": node, "host": host, "port": _DEFAULT_PORT,
            "engine_id": eid, "npus": npus, "topology": topo,
            "recipe_id": None, "source": "derived", "argv": argv, "docker_argv": [], "env": dict(fam_env),
            "kv_before": None,
        })

    shape = plan["platform"].get("shape")
    if shape == "pd":
        p_hosts, d_hosts = pd_nodes["p"], pd_nodes["d"]
        for i, h in enumerate(p_hosts):
            node = hosts.index(h) if h in hosts else i
            inst("prefill", f"P{i}", node, h, "0" if backend == "memcache" else str(len(plan["instances"])),
                 n, ["--tensor-parallel-size", str(min(n, 8))], {"tp": min(n, 8), "dp": 1, "pp": 1, "pcp": 1})
        for j, h in enumerate(d_hosts):
            node = hosts.index(h) if h in hosts else len(p_hosts) + j
            inst("decode", f"D{j}", node, h, "1" if backend == "memcache" else str(len(plan["instances"])),
                 n, ["--tensor-parallel-size", "2", "--data-parallel-size", str(n // 2),
                     "--data-parallel-size-local", str(n // 2)],
                 {"tp": 2, "dp": n // 2, "pp": 1, "pcp": 1})
    elif len(hosts) == 1:
        inst("single", "node0", 0, hosts[0], "0", n,
             ["--tensor-parallel-size", str(n)], {"tp": n, "dp": 1, "pp": 1, "pcp": 1})
    else:
        # 合并部署多机单引擎：所有节点跑同一个引擎的命令（head 不带 start-rank，worker 带）
        total_dp = len(hosts) * n
        for i, h in enumerate(hosts):
            extra = ["--tensor-parallel-size", "1",
                     "--data-parallel-size", str(total_dp),
                     "--data-parallel-size-local", str(n),
                     "--data-parallel-address", hosts[0]]
            if i > 0:
                extra += ["--data-parallel-start-rank", str(i * n)]
            inst("single", f"node{i}", i, h, "0" if backend == "memcache" else str(i), n, extra,
                 {"tp": 1, "dp": total_dp, "pp": 1, "pcp": 1})
    contract.add_gate(plan, "NO-RECIPE", "RISK",
                      f"未命中官方 recipe：参数按规则库合成（模型族={fam}，场景={scene_key}，"
                      f"mml={max_model_len}，seqs={max_num_seqs}，mnbt={mnbt}）。"
                      f"建议先与相近的官方配置对拍确认。", "derived")


def _pool(plan: Dict[str, Any]) -> None:
    backend = plan["kv_backend"]["type"]
    level = plan["kv_backend"]["level"]
    policy = kb.load_policy()["backends"][backend]
    # R10-b：合并部署下的池化连接器配置没有任何 recipe 依据（25 个池化 point 全部 PD 分离），
    # 按 policy 的 p 侧（kv_producer）注入，首台真机确认
    if (plan["platform"].get("shape") or "colocated") != "pd":
        contract.add_gate(plan, "POOL-COLOCATED", "RISK",
                          "合并部署下的池化连接器配置无 recipe 依据（25 个池化 point 全部 PD 分离）："
                          "已按 policy p 侧（kv_producer）注入，首台真机确认", "kb")
    if backend == "mooncake":
        plan["kv_backend"]["per_node_ssd_gib"] = kb.load_policy()["defaults"]["mooncake_ssd_per_node_gb"] if level == 3 else 0
    else:
        plan["kv_backend"]["per_node_ssd_gib"] = 0
    plan["kv_backend"]["capacity_owner"] = policy["capacity_owner"]
    if backend == "memcache":
        # MemCache 主备由 policy.meta_ha.enable 决定：plan 字段必须跟随 policy，否则 plan 说主备而生成的
        # ock.mmc.meta.ha.enable 又是另一个值（S12 同类问题）。当前 policy=false（2026-12-27 真机实锤：
        # 只翻开关会报 META_POD_NAME 缺失、ConfigStore 非 HaConfigStore；真主备需 etcd:// + META_POD_NAME + 双实例）。
        plan["kv_backend"]["master_ha"] = bool((policy.get("meta_ha") or {}).get("enable", False))
    plan["kv_backend"]["master_addr"] = ("etcd://@P0_IP@:2379" if backend == "mooncake" and plan["kv_backend"]["master_ha"]
                                         else "@P0_IP@:" + str(policy["ports"].get("master_rpc", policy["ports"].get("meta"))))
    series = str(plan["platform"].get("server_type") or "")
    connector = {side: kb.pool_connector(kb.load_policy(), backend, series, side) for side in ("p", "d")}
    contract.set_value(plan, "kv_backend.connector", connector, "kb", evidence="pool_policy.json")
    if backend == "memcache":
        ids = [str(i.get("engine_id")) for i in plan["instances"] if i.get("role") == "single"]
        if len(ids) != len(set(ids)):
            contract.add_gate(plan, "ENGINE-ID-DUP", "RISK",
                              "MemCache 按 R5 口径 P/single 全为 0；多个独立 single 引擎共用同一 engine_id，"
                              "是否可用于多机池路由需首台真机确认（与 14 号 Checklist 的“每实例唯一”口径冲突）", "kb")
    contract.set_value(plan, "kv_backend.p2p", policy["p2p"], "kb", evidence="pool_policy.json")
    contract.set_value(plan, "kv_backend.startup", policy["startup"], "kb")
    for key, gate in policy.get("gates", {}).items():
        if key == "level3" and level == 3:
            contract.add_gate(plan, f"POOL-{key}", gate["level"], gate["msg"], "kb")
        if key == "holder_multi_node" and plan["platform"]["nodes"] > 1:
            contract.add_gate(plan, f"POOL-{key}", gate["level"], gate["msg"], "kb")
    hw = contract.HARDWARE[plan["platform"]["server_type"]]
    per_node = plan["kv_backend"]["per_node_dram_gib"]
    for host, mem in plan["infra"]["memory"]["per_node_gb"].items():
        if mem and per_node >= mem:
            contract.add_gate(plan, "POOL-HOST-MEM", "BLOCK",
                              f"{host}: 每台池 {per_node}GiB ≥ 主机内存 {mem}GiB", "derived")
        elif mem and per_node > mem * 0.5:
            contract.add_gate(plan, "POOL-HOST-MEM-RATIO", "RISK",
                              f"{host}: 每台池 {per_node}GiB 占主机内存 {mem}GiB 的 {per_node / mem:.0%}", "derived")
    if backend == "memcache" and hw.get("hugepages"):
        contract.add_gate(plan, "POOL-HUGEPAGES", "RISK",
                          f"A2 MemCache {hw['memcache_protocol']} 需 {hw['hugepages']} 大页（环境检查 POOL06 判定）", "kb")


def _liveness(plan: Dict[str, Any]) -> None:
    """按 plan 镜像版本查版本矩阵：absent → BLOCK（带 replaced_by），unknown → RISK。"""
    image = plan["model"]["inference_image"] or ""
    version = engine_version_of(image)
    plan["model"]["engine_version"] = version
    # 镜像新于版本矩阵基线：tag 带版本号且新于基线（如 v0.99.0）、或 nightly 无版本号。
    # 规格第 2 轮第 14 条：按基线版本核对的同时必须给 IMAGE-NEWER 提示（用户知道参数按旧口径检查）。
    m = _VERSION_TAG.search(image)
    tag = m.group(1) if m else None
    newer = version == contract.V1_BASE_IMAGE_TAG and (
        (tag is not None and _version_tuple(tag) > _version_tuple(contract.V1_BASE_IMAGE_TAG))
        or (tag is None and "nightly" in image))
    names: Dict[Tuple[str, str], List[str]] = {}
    for inst in plan["instances"]:
        for a in inst.get("argv", []):
            if isinstance(a, str) and a.startswith("--"):
                names.setdefault((a, "cli"), []).append(inst["name"])
        for k in (inst.get("env") or {}):
            names.setdefault((k, "env"), []).append(inst["name"])
    for k in (kb.load_policy()["backends"][plan["kv_backend"]["type"]].get("env") or {}):
        names.setdefault((k, "env"), []).append("pool")
    results = []
    counts = {"present": 0, "absent": 0, "unknown": 0, "not_in_matrix": 0}
    for (name, kind), used in sorted(names.items()):
        rec = kb.matrix_lookup("vllm_ascend_params", name, kind)
        if not rec:
            rec = kb.matrix_lookup("kv_pool_params", name, kind)
            if rec:
                rec = dict(rec, versions={"v0.34.0rc1": (rec.get("versions") or {}).get("v0.34.0rc1", "present")})
        if not rec:
            counts["not_in_matrix"] += 1
            results.append({"name": name, "kind": kind, "status": "not_in_matrix", "used_by": sorted(set(used))})
            continue
        status = (rec.get("versions") or {}).get(version)
        if status is None:
            alt = contract.V1_BASE_IMAGE_TAG if version != contract.V1_BASE_IMAGE_TAG else None
            status = (rec.get("versions") or {}).get(alt) if alt else None
        status = status or "unknown"
        counts[status] = counts.get(status, 0) + 1
        entry = {"name": name, "kind": kind, "status": status, "version": version,
                 "renamed_to": rec.get("renamed_to"), "replaced_by": rec.get("replaced_by"),
                 "used_by": sorted(set(used))}
        results.append(entry)
        if status in ("absent", "renamed"):
            hint = rec.get("replaced_by") or rec.get("renamed_to")
            contract.add_gate(plan, "PARAM-ABSENT", "BLOCK",
                              f"{name} 在 {version} 不存在" + (f"；替代：{hint}" if hint else ""), "kb")
    plan["param_liveness"] = {"image": image, "version": version, "newer_than_matrix": newer,
                              "counts": counts, "params": results}
    if counts["unknown"]:
        contract.add_gate(plan, "PARAM-UNKNOWN", "RISK",
                          f"{counts['unknown']} 个参数在 {version} 的版本矩阵中为 unknown（源码未能核实）", "kb")
    if newer:
        contract.add_gate(plan, "IMAGE-NEWER", "RISK",
                          f"镜像 {image} 新于版本矩阵基线 {contract.V1_BASE_IMAGE_TAG}，参数按 0.34 口径检查", "kb")
    # I-003：浮动 tag（nightly-main / latest 等，无版本或日期锚定）无法复现 recipe 实测版本
    tag = image.rsplit("/", 1)[-1]
    if ":" in tag:
        tag = tag.split(":", 1)[1]
    if tag and not re.search(r"\d", tag) and ("nightly" in tag.lower() or tag.lower() in ("main", "latest", "dev")):
        contract.add_gate(plan, "IMAGE-FLOAT", "RISK",
                          f"镜像 {image} 的 tag {tag!r} 为浮动 tag（无版本/日期锚定），无法复现 recipe 实测版本；"
                          f"建议固定到带版本或日期的 tag（I-003）", "kb")


def _gates_topology(plan: Dict[str, Any]) -> None:
    hw = contract.HARDWARE[plan["platform"]["server_type"]]
    for inst in plan["instances"]:
        if inst["role"] == "capacity-only":
            continue
        if inst["npus"] > hw["logical_npus_per_node"]:
            contract.add_gate(plan, "TOPO-NPUS", "BLOCK",
                              f"{inst['name']}: 每节点 {inst['npus']} 个 NPU worker > 单机逻辑 NPU {hw['logical_npus_per_node']}", "derived")
    st = plan["platform"]["server_type"]
    if st == "A2" and plan["kv_backend"]["type"] == "memcache":
        contract.add_gate(plan, "LINK-NIC", "RISK", "A2 走 RoCE：业务网卡必须明确（环境检查 ROCE-001 判定）", "kb")


# ---------------------------------------------------------------------------
# 启动关键规则第 6 节 G01–G15：生成前校验（对拍后补齐的 15 项生成器缺口）
# ---------------------------------------------------------------------------
def _flag_int(argv: List[str], flag: str, default: Optional[int] = None) -> Optional[int]:
    v = _argv_flag(argv, flag)
    if v is None:
        return default
    try:
        return int(str(v))
    except ValueError:
        return default


def _visible_devices(inst: Dict[str, Any]) -> Optional[List[str]]:
    v = (inst.get("env") or {}).get("ASCEND_RT_VISIBLE_DEVICES")
    if not v or "$" in str(v):
        return None            # 未写 / 现场注入占位符：设备数未知
    return [x for x in str(v).replace(" ", "").split(",") if x]


def _dp_mode_of(argv: List[str]) -> str:
    """G02/G03：DP 负载均衡方式识别（S2-01/S2-05，vLLM 入口隐式选定）。

    external_lb : 写了 --data-parallel-rank 或 --data-parallel-external-lb（一进程一 rank）
    multi_port  : 写了 --data-parallel-multi-port-external-lb（监督进程拉起 dp_local 个子进程）
    multi_node  : 写了 --nnodes>1（多机单引擎 TP/PCP，head/worker）
    internal    : 以上都没写（默认：一条命令管本机多个 DP rank）
    """
    if "--data-parallel-rank" in argv or "--data-parallel-external-lb" in argv:
        return "external_lb"
    if "--data-parallel-multi-port-external-lb" in argv:
        return "multi_port"
    if _flag_int(argv, "--nnodes", 1) and _flag_int(argv, "--nnodes", 1) > 1:
        return "multi_node"
    return "internal"


def _http_ports_of(inst: Dict[str, Any]) -> List[int]:
    """实例对外 HTTP 端口集合（外部 LB / 单进程 1 个；多端口按 dp_local 展开）。"""
    port = inst.get("port")
    if not port:
        return []
    argv = inst.get("argv") or []
    if inst.get("dp_mode") == "multi_port":
        n = _flag_int(argv, "--data-parallel-size-local", 1) or 1
        return [int(port) + k for k in range(n)]
    return [int(port)]


def _gates_startup_rules(plan: Dict[str, Any]) -> None:
    """启动关键规则.md 第 6 节列出的 15 项生成器校验缺口（G01–G15）。

    G01/G03 拓扑乘积与可见设备、G02/G14 DP 方式与多机一致性、G04 headless 不作访问目标、
    G05 engine_id 引擎内一致、G06 router 条目、G07 矩阵外参数、G09 hif8 附带条件、
    G10 连接器结构、G11 环境变量格式、G13 同机端口唯一、G12 端口清单进 envcheck。
    G08（P/D TP 整除）证据冲突未实测，只记 RISK 不拦截（见 启动关键规则.md §5）。
    """
    hw = contract.HARDWARE[plan["platform"]["server_type"]]
    logic = hw["logical_npus_per_node"]
    backend = plan["kv_backend"]["type"]
    ports_used: Dict[Tuple[str, int], List[str]] = {}
    node_workers: Dict[str, int] = {}
    http_by_host: Dict[str, List[int]] = {}
    dp_groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    engine_groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    envcheck_ports: set = set()
    for inst in plan["instances"]:
        if inst["role"] == "capacity-only":
            continue
        argv = inst.get("argv") or []
        # G02：DP 方式识别进 plan（渲染器 / 校验按方式分支）
        inst["dp_mode"] = _dp_mode_of(argv)
        tp = _flag_int(argv, "--tensor-parallel-size", 1) or 1
        pp = _flag_int(argv, "--pipeline-parallel-size", 1) or 1
        pcp = _flag_int(argv, "--prefill-context-parallel-size", 1) or 1
        dcp = _flag_int(argv, "--decode-context-parallel-size", 1) or 1
        dp_local = 1
        if inst["dp_mode"] != "external_lb":
            # 内部 LB：本机承担的 rank 数；不写 local 时单节点写的是全局 DP（都是本机的）
            dp_local = (_flag_int(argv, "--data-parallel-size-local", None)
                        or _flag_int(argv, "--data-parallel-size", None) or 1)
        nnodes = _flag_int(argv, "--nnodes", 1) or 1
        # S2-02：外部 LB 下 dp_local 必须是 1（或不写）
        if inst["dp_mode"] == "external_lb" and _flag_int(argv, "--data-parallel-size-local", None) not in (None, 1):
            contract.add_gate(plan, "DP-EXTLB-LOCAL", "BLOCK",
                              f"{inst['name']}: 外部 LB 方式（--data-parallel-rank）下 --data-parallel-size-local "
                              f"必须是 1（S2-02）", "kb")
        product = tp * pp * pcp * dp_local
        # G01/G03（S3-12/C01）：可见设备数 == tp × pp × pcp × dp_local（多机单引擎 × nnodes）
        vis = _visible_devices(inst)
        if vis is not None:
            expect = len(vis) * nnodes
            if product != expect:
                level = "BLOCK" if product > expect else "RISK"
                contract.add_gate(plan, "TOPO-PRODUCT", level,
                                  f"{inst['name']}: 可见设备 {len(vis)} × nnodes {nnodes} ≠ tp{tp}×pp{pp}×pcp{pcp}×dp_local{dp_local}"
                                  f"={product}（S3-12/C01）", "derived")
            if len(set(vis)) != len(vis):
                contract.add_gate(plan, "VIS-DEVICES-DUP", "RISK",
                                  f"{inst['name']}: ASCEND_RT_VISIBLE_DEVICES 有重复设备（S4-01）", "derived")
        node_workers[inst["host"]] = node_workers.get(inst["host"], 0) + max(1, product // max(1, nnodes))
        # G13（S3-05）：同机 HTTP 端口互不相同
        for p in _http_ports_of(inst):
            ports_used.setdefault((inst["host"], p), []).append(inst["name"])
            envcheck_ports.add(p)
            http_by_host.setdefault(inst["host"], []).append(p)
        if inst.get("dp_mode") == "external_lb":
            envcheck_ports.add(_flag_int(argv, "--data-parallel-rpc-port", 0) or 0)
            # G05/G14（S3-03/S3-04）：外部 LB 组的 rank 覆盖 0..dp_size-1、engine_id 组内一致
            key = (inst["role"], str(_argv_flag(argv, "--data-parallel-address") or ""),
                   str(_flag_int(argv, "--data-parallel-rpc-port", 0)))
            g = dp_groups.setdefault(key, {"names": [], "ranks": set(), "sizes": set(), "engine_ids": set()})
            g["names"].append(inst["name"])
            rank = _flag_int(argv, "--data-parallel-rank")
            if rank is not None:
                g["ranks"].add(rank)
            g["sizes"].add(_flag_int(argv, "--data-parallel-size", 1) or 1)
            if inst.get("engine_id") is not None:
                g["engine_ids"].add(str(inst["engine_id"]))
        if inst.get("dp_mode") == "multi_node":
            # G14（S3-09）：多机单引擎的 node-rank 0..N-1 各一次；非 0 带 --headless
            mkey = (inst["role"], str(_argv_flag(argv, "--master-addr") or ""))
            g = engine_groups.setdefault(mkey, {"names": [], "ranks": [], "nnodes": set(), "headless": []})
            g["names"].append(inst["name"])
            g["ranks"].append(_flag_int(argv, "--node-rank", 0) or 0)
            g["nnodes"].add(nnodes)
            g["headless"].append("--headless" in argv)
        # G11（S4-01/S4-02）：环境变量格式（$占位符跳过——现场注入）
        if vis is not None and "$" not in str((inst.get("env") or {}).get("ASCEND_RT_VISIBLE_DEVICES")) \
                and any(not x.isdigit() for x in vis):
            contract.add_gate(plan, "ENV-FORMAT", "RISK",
                              f"{inst['name']}: ASCEND_RT_VISIBLE_DEVICES 应为逗号分隔的设备号列表（S4-01）", "derived")
        tmo = (inst.get("env") or {}).get("ASCEND_TRANSFER_TIMEOUT")
        if tmo is not None and "$" not in str(tmo) and not str(tmo).isdigit():
            contract.add_gate(plan, "ENV-FORMAT", "RISK",
                              f"{inst['name']}: ASCEND_TRANSFER_TIMEOUT 以毫秒计，应为整数（S4-02）", "derived")
        # G09（S2-11）：hif8 精度要求 PCP、DCP 为 1
        kvdt = (_argv_flag(argv, "--kv-cache-dtype") or "").lower()
        if kvdt == "hif8" and (pcp > 1 or dcp > 1):
            contract.add_gate(plan, "HW-DTYPE-HIF8", "BLOCK",
                              f"{inst['name']}: hif8 精度要求 --prefill-context-parallel-size 与 "
                              f"--decode-context-parallel-size 为 1（S2-11）", "kb")
        # G10（S5-01/S5-04）：连接器必须有 kv_role；MemCache 池化必须显式写 backend
        cfg = inst.get("kv_before")
        if isinstance(cfg, dict) and cfg:
            subs = [cfg] + [c for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
                            if isinstance(c, dict)]
            for c in subs:
                if c.get("kv_connector") and not c.get("kv_role") and c is not cfg:
                    contract.add_gate(plan, "KV-ROLE", "BLOCK",
                                      f"{inst['name']}: 子连接器 {c.get('kv_connector')} 设了连接器但缺 kv_role（S5-01）", "kb")
                if c.get("kv_connector") in ("AscendStoreConnector", "AscendMemConnector"):
                    b = (c.get("kv_connector_extra_config") or {}).get("backend")
                    if b and b != backend:
                        contract.add_gate(plan, "KV-BACKEND", "RISK",
                                          f"{inst['name']}: 原 recipe 池连接器 backend={b} 与所选后端 {backend} 不同，"
                                          f"注入时统一为 {backend}（S5-04）", "derived")
                    if not b and backend == "memcache":
                        contract.add_gate(plan, "KV-BACKEND", "BLOCK",
                                          f"{inst['name']}: MemCache 池化必须显式写 backend=memcache（S5-04）", "kb")
            # kv_port 进端口清单（G12）
            if cfg.get("kv_port"):
                try:
                    envcheck_ports.add(int(cfg["kv_port"]))
                except (TypeError, ValueError):
                    pass
    # G01/C01：每节点 worker 合计不得超过单机逻辑 NPU（不足是合法的部分节点部署——
    # 26 条官方 recipe 就是部分节点部署，如 A3 上 tp=2；只拦超出）
    for host, workers in node_workers.items():
        if workers > logic:
            contract.add_gate(plan, "TOPO-PRODUCT", "BLOCK",
                              f"{host}: 各实例 worker 合计 {workers} > 单机逻辑 NPU {logic}（C01）", "derived")
    # G13：同机端口冲突
    for (host, port), names in sorted(ports_used.items()):
        if len(names) > 1:
            contract.add_gate(plan, "PORT-DUP", "BLOCK",
                              f"{host}:{port} 被 {len(names)} 个实例占用：{names}（S3-05）", "derived")
    # G05/G14：外部 LB 组一致性
    for key, g in dp_groups.items():
        if len(g["sizes"]) > 1:
            contract.add_gate(plan, "DP-GROUP", "BLOCK",
                              f"外部 LB 组 {key[0]}（{','.join(g['names'])}）--data-parallel-size 不一致：{sorted(g['sizes'])}（S3-03）", "derived")
        if g["ranks"] and g["sizes"]:
            size = max(g["sizes"])
            if g["ranks"] != set(range(size)):
                contract.add_gate(plan, "DP-RANK", "RISK",
                                  f"外部 LB 组 {key[0]}（{','.join(g['names'])}）rank 集合 {sorted(g['ranks'])} "
                                  f"≠ 0..{size - 1}（S3-03）", "derived")
        if len(g["engine_ids"]) > 1:
            contract.add_gate(plan, "ENGINE-ID", "BLOCK",
                              f"外部 LB 组 {key[0]}（{','.join(g['names'])}）engine_id 不一致：{sorted(g['engine_ids'])}（S3-07）", "derived")
    # G14：多机单引擎 headless / node-rank
    for key, g in engine_groups.items():
        if len(g["nnodes"]) > 1 or not g["ranks"]:
            continue
        n = max(g["nnodes"])
        if sorted(g["ranks"]) != list(range(n)):
            contract.add_gate(plan, "NODE-RANK", "RISK",
                              f"多机单引擎 {key[0]}（{','.join(g['names'])}）node-rank {sorted(g['ranks'])} "
                              f"≠ 0..{n - 1}（S2-16）", "derived")
        for name, rank, headless in zip(g["names"], g["ranks"], g["headless"]):
            if rank == 0 and headless:
                contract.add_gate(plan, "HEADLESS", "BLOCK",
                                  f"{name}: node-rank 0（首节点）不应带 --headless（S3-09）", "kb")
            if rank and rank != 0 and not headless:
                contract.add_gate(plan, "HEADLESS", "RISK",
                                  f"{name}: node-rank {rank} 非 0 节点必须带 --headless（S3-09）", "kb")
    # Q4-08：P 侧与 D 侧 --max-model-len 的大小关系——MemCache 实测样例 D 侧可以大于 P 侧
    #（128K 时 P=130000、D=200000），但 D 侧小于 P 侧时 KV 传输放不下 P 的更长上下文，提示确认
    p_mml = [x for x in (_flag_int(i.get("argv") or [], "--max-model-len") for i in plan["instances"]
                          if i.get("role") == "prefill") if x is not None]
    d_mml = [x for x in (_flag_int(i.get("argv") or [], "--max-model-len") for i in plan["instances"]
                          if i.get("role") == "decode") if x is not None]
    if p_mml and d_mml and min(d_mml) < max(p_mml):
        contract.add_gate(plan, "PD-MAX-MODEL-LEN", "RISK",
                          f"D 侧 --max-model-len 最小 {min(d_mml)} < P 侧最大 {max(p_mml)}："
                          f"D 侧放不下 P 的更长上下文，请确认（MemCache 实测样例为 D ≥ P）", "derived")
    # G06（S3-13/S3-14）：router 条目与实例端口一致
    router = (plan.get("router") or {}).get("argv") or []
    if router:
        def _argv_list(flag: str) -> List[str]:
            if flag in router:
                i = router.index(flag)
                out = []
                for t in router[i + 1:]:
                    if t.startswith("--"):
                        break
                    out.append(t)
                return out
            return []
        for hflag, pflag in (("--prefiller-hosts", "--prefiller-ports"), ("--decoder-hosts", "--decoder-ports")):
            hosts_l, ports_l = _argv_list(hflag), _argv_list(pflag)
            if len(hosts_l) != len(ports_l):
                contract.add_gate(plan, "ROUTER", "BLOCK",
                                  f"router {hflag}（{len(hosts_l)}）与 {pflag}（{len(ports_l)}）个数不等（S3-13）", "derived")
            try:
                pset = sorted({int(x) for x in ports_l})
            except ValueError:
                pset = []
            want = sorted({p for h, ps in http_by_host.items() for p in ps
                           if (hflag == "--decoder-hosts") == (plan_role_of_host(plan, h) == "decode")})
            # 集合比较（多机单引擎只有 node-rank 0 对外、同端口多主机都算 1 个端点）；
            # router 多列的端口（老式 recipe 的副本扩缩容端口）不算不一致，
            # 实例端口不在 router 列表里才是 router 连不到实例。
            if pset and want and not set(want) <= set(pset):
                contract.add_gate(plan, "ROUTER-PORTS", "RISK",
                                  f"router {pflag} {pset} 未覆盖实例 HTTP 端口 {want}（S3-14）", "derived")
        envcheck_ports.update(_argv_ints(router, "--port"))
    # G07：版本矩阵外参数至少提示
    nim = (plan.get("param_liveness", {}).get("counts") or {}).get("not_in_matrix", 0)
    if nim:
        names = sorted({p["name"] for p in plan["param_liveness"]["params"] if p["status"] == "not_in_matrix"})
        contract.add_gate(plan, "PARAM-NOT-IN-MATRIX", "RISK",
                          f"{nim} 个参数不在版本矩阵里（无版本证据）：{', '.join(names[:8])}"
                          + ("…" if len(names) > 8 else ""), "kb")
    # G12：环境检查端口清单从 plan 实际端口推导（不再用固定 16 个端口）
    pol_ports = kb.load_policy()["backends"][backend].get("ports") or {}
    envcheck_ports.update(int(v) for v in pol_ports.values())
    if backend == "mooncake" and plan["kv_backend"].get("master_ha"):
        envcheck_ports.update((2379, 2380))
    if http_by_host and not ((plan.get("router") or {}).get("argv")):
        envcheck_ports.add(8000)          # 无 router 段时生成器用 $ROUTER_PORT 默认 8000
    envcheck_ports.discard(0)
    plan["envcheck"] = {"ports": sorted(envcheck_ports)}


def _argv_ints(argv: List[str], flag: str) -> List[int]:
    v = _argv_flag(argv, flag)
    if v is None:
        return []
    try:
        return [int(v)]
    except (TypeError, ValueError):
        return []


def plan_role_of_host(plan: Dict[str, Any], host: str) -> str:
    for inst in plan["instances"]:
        if inst.get("host") == host and inst.get("role") in ("prefill", "decode", "single"):
            return inst["role"]
    return ""


# 硬件 × KV 精度支持矩阵（来源：三库一表/rules/constraints.yaml C04，指导书 §6 表6.1 第4行 + 表4.2 乙-5）
# 注意：fp8_e4m3 / fp8_e5m2 是 fp8 的子格式，官方 recipe（如 GLM5.3/ascend_910b_core_python）在 A2 上也用了
# fp8_e4m3——与指导书"A2 只支持 [bfloat16, int8]"矛盾。此处 A2 保留 fp8 子格式但标 RISK，等硬件分档
# 频率统计（param-freq-hw agent）出结果后再定。
_KV_DTYPE_SUPPORT = {
    "A2": {"bfloat16", "int8", "auto", "bf16", "fp8_e4m3", "fp8_e5m2"},
    "A3": {"bfloat16", "int8", "fp8", "fp8_e4m3", "fp8_e5m2", "auto", "bf16"},
    "A5": {"bfloat16", "int8", "fp8", "fp8_e4m3", "fp8_e5m2", "auto", "bf16", "mxfp8", "hif8"},
}
# A2 上使用 fp8 子格式的 recipe 是官方的（GLM5.3 core_python），但指导书说 A2 不支持 fp8——待真机确认
_FP8_SUBFORMATS = {"fp8_e4m3", "fp8_e5m2"}


def _gates_hardware_precision(plan: Dict[str, Any]) -> None:
    """硬件 × KV 精度门禁：kv-cache-dtype / indexer_kv_dtype 不得超出卡型支持的档位（C04 BLOCK）。

    防止 A2 上配 fp8（静默降 bf16、意图被无声忽略）之类的乌龙。
    """
    series = plan["platform"]["server_type"]
    supported = _KV_DTYPE_SUPPORT.get(series)
    if not supported:
        return
    for inst in plan["instances"]:
        if inst["role"] == "capacity-only":
            continue
        argv = inst.get("argv") or []
        # 1) --kv-cache-dtype
        kvdt = _argv_flag(argv, "--kv-cache-dtype")
        if kvdt and kvdt.lower() not in supported:
            contract.add_gate(plan, "HW-DTYPE", "BLOCK",
                              f"{inst['name']}: kv-cache-dtype={kvdt} 不被 {series} 支持"
                              f"（{series} 支持: {sorted(x for x in supported if x != 'bf16')}）"
                              f"——静默降级 bf16，意图被无声忽略", "kb")
        elif kvdt and series == "A2" and kvdt.lower() in _FP8_SUBFORMATS:
            contract.add_gate(plan, "HW-DTYPE", "RISK",
                              f"{inst['name']}: A2 上使用 {kvdt}——指导书说 A2 不支持 fp8，"
                              f"但官方 recipe（如 GLM5.3 core_python）确实用了；待真机确认是否真的可用", "kb")
        # 2) --attention-config 里的 indexer_kv_dtype
        attn = _argv_flag(argv, "--attention-config")
        if attn:
            try:
                a = json.loads(attn) if isinstance(attn, str) else attn
                idx_dt = (a or {}).get("indexer_kv_dtype")
                if idx_dt and str(idx_dt).lower() not in supported:
                    contract.add_gate(plan, "HW-IDX-DTYPE", "BLOCK",
                                      f"{inst['name']}: indexer_kv_dtype={idx_dt} 不被 {series} 支持（C04）", "kb")
            except (ValueError, TypeError):
                pass


def build_plan(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """返回 (plan, errors)。errors 非空表示输入不合法。"""
    try:
        inp, resolved = contract.normalize_input(raw)
    except contract.ContractError as exc:
        return {}, [str(exc)]
    plan = contract.new_plan(inp)
    plan["metadata"]["resolved"] = {k: v for k, v in resolved.items() if not k.startswith("_")}
    for w in (resolved.get("_warnings") or {}).values():
        contract.add_gate(plan, "INPUT-SSD", "RISK", str(w.get("value")), "derived")

    hosts = [n["host"] for n in inp["nodes"]]
    plan["platform"]["hosts"] = hosts
    plan["model"]["family"] = kb.family_of(inp["model"])
    # I-002：用户填写的镜像优先（source=user）。recipe 镜像只在用户未填时生效，
    # 不再无条件覆盖用户输入（set_value 按 source 优先级自动拒绝 recipe/default 覆盖）。
    if str(inp.get("image") or "").strip():
        contract.set_value(plan, "model.inference_image", str(inp["image"]).strip(), "user",
                           note="用户填写的推理镜像；recipe 镜像不覆盖（I-002）")
    scenes = kb.load_scenes()
    prof = scenes.get(inp["scene"]) or contract.scene_profile(inp["scene"])
    # 目标并发（D-08）：高级区可改；不给时按场景画像默认
    concurrency = inp.get("concurrency")
    workload = {
        "scene": inp["scene"], "input_len_p90": prof.get("input_len_p90"), "input_len_max": prof.get("input_len_max"),
        "output_len_p90": prof.get("output_len_p90"), "output_len_max": prof.get("output_len_max"),
        "concurrency_normal": int(concurrency or prof.get("concurrency_normal") or 8),
        "concurrency_peak": int(concurrency or prof.get("concurrency_peak") or 8),
        "reuse_pct": prof.get("reuse_pct"),
    }
    contract.set_value(plan, "workload", workload, "kb", note=f"场景画像 {inp['scene']}", evidence=prof)

    recipes = kb.load_recipes()
    exclude_id = str(inp.get("exclude_recipe_id") or "").strip()
    if exclude_id:
        recipes = [r for r in recipes if r.recipe_id != exclude_id]
    # P/D 列表留空（source=auto）：按同族 recipe 的 P/D 台数自动拆分服务器列表（定案建议 5a/5b：预填、可改）
    if plan["platform"]["shape"] == "pd" and not (inp["pd_nodes"]["p"] or inp["pd_nodes"]["d"]):
        if len(hosts) < 2:
            return {}, ["PD 分离至少需要 2 台服务器（P 与 D 不同机）；只有 1 台请选合并部署"]
        r0, _ = _match_recipe(recipes, plan, inp["model"], len(hosts))
        need_p = len({i.node for i in r0.instances if i.role == "prefill"}) if r0 else 0
        need_d = len({i.node for i in r0.instances if i.role == "decode"}) if r0 else 0
        if need_p and need_d and need_p + need_d <= len(hosts):
            p_hosts, d_hosts = hosts[:need_p], hosts[need_p:]
            split_note = f"命中 recipe {r0.recipe_id}：服务器列表前 {need_p} 台作 P、其余 {len(hosts) - need_p} 台作 D"
        else:
            half = max(1, len(hosts) // 2)
            p_hosts, d_hosts = hosts[:half], hosts[half:]
            split_note = "未命中 recipe：服务器列表对半拆分"
        inp["pd_nodes"] = {"p": p_hosts, "d": d_hosts}
        # 与契约层用同一个 resolved 键（pd_nodes），避免 platform.pd_nodes 双份记录
        plan["platform"]["pd_nodes"] = inp["pd_nodes"]
        plan["metadata"]["resolved"]["pd_nodes"] = {
            "value": inp["pd_nodes"], "source": "derived",
            "note": f"P/D 留空自动拆分——{split_note}；在表单手填 P/D 列表可覆盖"}
    # PD 分离时按 P+D 台数匹配；合并部署按服务器台数匹配
    match_nodes = (len(inp["pd_nodes"]["p"]) + len(inp["pd_nodes"]["d"])
                   if plan["platform"]["shape"] == "pd" else len(hosts))
    # 界面三级选择的“基础量化档”：只做筛选/校验，默认不写进 plan（保持旧 plan 字节不变）
    if inp.get("quant_tag"):
        contract.set_value(plan, "model.quant_tag", inp["quant_tag"], "user")
    # 用户在并列候选里点选的官方配置（24 号比对第 7 项）：多条完全同分时界面让用户选，
    # 选中的 recipe_id 随输入提交；硬条件（代次、部署形态）仍必须满足
    pin = str(inp.get("recipe_id") or "").strip()
    force_derived = bool(inp.get("force_derived"))
    recipe, hits = (None, []) if force_derived else _match_recipe(recipes, plan, inp["model"], match_nodes)
    # 未命中官方 recipe，或命中但形态（P/D 台数）与输入不一致：按 P/D 分侧选模板
    # （模板来自 recipes；池/router 在渲染期解耦注入，拓扑重算由 P4 修复环完成）
    template_sels = None
    need_template = (not force_derived and not inp.get("disable_template")
                     and (recipe is None or _recipe_shape(recipe) != tpl.shape_key(plan)))
    if need_template and not pin:
        template_sels = _select_templates(plan, inp)
        if template_sels:
            combined = tpl.primary_recipe(template_sels)
            if combined is not None:
                recipe = combined
                hits = _template_hits(template_sels)
    if pin:
        pinned = next((r for r in recipes if r.recipe_id == pin), None)
        if pinned is None:
            return {}, [f"指定的官方配置 {pin!r} 不在知识库里"]
        bad = []
        if pinned.series != plan["platform"]["server_type"]:
            bad.append(f"代次 {pinned.series} ≠ 当前 {plan['platform']['server_type']}")
        if (pinned.deploy == "pd") != (plan["platform"]["shape"] == "pd"):
            bad.append(f"部署形态 {pinned.deploy} 与当前输入不符")
        # 2026-12-29：pin 必须五道门禁，防止“选 A 配方、静默生成 B 模型/机型”
        pm_core, im_core = kb.norm_model_core(pinned.model), kb.norm_model_core(inp["model"])
        if pm_core and im_core and pm_core != im_core:
            bad.append(f"模型 {pinned.model!r} ≠ 当前输入 {inp['model']!r}")
        pm_machine = machine_model_of_recipe(pinned)
        im_machine = plan["platform"].get("machine_model")
        if pm_machine and im_machine and str(pm_machine) != str(im_machine):
            bad.append(f"机型 {pm_machine} ≠ 当前 {im_machine}")
        need_npus = _recipe_need_npus(pinned)
        if need_npus > _npus_per_node(plan):
            bad.append(f"每台需要 {need_npus} 卡，当前每台 {_npus_per_node(plan)} 卡")
        need_nodes = len({i.node for i in pinned.instances})
        if need_nodes > match_nodes:
            bad.append(f"需要 {need_nodes} 台，当前只有 {match_nodes} 台")
        qtag = str((plan.get("model") or {}).get("quant_tag") or "").strip()
        qbase = catalog.base_of(pin)
        if qtag and qbase and qtag != qbase:
            bad.append(f"量化档 {qbase} ≠ 当前选择 {qtag}")
        if bad:
            return {}, [f"指定的官方配置 {pin!r} 与当前输入不符：" + "；".join(bad)]
        recipe = pinned
        contract.set_value(plan, "model.inference_image", pinned.image, "recipe", evidence=pinned.recipe_id)
    # selected 只表示“精确命中官方 recipe”；模板路径单独记在 metadata.template
    plan["metadata"]["recipe"] = {"selected": None if template_sels else (recipe.recipe_id if recipe else None),
                                  "hits": hits,
                                  "corpus": {"recipes": len(recipes), "docs_with_commands": len(kb.docs_with_commands())}}
    if recipe:
        contract.set_value(plan, "model.inference_image", recipe.image, "recipe", evidence=recipe.recipe_id)
        contract.set_value(plan, "model.name", recipe.model or inp["model"], "recipe", note="官方 recipe 的模型标识")
        mml = None
        for inst in recipe.instances:
            mml = _argv_flag(inst.argv, "--max-model-len")
            if mml:
                break
        if mml:
            contract.set_value(plan, "workload.max_model_len", int(mml), "recipe", evidence=recipe.recipe_id)
        q = None
        for inst in recipe.instances:
            q = _argv_flag(inst.argv, "--quantization")
            kvd = _argv_flag(inst.argv, "--kv-cache-dtype")
            if q or kvd:
                q = f"{q or ''}{'/kv=' + kvd if kvd else ''}"
                break
        if q:
            contract.set_value(plan, "model.quantization", q, "recipe", evidence=recipe.recipe_id)
        # .129 真机测试 #7：权重路径与官方配置量化版本不匹配 → RISK（如 w8a8c8 配方配了 w8a8 权重）
        wp = str(inp.get("weight_path") or "")
        _quant_variants = ("w8a8c8", "w8a8", "w4a8", "w4a16", "w8a16", "bf16", "mxfp8", "fp8", "mxfp4")
        wp_q = next((v for v in _quant_variants if v in wp.lower()), "")
        rq = (q or "").lower()
        if wp_q and rq and wp_q not in rq and rq not in wp_q:
            contract.add_gate(plan, "WEIGHT-QUANT", "RISK",
                              f"权重路径含 {wp_q!r} 但命中的官方配置量化为 {q!r}——"
                              f"权重精度与配置可能不匹配，请确认权重目录是否正确（.129 #7）",
                              "kb", keys=["weight_path"])
        if template_sels:
            # 模板路径：台数不匹配由修复环“裁剪/复制”处理，不在这里报 TOPO-NODES
            plan["metadata"]["_template_mode"] = True
        _instances_from_recipe(plan, recipe, hosts)
        if template_sels:
            tpl.annotate(plan, template_sels)
            tpl.apply_origins(plan, template_sels)
            non_exact = [s for s in template_sels.values() if s.confidence != "exact"]
            if non_exact:
                contract.add_gate(
                    plan, "TEMPLATE-BORROW", "RISK",
                    "未命中官方 recipe，按最近模板生成："
                    + "；".join("%s 侧 %s（%s，distance=%.2f）" % (
                        s.side, (s.template.get("key") or {}).get("model"),
                        s.confidence, s.distance) for s in non_exact),
                    "template")
        _fix_static_kv_dtype(plan)
    else:
        tested = kb.load_policy()["tested_images"][plan["kv_backend"]["type"]]
        contract.set_value(plan, "model.inference_image", tested, "default", note="未命中 recipe，用实测镜像")
        _instances_derived(plan, hosts, inp["model"])

    # 官方配置（或推导结果）自己用了哪些参数：在应用调优参数之前留底，供 N01（官方原值不拦截）
    # 和内层键版本检查（矩阵与官方配置冲突时只提示）判断"这个键是不是官方配置带来的"
    plan["metadata"]["recipe_usage"] = _recipe_usage(plan)

    # ---- 性能高级参数内核（22 号 §2.6）：启动命令的改写顺序 ----
    # 1. 复制官方配置的启动命令（_instances_from_recipe 已完成）
    plan["diff"] = {"user": [], "user-raw": [], "auto": []}
    ctx = _tuning_context(plan, recipe)                       # 命中官方配置时各参数的预填值 = 官方配置实际取值
    _apply_pool_tuning(plan, inp.get("tuning") or {}, ctx)    # H 组不写启动命令，先落到方案里（按出现条件逐个核对）
    _pool(plan)                                               # 4. 注入池化（容量与连接器策略；脚本渲染时套连接器）
    _apply_tuning(plan, inp.get("tuning") or {}, ctx)         # 2. 应用 tuning（含并行度联动重算）
    _apply_raw_args(plan, inp.get("raw_args") or [])          # 3. 应用 raw_args
    if template_sels:
        # 策略规则：env 骨架、网卡名、节点 IP、场景长度（只补缺失，不覆盖模板/用户值）
        # 生成只跑 policy/preference；invariant 由 kernel.audit_plan 做审计，避免生成期误拦
        rule_engine.run(plan, exclude=_RULE_COVERED, layers=("policy", "preference"))
        # 修复环：拓扑重算、节点覆盖、端口/engine_id/kv_role/池容量（可配置轮次）
        if not inp.get("disable_repair"):
            repair_loop.run(plan)
        origins.backfill_missing(plan, "user")                # tuning/raw_args 新写入的参数记 user
    # 模板借用/裁剪后拓扑变了：连接器的 prefill/decode 声明必须跟实际并行度同步
    _sync_connector_decls(plan, plan["diff"]["auto"])
    _sync_kv_argv(plan)                                        # kv_before 的改写同步回启动命令（UI D1）
    _sync_instance_npus(plan)                                  # 并行度改动后 npus 与 topology 对齐（验收客户端数）
    _assign_engine_ids(plan)                                   # 引擎分组以最终 argv 为准（模板/recipe 混用时也一致）
    refresh_param_values(plan)
    _liveness(plan)
    _gates_leaf_versions(plan)                                # 内层键的版本检查（19 号 §4.2、L41）
    _gates_topology(plan)
    _gates_topology_layers(plan)                              # 5. 拓扑乘积两层核对（21 号 §3.4）
    _gates_hardware_precision(plan)
    # 启动关键规则 G01–G15（含 headless/G02-G04、端口清单 G12、DP 方式 G03 等）
    _gates_startup_rules(plan)
    _gates_tuning_hints(plan)
    # 连接器结构、拓扑声明核对、参数组合检查：读取的是应用调优参数并套上池化连接器之后的配置
    _gates_connector(plan)
    _gates_combos(plan, inp, recipe)
    _gates_deprecated_input(plan, inp, recipe)

    # G04：--headless 节点不作为访问目标（多机单引擎只有 node-rank 0 对外服务）
    plan["acceptance"]["targets"] = sorted(
        {f"{i['host']}:{i['port']}" for i in plan["instances"]
         if i["port"] and "--headless" not in (i.get("argv") or [])})
    # Q4-07：压测请求长度不得超出 --max-model-len（否则请求会被引擎拒绝）
    mml = plan["workload"].get("max_model_len")
    im, om = plan["workload"].get("input_len_max"), plan["workload"].get("output_len_max")
    if mml and im and om and int(im) + int(om) > int(mml):
        contract.add_gate(plan, "BENCH-LEN", "RISK",
                          f"压测输入上限 {im} + 输出上限 {om} > --max-model-len {mml}："
                          f"验收脚本将按 --max-model-len 截断压测长度（Q4-07）", "derived")
    plan["kv_backend"]["nodes"] = [{"name": f"N{i}", "host": h, "role": _role_of(plan, h)} for i, h in enumerate(hosts)]
    plan["infra"]["nic"] = {"name": inp.get("nic"), "source": "user" if inp.get("nic") else "default"}
    # bench_host（D-06 特定条件下必填）：生成验收脚本时必填；plan 阶段缺值只记 RISK
    if not (inp.get("bench_host") or "").strip():
        contract.add_gate(plan, "BENCH-HOST", "RISK",
                          "未填压测机 IP（bench_host）：生成验收脚本时必填，当前压测回退到 P0 节点执行", "derived")
    plan["refs"].update(kb.data_versions())
    plan["refs"]["param_meta_version"] = param_meta.load_meta()["param_meta_version"]
    plan["refs"]["assets_hash"] = hashlib.sha256(
        json.dumps(plan["refs"], sort_keys=True).encode("utf-8")).hexdigest()[:16]
    if plan["kv_backend"]["type"] == "memcache" and plan["kv_backend"]["master_ha"]:
        contract.add_gate(plan, "META-HA", "RISK",
                          "MemCache MetaService 主备尚未实测（R5 为单实例）；plan 按默认主备生成，首台真机确认", "kb")
    errors = contract.validate_plan(plan)
    return plan, errors


def _role_of(plan: Dict[str, Any], host: str) -> str:
    roles = {i["role"] for i in plan["instances"] if i["host"] == host}
    for r in ("prefill", "decode", "single"):
        if r in roles:
            return r
    return "capacity-only"


def plan_to_yaml(plan: Dict[str, Any]) -> str:
    import yaml
    return yaml.safe_dump(plan, allow_unicode=True, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# 性能高级参数内核：取值读写、tuning / raw_args 应用、并行度联动、拓扑两层核对
# 规格见 00_设计/参数分析/22_性能高级参数三方案_三轮优化定稿_20261226.md
# ---------------------------------------------------------------------------
_RAW_FORBIDDEN = (
    # 权重路径、各类端口、节点与地址、--headless、负载均衡方式开关、整个 --kv-transfer-config（22 号 §2.6）
    "--model", "--port", "--master-port", "--data-parallel-rpc-port", "--data-parallel-supervisor-port",
    "--kv-port", "--lookup-port", "--lookup-rpc-port", "--api-server-count",
    "--nnodes", "--node-rank", "--master-addr", "--data-parallel-address", "--data-parallel-rank",
    "--data-parallel-start-rank", "--headless",
    "--data-parallel-external-lb", "--data-parallel-multi-port-external-lb",
    "--data-parallel-hybrid-lb", "--data-parallel-backend", "--kv-transfer-config",
)
# 由工具按实例分配的环境变量（与禁改名单里的启动参数对应）
_RAW_ENV_FORBIDDEN = ("VLLM_HOST_IP", "VLLM_PORT", "MC_STORE_CLUSTER_ID", "MOONCAKE_CONFIG_PATH",
                      "MMC_LOCAL_CONFIG_PATH", "ASCEND_RT_VISIBLE_DEVICES")
_RAW_TOPO = ("--tensor-parallel-size", "--pipeline-parallel-size", "--prefill-context-parallel-size",
             "--decode-context-parallel-size", "--data-parallel-size", "--data-parallel-size-local")
_JSON_FLAGS = ("--compilation-config", "--speculative-config", "--additional-config", "--attention-config",
               "--kernel-config", "--eplb-config", "--override-generation-config")
_GRAPH_MODE_WRITE = {"piecewise": "PIECEWISE", "full_decode_only": "FULL_DECODE_ONLY",
                     "full_and_piecewise": "FULL_AND_PIECEWISE", "none": "NONE"}
_POOL_FIELDS = {
    "pool.level": "level", "pool.per_npu_dram_gb": "per_npu_dram_gb", "pool.master_ha": "master_ha",
    "pool.kv_lease_ttl": "kv_lease_ttl",
    "pool.ssd.disks_per_server": "ssd.disks_per_server", "pool.ssd.capacity_tb_each": "ssd.capacity_tb_each",
    "pool.ssd.media": "ssd.media", "pool.ssd.path_p": "ssd.path_p", "pool.ssd.path_d": "ssd.path_d",
}
# 驱逐水位、驱逐比例、本地缓冲字节数：由渲染器写入 master 启动参数和池配置文件（Mooncake 底座）；
# MemCache 底座的池配置里没有对应项，填写后只提示未生效
_POOL_MOONCAKE_ONLY = ("pool.eviction_high_watermark", "pool.eviction_ratio", "pool.local_buffer_bytes")


def _npus_per_node(plan: Dict[str, Any]) -> int:
    """每台 NPU 数 = 每台卡数（物理卡）× 每卡逻辑 NPU 数（A3 为 2，A2、A5 为 1；22 号第 1.3 节 E3）。"""
    hw = contract.HARDWARE[plan["platform"]["server_type"]]
    cards = int(plan["platform"].get("cards_per_node") or contract.DEFAULTS["cards_per_node"])
    return cards * hw["logical_npus_per_node"] // hw["physical_cards_per_node"]


def machine_model_of_recipe(recipe: Any) -> Optional[str]:
    """官方配置的机型：取自硬件目录名里的 950dt / 950pr（22 号 §5 第 1 项）。"""
    hw = f"{recipe.hardware} {recipe.recipe_id}".lower()
    for mm in param_meta.MACHINE_MODELS:
        if mm.lower() in hw:
            return mm
    return None


def _inst_geo(inst: Dict[str, Any]) -> Dict[str, Any]:
    """一个进程的并行度与负载均衡方式（全部取自启动命令）。"""
    argv = inst.get("argv") or []
    mode = _dp_mode_of(argv)
    tp = _flag_int(argv, "--tensor-parallel-size", 1) or 1
    pp = _flag_int(argv, "--pipeline-parallel-size", 1) or 1
    pcp = _flag_int(argv, "--prefill-context-parallel-size", 1) or 1
    dcp = _flag_int(argv, "--decode-context-parallel-size", 1) or 1
    dp = _flag_int(argv, "--data-parallel-size", 1) or 1
    dpl_flag = _flag_int(argv, "--data-parallel-size-local", None)
    nn = _flag_int(argv, "--nnodes", 1) or 1
    if dpl_flag is not None:
        dp_local = dpl_flag
    elif mode == "external_lb":
        dp_local = 1                       # 一进程一份（L04）
    elif mode == "multi_node" and dp % nn == 0:
        dp_local = dp // nn                # 没写本机份数：总份数按节点均摊
    else:
        dp_local = dp                      # 单节点写的 DP 都是本机的
    return {"mode": mode, "tp": tp, "pp": pp, "pcp": pcp, "dcp": dcp, "dp": dp, "dp_local": dp_local,
            "dpl_flag": dpl_flag, "nnodes": nn}


def _proc_npus(g: Dict[str, Any], side: str = "p") -> float:
    """一个进程在本机占用的 NPU 数：TP × PP × PCP（仅 P 侧计入）× 本机 DP 份数 ÷ 节点数。D 侧不计 DCP。"""
    return g["tp"] * g["pp"] * (g["pcp"] if side != "d" else 1) * g["dp_local"] / g["nnodes"]


def _side_instances(plan: Dict[str, Any], side: str) -> List[Dict[str, Any]]:
    roles = ("decode",) if side == "d" else ("prefill", "single")
    return [i for i in plan["instances"] if i.get("role") in roles]


def _side_label(side: str) -> str:
    return "D 侧" if side == "d" else "P 侧"


def _recipe_need_npus(recipe: Any) -> int:
    """官方配置每台最多用多少个 NPU（各角色、各节点取最大，向上取整）。"""
    need: Dict[Tuple[str, int], float] = {}
    for inst in recipe.instances:
        if inst.role == "router":
            continue
        side = "d" if inst.role == "decode" else "p"
        key = (side, inst.node)
        need[key] = max(need.get(key, 0), _proc_npus(_inst_geo({"argv": inst.argv}), side))
    return int(max(need.values())) if need else 0


# ---- 取值读写 -----------------------------------------------------------------
def _read_param(rec: Dict[str, Any], inst: Dict[str, Any]) -> Any:
    """一个参数在实例上的当前取值（图模式由两个写入目标共同决定）。"""
    if rec["key"] == "engine.graph_mode":
        if "--enforce-eager" in (inst.get("argv") or []):
            return "eager"
        leaf = param_meta.read_value({"key": rec["key"], "target": [rec["target"][1]], "pd": rec["pd"]}, inst)
        return str(leaf).lower() if leaf is not None else None
    return param_meta.read_value(rec, inst)


def _pool_param_value(rec: Dict[str, Any], plan: Dict[str, Any]) -> Any:
    field = _POOL_FIELDS.get(rec["key"])
    if field is None:
        return (plan["kv_backend"].get("pool_tuning") or {}).get(rec["key"])
    if field.startswith("ssd."):
        return (plan["infra"].get("ssd") or {}).get(field[4:])
    return plan["kv_backend"].get(field)


def _param_values(plan: Dict[str, Any]) -> Dict[str, Any]:
    """各参数在当前方案里的取值；命中官方配置时即官方配置的实际取值。P、D 不同侧的给 {"p": …, "d": …}。"""
    out: Dict[str, Any] = {}
    sides_insts = {s: _side_instances(plan, s) for s in ("p", "d")}
    for rec in param_meta.records():
        if rec["target"][0].get("kind") in ("pool", "derived"):
            v = _pool_param_value(rec, plan)
            if v is not None:
                out[rec["key"]] = v
            continue
        sides = [s for s in param_meta.sides_of(rec) if sides_insts[s]]
        vals = {s: _read_param(rec, sides_insts[s][0]) for s in sides}
        if all(v is None for v in vals.values()):
            continue
        out[rec["key"]] = vals["p"] if list(vals) == ["p"] else vals
    return out


def _fix_static_kv_dtype(plan: Dict[str, Any]) -> None:
    """权重自带静态 KV 量化（C8 / QFA INT8）时，去掉 `--kv-cache-dtype int8`。

    真机（Qwen3.8-27B-w8a8c8）验证：vLLM 明确报
    ``ValueError: The current GQA-related models adopt static quantization ... Expected one of:
    QK_INT8_DYNAMIC_V_INT8 or C8, or run with --kv-cache-dtype mxfp8`` —— 官方 recipe 里的
    ``--kv-cache-dtype int8`` 与静态量化权重冲突，导致 EngineCore 起不来。去掉后按权重自带
    KV 量化启动（不改权重语义）。
    """
    name = str((plan.get("model") or {}).get("name") or "").lower()
    if not ("c8" in name or "w8a8c8" in name):
        return
    changed = []
    for inst in plan.get("instances") or []:
        argv = inst.get("argv") or []
        if "--kv-cache-dtype" in argv:
            i = argv.index("--kv-cache-dtype")
            if i + 1 < len(argv) and argv[i + 1] == "int8":
                del argv[i:i + 2]
                changed.append(inst.get("name"))
    if changed:
        contract.add_gate(plan, "KV-DTYPE-STATIC", "RISK",
                          "模型权重自带静态 KV 量化（C8/QFA INT8）：官方 argv 的 --kv-cache-dtype int8 "
                          "会被当前 vLLM 拒绝（GQA static quantization 报错），已移除该参数、按权重静态配置启动",
                          "kb", keys=["engine.kv_cache_dtype"])


def _tuning_context(plan: Dict[str, Any], recipe: Any) -> Dict[str, Any]:
    """适用范围与出现条件的判断上下文，连同预填值一起留在 plan.tuning_meta 供预览接口使用。"""
    names: set = set()
    leaves: Dict[str, set] = {}
    for inst in plan["instances"]:
        argv = inst.get("argv") or []
        names.update(a for a in argv if isinstance(a, str) and a.startswith("--"))
        names.update((inst.get("env") or {}).keys())
        for c in _kv_holders(inst.get("kv_before")):
            for holder in (c, c.get("kv_connector_extra_config") or {}):
                for k, v in holder.items():
                    names.add(f"{c.get('kv_connector')}.{k}")
                    if isinstance(v, dict):
                        names.update(f"{c.get('kv_connector')}.{k}.{kk}" for kk in v)
        for idx, a in enumerate(argv):
            if a in _JSON_FLAGS and idx + 1 < len(argv):
                leaves.setdefault(a, set())
                _walk_leaves(_json_arg(argv, a), "", leaves[a])
    values = _param_values(plan)
    family = plan["model"].get("family")
    if not family and recipe is not None:
        family = kb.family_of(recipe.recipe_id.split("/")[0])       # 官方配置按模型目录归族
    plan["model"]["family"] = family
    ctx = {"framework": param_meta.norm_framework(plan["model"].get("inference_engine")),
           "generation": plan["platform"]["server_type"], "model_family": family,
           "pool_backend": plan["kv_backend"]["type"],
           # 是否带 KV 池：方案有池（底座合法、standalone 模式）才算选了池
           "pool_selected": plan["kv_backend"]["type"] in ("memcache", "mooncake") and plan["kv_backend"].get("mode") == "standalone",
           "deploy_mode": plan["platform"].get("shape") or "colocated",
           "level": plan["kv_backend"]["level"], "values": values,
           "recipe_names": sorted(names),
           "recipe_json_leaves": {k: sorted(v) for k, v in sorted(leaves.items())}}
    dp_mode = {s: (_inst_geo(i[0])["mode"] if i else None) for s, i in
               ((s, _side_instances(plan, s)) for s in ("p", "d"))}
    plan["tuning_meta"] = {"param_meta_version": plan["refs"].get("param_meta_version"), "dp_mode": dp_mode,
                           "param_values": values, "recipe_values": copy.deepcopy(values),
                           "recipe_id": recipe.recipe_id if recipe else None, "ctx": ctx}
    return ctx


def refresh_param_values(plan: Dict[str, Any]) -> None:
    """调优参数应用之后重新读取各参数的当前取值（预览、校验、导入导出接口用）。"""
    meta = plan.get("tuning_meta")
    if meta is not None:
        meta["param_values"] = _param_values(plan)


def _walk_leaves(obj: Any, prefix: str, acc: set) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                _walk_leaves(v, prefix + k + ".", acc)
            else:
                acc.add(prefix + k)


def _fmt_value(value: Any, typ: str) -> str:
    if isinstance(value, bool) or typ == "bool":
        return "1" if value else "0"
    if typ == "int_list":
        return ",".join(str(x) for x in value)
    return repr(value) if typ == "float" and isinstance(value, float) else str(value)


def _set_flag(argv: List[str], flag: str, text: Optional[str]) -> List[str]:
    """有则替换（--flag v 或 --flag=v），没有则追加；text 为 None 表示该开关不带值。"""
    out = list(argv)
    for i, a in enumerate(out):
        if a == flag:
            if text is None:
                return out
            if i + 1 < len(out) and not str(out[i + 1]).startswith("--"):
                out[i + 1] = text
            else:
                out.insert(i + 1, text)
            return out
        if isinstance(a, str) and a.startswith(flag + "="):
            out[i] = f"{flag}={text}"
            return out
    return out + ([flag, text] if text is not None else [flag])


def _remove_flag(argv: List[str], flag: str, has_value: bool = False) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == flag:
            i += 2 if has_value and i + 1 < len(argv) and not str(argv[i + 1]).startswith("--") else 1
            continue
        if isinstance(a, str) and a.startswith(flag + "="):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def _json_arg(argv: List[str], flag: str) -> Any:
    raw = _argv_flag(argv, flag)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return "<unparsable>"


def _set_json_leaf(argv: List[str], flag: str, path: str, value: Any) -> Optional[List[str]]:
    """JSON 类参数按子键合并，不整体覆盖。"""
    obj = _json_arg(argv, flag)
    if obj == "<unparsable>":
        return None
    obj = param_meta.set_json_leaf(obj if isinstance(obj, dict) else {}, path, value)
    return _set_flag(argv, flag, json.dumps(obj, ensure_ascii=False))


def _kv_holders(cfg: Any) -> List[Dict[str, Any]]:
    if not isinstance(cfg, dict):
        return []
    return [cfg] + [c for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
                    if isinstance(c, dict)]


def _version_tuple(v: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v or ""))[:3]


def _leaf_name(t: Dict[str, Any], version: str) -> str:
    """按键名版本对照（L40）：引擎版本早于条件里的版本时写旧键名。"""
    for cond, old in (t.get("renames") or {}).items():
        if cond.startswith("<") and _version_tuple(version) < _version_tuple(cond[1:]):
            return old
    return t.get("path", "")


def _write_kv_leaf(kvb: Any, kvt: Dict[str, Any], t: Dict[str, Any], value: Any, version: str) -> bool:
    """连接器叶子：官方配置里已有该连接器则就地改写（渲染时官方配置的值覆盖策略默认值）；
    没有该连接器时记入实例的 kv_tuning，由渲染器套到策略给出的连接器上。"""
    name = t.get("connector")
    path = _leaf_name(t, version)
    siblings = {t.get("path")} | set((t.get("renames") or {}).values())
    for c in _kv_holders(kvb):
        if name == "outer" or c.get("kv_connector") == name:
            holder = c if name == "outer" else c.setdefault("kv_connector_extra_config", {})
            for k in list(holder):
                if k in siblings and k != path:
                    del holder[k]
            holder[path] = value
            return True
    if name == "outer":
        return False
    kvt.setdefault(name, {})[path] = value
    return True


def _target_exists(t: Dict[str, Any], inst: Dict[str, Any]) -> bool:
    kind = t.get("kind")
    if kind in ("flag", "json_leaf"):
        return t["flag"] in (inst.get("argv") or [])
    if kind == "env":
        return t["env"] in (inst.get("env") or {})
    if kind == "kv_leaf":
        return any(t.get("connector") == "outer" or c.get("kv_connector") == t.get("connector")
                   for c in _kv_holders(inst.get("kv_before")))
    return False


def _write_instance(inst: Dict[str, Any], rec: Dict[str, Any], value: Any, side: str,
                    version: str) -> Tuple[Optional[Dict[str, Any]], List[str], Optional[str]]:
    """把一个参数写给一个实例。返回 (新值, 写入的目标, 失败原因)；不修改入参。"""
    argv = list(inst.get("argv") or [])
    env = dict(inst.get("env") or {})
    kvb = copy.deepcopy(inst.get("kv_before"))
    kvt: Dict[str, Any] = copy.deepcopy(inst.get("kv_tuning") or {})
    targets = [t for t in rec["target"] if side in (t.get("roles") or ["p", "d"])]
    touched: List[str] = []
    if rec["key"] == "engine.graph_mode":
        # N02：一个控件同时决定 --enforce-eager 有没有、cudagraph_mode 是什么。
        # 两个写入目标要么全写、要么不写：--compilation-config 不是合法 JSON 无法按子键合并时整体不写并报拦截。
        mode = str(value)
        if mode == "eager":
            argv = _set_flag(argv, "--enforce-eager", None)
            obj = _json_arg(argv, "--compilation-config")
            if isinstance(obj, dict) and "cudagraph_mode" in obj:
                del obj["cudagraph_mode"]
                argv = _set_flag(argv, "--compilation-config", json.dumps(obj, ensure_ascii=False))
        else:
            argv = _remove_flag(argv, "--enforce-eager")
            new = _set_json_leaf(argv, "--compilation-config", "cudagraph_mode", _GRAPH_MODE_WRITE[mode])
            if new is None:
                return None, [], (f"{inst.get('name')}：--compilation-config 的现有取值不是合法 JSON，"
                                  f"无法按子键合并 cudagraph_mode；图模式整体未写入")
            argv = new
        return {"argv": argv, "env": env, "kv_before": kvb, "kv_tuning": kvt}, ["--enforce-eager", "--compilation-config.cudagraph_mode"], None
    # 同一概念有多个写入目标：命令里已出现的全部写入；都没出现时写第一个
    use = [t for t in targets if _target_exists(t, inst)] or targets[:1]
    for t in use:
        kind, typ = t.get("kind"), t.get("type", "str")
        if kind == "flag":
            if t.get("tri_state"):
                pos, neg = t["flag"], t.get("neg_flag")
                if value is None:
                    argv = _remove_flag(_remove_flag(argv, pos), neg)
                elif value:
                    argv = _set_flag(_remove_flag(argv, neg or ""), pos, None)
                else:
                    argv = _set_flag(_remove_flag(argv, pos), neg, None)
            elif t.get("store_true"):
                argv = _set_flag(argv, t["flag"], None) if value else _remove_flag(argv, t["flag"])
            else:
                argv = _set_flag(argv, t["flag"], _fmt_value(value, typ))
            touched.append(t["flag"])
        elif kind == "json_leaf":
            new = _set_json_leaf(argv, t["flag"], t.get("path", ""), value)
            if new is None:
                return None, [], f"{inst.get('name')}：{t['flag']} 的现有取值不是合法 JSON，无法按子键合并"
            argv = new
            touched.append(f"{t['flag']}.{t.get('path', '')}")
        elif kind == "env":
            env[t["env"]] = _fmt_value(value, typ)
            touched.append(t["env"])
        elif kind == "kv_leaf":
            if not _write_kv_leaf(kvb, kvt, t, value, version):
                return None, [], f"{inst.get('name')}：官方配置里没有连接器配置，无法写入 {t.get('connector')}.{t.get('path')}"
            touched.append(f"{t.get('connector')}.{_leaf_name(t, version)}")
    return {"argv": argv, "env": env, "kv_before": kvb, "kv_tuning": kvt}, touched, None


# ---- H 组：池容量类参数 ---------------------------------------------------------
def _apply_pool_tuning(plan: Dict[str, Any], tuning: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> None:
    """H 组池容量类参数。与其它参数一样受适用范围和出现条件约束（L55、N06）：不适用的拒绝，
    当前场景不出现的（如缓存层级为 2 时的固态盘各项）不写入方案并提示已忽略。"""
    kb_ = plan["kv_backend"]
    ctx = ctx if ctx is not None else _tuning_context(plan, None)
    meta = param_meta.load_meta()

    def order(item: Tuple[str, Any]) -> int:
        return 0 if item[0] == "pool.level" else 1          # 缓存层级先落地，其余参数按新的层级判断是否出现

    for key, val in sorted(tuning.items(), key=order):
        if not key.startswith("pool.") or not isinstance(val, (int, float, str, bool)):
            continue
        rec = param_meta.record_by_key(key, meta)
        ctx["level"] = int(kb_["level"])
        if rec is not None:
            ok, why = param_meta.applies(rec, ctx)
            if not ok:
                contract.add_gate(plan, "NO-TARGET", "BLOCK", f"{key}（{rec['label']}）{why}，没有写入目标，已拒绝", "derived", keys=[key], rules=["L55"])
                continue
            vis, why = param_meta.appears(rec, ctx)
            if not vis:
                contract.add_gate(plan, "PARAM-IGNORED", "RISK", f"{key}（{rec['label']}）在本场景不适用，已忽略：{why}", "derived", keys=[key], rules=["L56"])
                continue
        # 池参数记入"用户修改"的差异项，供 L44 等规则判断是否改过
        plan["diff"]["user"].append({"key": key, "label": (param_meta.record_by_key(key) or {}).get("label", key),
                                     "side": "p", "instance": None, "targets": [], "from": None, "to": val})
        if key in _POOL_MOONCAKE_ONLY:
            kb_.setdefault("pool_tuning", {})[key] = val
            if kb_["type"] != "mooncake":
                contract.add_gate(plan, "PARAM-IGNORED", "RISK",
                                  f"{key}：MemCache 池配置里没有对应项，本次填写值未生效（仅 Mooncake 底座的 master 参数和池配置文件使用它）",
                                  "derived", keys=[key], rules=["L44"])
            continue
        field = _POOL_FIELDS.get(key)
        if field is None:
            continue
        if field.startswith("ssd."):
            plan["infra"]["ssd"][field[4:]] = val
            contract.set_value(plan, f"infra.ssd.{field[4:]}", val, "user", note=f"调优参数 {key}")
        else:
            contract.set_value(plan, f"kv_backend.{field}", val, "user", note=f"调优参数 {key}")
    hw = contract.HARDWARE[plan["platform"]["server_type"]]
    kb_["per_node_dram_gib"] = int(kb_["per_npu_dram_gb"]) * hw["logical_npus_per_node"]
    kb_["total_dram_gib"] = kb_["per_node_dram_gib"] * plan["platform"]["nodes"]
    plan["infra"]["ssd"]["enabled"] = int(kb_["level"]) == 3
    # 缓存层级已按本次调优落地：出现条件（level == 3）按新层级判断，
    # 预览接口据此把固态盘参数（路径、每台盘数、单盘容量）显示出来（D3：否则选三级后字段不出现却被 POOL-SSD-PATH 拦）
    ctx["level"] = int(kb_["level"])
    if int(kb_["level"]) == 3 and not int(plan["infra"]["ssd"].get("disks_per_server") or 0):
        contract.add_gate(plan, "POOL-SSD", "RISK", "缓存层级为 3，但没有填写固态盘数量（RQ08）", "derived", keys=["pool.ssd.disks_per_server"])


# ---- 2. 应用 tuning --------------------------------------------------------------
def _model_layers(plan: Dict[str, Any]) -> Optional[int]:
    facts = param_meta.load_model_facts().get("models") or {}
    for name, rec in facts.items():
        if name and name.lower() in str(plan["model"].get("name") or "").lower() and rec.get("num_hidden_layers"):
            return int(rec["num_hidden_layers"])
    # 没有登记模型事实：以官方配置里的层切分之和作为层数依据
    for inst in plan["instances"]:
        v = (inst.get("env") or {}).get("VLLM_PP_LAYER_PARTITION")
        if v and "," in str(v) and "$" not in str(v):
            try:
                return sum(int(x) for x in str(v).split(",") if x != "")
            except ValueError:
                return None
    return None


def _pp_needs_layers(plan: Dict[str, Any], insts: List[Dict[str, Any]]) -> bool:
    for inst in insts:
        if "VLLM_PP_LAYER_PARTITION" in (inst.get("env") or {}):
            return True
        for c in _kv_holders(inst.get("kv_before")):
            if isinstance((c.get("kv_connector_extra_config") or {}).get("prefill"), dict) and \
                    "pp_layer_partition" in c["kv_connector_extra_config"]["prefill"]:
                return True
    return False


def _apply_tuning(plan: Dict[str, Any], tuning: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    meta = param_meta.load_meta()
    version = engine_version_of(plan["model"].get("inference_image") or "")
    topo = {s: {"modified": False, "tuned": set()} for s in ("p", "d")}
    per_inst: Dict[int, Dict[str, Any]] = {}
    for key, val in tuning.items():
        rec = param_meta.record_by_key(key, meta)
        if rec is None or rec["target"][0].get("kind") == "pool":
            continue
        ok, why = param_meta.applies(rec, ctx)
        if not ok:
            contract.add_gate(plan, "NO-TARGET", "BLOCK", f"{key}（{rec['label']}）{why}，没有写入目标，已拒绝", "derived", keys=[key], rules=["L55"])
            continue
        vis, why = param_meta.appears(rec, ctx)
        if not vis:
            contract.add_gate(plan, "PARAM-IGNORED", "RISK", f"{key}（{rec['label']}）在本场景不适用，已忽略：{why}", "derived", keys=[key], rules=["L56"])
            continue
        # pd == same 的参数两侧共用一个值：单值填写时写到两侧的全部实例（此前只写 P 侧，
        # D 侧实例拿不到值——UI D6：改"最大长度"只有 P 侧生效）
        if isinstance(val, dict):
            sides = dict(val)
        else:
            sides = {s: val for s in (["p", "d"] if rec["pd"] == "same" else param_meta.sides_of(rec))}
        for side, v in sides.items():
            insts = _side_instances(plan, side)
            if not insts:
                # 单值填写时没有该侧实例：值已由存在的一侧承载，不再提示"已忽略"（K-D5：
                # 合并部署下按单值填写 P、D 分填参数曾同时提示"本场景没有 D 侧实例，已忽略"）
                if isinstance(val, dict):
                    contract.add_gate(plan, "PARAM-IGNORED", "RISK", f"{key}（{rec['label']}）本场景没有{ _side_label(side) }实例，已忽略", "derived", keys=[key], rules=["L56"])
                continue
            ext_lb = key == "engine.dp_local" and all(_inst_geo(i)["mode"] == "external_lb" for i in insts)
            if rec["tier"] != "editable" or (ext_lb and v != 1):
                if all(_read_param(rec, i) == v for i in insts):
                    continue
                why = rec.get("readonly_reason") or "只读"
                if ext_lb:
                    why = "外部负载均衡下每节点 DP 固定为 1（L04）"
                contract.add_gate(plan, "PARAM-READONLY", "RISK", f"{key}（{rec['label']}）为只读参数：{why}；本次填写值未生效", "derived", keys=[key], rules=["L04"] if ext_lb else [])
                continue
            if key == "engine.pp" and _pp_needs_layers(plan, insts) and _model_layers(plan) is None:
                contract.add_gate(plan, "NO-MODEL-FACTS", "BLOCK", f"{key}：缺少模型层数，暂不能修改流水线并行度（N07）", "derived", keys=[key], rules=["L07"])
                continue
            # 取值与当前实际值相同（按含义比较，不是按写法）：不重写、不记"用户修改"——
            # 官方原值只提示的保护（N01）不能因为 JSON/数值写法变化而失效（24 号比对第 3 项）
            if all(_read_param(rec, i) == v for i in insts):
                continue
            writes = []
            err = None
            for i in insts:
                w, touched, e = _write_instance(i, rec, v, side, version)
                if e:
                    err = e
                    break
                writes.append((i, w, touched))
            if err:
                contract.add_gate(plan, "TUNE-APPLY", "BLOCK", f"{key}：{err}；整体未写入", "derived", keys=[key])
                continue
            changed = False
            for i, w, touched in writes:
                if w["argv"] != list(i.get("argv") or []) or w["env"] != dict(i.get("env") or {}) \
                        or w["kv_before"] != i.get("kv_before") or w["kv_tuning"] != (i.get("kv_tuning") or {}):
                    changed = True
                    plan["diff"]["user"].append({"key": key, "label": rec["label"], "side": side, "instance": i["name"],
                                                 "targets": touched, "from": _read_param(rec, i), "to": v})
                i.update(w)
                per_inst.setdefault(plan["instances"].index(i), {})[key] = v if not isinstance(val, dict) else {side: v}
            if changed and key in param_meta.TOPOLOGY_KEYS:
                topo[side]["modified"] = True
                topo[side]["tuned"].add(key)
    for idx, t in per_inst.items():
        contract.set_value(plan, f"instances.{idx}.tuning", t, "user", note="用户填写的调优参数（已写入启动命令）")
    # L20：最大长度改动后，验收脚本的截断长度取两侧最大长度中较小的一个
    if any(d["key"] == "engine.max_len" for d in plan["diff"]["user"]):
        lens = [x for x in (_flag_int(i.get("argv") or [], "--max-model-len") for i in plan["instances"]
                            if i.get("role") != "capacity-only") if x]
        if lens:
            plan["workload"]["max_model_len"] = min(lens)
            rec = plan["metadata"]["resolved"].get("workload.max_model_len")
            if rec:
                rec["note"] = "最大长度已修改：验收脚本的截断长度按两侧最大长度中较小的一个重算（L20）"
            contract.add_gate(plan, "ACCEPT-LEN-SYNC", "PASS",
                              f"最大长度已修改：验收脚本的请求截断长度已同步为 {min(lens)}（两侧最大长度中较小的一个）",
                              "derived", keys=["engine.max_len"], rules=["L20"])
    modified = [s for s in ("p", "d") if topo[s]["modified"]]
    plan["metadata"]["topology_modified"] = modified
    plan["metadata"]["topology_tuned"] = {s: sorted(topo[s]["tuned"]) for s in modified}
    if modified:
        _relink_topology(plan, topo)
    if modified:
        # 只读区展示用（22 号 §2.2 第 1 类）：连接器拓扑声明已同步为两侧实际并行度。
        # 放在联动重算之后：DP 总数按台数重算、层切分均分都完成后才是最终声明（D16：此前显示旧的 DP 总数）
        decl = []
        for sec in ("prefill", "decode"):
            insts = _side_instances(plan, "d" if sec == "decode" else "p")
            if insts:
                g = _inst_geo(insts[0])
                decl.append(f"{'D' if sec == 'decode' else 'P'}: TP{g['tp']}×PP{g['pp']}×{'PCP' + str(g['pcp']) + '×' if sec == 'prefill' else ''}DP{g['dp']}")
        contract.add_gate(plan, "LINK-DECL-SYNC", "PASS", "连接器拓扑声明已同步为 " + "，".join(decl)
                          + "（P、D 两侧所有进程里写同一份声明）", "derived",
                          keys=["engine.tp", "engine.pp", "engine.pcp", "engine.dp"], rules=["L01"])


# ---- 并行度改动后的联动重算（22 号 §2.2、§4.4 L01–L12） ---------------------------
def _even_split(total: int, parts: int) -> List[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if k < extra else 0) for k in range(parts)]


def _auto(plan: Dict[str, Any], diff: List[Dict[str, Any]], key: str, side: str, inst: Dict[str, Any],
          target: str, old: Any, new: Any, reason: str) -> None:
    diff.append({"key": key, "side": side, "instance": inst["name"], "target": target,
                 "from": old, "to": new, "reason": reason})


def _relink_topology(plan: Dict[str, Any], topo: Dict[str, Dict[str, Any]]) -> None:
    auto = plan["diff"]["auto"]
    for side in ("p", "d"):
        if not topo[side]["modified"]:
            continue
        insts = _side_instances(plan, side)
        tuned = topo[side]["tuned"]
        g = _inst_geo(insts[0])
        n_nodes = g["nnodes"] if g["mode"] == "multi_node" else len({i["host"] for i in insts})
        # L02 / L03 / L05：DP 总份数与本机份数、台数的关系
        if g["mode"] == "external_lb":
            if "engine.dp" in tuned and g["dp"] != len(insts):
                contract.add_gate(plan, "LINK-DP-PROCS", "BLOCK",
                                  f"{_side_label(side)}：外部负载均衡下 DP 总数须等于进程数（现为 {len(insts)}），填写的 {g['dp']} 会让进程重复或缺失；"
                                  f"此方式下 DP 不能按公式推导，请先增减节点", "derived", keys=["engine.dp"], rules=["L05", "S3-03"])
        elif not (g["mode"] == "multi_node" and g["dpl_flag"] is None and "engine.dp_local" not in tuned):
            want_dp, want_local = g["dp"], g["dp_local"]
            if "engine.dp_local" in tuned and "engine.dp" not in tuned:
                want_dp = want_local * n_nodes
            elif "engine.dp" in tuned and "engine.dp_local" not in tuned and want_dp % n_nodes == 0:
                want_local = want_dp // n_nodes
            consistent = want_dp == want_local * n_nodes
            if not consistent and "engine.dp" in tuned:
                contract.add_gate(plan, "LINK-DP-SPLIT", "BLOCK",
                                  f"{_side_label(side)}：DP 总数 {want_dp} 无法在 {n_nodes} 台之间均分（每节点份数 {want_local}）", "derived",
                                  keys=["engine.dp", "engine.dp_local"], rules=["L03", "S3-01"])
            elif consistent:
                for i in insts:
                    gi = _inst_geo(i)
                    old_dp = gi["dp"]
                    if gi["dp"] != want_dp:
                        i["argv"] = _set_flag(i["argv"], "--data-parallel-size", str(want_dp))
                        _auto(plan, auto, "engine.dp", side, i, "--data-parallel-size", gi["dp"], want_dp,
                              (f"每节点 DP 由 {old_dp // n_nodes if old_dp % n_nodes == 0 else old_dp} 改为 {want_local}，DP 总数已按 {n_nodes} 台重算"
                               if "engine.dp_local" in tuned else "DP 总数由用户修改"))
                    gi = _inst_geo(i)
                    if gi["dp_local"] != want_local or (gi["dpl_flag"] is not None and gi["dpl_flag"] != want_local):
                        i["argv"] = _set_flag(i["argv"], "--data-parallel-size-local", str(want_local))
                        _auto(plan, auto, "engine.dp_local", side, i, "--data-parallel-size-local", gi["dpl_flag"], want_local,
                              (f"DP 由 {old_dp} 改为 {want_dp}，每节点 DP 按 {n_nodes} 台重算"
                               if "engine.dp" in tuned else "随 DP 重算"))
        layers = _model_layers(plan)
        for i in insts:
            gi = _inst_geo(i)
            per = _proc_npus(gi, side)
            # L06：可见设备列表重算为 TP × PP × PCP × 每节点 DP 个设备
            vis = (i.get("env") or {}).get("ASCEND_RT_VISIBLE_DEVICES")
            if vis is not None and "$" not in str(vis) and str(vis).strip():
                devs = [x for x in str(vis).replace(" ", "").split(",") if x]
                n = per
                if n < 1 or n != int(n):
                    contract.add_gate(plan, "LINK-DEVICES", "BLOCK", f"{i['name']}：并行度乘积不是整数个设备（{n}），无法重算可见设备列表", "derived", keys=["env.ASCEND_RT_VISIBLE_DEVICES"], rules=["L06"])
                else:
                    n = int(n)
                    new: Optional[List[str]] = None
                    if n <= len(devs):
                        new = devs[:n]
                    elif all(x.isdigit() for x in devs) and [int(x) for x in devs] == list(range(int(devs[0]), int(devs[0]) + len(devs))):
                        start = int(devs[0])
                        if start + n <= contract.HARDWARE[plan["platform"]["server_type"]]["logical_npus_per_node"]:
                            new = [str(start + k) for k in range(n)]
                    if new is None:
                        contract.add_gate(plan, "LINK-DEVICES", "BLOCK", f"{i['name']}：可见设备列表 {vis} 无法按新的并行度扩展到 {n} 个设备", "derived", keys=["env.ASCEND_RT_VISIBLE_DEVICES"], rules=["L06"])
                    elif new != devs:
                        i["env"]["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(new)
                        _auto(plan, auto, "env.ASCEND_RT_VISIBLE_DEVICES", side, i, "ASCEND_RT_VISIBLE_DEVICES", vis, ",".join(new), "随拓扑重新计算")
            # L07：层切分按模型层数均分成 PP 段
            part = (i.get("env") or {}).get("VLLM_PP_LAYER_PARTITION")
            if "engine.pp" in tuned and part and "$" not in str(part):
                if layers:
                    new_part = ",".join(str(x) for x in _even_split(layers, gi["pp"]))
                    if new_part != str(part):
                        i["env"]["VLLM_PP_LAYER_PARTITION"] = new_part
                        _auto(plan, auto, "env.VLLM_PP_LAYER_PARTITION", side, i, "VLLM_PP_LAYER_PARTITION", part, new_part, f"按模型层数 {layers} 均分成 {gi['pp']} 段")
                else:
                    contract.add_gate(plan, "NO-MODEL-FACTS", "BLOCK", f"{i['name']}：缺少模型层数，无法重算层切分", "derived", keys=["engine.pp", "env.VLLM_PP_LAYER_PARTITION"], rules=["L07"])
            # L08：起始 rank 随每节点 DP 重算（起始 rank = 节点序号 × 每节点份数）。
            # --node-rank 写了用 node-rank；没写时按该侧去重后的主机顺序取节点序号
            #（此前只认多机单引擎且要求带 --node-rank，88 条官方配置没有一条满足，重算从不执行——缺陷 K-D2）
            if "--data-parallel-start-rank" in i["argv"] and ("engine.dp" in tuned or "engine.dp_local" in tuned):
                rank = _flag_int(i["argv"], "--node-rank", None)
                if rank is None:
                    host_order = list(dict.fromkeys(x["host"] for x in insts))
                    rank = host_order.index(i["host"]) if i["host"] in host_order else None
                if rank is not None:
                    old = _flag_int(i["argv"], "--data-parallel-start-rank", 0)
                    new_rank = rank * gi["dp_local"]
                    if new_rank != old:
                        i["argv"] = _set_flag(i["argv"], "--data-parallel-start-rank", str(new_rank))
                        _auto(plan, auto, "--data-parallel-start-rank", side, i, "--data-parallel-start-rank", old, new_rank, "随节点与每节点份数重新计算")
            # D16：plan.json 里 instances[].topology 元数据与启动命令保持一致（此前一直停留在官方配置的旧值）
            topo_keys = {"tp": gi["tp"], "pp": gi["pp"], "pcp": gi["pcp"], "dcp": gi["dcp"], "dp": gi["dp"]}
            if isinstance(i.get("topology"), dict) and any(i["topology"].get(k) != v for k, v in topo_keys.items()):
                i["topology"] = dict(i["topology"], **{k: v for k, v in topo_keys.items()
                                                       if k in i["topology"] or v != 1})
    _sync_connector_decls(plan, auto)
    _sync_kv_roles(plan, auto)
    _assign_engine_ids(plan)
    for side in ("p", "d"):
        # router 条目重新生成：改每节点 DP 或 DP 总数都会改变实例端口数（此前只认每节点 DP——缺陷 K-D1：
        # 只改 DP 总数时每节点 DP 被自动重算，多端口模式的 router 条目仍是旧的 16 条）
        if topo[side]["modified"] and ({"engine.dp", "engine.dp_local"} & topo[side]["tuned"]):
            _regen_router_ports(plan, side, auto)


def _sync_connector_decls(plan: Dict[str, Any], auto: List[Dict[str, Any]]) -> None:
    """L01：P、D 两侧所有进程里连接器的 prefill 段 = P 侧实际值，decode 段 = D 侧实际值。"""
    by_side = {s: _side_instances(plan, s) for s in ("p", "d")}

    def actual(sec: str) -> Dict[str, Any]:
        insts = by_side["d" if sec == "decode" else "p"] or by_side["p"] or by_side["d"]
        g = _inst_geo(insts[0])
        return {"tp_size": g["tp"], "dp_size": g["dp"], "pp_size": g["pp"], "pcp_size": g["pcp"], "dcp_size": g["dcp"]}

    act = {"prefill": actual("prefill"), "decode": actual("decode")}
    for inst in plan["instances"]:
        if inst.get("role") == "capacity-only" or not isinstance(inst.get("kv_before"), dict):
            continue
        for c in _kv_holders(inst["kv_before"]):
            extra = c.get("kv_connector_extra_config")
            if not isinstance(extra, dict):
                continue
            for sec in ("prefill", "decode"):
                d = extra.get(sec)
                if not isinstance(d, dict):
                    continue
                for k, v in act[sec].items():
                    if k in d or (k != "pp_size" and v != 1):
                        if d.get(k) != v:
                            d[k] = v
                            _auto(plan, auto, "connector." + sec + "." + k, "p" if inst["role"] != "decode" else "d", inst,
                                  f"{c.get('kv_connector')}.{sec}.{k}", None, v, "连接器拓扑声明已随并行度同步")
                part = d.get("pp_layer_partition")
                layers = _model_layers(plan)
                if part and layers and "," in str(part):
                    pp = act[sec]["pp_size"]
                    new_part = ",".join(str(x) for x in _even_split(layers, pp))
                    if new_part != str(part):
                        d["pp_layer_partition"] = new_part
                        _auto(plan, auto, "connector." + sec + ".pp_layer_partition", "p" if inst["role"] != "decode" else "d", inst,
                              f"{c.get('kv_connector')}.{sec}.pp_layer_partition", part, new_part, "层切分已随流水线并行度重算")


def _sync_kv_argv(plan: Dict[str, Any]) -> None:
    """调优参数和拓扑联动改写 kv_before 之后，把它写回启动命令里的 --kv-transfer-config
    （此前只有渲染时会用 kv_before，plan 的 argv 一直停留在官方配置原值——UI D1：改 TP/PP 后
    连接器里 prefill.tp_size / pp_size 在方案里看不出同步）。"""
    for inst in plan["instances"]:
        kvb = inst.get("kv_before")
        argv = inst.get("argv") or []
        if not isinstance(kvb, dict) or not kvb or "--kv-transfer-config" not in argv:
            continue
        idx = argv.index("--kv-transfer-config")
        if idx + 1 >= len(argv):
            continue
        try:
            cur = json.loads(argv[idx + 1])
        except (ValueError, TypeError):
            cur = None
        if cur != kvb:
            argv[idx + 1] = json.dumps(kvb, ensure_ascii=False)


def _sync_instance_npus(plan: Dict[str, Any]) -> None:
    """调优/raw_args 改了并行度后，把 instances[].npus 与 topology 重新对齐。

    验收的 EXPECT_ACTIVE_CLIENTS = Σnpus（P 卡 + D 卡）；只改 argv/topology 不改 npus 会让
    TP=1 的方案仍声明 2 个 NPU，验收门禁与宿主机对账不一致（2026-12-27 TP=1 实测）。
    """
    for inst in plan["instances"]:
        t = inst.get("topology") or {}
        per = int(t.get("per_node") or 0)
        if per > 0:
            n = per
        else:
            tp = int(t.get("tp", 1) or 1)
            pp = int(t.get("pp", 1) or 1)
            pcp = int(t.get("pcp", 1) or 1)
            # 多机单引擎：每节点 worker 数 = tp×pp×pcp×dp_local，不能用全局 dp（否则 npus 翻倍）
            dp_local = _flag_int(inst.get("argv") or [], "--data-parallel-size-local", None)
            if dp_local:
                n = tp * pp * pcp * int(dp_local)
            else:
                n = tp * int(t.get("dp", 1) or 1) * pp * pcp
                nnodes = int(t.get("nnodes") or 1)
                if nnodes > 1 and n % nnodes == 0:
                    n //= nnodes
        if n > 0:
            inst["npus"] = n


def _sync_kv_roles(plan: Dict[str, Any], auto: List[Dict[str, Any]]) -> None:
    """L12：kv_role 按角色，P 为 kv_producer，D 为 kv_consumer（只改角色不符的）。"""
    for inst in plan["instances"]:
        kvb = inst.get("kv_before")
        if not isinstance(kvb, dict) or inst.get("role") not in ("prefill", "decode"):
            continue
        want = "kv_producer" if inst["role"] == "prefill" else "kv_consumer"
        for c in _kv_holders(kvb):
            if "kv_role" in c and c["kv_role"] != want:
                _auto(plan, auto, "kv.role", "p" if inst["role"] == "prefill" else "d", inst, "kv_role", c["kv_role"], want, "按角色自动给出")
                c["kv_role"] = want


def _assign_engine_ids(plan: Dict[str, Any]) -> None:
    """L12：engine_id 同一引擎内一致、P 组与 D 组不同（规则同 _instances_from_recipe）。"""
    backend = plan["kv_backend"]["type"]
    order: Dict[Any, int] = {}
    for inst in plan["instances"]:
        if inst.get("role") == "capacity-only":
            continue
        argv = inst.get("argv") or []
        addr = str(_argv_flag(argv, "--data-parallel-address") or "")
        rpc = _flag_int(argv, "--data-parallel-rpc-port", 0)
        dp = _flag_int(argv, "--data-parallel-size", 1) or 1
        if addr and dp > 1:
            # rpc 可能不写（派生路径）；同一 dp 地址 + dp>1 仍是同一个多机引擎
            key = ("dp", inst["role"], addr, str(rpc))
        elif "--data-parallel-rank" in argv or "--data-parallel-external-lb" in argv:
            key = ("dp", inst["role"], addr, str(rpc))
        elif (_flag_int(argv, "--nnodes", 1) or 1) > 1:
            key = ("multi", inst["role"], str(_argv_flag(argv, "--master-addr") or ""))
        else:
            key = ("inst", inst["name"])
        order.setdefault(key, len(order))
        inst["engine_group"] = order[key]
        if backend == "mooncake":
            inst["engine_id"] = str(order[key])


def _replace_list(argv: List[str], flag: str, items: List[str]) -> List[str]:
    out = list(argv)
    if flag not in out:
        return out + [flag] + items
    i = out.index(flag)
    j = i + 1
    while j < len(out) and not str(out[j]).startswith("--"):
        j += 1
    return out[:i + 1] + items + out[j:]


def _regen_router_ports(plan: Dict[str, Any], side: str, auto: List[Dict[str, Any]]) -> None:
    """L11：多端口模式下每节点 DP 变化后，router 里该角色的实例条目重新生成。"""
    router = plan.get("router") or {}
    argv = router.get("argv") or []
    insts = _side_instances(plan, side)
    if not argv or not any(_inst_geo(i)["mode"] == "multi_port" for i in insts):
        return
    hflag, pflag = ("--prefiller-hosts", "--prefiller-ports") if side == "p" else ("--decoder-hosts", "--decoder-ports")

    def lst(f: str) -> List[str]:
        if f not in argv:
            return []
        i = argv.index(f)
        out = []
        for t in argv[i + 1:]:
            if t.startswith("--"):
                break
            out.append(t)
        return out
    hosts, ports = lst(hflag), lst(pflag)
    if not hosts or len(hosts) != len(ports):
        return
    groups = list(dict.fromkeys(hosts))
    ordered = sorted(insts, key=lambda x: (x["node"], x["name"]))
    new_hosts: List[str] = []
    new_ports: List[str] = []
    for k, inst in enumerate(ordered):
        h = groups[k] if k < len(groups) else groups[-1]
        n = _inst_geo(inst)["dp_local"]
        new_hosts += [h] * n
        new_ports += [str(int(inst["port"]) + m) for m in range(n)]
    router["argv"] = _replace_list(_replace_list(argv, hflag, new_hosts), pflag, new_ports)
    _auto(plan, auto, "router", side, {"name": "router"}, f"{pflag}", ports, new_ports, "D 侧并发规模变化后 router 条目重新生成" if side == "d" else "router 条目重新生成")


# ---- 3. 应用 raw_args（逃生口，22 号 §2.6、L50–L53） -----------------------------
def _in_matrix(name: str, kind: str) -> bool:
    return bool(kb.matrix_lookup("vllm_ascend_params", name, kind) or kb.matrix_lookup("kv_pool_params", name, kind))


def _apply_raw_args(plan: Dict[str, Any], raw_args: List[Dict[str, Any]]) -> None:
    if not raw_args:
        return
    meta = param_meta.load_meta()
    reg_flags, reg_envs = param_meta.registered_flags(meta), param_meta.registered_envs(meta)
    per_inst: Dict[int, List[Dict[str, Any]]] = {}
    for n, item in enumerate(raw_args):
        tag = f"raw_args 第 {n + 1} 项 {item['flag']}"
        flag, op = item["flag"], item["op"]
        if op != "env" and flag in _RAW_FORBIDDEN:
            contract.add_gate(plan, "RAW-FORBIDDEN", "BLOCK", f"{tag}：端口、节点、地址、负载均衡方式开关、权重路径和 KV 传输配置由工具按实例分配，不能在此修改", "derived", rules=["L50"])
            continue
        if flag in _RAW_TOPO:
            contract.add_gate(plan, "RAW-TOPO", "BLOCK", f"{tag}：并行度必须通过拓扑并行组的字段修改", "derived", keys=[reg_flags.get(flag, "")], rules=["L52"])
            continue
        if (op != "env" and flag in reg_flags) or (op == "env" and flag in reg_envs):
            contract.add_gate(plan, "RAW-DUP", "BLOCK", f"{tag}：该参数已在参数表登记，请改用对应分组的字段（{reg_flags.get(flag) or reg_envs.get(flag)}）", "derived", keys=[reg_flags.get(flag) or reg_envs.get(flag)], rules=["L51"])
            continue
        if (op == "env" and flag in _RAW_ENV_FORBIDDEN) or not _in_matrix(flag, "env" if op == "env" else "cli"):
            if op == "env" and flag in _RAW_ENV_FORBIDDEN:
                contract.add_gate(plan, "RAW-FORBIDDEN", "BLOCK", f"{tag}：该环境变量由工具按实例分配，不能在此修改", "derived", rules=["L50"])
                continue
            contract.add_gate(plan, "RAW-UNKNOWN", "RISK", f"{tag}：该参数不在当前推理框架的版本矩阵中，未经本工具校验，请在脚本预览里核对", "kb", rules=["L53"])
        if item["scope"] == "router":
            targets: List[Tuple[int, Dict[str, Any]]] = [(-1, plan.setdefault("router", {"argv": [], "source": "user-raw"}))]
        else:
            roles = {"p": ("prefill", "single"), "d": ("decode",), "all": ("prefill", "decode", "single")}[item["scope"]]
            targets = [(k, i) for k, i in enumerate(plan["instances"]) if i.get("role") in roles]
        if not targets or not (targets[0][1].get("argv") or op == "env"):
            contract.add_gate(plan, "RAW-SCOPE", "RISK", f"{tag}：作用范围 {item['scope']} 在本方案里没有对应实例，未写入", "derived")
            continue
        text = None if item.get("value") is None else str(item["value"])
        for idx, inst in targets:
            if op == "env":
                inst["env"] = dict(inst.get("env") or {})
                inst["env"][flag] = text if text is not None else ""
                present = True
            else:
                argv = list(inst.get("argv") or [])
                if op == "set":
                    argv = _set_flag(argv, flag, text)
                elif op == "append":
                    argv = argv + ([flag, text] if text is not None else [flag])
                else:
                    argv = _remove_flag(argv, flag, has_value=False)
                present = flag in argv
                inst["argv"] = argv
            if op != "remove" and not present:
                contract.add_gate(plan, "RAW-MISSING", "BLOCK", f"{tag}：改写后没有出现在 {inst.get('name')} 的启动命令里", "derived", rules=["L53"])
            plan["diff"]["user-raw"].append({"flag": flag, "op": op, "value": item.get("value"), "scope": item["scope"], "instance": inst.get("name")})
            per_inst.setdefault(idx, []).append(dict(item))
    for idx, items in per_inst.items():
        if idx >= 0:
            contract.set_value(plan, f"instances.{idx}.raw_args", items, "user-raw", note="逃生口追加的原始命令行参数")


# ---- 5. 拓扑乘积两层核对（21 号 §3.4、22 号 §2.1、L09/L10、N01） ----------------
def _gates_topology_layers(plan: Dict[str, Any]) -> None:
    npus = _npus_per_node(plan)
    modified = set(plan.get("metadata", {}).get("topology_modified") or [])
    tuned = {s: set(v) for s, v in (plan.get("metadata", {}).get("topology_tuned") or {}).items()}
    for side in ("p", "d"):
        insts = _side_instances(plan, side)
        if not insts:
            continue
        label = _side_label(side)
        pristine = side not in modified          # N01：取值全部等于官方配置原值时，拦截降为提示
        # N09：每条生成时结果带"相关参数"（keys）——用户改过时定位到改过的并行度字段，
        # 没改过时定位到拓扑并行组（E 组），界面的"返回调优"靠它定位
        rel_keys = sorted(tuned.get(side) or set()) or ["engine.tp", "engine.dp", "engine.dp_local",
                                                        "engine.pp", "engine.pcp", "engine.dcp"]

        def gate(gid: str, msg: str, rules: List[str], is_pristine: Optional[bool] = None) -> None:
            if pristine if is_pristine is None else is_pristine:
                contract.add_gate(plan, gid + "-RECIPE", "RISK", msg + "（取值与命中的官方配置相同，只提示）",
                                  "derived", keys=rel_keys, rules=rules)
            else:
                contract.add_gate(plan, gid, "BLOCK", msg, "derived", keys=rel_keys, rules=rules)
        per: Dict[str, int] = {}
        per_host: Dict[str, float] = {}
        total = 0.0
        for inst in insts:
            g = _inst_geo(inst)
            n = _proc_npus(g, side)
            per[inst["name"]] = n
            per_host[inst["host"]] = per_host.get(inst["host"], 0) + n
            total += n
        nodes = len(per_host)
        cap = nodes * npus
        total_i = int(round(total))
        if total > cap:
            gate("LINK-TOPO-ENGINE", f"{label}需要 {total_i} 个 NPU，超过 {nodes} 台 × 每台 {npus} 个，推理起不来", ["L09", "C01"])
        elif total < cap and (total != total_i or total_i % nodes or len(set(per_host.values())) > 1):
            gate("LINK-TOPO-ENGINE", f"{label}共 {total_i} 个 NPU，无法在 {nodes} 台之间均分", ["L09", "C01"])
        elif total < cap:
            contract.add_gate(plan, "TOPO-SPARE", "RISK", f"{label}每台有 {int(cap / nodes - total_i / nodes)} 个 NPU 未使用", "derived", rules=["L09"])
        for name, n in per.items():
            if n > npus or n < 1 or n != int(n):
                gate("LINK-TOPO-PROC", f"{label}单个进程（{name}）需要 {n:g} 个 NPU，超过每台 {npus} 个", ["L10", "C23", "S3-12"])
        for host, n in per_host.items():
            if n > npus:
                gate("LINK-TOPO-PROC", f"{label}同一台机器（{host}）上的进程合计需要 {n:g} 个 NPU，超过每台 {npus} 个", ["L10", "C23", "S3-12"])
        # DP 总份数与进程数或台数的关系
        g = _inst_geo(insts[0])
        if g["mode"] == "external_lb":
            if g["dp"] != len(insts):
                gate("LINK-DP-PROCS", f"{label}外部负载均衡下 DP 总数（{g['dp']}）与进程数（{len(insts)}）对不上", ["L05", "S3-03"], not ({"engine.dp", "engine.dp_local"} & tuned.get(side, set())))
        elif g["mode"] == "multi_node" and g["dpl_flag"] is None:
            pass                                    # 总份数按节点均摊，由乘积核对覆盖
        elif g["mode"] == "multi_node":
            # 多机单引擎：DP 可以不跨节点（靠 TP / PP 跨机），跨节点时总份数 = 本机份数 × 参与的节点数
            if g["dp"] % g["dp_local"] or not 1 <= g["dp"] // g["dp_local"] <= g["nnodes"]:
                gate("LINK-DP-SPLIT", f"{label}DP 总数（{g['dp']}）与每节点份数（{g['dp_local']}）在 {g['nnodes']} 台上对不上", ["L02", "L03", "S3-01"], not ({"engine.dp", "engine.dp_local"} & tuned.get(side, set())))
        else:
            n_nodes = g["nnodes"] if g["mode"] == "multi_node" else nodes
            if g["dp"] != g["dp_local"] * n_nodes:
                gate("LINK-DP-SPLIT", f"{label}DP 总数（{g['dp']}）与每节点份数（{g['dp_local']}）× {n_nodes} 台对不上", ["L02", "L03", "S3-01"], not ({"engine.dp", "engine.dp_local"} & tuned.get(side, set())))


# ---- 提示类规则（只提示、不拦截） --------------------------------------------------
def _effective_kv(plan: Dict[str, Any], inst: Dict[str, Any], connector: str, leaf: str) -> Any:
    v = ((inst.get("kv_tuning") or {}).get(connector) or {}).get(leaf)
    if v is not None:
        return v
    for c in _kv_holders(inst.get("kv_before")):
        if c.get("kv_connector") == connector:
            return (c.get("kv_connector_extra_config") or {}).get(leaf)
    return None


def _policy_kv_default(plan: Dict[str, Any], side: str, connector: str, leaf: str) -> Any:
    policy = kb.load_policy()
    bpol = policy["backends"][plan["kv_backend"]["type"]]
    if connector == "AscendStoreConnector":
        series = str(plan["platform"].get("server_type") or "")
        return (kb.pool_connector(policy, plan["kv_backend"]["type"], series, side)
                .get("kv_connector_extra_config") or {}).get(leaf)
    return (bpol.get("p2p", {}).get("extra") or {}).get(leaf)


def _gates_tuning_hints(plan: Dict[str, Any]) -> None:
    meta = param_meta.load_meta()
    rec_tokens = param_meta.record_by_key("engine.max_batch_tokens", meta)
    tuned_sides: Dict[str, set] = {}
    for d in plan["diff"]["user"]:
        tuned_sides.setdefault(d["key"], set()).add(d["side"])
    measured = set((rec_tokens["value_domain"] or {}).get("measured_values") or [])
    for inst in plan["instances"]:
        if inst.get("role") == "capacity-only":
            continue
        side = "d" if inst["role"] == "decode" else "p"
        if side in tuned_sides.get("engine.max_batch_tokens", set()):
            v = _flag_int(inst["argv"], "--max-num-batched-tokens", 0) or 0
            block = _flag_int(inst["argv"], "--block-size", 128) or 128
            reasons = []
            if v & (v - 1):
                reasons.append("不是 2 的幂")
            if v < 2 * block:
                reasons.append(f"小于 2 倍块大小（{2 * block}）")
            if v not in measured:
                reasons.append("官方配置中未见此取值")
            if reasons:
                contract.add_gate(plan, "PARAM-HINT", "RISK", f"{inst['name']}：批预算 {v} {'、'.join(reasons)}（规则 C25 已降为提示，不拦截）", "derived", keys=["engine.max_batch_tokens"], rules=["L23", "C25"])
    # L31 / L32 / L33（按层传输、图模式、读写池的成对校验）并入 _gates_combos：那里读取的是套上池化连接器之后的配置


def _gates_deprecated_input(plan: Dict[str, Any], inp: Dict[str, Any], recipe: Any) -> None:
    """L54：旧输入里的 topology_override、quantization 未生效，给提示。"""
    dep = inp.get("deprecated") or {}
    if dep.get("topology_override") not in (None, "", {}, []):
        contract.add_gate(plan, "INPUT-DEPRECATED", "RISK", "输入里的 topology_override 已由拓扑并行组替代，本次未生效；请改用 tuning 中的 engine.tp、engine.dp 等参数", "derived")
    q = dep.get("quantization")
    if q not in (None, ""):
        cur = None
        if recipe:
            for inst in recipe.instances:
                cur = _argv_flag(inst.argv, "--quantization")
                if cur:
                    break
        if cur is None:
            contract.add_gate(plan, "INPUT-DEPRECATED", "RISK", f"输入里的 quantization={q!r} 未生效：权重精度随命中的官方配置确定，当前未命中官方配置", "derived")
        elif str(q) != str(cur):
            contract.add_gate(plan, "INPUT-DEPRECATED", "RISK", f"输入里的 quantization={q!r} 未生效：权重精度随命中的官方配置确定（官方配置为 {cur}）", "derived", keys=["engine.weight_quant"])


# ---------------------------------------------------------------------------
# 第二段：连接器结构、内层键版本、参数组合（22 号 §2.5 第 3 层、§4.4；19 号 §2.2、§4.2）
# 这些检查读取的都是"应用调优参数并套上池化连接器之后"的配置（与渲染器用同一个函数算出）。
# 拦截级规则一律受 N01 约束：涉及的取值全部等于官方配置原值时降为提示。
# ---------------------------------------------------------------------------
LEGAL_KV_ROLES = ("kv_producer", "kv_consumer", "kv_both")
_STORE_CONNECTORS = ("AscendStoreConnector", "AscendMemConnector")
# 取值为 JSON 的启动参数：逐个展开到叶子键后查版本矩阵（19 号 §4.2）
_JSON_FLAGS_ALL = _JSON_FLAGS + ("--profiler-config", "--engram-config")
# 连接器拓扑声明里的键 → 本侧启动命令里的并行度
_DECL_KEYS = {"tp_size": "tp", "dp_size": "dp", "pp_size": "pp", "pcp_size": "pcp", "dcp_size": "dcp"}
# 主精度与索引精度的"档"（22 号 §5 第 6 项：档位定义不明确，只提示）
_DTYPE_TIERS = (("bfloat16", "bf16", "auto", "float16", "fp16"), ("int8", "uint8"),
                ("fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "hif8"))


def _effective_kv(plan: Dict[str, Any], inst: Dict[str, Any]) -> Dict[str, Any]:
    """实例套上池化连接器之后的 --kv-transfer-config（与渲染器 _serve 用同一个函数，结果相同）。"""
    from .render import deploy
    return deploy.build_kv_transfer(plan, deploy.load_policy(plan), inst)[0]


def _subs_of(outer: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [c for c in ((outer.get("kv_connector_extra_config") or {}).get("connectors") or []) if isinstance(c, dict)]


def _walk_leaves_path(obj: Any, prefix: str, acc: Dict[str, Any]) -> None:
    """把嵌套结构展开到叶子：返回 {叶子路径: 值}；列表按顺序编号。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk_leaves_path(v, f"{prefix}{k}.", acc)
    elif isinstance(obj, list):
        for n, v in enumerate(obj):
            _walk_leaves_path(v, f"{prefix}{n}.", acc)
    else:
        acc[prefix[:-1]] = obj


def _recipe_usage(plan: Dict[str, Any]) -> Dict[str, List[str]]:
    """官方配置（或推导结果）自己用了哪些参数：启动参数名、环境变量名、连接器叶子、JSON 子键。"""
    usage: Dict[str, set] = {"cli": set(), "env": set(), "kv": set(), "json": set()}
    for inst in plan["instances"]:
        argv = inst.get("argv") or []
        usage["cli"].update(a for a in argv if isinstance(a, str) and a.startswith("--"))
        usage["env"].update((inst.get("env") or {}).keys())
        kvb = inst.get("kv_before")
        for c in _kv_holders(kvb):
            name = "outer" if c is kvb else str(c.get("kv_connector"))
            for holder in (c, c.get("kv_connector_extra_config") or {}):
                if not isinstance(holder, dict):
                    continue
                for k, v in holder.items():
                    if isinstance(v, dict):
                        usage["kv"].update(f"{name}.{k}.{kk}" for kk in v)
                    else:
                        usage["kv"].add(f"{name}.{k}")
        for flag in _JSON_FLAGS_ALL:
            leaves: Dict[str, Any] = {}
            _walk_leaves_path(_json_arg(argv, flag), flag + ".", leaves)
            usage["json"].update(leaves)
    return {k: sorted(v) for k, v in usage.items()}


def _matrix_status(name: str, kind: Optional[str], version: str) -> Tuple[Dict[str, Any], str]:
    """按键名查版本矩阵，返回 (矩阵记录, 状态)。状态取不到对应版本的列时退到 baseline 列。

    先查 vllm_ascend_params（启动参数、环境变量），再查 kv_pool_params
    （连接器名、连接器叶子、池配置键、master 参数）。都不在 → not_in_matrix。
    """
    for matrix in ("vllm_ascend_params", "kv_pool_params"):
        rec = kb.matrix_lookup(matrix, name, kind)
        if rec is not None:
            vers = rec.get("versions") or {}
            return rec, (vers.get(version) or vers.get("baseline") or "unknown")
    return {}, "not_in_matrix"


def _leaf_version_items(plan: Dict[str, Any], inst: Dict[str, Any]) -> List[Dict[str, Any]]:
    """一个实例里需要查版本矩阵的全部键。每项：name / kind / where / origin。

    origin：recipe（官方配置带来）、tuning（调优参数或逃生口写入）、policy（池化策略注入）。
    """
    usage = plan["metadata"].get("recipe_usage") or {}
    recipe_kv = set(usage.get("kv") or [])
    recipe_json = set(usage.get("json") or [])
    raw_flags = {x["flag"] for x in (inst.get("raw_args") or [])}
    tuned_leaves: set = set()
    for leaves in (inst.get("kv_tuning") or {}).values():
        tuned_leaves.update(leaves.keys())
    items: List[Dict[str, Any]] = []

    def add(name: Any, kind: str, where: str, path: str = "") -> None:
        if name == "MultiConnector":
            return            # 外层固定为 MultiConnector，由工具给出
        if kind == "json_leaf":
            origin = "recipe" if path in recipe_json else "tuning"
        elif path in recipe_kv:
            origin = "recipe"
        elif str(name) in tuned_leaves or str(name) in raw_flags:
            origin = "tuning"
        else:
            origin = "policy"
        items.append({"name": str(name), "kind": kind, "where": where, "origin": origin})

    argv = inst.get("argv") or []
    for flag in _JSON_FLAGS_ALL:
        leaves: Dict[str, Any] = {}
        _walk_leaves_path(_json_arg(argv, flag), flag + ".", leaves)
        for path in leaves:
            add(path, "json_leaf", flag, path)
    outer = _effective_kv(plan, inst)
    for k in outer:
        add(k, "connector_key", "outer", f"outer.{k}")
    for c in _subs_of(outer):
        conn = str(c.get("kv_connector"))
        add(conn, "connector_key", "连接器名", f"{conn}.kv_connector")
        for k in c:
            if k != "kv_connector":
                add(k, "connector_key", "子连接器", f"{conn}.{k}")
        extra = c.get("kv_connector_extra_config") or {}
        for k, v in extra.items():
            if isinstance(v, dict):
                for kk in v:
                    add(kk, "connector_key", f"{conn} 连接器 {k} 段", f"{conn}.{k}.{kk}")
            else:
                add(k, "kv_leaf", f"{conn} 连接器", f"{conn}.{k}")
    return items


def _gates_leaf_versions(plan: Dict[str, Any]) -> None:
    """内层键的版本检查（L41；19 号 §4.2）。

    不认识（absent / renamed）→ 拦截 PARAM-ABSENT；未核实（unknown）→ 提示 PARAM-UNKNOWN；
    不在矩阵 → 提示 PARAM-NOT-IN-MATRIX；矩阵说某个键不存在、但命中的官方配置自己就在用
    → 只提示 MATRIX-CONFLICT，不拦官方配置。
    """
    version = plan["model"]["engine_version"]
    seen: Dict[Tuple[str, str], str] = {}
    rows: List[Dict[str, Any]] = []
    absent: Dict[str, Dict[str, Any]] = {}
    unknown: List[str] = []
    nim: List[str] = []
    for inst in plan["instances"]:
        if inst["role"] == "capacity-only":
            continue
        for item in _leaf_version_items(plan, inst):
            key = (item["name"], item["origin"])
            if key in seen:
                continue
            seen[key] = inst["name"]
            rec, status = _matrix_status(item["name"], None if item["kind"] == "json_leaf" else "connector_key", version)
            row = dict(item, status=status, version=version, used_by=inst["name"])
            if status in ("absent", "renamed"):
                row["replaced_by"] = rec.get("replaced_by") or rec.get("renamed_to")
                absent.setdefault(item["name"], row)
            elif status == "unknown":
                unknown.append(item["name"])
            elif status == "not_in_matrix":
                nim.append(item["name"])
            rows.append(row)
    user_image = (plan["metadata"]["resolved"].get("model.inference_image") or {}).get("source") == "user"
    for name, row in sorted(absent.items()):
        hint = row.get("replaced_by")
        msg = (f"{row['used_by']}：{row['where']}里的 {name} 在引擎版本 {version} 不存在"
               + (f"；替代键：{hint}" if hint else "") + "；该键不被这个版本读取，填写意图会静默丢失")
        # 用户把镜像换成旧版本（source=user）而官方配置带来的连接器名在该版本不存在：
        # 连接器整体不被读取，会生成无法生效的配置 → 拦截（22 号 MX34）；其余 recipe 键仍只提示
        conn_name = row.get("kind") == "connector_key" and row.get("where") == "连接器名"
        if row["origin"] == "recipe" and not (user_image and conn_name):
            contract.add_gate(plan, "MATRIX-CONFLICT", "RISK", msg + "。这个键来自命中的官方配置，矩阵与官方配置冲突，只提示",
                              "kb", rules=["L41", "N04"])
        else:
            contract.add_gate(plan, "PARAM-ABSENT", "BLOCK", msg, "kb", rules=["L41"])
    if unknown:
        names = sorted(set(unknown))
        contract.add_gate(plan, "PARAM-UNKNOWN", "RISK",
                          f"{len(names)} 个内层键在 {version} 的版本矩阵中为 unknown（源码未能核实）：{', '.join(names[:8])}"
                          + ("…" if len(names) > 8 else ""), "kb", rules=["L41"])
    if nim:
        names = sorted(set(nim))
        contract.add_gate(plan, "PARAM-NOT-IN-MATRIX", "RISK",
                          f"{len(names)} 个 JSON 子键、连接器键不在版本矩阵里（无版本证据）：{', '.join(names[:8])}"
                          + ("…" if len(names) > 8 else ""), "kb", rules=["L41"])
    plan["leaf_liveness"] = {"version": version,
                             "counts": {"absent": len(absent), "unknown": len(set(unknown)), "not_in_matrix": len(set(nim))},
                             "params": rows}


def _tuned_keys(plan: Dict[str, Any]) -> set:
    return {d["key"] for d in plan["diff"]["user"]}


def _combo(plan: Dict[str, Any], gid: str, msg: str, keys: List[str], rules: List[str]) -> None:
    """参数组合规则（N01）：涉及的全部取值都等于官方配置原值时降为提示，编号加 -RECIPE。"""
    if _tuned_keys(plan) & set(keys):
        contract.add_gate(plan, gid, "BLOCK", msg, "derived", keys=keys, rules=rules)
    else:
        contract.add_gate(plan, gid + "-RECIPE", "RISK", msg + "（取值与命中的官方配置相同，只提示）", "derived", keys=keys, rules=rules)


def _json_leaves_of(argv: List[str], flag: str) -> Dict[str, Any]:
    leaves: Dict[str, Any] = {}
    _walk_leaves_path(_json_arg(argv, flag), "", leaves)
    return leaves


def _dtype_tier(value: Any) -> Optional[int]:
    for k, vals in enumerate(_DTYPE_TIERS):
        if str(value).lower() in vals:
            return k
    return None


def _gates_connector(plan: Dict[str, Any]) -> None:
    """连接器结构：角色合法且 P 为生产者、D 为消费者；engine_id 只在外层；池底座与方案一致；
    连接器里 prefill / decode 两段的并行度声明与本侧及对侧的实际并行度一致（19 号 R01、R02、R04、R05、R08）。"""
    backend = plan["kv_backend"]["type"]
    by_side = {s: _side_instances(plan, s) for s in ("p", "d")}

    def actual(sec: str) -> Dict[str, Any]:
        insts = by_side["d" if sec == "decode" else "p"] or by_side["p"] or by_side["d"]
        g = _inst_geo(insts[0])
        return {k: g[v] for k, v in _DECL_KEYS.items()}

    act = {"prefill": actual("prefill"), "decode": actual("decode")}
    topo_modified = bool(plan["metadata"].get("topology_modified"))
    decl_keys = ["engine.tp", "engine.dp", "engine.pp", "engine.pcp", "engine.dcp"]
    for inst in plan["instances"]:
        role = inst.get("role")
        if role == "capacity-only":
            continue
        name = inst["name"]
        outer = _effective_kv(plan, inst)
        subs = _subs_of(outer)
        side = "d" if role == "decode" else "p"
        # R04：角色合法；P 侧为生产者，D 侧为消费者
        want = "kv_consumer" if side == "d" else "kv_producer"
        if outer.get("kv_role") not in LEGAL_KV_ROLES:
            contract.add_gate(plan, "KV-ROLE", "BLOCK",
                              f"{name}：kv_role={outer.get('kv_role')!r} 不合法，只能是 {'、'.join(LEGAL_KV_ROLES)}（S5-01）",
                              "derived", rules=["L12", "S5-01"])
        elif outer["kv_role"] != want:
            contract.add_gate(plan, "KV-ROLE", "BLOCK",
                              f"{name}：{'D 侧须为 kv_consumer' if side == 'd' else 'P 侧须为 kv_producer'}，现为 {outer['kv_role']}（C15）",
                              "derived", rules=["L12", "C15"])
        for c in subs:
            conn = c.get("kv_connector")
            if conn and c.get("kv_role") not in LEGAL_KV_ROLES:
                contract.add_gate(plan, "KV-ROLE", "BLOCK",
                                  f"{name}：子连接器 {conn} 的 kv_role={c.get('kv_role')!r} 缺失或不合法（S5-01）",
                                  "derived", rules=["L12", "S5-01"])
            # R08：engine_id 只出现在外层
            if "engine_id" in c:
                contract.add_gate(plan, "KV-ENGINE-ID", "BLOCK",
                                  f"{name}：子连接器 {conn} 里写了 engine_id，它只能出现在连接器配置的外层（S3-07）",
                                  "derived", rules=["L12", "S3-07"])
            # R05：池底座与方案一致；MemCache 必须显式写出
            if conn in _STORE_CONNECTORS:
                b = (c.get("kv_connector_extra_config") or {}).get("backend")
                if b != backend:
                    contract.add_gate(plan, "KV-BACKEND", "BLOCK",
                                      f"{name}：池连接器 backend={b!r} 与所选池底座 {backend} 不一致"
                                      + ("" if b else "（MemCache 必须显式写 backend=memcache）") + "（S5-04）",
                                      "derived", rules=["L42", "S5-04"])
        # R01 / R02：连接器里 prefill、decode 两段的并行度声明与本侧及对侧的实际并行度一致
        for holder in [outer] + subs:
            extra = holder.get("kv_connector_extra_config")
            if not isinstance(extra, dict):
                continue
            for sec in ("prefill", "decode"):
                d = extra.get(sec)
                if not isinstance(d, dict):
                    continue
                bad = [f"{sec}.{k}={d[k]}（实际 {act[sec][k]}）" for k, _ in _DECL_KEYS.items()
                       if k in d and d[k] != act[sec][k]]
                if not bad:
                    continue
                msg = f"{name}：连接器 {holder.get('kv_connector')} 的拓扑声明与实际并行度不一致：{'、'.join(bad)}"
                if topo_modified:
                    contract.add_gate(plan, "LINK-DECL", "BLOCK", msg + "；两侧进程里的声明必须逐项相等，否则引擎启动时报错",
                                      "derived", keys=decl_keys, rules=["L01", "C06", "PD03"])
                else:
                    contract.add_gate(plan, "LINK-DECL-RECIPE", "RISK", msg + "（取值与命中的官方配置相同，只提示）",
                                      "derived", keys=decl_keys, rules=["L01", "C06", "PD03"])


def _gates_combos(plan: Dict[str, Any], inp: Dict[str, Any], recipe: Any) -> None:
    """参数组合检查：22 号 §4.4 联动与互斥清单里属于生成时的部分，以及第 2 轮补的 N01–N10。
    读取的是套上池化连接器之后的配置。"""
    backend = plan["kv_backend"]["type"]
    tuned = _tuned_keys(plan)
    rec_mode = param_meta.record_by_key("engine.graph_mode")
    is_mla: Optional[bool] = None
    for mname, frec in (param_meta.load_model_facts().get("models") or {}).items():
        if mname and mname.lower() in str(plan["model"].get("name") or "").lower() and frec.get("is_mla") is not None:
            is_mla = bool(frec["is_mla"])
    kvdt_tuned = bool(tuned & {"engine.kv_dtype", "engine.attn.indexer_kv_dtype"})
    pool_cp: List[str] = []
    for inst in plan["instances"]:
        role = inst.get("role")
        if role == "capacity-only":
            continue
        argv = inst.get("argv") or []
        side = "d" if role == "decode" else "p"
        name = inst["name"]
        subs = _subs_of(_effective_kv(plan, inst))
        store = next((c for c in subs if c.get("kv_connector") in _STORE_CONNECTORS), {})
        s_extra = store.get("kv_connector_extra_config") or {}
        # 旧版本镜像下键名已按 L40 改写，两种键名都认
        lookup = s_extra.get("enable_lookup", s_extra.get("consumer_is_to_load"))
        save = s_extra.get("save_decode_cache", s_extra.get("consumer_is_to_put"))
        p2p = [c for c in subs if c.get("kv_connector") == "MooncakeConnectorV2"]
        p2p_layer = any((c.get("kv_connector_extra_config") or {}).get("use_layerwise") for c in p2p)
        layer = bool(s_extra.get("use_layerwise"))
        has_hisparse = any(c.get("kv_connector") == "HiSparseConnector" for c in subs)
        g = _inst_geo(inst)
        mode = _read_param(rec_mode, inst)
        additional = _json_leaves_of(argv, "--additional-config")
        spec = _json_arg(argv, "--speculative-config")
        has_spec = isinstance(spec, dict)
        mml = _flag_int(argv, "--max-model-len")
        # L31（MX07）：池连接器按层传输要求分段图模式；立即执行没有整图，不冲突
        if layer and mode not in (None, "piecewise", "eager"):
            _combo(plan, "PARAM-CONFLICT", f"{name}：开启按层传输时图模式必须为分段模式（现为 {mode}）",
                   ["engine.graph_mode", "kv.layerwise", "kv.p2p_layerwise"], ["L31", "MX07"])
        # L32（MX08）
        if side == "d" and save and (layer or p2p_layer):
            _combo(plan, "PARAM-CONFLICT", f"{name}：写回池不能与按层传输同时开启",
                   ["kv.d_save", "kv.layerwise", "kv.p2p_layerwise"], ["L32", "MX08"])
        # L33（RQ17）
        if side == "d" and save and lookup is False:
            contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：D 侧开启了写回池但关闭了读池，请确认（RQ17）", "derived",
                              keys=["kv.d_save", "kv.d_lookup"], rules=["L33"])
        # L16：上下文并行与特性的互斥
        if g["dcp"] > 1 and (has_hisparse or additional.get("enable_kvpp")):
            _combo(plan, "PARAM-CONFLICT", f"{name}：{'带 HiSparse' if has_hisparse else '开启 KVPP'}时 DCP 必须为 1（现为 {g['dcp']}）",
                   ["engine.dcp"], ["L16", "MX12", "MX17", "S2-08"])
        if (layer or p2p_layer) and g["pcp"] > 1 and g["dcp"] > 1:
            _combo(plan, "PARAM-CONFLICT", f"{name}：开启按层传输时 PCP、DCP 至多一个大于 1（现为 PCP {g['pcp']}、DCP {g['dcp']}）",
                   ["engine.pcp", "engine.dcp", "kv.layerwise", "kv.p2p_layerwise"], ["L16", "MX19"])
        if g["pp"] > 1 or g["pcp"] > 1 or g["dcp"] > 1:
            pool_cp.append(name)
        # L22：短序列不需要上下文并行和按层传输
        if mml and mml <= 32768 and (g["pcp"] > 1 or g["dcp"] > 1 or layer or p2p_layer):
            contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：最大长度 {mml} 不大于 32768，短序列不需要上下文并行和按层传输（C19）",
                              "derived", keys=["engine.max_len", "engine.pcp", "engine.dcp"], rules=["L22", "C19"])
        # L24：投机配置开启或投机 token 数变化
        if has_spec and "engine.spec.num_speculative_tokens" in tuned:
            contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：投机 token 数已修改，请复核并发数（C38）", "derived",
                              keys=["engine.spec.num_speculative_tokens", "engine.max_seqs"], rules=["L24", "C38"])
        # L25：开启 --use-replayssm 而未开投机
        if "--use-replayssm" in argv and not has_spec:
            contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：开启了 --use-replayssm 但没有投机配置（C41）", "derived",
                              keys=["engine.use_replayssm"], rules=["L25", "C41"])
        # L27：KV 精度改动后按新的占用复核并发数
        if "engine.kv_dtype" in tuned:
            contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：KV 精度已修改，请按新的 KV 占用复核并发数（C37）", "derived",
                              keys=["engine.kv_dtype", "engine.max_seqs"], rules=["L27", "C37"])
        # L26：GQA 模型 + 非按层的 Mooncake 直连 + int8 → 拦截（模型事实表没有该模型时不核对）
        kvd = _argv_flag(argv, "--kv-cache-dtype")
        idx = (_json_leaves_of(argv, "--attention-config").get("indexer_kv_dtype")
               or _argv_flag(argv, "--attention_config.indexer_kv_dtype"))
        if kvd and kvdt_tuned and is_mla is False and p2p and not p2p_layer and kvd.lower() == "int8":
            contract.add_gate(plan, "PARAM-CONFLICT", "BLOCK", f"{name}：GQA 模型在非按层的 Mooncake 直连上不能用 int8 KV 精度（S2-13）",
                              "derived", keys=["engine.kv_dtype", "kv.p2p_layerwise"], rules=["L26", "S2-13"])
        if kvd and idx and kvdt_tuned:
            t1, t2 = _dtype_tier(kvd), _dtype_tier(idx)
            if t1 is not None and t2 is not None and t1 != t2:
                contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：主精度 {kvd} 与索引精度 {idx} 不属于同一档，请确认（C03）",
                                  "derived", keys=["engine.kv_dtype", "engine.attn.indexer_kv_dtype"], rules=["L26", "C03"])
        # L28：块大小与交错粒度
        if "engine.block_size" in tuned:
            block = _flag_int(argv, "--block-size")
            inter = _flag_int(argv, "--cp-kv-cache-interleave-size")
            if block and inter and inter not in (block, 2 * block):
                contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：交错粒度 {inter} 不是块大小 {block} 的 1 倍或 2 倍（C07）",
                                  "derived", keys=["engine.block_size", "engine.cp_interleave"], rules=["L28", "C07"])
        # L29：显存比例与块数覆盖、KV 显存字节一起决定块数
        if "engine.mem_util" in tuned and ("--num-gpu-blocks-override" in argv or "--kv-cache-memory-bytes" in argv):
            contract.add_gate(plan, "PARAM-HINT", "RISK",
                              f"{name}：当前配置同时写了块数覆盖或 KV 显存字节，两者一起决定块数，请同时复核", "derived",
                              keys=["engine.mem_util", "engine.num_gpu_blocks", "engine.kv_cache_bytes"], rules=["L29"])
        # L34：投机配置带 enforce_eager，或异步调度与投机同时开启（关系未确认，只提示）
        if tuned & {"engine.async_scheduling", "engine.spec.num_speculative_tokens", "engine.graph_mode"}:
            problems = []
            if has_spec and "enforce_eager" in spec:
                problems.append("投机配置带 enforce_eager，它与实例图模式")
            if "--async-scheduling" in argv and has_spec:
                problems.append("异步调度与投机解码")
            if problems:
                contract.add_gate(plan, "PARAM-HINT", "RISK", f"{name}：{'、'.join(problems)}的组合关系未经确认，请确认", "derived",
                                  keys=["engine.async_scheduling", "engine.spec.enforce_eager"], rules=["L34"])
        # L42：模型带 HiSparse 而池底座为 Mooncake → 拦截
        if has_hisparse and backend == "mooncake":
            recipe_pooled_mooncake = bool(recipe is not None and getattr(recipe, "has_pool", False)
                                          and getattr(recipe, "pool_backend", None) == "mooncake")
            if recipe_pooled_mooncake:
                contract.add_gate(plan, "POOL-BACKEND-RECIPE", "RISK",
                                  f"{name}：模型带 HiSparse 而池底座为 Mooncake，两者禁止叠加（MX13）；取值与官方配置相同，只提示",
                                  "derived", rules=["L42", "MX13"])
            else:
                contract.add_gate(plan, "POOL-BACKEND", "BLOCK",
                                  f"{name}：模型带 HiSparse 时不能把池底座选为 Mooncake，两者禁止叠加（MX13）",
                                  "derived", keys=[], rules=["L42", "MX13"])
    # L26：两侧 KV 精度不同 → 提示
    p_dt = {_argv_flag(i.get("argv") or [], "--kv-cache-dtype") for i in _side_instances(plan, "p")}
    d_dt = {_argv_flag(i.get("argv") or [], "--kv-cache-dtype") for i in _side_instances(plan, "d")}
    if kvdt_tuned and p_dt and d_dt and p_dt != d_dt:
        contract.add_gate(plan, "PARAM-HINT", "RISK",
                          f"两侧 KV 精度不同（P 侧 {sorted(x or 'auto' for x in p_dt)}，D 侧 {sorted(x or 'auto' for x in d_dt)}），请确认",
                          "derived", keys=["engine.kv_dtype"], rules=["L26"])
    # 共享池要求 PP、PCP、DCP 都为 1（RQ20）：官方配置里大量出现大于 1 的情况，按 N01 只在用户改过时拦截
    if pool_cp:
        if tuned & {"engine.pp", "engine.pcp", "engine.dcp"}:
            contract.add_gate(plan, "POOL-CP", "BLOCK",
                              "共享池要求 PP、PCP、DCP 都为 1，以下实例在修改后仍大于 1：" + "、".join(pool_cp[:6])
                              + ("…" if len(pool_cp) > 6 else "") + "（RQ20）", "derived",
                              keys=["engine.pp", "engine.pcp", "engine.dcp"], rules=["L16", "RQ20"])
        else:
            contract.add_gate(plan, "POOL-CP-RECIPE", "RISK",
                              f"{len(pool_cp)} 个实例在共享池下 PP、PCP 或 DCP 大于 1（规则 RQ20）；取值与命中的官方配置相同，只提示",
                              "derived", keys=["engine.pp", "engine.pcp", "engine.dcp"], rules=["L16", "RQ20"])
    # L43：层级为 3 时 SSD 路径必须填写，且为绝对路径（本地缓冲字节数不填时用策略默认值，不算缺填）
    if int(plan["kv_backend"]["level"]) == 3:
        ssd = plan["infra"].get("ssd") or {}
        missing = [lbl for key, lbl in (("path_p", "P 侧 SSD 路径"), ("path_d", "D 侧 SSD 路径"))
                   if not str(ssd.get(key) or "").strip()]
        if missing:
            contract.add_gate(plan, "POOL-SSD-PATH", "BLOCK", f"缓存层级为 3，但没有填写：{'、'.join(missing)}（C32、RQ08）",
                              "derived", keys=["pool.ssd.path_p", "pool.ssd.path_d"], rules=["L43"])
        for key, lbl in (("path_p", "P 侧 SSD 路径"), ("path_d", "D 侧 SSD 路径")):
            v = str(ssd.get(key) or "")
            if v and not v.startswith("/"):
                contract.add_gate(plan, "POOL-SSD-PATH", "RISK", f"{lbl} {v!r} 不是绝对路径（C32）", "derived",
                                  keys=[f"pool.ssd.{key}"], rules=["L43"])
    # L44：租约时长、驱逐水位、驱逐比例任一项修改后提示同时复核
    if tuned & {"pool.kv_lease_ttl", "pool.eviction_high_watermark", "pool.eviction_ratio"}:
        contract.add_gate(plan, "PARAM-HINT", "RISK", "租约时长、驱逐水位或驱逐比例已修改，请同时复核水位与驱逐比例（RQ12、C44）",
                          "derived", keys=["pool.kv_lease_ttl", "pool.eviction_high_watermark", "pool.eviction_ratio"], rules=["L44"])
