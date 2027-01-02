# -*- coding: utf-8 -*-
"""构建四层模板注册表：serve / pool / router / env（确定性，只读 recipes 与 pool_policy）。

设计口径（与 ci/01_方法/05_变更影响面与分层验收.md 一致）：

- **serve 模板是指针**：只存 `source_recipe + side + 元数据`，不复制 argv/env。
  语料 40MB，复制会漂移；加载时回 recipes 取原文，保证“模板有据”。
- **pool / router 模板是值**：它们与模型无关（池段只依赖 池类型/代次/台数，router 只依赖 P/D 台数），
  由 `kv_navigator/data/pool_policy.json` + 语料证据生成，可独立做 CI。
- **env 模板是值**：按 (代次, 台数) 取众数，IFNAME/IP 保留占位符，渲染期替换。
- 缺失的 serve 形态不预烘拓扑，只记 `borrow_from`，由生成期规则重算（避免造出未经验证的配置）。

用法：
    python tools/build_template_registry.py            # 生成到 templates/
    python tools/build_template_registry.py --check    # 只校验是否与磁盘一致（CI）
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator import catalog, knowledge_base as kb, planner  # noqa: E402
from kv_navigator.recipe_schema import kv_transfer_of  # noqa: E402

OUT_DIR = REPO_ROOT / "templates"

# 与 (代次, 台数) 无关的样板参数：不计入完整度，避免“参数最多”被端口/路径刷分
VOLATILE_FLAGS = {
    "--model", "--port", "--host", "--served-model-name", "--data-parallel-address",
    "--data-parallel-rpc-port", "--data-parallel-start-rank", "--node-rank", "--nnodes",
    "--master-addr", "--master-port", "--headless", "--api-server-count",
    "--data-parallel-supervisor-port", "--kv-port", "--lookup-port", "--lookup-rpc-port",
}
VOLATILE_ENV = {
    "VLLM_HOST_IP", "HCCL_IF_IP", "GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "ASCEND_RT_VISIBLE_DEVICES", "PYTHONPATH",
    "IP_ADDRESS", "NETWORK_CARD_NAME", "MOONCAKE_CONFIG_PATH", "MMC_LOCAL_CONFIG_PATH",
    "MC_STORE_CLUSTER_ID", "HCCL_IF_BASE_PORT", "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_HOST_SOCKET_PORT_RANGE", "MF_CONFIG_STORE_PORT_START", "MF_CONFIG_STORE_PORT_END",
    "TMPDIR", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "ASCEND_CACHE_PATH", "ASCEND_WORK_PATH",
    "MODELSCOPE_CACHE", "PROMETHEUS_MULTIPROC_DIR", "ASCEND_PROCESS_LOG_PATH",
}
# 决定性能的参数：完整度权重 ×2
KERNEL_FLAGS = {
    "--compilation-config", "--speculative-config", "--additional-config", "--attention-config",
    "--engram-config", "--kv-cache-dtype", "--block-size", "--enable-prefix-caching",
    "--no-enable-prefix-caching", "--enable-expert-parallel", "--eplb-config", "--enable-eplb",
    "--use-replayssm", "--enable-chunked-prefill", "--async-scheduling", "--kv-transfer-config",
}
JSON_FLAGS = {
    "--compilation-config", "--speculative-config", "--additional-config", "--attention-config",
    "--engram-config", "--eplb-config", "--override-generation-config", "--kernel-config",
}
# env 模板里的占位符（渲染期替换）
ENV_PLACEHOLDER = {
    "GLOO_SOCKET_IFNAME": "${IFACE_NAME}",
    "HCCL_SOCKET_IFNAME": "${IFACE_NAME}",
    "TP_SOCKET_IFNAME": "${IFACE_NAME}",
    "NCCL_SOCKET_IFNAME": "${IFACE_NAME}",
    "HCCL_IF_IP": "${NODE_IP}",
    "VLLM_HOST_IP": "${NODE_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
}
# 池/路径类 env 由 pool_policy 在渲染期注入，不进 env 骨架（含 shell 变量表达式）
ENV_EXCLUDE = {
    "LD_LIBRARY_PATH", "PYTHONPATH", "MMC_LOCAL_CONFIG_PATH", "MMC_STORAGE_CONFIG_PATH",
    "MOONCAKE_CONFIG_PATH", "MC_STORE_CLUSTER_ID", "MEMCACHE_HYBRID_HOME_PATH",
    "MEMCACHE_ROOT", "MEMCACHE_CONFIG_DIR", "MEMCACHE_PACKAGE_DIR", "MEMFABRIC_LIB_DIR",
    "PYTHON_LIB_DIR", "PY_LIB",
}

SHAPE_GROUP = {"COLOC": "coloc", "1P1D": "1p1d"}


def shape_of(r: Any) -> str:
    p = len({i.node for i in r.instances if i.role == "prefill"})
    d = len({i.node for i in r.instances if i.role == "decode"})
    s = len({i.node for i in r.instances if i.role == "single"})
    if r.deploy == "pd":
        return "%dP%dD" % (p, d)
    if r.deploy == "multi_node":
        return "COLOC-%dN" % max(s, 1)
    return "COLOC-1N"


def shape_group(shape: str) -> str:
    if shape.startswith("COLOC"):
        return "coloc"
    return SHAPE_GROUP.get(shape, "multi")


def side_instances(r: Any, side: str) -> List[Any]:
    role = {"P": "prefill", "D": "decode", "S": "single"}[side]
    return [i for i in r.instances if i.role == role]


def json_leaves(obj: Any, prefix: str = "") -> Iterable[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from json_leaves(v, prefix + str(k) + ".")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from json_leaves(v, prefix + str(i) + ".")
    else:
        yield prefix[:-1]


def side_params(inst: Any) -> Dict[str, Any]:
    """一个实例的参数集：flag 集合、env、JSON 叶子、拓扑、长度。"""
    argv = list(inst.argv or [])
    flags = {a.split("=")[0] for a in argv if a.startswith("--")}
    jl = set()
    for idx, a in enumerate(argv):
        if a in JSON_FLAGS and idx + 1 < len(argv):
            try:
                jl |= {a + ":" + x for x in json_leaves(json.loads(argv[idx + 1]))}
            except (ValueError, TypeError):
                pass
    return {"flags": flags, "env": dict(inst.env or {}), "json": jl, "argv": argv,
            "topology": dict(inst.topology or {})}


def completeness(params: Dict[str, Any]) -> Dict[str, int]:
    """归一化完整度：剔除样板参数，内核参数 ×2。"""
    f = sum(2 if x in KERNEL_FLAGS else 1 for x in params["flags"] if x not in VOLATILE_FLAGS)
    e = sum(1 for k in params["env"] if k not in VOLATILE_ENV)
    j = len(params["json"])
    return {"flags": len(params["flags"]), "env": len(params["env"]), "json": len(params["json"]),
            "score": f + e + j}


def max_model_len(params: Dict[str, Any]) -> Optional[int]:
    argv = params["argv"]
    if "--max-model-len" in argv:
        i = argv.index("--max-model-len")
        if i + 1 < len(argv):
            try:
                return int(argv[i + 1])
            except ValueError:
                return None
    return None


def transport_of(r: Any) -> str:
    """router/连接器是否按层传输：use_layerwise=true → layerwise。"""
    for inst in list(r.instances) + ([r.router] if r.router else []):
        cfg = kv_transfer_of(inst.argv or [])
        if not cfg:
            continue
        subs = [cfg] + [c for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
                        if isinstance(c, dict)]
        for c in subs:
            if (c.get("kv_connector_extra_config") or {}).get("use_layerwise"):
                return "layerwise"
    return "stream"


def family_of(recipe_id: str) -> str:
    return kb.family_of(recipe_id.split("/")[0]) or "other"


def model_of(recipe_id: str) -> str:
    return recipe_id.split("/")[0]


def _modal(values: List[str]) -> Optional[str]:
    if not values:
        return None
    c = Counter(values)
    top = max(c.values())
    return sorted(k for k, v in c.items() if v == top)[0]


def _dump(path: Path, doc: Dict[str, Any]) -> str:
    text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, default_flow_style=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return text


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_serve(recipes: List[Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """serve 模板：指针 + 元数据；同键多条时按 (完整度, 典型性, recipe_id) 取最优。"""
    qindex = catalog.recipe_index()
    # 典型性分组：同族同代同侧
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    rows: List[Dict[str, Any]] = []
    for r in recipes:
        if not r.instances:
            continue
        for side in ("P", "D", "S"):
            insts = side_instances(r, side)
            if not insts:
                continue
            inst = insts[0]
            params = side_params(inst)
            rows.append({
                "recipe": r, "side": side, "inst": inst, "params": params,
                "shape": shape_of(r), "group": shape_group(shape_of(r)),
                "gen": r.series, "model": model_of(r.recipe_id), "family": family_of(r.recipe_id),
            })
            groups[(family_of(r.recipe_id), r.series, side)].append(rows[-1])

    # 每组每个 flag 的众数 → 典型性
    modal: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    for key, items in groups.items():
        vals: Dict[str, List[str]] = defaultdict(list)
        for row in items:
            argv = row["params"]["argv"]
            for i, a in enumerate(argv):
                if not a.startswith("--"):
                    continue
                v = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "<on>"
                vals[a].append(v)
        modal[key] = {k: _modal(v) for k, v in vals.items()}

    def typicality(row: Dict[str, Any]) -> float:
        key = (row["family"], row["gen"], row["side"])
        m = modal.get(key) or {}
        argv = row["params"]["argv"]
        hit = tot = 0
        for i, a in enumerate(argv):
            if not a.startswith("--") or a not in m:
                continue
            v = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "<on>"
            tot += 1
            hit += 1 if m[a] == v else 0
        return round(hit / tot, 3) if tot else 0.0

    best: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for row in rows:
        row["completeness"] = completeness(row["params"])
        row["typicality"] = typicality(row)
        key = (row["gen"], row["model"], row["shape"], row["side"])
        cur = best.get(key)
        rank = (row["completeness"]["score"], row["typicality"], row["recipe"].recipe_id)
        if cur is None or rank > (cur["completeness"]["score"], cur["typicality"], cur["recipe"].recipe_id):
            best[key] = row

    templates = []
    for (gen, model, shape, side), row in sorted(best.items()):
        r = row["recipe"]
        templates.append({
            "key": {"gen": gen, "model": model, "shape": shape, "side": side},
            "shape_group": row["group"],
            "source_recipe": r.recipe_id,
            "nodes": len({i.node for i in (side_instances(r, side) or [row["inst"]])}),
            "topology": row["params"]["topology"],
            "image": r.image,
            "engine_version": planner.engine_version_of(r.image or ""),
            "quant_base": (qindex.get(r.recipe_id) or {}).get("quant_base"),
            "max_model_len": max_model_len(row["params"]),
            "pooled": bool(r.has_pool),
            "pool_backend": r.pool_backend,
            "router": bool(r.router and r.router.argv and side == "P"),
            "completeness": row["completeness"],
            "typicality": row["typicality"],
            "synthesized": False,
            "verified": True,
            "verify_class": "serve:%s:%s:%s" % (gen, shape, side),
        })

    # 缺失形态：记 borrow_from（不预烘拓扑）
    borrows = []
    # 以 (gen, model, 形态组, side) 为单位补借
    by_model: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for t in templates:
        by_model[(t["key"]["gen"], t["key"]["model"], t["key"]["side"])].append(t)
    for (gen, model, side), items in sorted(by_model.items()):
        shapes = {t["key"]["shape"] for t in items}
        groups_present = {t["shape_group"] for t in items}
        for target in ("COLOC-1N", "1P1D", "2P2D", "4P4D"):
            if target in shapes:
                continue
            tg = shape_group(target)
            if tg not in groups_present and target != "COLOC-1N":
                continue
            src = next((t for t in items if t["shape_group"] == tg), items[0])
            borrows.append({
                "key": {"gen": gen, "model": model, "shape": target, "side": side},
                "borrow_from": dict(src["key"]),
                "reason": "语料无该形态；生成期按拓扑规则重算（不预烘）",
                "verified": False,
            })
    return templates, borrows


def build_pool(policy: Dict[str, Any], recipes: List[Any]) -> List[Dict[str, Any]]:
    out = []
    for backend in ("memcache", "mooncake"):
        bpol = policy["backends"][backend]
        for gen in ("A2", "A3", "A5"):
            for nodes in (1, 2, 3, 4, 8):
                for level in (2, 3):
                    evidence = [r for r in recipes if r.pool_backend == backend and r.series == gen
                                and len({i.node for i in r.instances if i.role != "router"}) == nodes]
                    env = dict(bpol.get("env") or {})
                    env.update((bpol.get("env_by_series") or {}).get(gen) or {})
                    if gen == "A3":
                        fabric = dict(policy.get("fabric_env") or {})
                        fabric.pop("applies_to_series", None)
                        fabric.pop("docker_mounts_a3", None)
                        env.update(fabric)
                    connector = {}
                    for side in ("p", "d"):
                        base = dict((bpol.get("connector") or {}).get(side) or {})
                        over = (((bpol.get("connector_by_series") or {}).get(gen) or {}).get(side) or {})
                        base.update(over)
                        connector[side] = copy.deepcopy(base)
                    out.append({
                        "key": {"backend": backend, "gen": gen, "nodes": nodes, "level": level},
                        "capacity_owner": bpol.get("capacity_owner"),
                        "ports": dict(bpol.get("ports") or {}),
                        "startup": list(bpol.get("startup") or []),
                        "connector": connector,
                        "p2p": copy.deepcopy(bpol.get("p2p") or {}),
                        "env": env,
                        "evidence_recipes": len(evidence),
                        "synthesized": not evidence,
                        "verified": bool(evidence),
                        "verify_class": "pool:%s:%s:%d" % (backend, gen, nodes),
                    })
    return out


def build_router(recipes: List[Any], policy: Dict[str, Any]) -> List[Dict[str, Any]]:
    """router 模板：只依赖 (池类型, P 台数, D 台数, 传输模式)，与模型无关。"""
    rows: Dict[Tuple[str, int, int, str], Dict[str, Any]] = {}
    for r in recipes:
        if not (r.router and r.router.argv):
            continue
        p = len({i.node for i in r.instances if i.role == "prefill"})
        d = len({i.node for i in r.instances if i.role == "decode"})
        if not (p and d):
            continue
        backend = r.pool_backend or "none"
        tr = transport_of(r)
        key = (backend, p, d, tr)
        cand = {
            "key": {"backend": backend, "p": p, "d": d, "transport": tr},
            "source_recipe": r.recipe_id,
            "argv": list(r.router.argv),
            "env": dict(r.router.env or {}),
            "synthesized": False,
            "verified": True,
            "verify_class": "router:%s:%dP%dD" % (backend, p, d),
        }
        cur = rows.get(key)
        if cur is None or cand["source_recipe"] < cur["source_recipe"]:
            rows[key] = cand
    # 语料缺的组合：按 policy 合成（值型，可独立 CI）
    for backend in ("memcache", "mooncake"):
        p2p = dict(policy["backends"][backend].get("p2p") or {})
        for p, d in ((1, 1), (1, 2), (2, 2), (2, 4), (4, 4), (4, 8)):
            for tr in ("layerwise", "stream"):
                key = (backend, p, d, tr)
                if key in rows:
                    continue
                rows[key] = {
                    "key": {"backend": backend, "p": p, "d": d, "transport": tr},
                    "source_recipe": None,
                    "argv": [],
                    "env": {},
                    "p2p": copy.deepcopy(p2p),
                    "synthesized": True,
                    "verified": False,
                    "verify_class": "router:%s:%dP%dD" % (backend, p, d),
                }
    return [rows[k] for k in sorted(rows)]


def build_env(recipes: List[Any]) -> List[Dict[str, Any]]:
    """env 模板：(代次, 台数) → 众数 env；IFNAME/IP 用占位符。"""
    by_gen: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    by_gen_nodes: Dict[Tuple[str, int], List[Dict[str, str]]] = defaultdict(list)
    for r in recipes:
        if not r.instances:
            continue
        nodes = len({i.node for i in r.instances if i.role != "router"})
        for inst in r.instances:
            if inst.role == "router":
                continue
            by_gen[r.series].append(dict(inst.env or {}))
            by_gen_nodes[(r.series, nodes)].append(dict(inst.env or {}))

    def modal_env(items: List[Dict[str, str]]) -> Dict[str, str]:
        keys = sorted({k for e in items for k in e} - ENV_EXCLUDE)
        out = {}
        for k in keys:
            vals = [e[k] for e in items if k in e]
            if k in ENV_PLACEHOLDER:
                out[k] = ENV_PLACEHOLDER[k]
            else:
                v = _modal(vals)
                if v is not None:
                    out[k] = v
        return out

    out = []
    for gen in ("A2", "A3", "A5"):
        for nodes in (1, 2, 3, 4, 8):
            items = by_gen_nodes.get((gen, nodes)) or by_gen.get(gen) or []
            exact = bool(by_gen_nodes.get((gen, nodes)))
            out.append({
                "key": {"gen": gen, "nodes": nodes},
                "env": modal_env(items),
                "evidence_instances": len(items),
                "synthesized": not exact,
                "verified": exact,
                "verify_class": "env:%s:%d" % (gen, nodes),
            })
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="构建四层模板注册表")
    ap.add_argument("--out", default=str(OUT_DIR), help="输出目录（默认 templates/）")
    ap.add_argument("--check", action="store_true", help="只校验磁盘是否与当前数据一致")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    recipes = kb.load_recipes()
    policy = kb.load_policy()

    serve, borrows = build_serve(recipes)
    pool = build_pool(policy, recipes)
    router = build_router(recipes, policy)
    env = build_env(recipes)

    docs = {
        "serve.yaml": {"schema": "kv-serve-templates/1", "recipes": len(recipes),
                       "templates": serve, "borrows": borrows},
        "pool.yaml": {"schema": "kv-pool-templates/1", "templates": pool},
        "router.yaml": {"schema": "kv-router-templates/1", "templates": router},
        "env.yaml": {"schema": "kv-env-templates/1", "templates": env},
    }
    hashes = {}
    for name, doc in docs.items():
        text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, default_flow_style=False)
        hashes[name] = {"sha256": _sha(text), "bytes": len(text.encode("utf-8"))}
        if not args.check:
            _dump(out_dir / name, doc)

    registry = {
        "schema": "kv-template-registry/1",
        "built_from": {"recipes": len(recipes), "pool_policy": "kv_navigator/data/pool_policy.json"},
        "counts": {"serve": len(serve), "borrows": len(borrows), "pool": len(pool),
                   "router": len(router), "env": len(env)},
        "files": hashes,
    }
    text = yaml.safe_dump(registry, allow_unicode=True, sort_keys=False, default_flow_style=False)
    if args.check:
        cur = (out_dir / "registry.yaml").read_text(encoding="utf-8") if (out_dir / "registry.yaml").is_file() else ""
        if cur != text:
            print("TEMPLATE_REGISTRY_STALE")
            return 1
        print("TEMPLATE_REGISTRY_OK", json.dumps(registry["counts"], ensure_ascii=False))
        return 0
    _dump(out_dir / "registry.yaml", registry)
    print("TEMPLATE_REGISTRY_BUILT", json.dumps(registry["counts"], ensure_ascii=False))
    for name, meta in hashes.items():
        print("  %-12s %7d bytes  sha=%s" % (name, meta["bytes"], meta["sha256"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
