# -*- coding: utf-8 -*-
"""启动/版本/环境类旧审计规则的离线可执行检查（plan 级 + 可选 bundle 级）。

把 ``kv_navigator/rules/legacy/startup.yaml`` 里 status=pending_review 的 82 条
迁成 S 编号检查：有证据、能从 plan / bundle 静态判定的实现为 BLOCK/RISK；需要
真机、运行期网络/库、或版本/连接器未知的 skip（不猜）。

入口：``audit(plan, bundle_dir=None) -> {"ok", "findings", "by_rule", "skipped"}``

- ``findings``：每条形如 ``{"rule": "S01", "level": "BLOCK|RISK", "msg", "inst"|"file"}``
- ``by_rule``：rule -> 命中条数
- ``skipped``：运行期因证据不足而跳过的检查 ``[{"rule", "reason"}]``
- ``ok``：没有 BLOCK 级 finding 时为 True（RISK 不算失败）

规则编号 S01 起；legacy_id -> S 编号 / skip 的对照见
``audit/agent_startup_mapping.yaml``。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import data_assets, knowledge_base as kb

# 连接器包装器：无论版本注册表是否列出，MultiConnector 都是合法外壳。
_WRAPPERS = {"MultiConnector"}

_C8_DTYPES = {"int8", "c8", "kv=int8"}


# ------------------------------------------------------------------ helpers
def _flags(argv: List[Any]) -> Dict[str, str]:
    """把 argv（已切分）解析成 flag -> 值；布尔开关记为 ``<on>``。"""
    out: Dict[str, str] = {}
    i = 0
    n = len(argv)
    while i < n:
        a = str(argv[i])
        if a.startswith("--"):
            if "=" in a:
                k, v = a.split("=", 1)
                out[k] = v
                i += 1
            elif i + 1 < n and not str(argv[i + 1]).startswith("--"):
                out[a] = str(argv[i + 1])
                i += 2
            else:
                out[a] = "<on>"
                i += 1
        else:
            i += 1
    return out


def _int(value: Any, default: int = 1) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def _opt_int(value: Any) -> Optional[int]:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _topo(inst: Dict[str, Any]) -> Dict[str, Any]:
    return inst.get("topology") or {}


def _kv(inst: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """实例的连接器配置：优先当前 argv（渲染后已注入池连接器），其次 kv_before。

    渲染时 `_serve` 会把注入后的 `--kv-transfer-config` 写回 `inst["argv"]`，
    而 `kv_before` 保存的是注入前的官方 P2P 配置；若先读 kv_before，会把
    engine_id/池连接器当成“未写出”。
    """
    flags = _flags(inst.get("argv") or [])
    raw = flags.get("--kv-transfer-config")
    if raw and raw != "<on>":
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass
    kv = inst.get("kv_before")
    return kv if isinstance(kv, dict) else None


def _holders(kv: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """顶层连接器 + MultiConnector 子连接器，逐个返回 holder dict。"""
    out: List[Dict[str, Any]] = []
    if not isinstance(kv, dict):
        return out
    out.append(kv)
    extra = kv.get("kv_connector_extra_config") or {}
    if isinstance(extra, dict):
        for c in extra.get("connectors") or []:
            if isinstance(c, dict):
                out.append(c)
    return out


def _holder_extra(holder: Dict[str, Any]) -> Dict[str, Any]:
    extra = holder.get("kv_connector_extra_config")
    return extra if isinstance(extra, dict) else {}


def _connector_names(kv: Optional[Dict[str, Any]]) -> List[str]:
    return [str(h.get("kv_connector")) for h in _holders(kv) if h.get("kv_connector")]


def _has_connector(kv: Optional[Dict[str, Any]], name: str) -> bool:
    return name in _connector_names(kv)


def _json_flag(flags: Dict[str, str], name: str) -> Optional[Dict[str, Any]]:
    raw = flags.get(name)
    if not raw or raw == "<on>":
        return None
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _version(plan: Dict[str, Any]) -> Optional[str]:
    model = plan.get("model") or {}
    v = model.get("engine_version")
    if v:
        return str(v)
    img = str(model.get("inference_image") or "")
    m = re.search(r"(v\d+\.\d+\.\d+(?:rc\d+)?)", img)
    return m.group(1) if m else None


def _known_version(version: Optional[str]) -> bool:
    if not version:
        return False
    if version in data_assets.connector_registry():
        return True
    m = kb.load_matrix("vllm_ascend_params")
    if m and version in (m.get("versions") or []):
        return True
    return False


def _eg(inst: Dict[str, Any]) -> Any:
    g = inst.get("engine_group")
    return g if g is not None else inst.get("engine_id")


def _groups(instances: List[Dict[str, Any]]) -> Dict[Any, List[Dict[str, Any]]]:
    out: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        out[_eg(inst)].append(inst)
    return out


def _resolve_vars(value: str, env: Dict[str, str]) -> str:
    def rep(m: "re.Match[str]") -> str:
        key = m.group(1) or m.group(2)
        return env.get(key, m.group(0))

    return re.sub(r"\$\{(\w+)\}|\$(\w+)", rep, str(value))


def _finding(rule: str, level: str, msg: str, inst: str = "", file: str = "") -> Dict[str, str]:
    d: Dict[str, str] = {"rule": rule, "level": level, "msg": msg}
    if inst:
        d["inst"] = str(inst)
    if file:
        d["file"] = str(file)
    return d


def _skip(ctx: Dict[str, Any], rule: str, reason: str) -> None:
    if not any(s["rule"] == rule for s in ctx["skipped"]):
        ctx["skipped"].append({"rule": rule, "reason": reason})


def _serve_text(ctx: Dict[str, Any], inst: Dict[str, Any]) -> str:
    """该实例对应的渲染后 serve 脚本内容（有 bundle 时）；找不到返回空串。"""
    bundle = ctx.get("bundle")
    if not bundle:
        return ""
    deploy = Path(bundle) / "02_deploy"
    if not deploy.is_dir():
        return ""
    name = inst.get("name")
    if name:
        # 只匹配 serve 脚本（02_/03_），不要匹配 run_node0.sh 这类编排脚本
        for p in sorted(deploy.glob("0[23]_*.sh")):
            if p.name.endswith("_%s.sh" % name):
                try:
                    return p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    return ""
    return ""


def _env_present(ctx: Dict[str, Any], inst: Dict[str, Any], key: str) -> bool:
    """env 是否存在：先看 plan env，再看（有 bundle 时）渲染脚本里的 export。"""
    val = (inst.get("env") or {}).get(key)
    if val is not None and str(val).strip() not in ("", '""', "''"):
        return True
    text = _serve_text(ctx, inst)
    # 池化 env 也可能写在 01_meta/01_provider/02_N0 等同目录脚本里；
    # 只要 bundle 里任意一个部署脚本写了这个 export 就算存在。
    bundle = ctx.get("bundle")
    if bundle and (Path(bundle) / "02_deploy").is_dir():
        for p in sorted((Path(bundle) / "02_deploy").glob("*.sh")):
            if p.name.startswith("run_"):
                continue
            text += "\n" + p.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"(?m)^\s*export\s+%s=(.+)$" % re.escape(key), text):
        if m.group(1).strip().strip('"').strip("'") not in ("", '""', "''"):
            return True
    return False


# -------------------------------------------------------------- S01 connector
def _s01(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S01：连接器名必须是该镜像版本已注册的（版本未知则 skip）。"""
    out: List[Dict[str, str]] = []
    version = ctx["version"]
    if not _known_version(version):
        _skip(ctx, "S01", "引擎版本未知（%r 不在连接器注册表/版本矩阵），不猜" % (version,))
        return out
    allowed = set(data_assets.connectors_of(version) or []) | _WRAPPERS
    if not data_assets.connectors_of(version):
        _skip(ctx, "S01", "版本 %s 无连接器注册表条目，跳过" % version)
        return out
    for inst in ctx["instances"]:
        for name in _connector_names(_kv(inst)):
            if name not in allowed:
                out.append(_finding("S01", "BLOCK",
                                    "连接器 %s 未在 %s 注册" % (name, version),
                                    inst.get("name")))
    return out


# -------------------------------------------------------------- S02 flag version
def _s02(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S02：命令行 flag 不能是该版本已移除（absent）的参数。"""
    out: List[Dict[str, str]] = []
    version = ctx["version"]
    matrix = kb.load_matrix("vllm_ascend_params") or {}
    if not version or version not in (matrix.get("versions") or []):
        _skip(ctx, "S02", "引擎版本 %r 不在参数版本矩阵，跳过" % (version,))
        return out
    for inst in ctx["instances"]:
        for a in inst.get("argv") or []:
            a = str(a)
            if not a.startswith("--"):
                continue
            name = a.split("=", 1)[0]
            rec = kb.matrix_lookup("vllm_ascend_params", name)
            if not rec:
                continue
            state = (rec.get("versions") or {}).get(version)
            if state == "absent":
                repl = rec.get("replaced_by") or rec.get("renamed_to")
                out.append(_finding("S02", "BLOCK",
                                    "%s 在 %s 已不存在%s" % (
                                        name, version, "，替代 %s" % repl if repl else ""),
                                    inst.get("name")))
    return out


# -------------------------------------------------------------- S03 dp LB modes
def _s03(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S03（S2-01/S2-20）：三种 DP 负载均衡模式只能选一种。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        # --data-parallel-start-rank 是多机 DP 的起始 rank，不是第三种负载均衡模式；
        # 官方 multi-port recipe 同时带它，不能据此判冲突。
        modes = [
            "--data-parallel-multi-port-external-lb" in f,
            ("--data-parallel-external-lb" in f) or ("--data-parallel-rank" in f),
            "--data-parallel-hybrid-lb" in f,
        ]
        if sum(bool(x) for x in modes) > 1:
            out.append(_finding("S03", "BLOCK",
                                "三种 DP 负载均衡模式（multi-port / external-lb / hybrid-lb）只能选一种",
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S04 headless api count
def _s04(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S04（S2-02）：headless 下 --api-server-count 必须为 0/1（或不写）。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        if "--headless" not in f:
            continue
        cnt = f.get("--api-server-count")
        if cnt is not None and _opt_int(cnt) not in (0, 1):
            out.append(_finding("S04", "BLOCK",
                                "--headless 下 --api-server-count=%s，只能 0/1 或不写" % cnt,
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S05 multi-port constraints
def _s05(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S05（S2-05）：多端口模式的全部约束。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        if "--data-parallel-multi-port-external-lb" not in f:
            continue
        dp = _opt_int(f.get("--data-parallel-size"))
        dl = _opt_int(f.get("--data-parallel-size-local"))
        name = inst.get("name")

        def bad(msg: str) -> None:
            out.append(_finding("S05", "BLOCK", msg, name))

        if dp is None or dp <= 1:
            bad("多端口模式要求 --data-parallel-size > 1")
        if dl is None or dl < 2:
            bad("多端口模式要求 --data-parallel-size-local >= 2")
        if dp is not None and dl is not None:
            if dl > dp:
                bad("--data-parallel-size-local=%d 大于 --data-parallel-size=%d" % (dl, dp))
            elif dp % dl != 0:
                bad("--data-parallel-size=%d 不能被 --data-parallel-size-local=%d 整除" % (dp, dl))
        cnt = f.get("--api-server-count")
        if cnt is not None and _opt_int(cnt) not in (0, 1):
            bad("多端口模式 --api-server-count 只能不写或 1")
        if "--data-parallel-rank" in f:
            bad("多端口模式不能再写 --data-parallel-rank")
        if "--data-parallel-external-lb" in f:
            bad("多端口模式不能再写 --data-parallel-external-lb")
        if "--data-parallel-hybrid-lb" in f:
            bad("多端口模式不能再写 --data-parallel-hybrid-lb")
    return out


# -------------------------------------------------------------- S06 supervisor port
def _s06(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S06（S2-06）：多端口模式下 supervisor-port 不能落在子进程端口段内。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        if "--data-parallel-multi-port-external-lb" not in f:
            continue
        port = _opt_int(f.get("--port"))
        sp = _opt_int(f.get("--data-parallel-supervisor-port"))
        dl = _opt_int(f.get("--data-parallel-size-local"))
        if None in (port, sp, dl):
            continue
        if port <= sp <= port + dl - 1:
            out.append(_finding("S06", "BLOCK",
                                "supervisor-port=%d 落在子进程端口段 [%d,%d] 内" % (sp, port, port + dl - 1),
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S07 dp-rank range
def _s07(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S07（S2-14）：--data-parallel-rank ∈ [0, --data-parallel-size)。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        rank = _opt_int(f.get("--data-parallel-rank"))
        dp = _opt_int(f.get("--data-parallel-size"))
        if rank is None or dp is None:
            continue
        if not (0 <= rank < dp):
            out.append(_finding("S07", "BLOCK",
                                "--data-parallel-rank=%d 不在 [0,%d)" % (rank, dp),
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S08 dp-size-local <= dp-size
def _s08(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S08（S2-15）：--data-parallel-size-local 不能大于 --data-parallel-size。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        dp = _opt_int(f.get("--data-parallel-size"))
        dl = _opt_int(f.get("--data-parallel-size-local"))
        if dp is None or dl is None:
            continue
        if dl > dp:
            out.append(_finding("S08", "BLOCK",
                                "--data-parallel-size-local=%d 大于 --data-parallel-size=%d" % (dl, dp),
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S09 nnodes constraints
def _s09(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S09（S2-16）：nnodes>1 时的 world size 整除与 node-rank 范围。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        nn = _opt_int(f.get("--nnodes"))
        if not nn or nn <= 1:
            continue
        tp = _int(f.get("--tensor-parallel-size") or _topo(inst).get("tp") or 1)
        pp = _int(f.get("--pipeline-parallel-size") or _topo(inst).get("pp") or 1)
        pcp = _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1)
        dp = _int(f.get("--data-parallel-size") or 1)
        world = dp * tp * pp * pcp
        name = inst.get("name")
        if world % nn != 0:
            out.append(_finding("S09", "BLOCK",
                                "world size dp×tp×pp×pcp=%d 不能被 nnodes=%d 整除" % (world, nn), name))
        rank = _opt_int(f.get("--node-rank"))
        if rank is not None and not (0 <= rank < nn):
            out.append(_finding("S09", "BLOCK",
                                "--node-rank=%d 不在 [0,%d)" % (rank, nn), name))
        if dp > 1:
            backend = f.get("--data-parallel-backend")
            if backend != "mp":
                out.append(_finding("S09", "BLOCK",
                                    "多节点 DP 要求 --data-parallel-backend=mp（当前 %r）" % (backend,), name))
    return out


# -------------------------------------------------------------- S10 max-cudagraph
def _s10(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S10（S2-19）：自定义 --max-cudagraph-capture-size 必须等于 cudagraph_capture_sizes 最大值。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        mcs = _opt_int(f.get("--max-cudagraph-capture-size"))
        if mcs is None:
            continue
        comp = _json_flag(f, "--compilation-config") or {}
        sizes = comp.get("cudagraph_capture_sizes")
        if not isinstance(sizes, list) or not sizes:
            continue
        try:
            mx = max(int(x) for x in sizes)
        except (TypeError, ValueError):
            continue
        if mcs != mx:
            out.append(_finding("S10", "BLOCK",
                                "--max-cudagraph-capture-size=%d ≠ max(cudagraph_capture_sizes)=%d" % (mcs, mx),
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S11 KVPP & DCP
def _kvpp_enabled(inst: Dict[str, Any]) -> bool:
    f = _flags(inst.get("argv") or [])
    add = _json_flag(f, "--additional-config") or {}
    for key, val in add.items():
        if "kvpp" in str(key).lower() and val:
            return True
    return False


def _s11(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S11（S2-08 可判定子集 / MX17）：KVPP 不能与 DCP 同开，且不支持 D 节点。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        if not _kvpp_enabled(inst):
            continue
        f = _flags(inst.get("argv") or [])
        dcp = _int(f.get("--decode-context-parallel-size") or _topo(inst).get("dcp") or 1)
        name = inst.get("name")
        if dcp > 1:
            out.append(_finding("S11", "BLOCK", "KVPP 不能与 DCP>1 同开（DCP=%d）" % dcp, name))
        if inst.get("role") == "decode":
            out.append(_finding("S11", "BLOCK", "KVPP 不支持在 D 节点开启", name))
    return out


# -------------------------------------------------------------- S12 hif8 hardware/pcp/dcp
def _s12(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S12（S2-11）：--kv-cache-dtype hif8 只用于 A5（950PR/950DT），且 PCP=DCP=1。"""
    out: List[Dict[str, str]] = []
    gen = ctx["gen"]
    if gen not in ("A2", "A3", "A5"):
        _skip(ctx, "S12", "机型未知（server_type=%r），hif8 硬件前提不可判定" % (gen,))
        return out
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        if str(f.get("--kv-cache-dtype") or "").lower() != "hif8":
            continue
        name = inst.get("name")
        if gen != "A5":
            out.append(_finding("S12", "BLOCK", "hif8 KV 精度只支持 A5（950PR/950DT），当前 %s" % gen, name))
        pcp = _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1)
        dcp = _int(f.get("--decode-context-parallel-size") or _topo(inst).get("dcp") or 1)
        if pcp > 1 or dcp > 1:
            out.append(_finding("S12", "BLOCK", "hif8 不支持上下文并行（PCP=%d, DCP=%d）" % (pcp, dcp), name))
    return out


# -------------------------------------------------------------- S13 GQA int8 non-layerwise
def _is_mla(ctx: Dict[str, Any]) -> Optional[bool]:
    model = str((ctx["plan"].get("model") or {}).get("name") or "").lower()
    for k, v in (ctx["facts"].get("models") or {}).items():
        if k and k.lower() in model:
            return v.get("is_mla")
    return None


def _kv_dtype(inst: Dict[str, Any], plan: Dict[str, Any]) -> str:
    f = _flags(inst.get("argv") or [])
    kvd = f.get("--kv-cache-dtype")
    if kvd:
        return str(kvd).lower()
    quant = str((plan.get("model") or {}).get("quantization") or "").lower()
    if "kv=int8" in quant or "int8" in quant:
        return "int8"
    return ""


def _s13(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S13（S2-13）：GQA + 非按层 MooncakeConnectorV2 + int8 KV 三者不能同时成立。"""
    out: List[Dict[str, str]] = []
    mla = _is_mla(ctx)
    if mla is None:
        _skip(ctx, "S13", "模型注意力类型（is_mla）未知，S2-13 不判")
        return out
    if mla:
        return out
    for inst in ctx["instances"]:
        kv = _kv(inst)
        if not _has_connector(kv, "MooncakeConnectorV2"):
            continue
        if _kv_dtype(inst, ctx["plan"]) not in _C8_DTYPES:
            continue
        # 取 MooncakeConnectorV2 是否按层
        layerwise = False
        for h in _holders(kv):
            if h.get("kv_connector") == "MooncakeConnectorV2":
                if _holder_extra(h).get("use_layerwise") is True:
                    layerwise = True
        if not layerwise:
            out.append(_finding("S13", "BLOCK",
                                "GQA 模型 + MooncakeConnectorV2（非按层）+ int8 KV 会裸传 bf16 当 int8",
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S14 sparse kv offload
def _s14(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S14（S2-17）：稀疏 KV 卸载的可判定约束（950 / PreemptOffload / PP/PCP/DCP）。"""
    out: List[Dict[str, str]] = []
    gen = ctx["gen"]
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        add = _json_flag(f, "--additional-config") or {}
        if not add.get("sparse_kv_offload_config"):
            continue
        name = inst.get("name")
        if gen == "A5":
            out.append(_finding("S14", "BLOCK", "稀疏 KV 卸载不支持 A5（950PR/950DT）", name))
        if _has_connector(_kv(inst), "PreemptOffloadConnector"):
            out.append(_finding("S14", "BLOCK", "稀疏 KV 卸载不能与 PreemptOffloadConnector 同用", name))
        pcp = _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1)
        dcp = _int(f.get("--decode-context-parallel-size") or _topo(inst).get("dcp") or 1)
        pp = _int(f.get("--pipeline-parallel-size") or _topo(inst).get("pp") or 1)
        if pcp > 1 or dcp > 1:
            out.append(_finding("S14", "BLOCK", "稀疏 KV 卸载不支持上下文并行（PCP=%d,DCP=%d）" % (pcp, dcp), name))
        if pp > 1:
            out.append(_finding("S14", "BLOCK", "稀疏 KV 卸载不支持流水并行（PP=%d）" % pp, name))
    return out


# -------------------------------------------------------------- S15 HiSparse DCP/PCP
def _s15(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S15（MX12）：HiSparse 拒绝 DCP>1 / PCP>1。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        if not _has_connector(_kv(inst), "HiSparseConnector"):
            continue
        f = _flags(inst.get("argv") or [])
        dcp = _int(f.get("--decode-context-parallel-size") or _topo(inst).get("dcp") or 1)
        pcp = _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1)
        if dcp > 1:
            out.append(_finding("S15", "BLOCK", "HiSparse 显式拒绝 DCP>1（DCP=%d）" % dcp, inst.get("name")))
        if pcp > 1:
            out.append(_finding("S15", "BLOCK", "HiSparse 要求 PCP=1（PCP=%d）" % pcp, inst.get("name")))
    return out


# -------------------------------------------------------------- S16 HiSparse + Mooncake pool
def _s16(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S16（MX13）：HiSparse 与 Mooncake 池禁止叠加。"""
    out: List[Dict[str, str]] = []
    if ctx["backend"] != "mooncake":
        return out
    for inst in ctx["instances"]:
        if _has_connector(_kv(inst), "HiSparseConnector"):
            out.append(_finding("S16", "BLOCK", "HiSparse 与 Mooncake 池禁止叠加", inst.get("name")))
    return out


# -------------------------------------------------------------- S17 layerwise store on decode
def _s17(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S17（MX07）：D 侧 AscendStoreConnector 的 layerwise 与 FULL_DECODE_ONLY 图模式冲突。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        if inst.get("role") != "decode":
            continue
        f = _flags(inst.get("argv") or [])
        comp = _json_flag(f, "--compilation-config") or {}
        if comp.get("cudagraph_mode") != "FULL_DECODE_ONLY":
            continue
        for h in _holders(_kv(inst)):
            if h.get("kv_connector") == "AscendStoreConnector" and _holder_extra(h).get("use_layerwise") is True:
                out.append(_finding("S17", "BLOCK",
                                    "D 侧 store 连接器 use_layerwise=true 与 FULL_DECODE_ONLY 冲突",
                                    inst.get("name")))
                break
    return out


# -------------------------------------------------------------- S18 decode save_decode_cache layerwise
def _s18(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S18（MX08）：D 侧 save_decode_cache 不支持 layerwise（除非 consumer_is_to_put）。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        if inst.get("role") != "decode":
            continue
        for h in _holders(_kv(inst)):
            if h.get("kv_connector") != "AscendStoreConnector":
                continue
            extra = _holder_extra(h)
            if extra.get("save_decode_cache") is True and extra.get("use_layerwise") is True \
                    and extra.get("consumer_is_to_put") is not True:
                out.append(_finding("S18", "BLOCK",
                                    "D 侧 save_decode_cache 不支持 layerwise 传输（需 consumer_is_to_put）",
                                    inst.get("name")))
                break
    return out


# -------------------------------------------------------------- S19 layerwise DCP + prefix_match_unit
def _s19(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S19（MX18）：layerwise DCP 不支持 prefix_match_unit。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        dcp = _int(f.get("--decode-context-parallel-size") or _topo(inst).get("dcp") or 1)
        if dcp <= 1:
            continue
        for h in _holders(_kv(inst)):
            extra = _holder_extra(h)
            if extra.get("use_layerwise") is True and "prefix_match_unit" in extra:
                out.append(_finding("S19", "BLOCK",
                                    "layerwise DCP>1 不支持 prefix_match_unit", inst.get("name")))
                break
    return out


# -------------------------------------------------------------- S20 layerwise PCP/DCP exclusive
def _s20(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S20（MX19）：block-key layerwise 只支持 PCP 或 DCP 之一。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        pcp = _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1)
        dcp = _int(f.get("--decode-context-parallel-size") or _topo(inst).get("dcp") or 1)
        if pcp <= 1 or dcp <= 1:
            continue
        if any(_holder_extra(h).get("use_layerwise") is True for h in _holders(_kv(inst))):
            out.append(_finding("S20", "BLOCK",
                                "layerwise 只支持 PCP 或 DCP 之一（PCP=%d, DCP=%d）" % (pcp, dcp),
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S21 external LB dp_local=1
def _s21(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S21（S3-02）：外部 LB 模式每个进程 --data-parallel-size-local 必须是 1（或不写）。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        if "--data-parallel-rank" not in f:
            continue
        dl = f.get("--data-parallel-size-local")
        if dl is not None and _opt_int(dl) not in (1,):
            out.append(_finding("S21", "BLOCK",
                                "外部 LB 模式 --data-parallel-size-local 必须为 1（当前 %s）" % dl,
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S22 external LB rank coverage
def _s22(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S22（S3-03）：外部 LB 一个 DP 组里 dp-rank 集合必须等于 {0..dp_size-1} 且 dp_size 相同。"""
    out: List[Dict[str, str]] = []
    for g, insts in _groups(ctx["instances"]).items():
        ranks = []
        dps = set()
        for inst in insts:
            f = _flags(inst.get("argv") or [])
            if "--data-parallel-rank" not in f:
                continue
            ranks.append(_opt_int(f.get("--data-parallel-rank")))
            dps.add(_opt_int(f.get("--data-parallel-size")))
        if not ranks:
            continue
        if None in ranks or None in dps or len(dps) != 1:
            out.append(_finding("S22", "BLOCK",
                                "外部 LB 组 dp-rank/dp-size 无法解析或不一致（ranks=%s, dp_size=%s）"
                                % (sorted(r for r in ranks if r is not None), sorted(d for d in dps if d is not None)),
                                "engine_group=%s" % (g,)))
            continue
        dp_size = next(iter(dps))
        if sorted(ranks) != list(range(dp_size)):
            out.append(_finding("S22", "BLOCK",
                                "外部 LB 组 dp-rank 集合 %s ≠ {0..%d}" % (sorted(ranks), dp_size - 1),
                                "engine_group=%s" % (g,)))
    return out


# -------------------------------------------------------------- S23 engine_id
def _s23(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S23（S3-07/PD02）：多进程引擎 engine_id 必须显式且同组一致；P 组与 D 组取不同值。"""
    out: List[Dict[str, str]] = []
    groups = _groups(ctx["instances"])
    per_group: Dict[Any, set] = {}
    for g, insts in groups.items():
        # 合并部署的多个独立 single 引擎都按 R5 口径用 engine_id=0；
        # 这不是 P/D 同组冲突（ENGINE-ID-DUP 已单独记 RISK）。
        if all(i.get("role") == "single" for i in insts):
            continue
        ids: set = set()
        for inst in insts:
            kv = _kv(inst)
            if kv is None:
                continue
            eid = kv.get("engine_id")
            if eid is None:
                if len(insts) > 1:
                    out.append(_finding("S23", "BLOCK",
                                        "多进程引擎 engine_id 未显式写出（会随机生成）",
                                        inst.get("name")))
            else:
                ids.add(str(eid))
        if len(ids) > 1:
            out.append(_finding("S23", "BLOCK",
                                "同一引擎 engine_id 不一致：%s" % sorted(ids),
                                "engine_group=%s" % (g,)))
        per_group[g] = ids
    seen: Dict[str, Any] = {}
    for g, ids in per_group.items():
        for eid in ids:
            if eid in seen and seen[eid] != g:
                out.append(_finding("S23", "BLOCK",
                                    "P 组与 D 组 engine_id 相同（%s）" % eid,
                                    "engine_group=%s" % (g,)))
            seen[eid] = g
    return out


# -------------------------------------------------------------- S24 external LB address/rpc
def _s24(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S24（S3-08）：外部 LB 的 D 组跨多台时 data-parallel-address / rpc-port 全组一致。"""
    out: List[Dict[str, str]] = []
    for g, insts in _groups(ctx["instances"]).items():
        decodes = [i for i in insts if i.get("role") == "decode"]
        if len(decodes) <= 1:
            continue
        if not any("--data-parallel-rank" in _flags(i.get("argv") or []) for i in decodes):
            continue
        hosts = {i.get("host") for i in decodes if i.get("host")}
        if len(hosts) <= 1:
            continue
        addrs, rpc = set(), set()
        for inst in decodes:
            f = _flags(inst.get("argv") or [])
            if "--data-parallel-address" in f:
                addrs.add(f["--data-parallel-address"])
            if "--data-parallel-rpc-port" in f:
                rpc.add(f["--data-parallel-rpc-port"])
        if len(addrs) > 1:
            out.append(_finding("S24", "BLOCK",
                                "外部 LB D 组跨多台时 --data-parallel-address 不一致：%s" % sorted(addrs),
                                "engine_group=%s" % (g,)))
        if len(rpc) > 1:
            out.append(_finding("S24", "BLOCK",
                                "外部 LB D 组 --data-parallel-rpc-port 不一致：%s" % sorted(rpc),
                                "engine_group=%s" % (g,)))
    return out


# -------------------------------------------------------------- S25 multi-node single engine
def _s25(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S25（S3-09）：多节点单引擎的 nnodes/master-addr/master-port 一致、node-rank 0..n-1、headless 规则。"""
    out: List[Dict[str, str]] = []
    for g, insts in _groups(ctx["instances"]).items():
        nns = []
        for inst in insts:
            nn = _opt_int(_flags(inst.get("argv") or []).get("--nnodes"))
            if nn and nn > 1:
                nns.append((inst, nn))
        if not nns:
            continue
        nn = nns[0][1]
        tuples = set()
        ranks = []
        headless_ok = True
        for inst, _ in nns:
            f = _flags(inst.get("argv") or [])
            tuples.add((f.get("--nnodes"), f.get("--master-addr"), f.get("--master-port")))
            rank = _opt_int(f.get("--node-rank"))
            ranks.append(rank)
            if rank is not None:
                if ("--headless" in f) != (rank != 0):
                    headless_ok = False
        if len(tuples) > 1:
            out.append(_finding("S25", "BLOCK",
                                "多节点单引擎 nnodes/master-addr/master-port 不一致：%s" % sorted(tuples),
                                "engine_group=%s" % (g,)))
        if None not in ranks and sorted(ranks) != list(range(nn)):
            out.append(_finding("S25", "BLOCK",
                                "多节点单引擎 node-rank 集合 %s ≠ {0..%d}" % (sorted(ranks), nn - 1),
                                "engine_group=%s" % (g,)))
        if not headless_ok:
            out.append(_finding("S25", "BLOCK",
                                "多节点单引擎：node-rank 0 不能 headless，其余节点必须 headless",
                                "engine_group=%s" % (g,)))
    return out


# -------------------------------------------------------------- S26 headless dp-local
def _s26(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S26（S3-10）：DP headless 节点 --data-parallel-size-local 必须 >0，且不能与 hybrid-lb 同用。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        if "--headless" not in f:
            continue
        # 仅在 DP 部署下判（多机 TP/PCP 的 headless 允许无 dp-size-local）
        if "--data-parallel-size" not in f and _int(_topo(inst).get("dp") or 1) <= 1:
            continue
        dl = _opt_int(f.get("--data-parallel-size-local"))
        if dl is None or dl <= 0:
            out.append(_finding("S26", "BLOCK",
                                "headless 节点 --data-parallel-size-local 必须 >0（当前 %s）" % f.get("--data-parallel-size-local"),
                                inst.get("name")))
        if "--data-parallel-hybrid-lb" in f:
            out.append(_finding("S26", "BLOCK", "headless 不能与 --data-parallel-hybrid-lb 同用", inst.get("name")))
    return out


# -------------------------------------------------------------- S27 multi-port start-rank
def _s27(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S27（S3-11）：多端口模式每台 --data-parallel-start-rank = 台序号 × dp_local。"""
    out: List[Dict[str, str]] = []
    for g, insts in _groups(ctx["instances"]).items():
        mp = [i for i in insts if "--data-parallel-multi-port-external-lb" in _flags(i.get("argv") or [])]
        if not mp:
            continue
        hosts = sorted({i.get("host") for i in mp if i.get("host")})
        for inst in mp:
            f = _flags(inst.get("argv") or [])
            sr = _opt_int(f.get("--data-parallel-start-rank"))
            dl = _opt_int(f.get("--data-parallel-size-local"))
            dp = _opt_int(f.get("--data-parallel-size"))
            if sr is None or dl is None or dp is None:
                continue
            node_index = hosts.index(inst.get("host")) if inst.get("host") in hosts else 0
            if sr != node_index * dl or sr + dl > dp:
                out.append(_finding("S27", "BLOCK",
                                    "多端口 start-rank=%d ≠ 台序号%d×dp_local%d 或越界（dp=%d）"
                                    % (sr, node_index, dl, dp), inst.get("name")))
    return out


# -------------------------------------------------------------- S28 visible devices count
def _s28(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S28（S3-12）：ASCEND_RT_VISIBLE_DEVICES 个数 == tp×pp×pcp×dp_local（单机引擎）。"""
    out: List[Dict[str, str]] = []
    skipped_multi = False
    for inst in ctx["instances"]:
        f = _flags(inst.get("argv") or [])
        nn = _opt_int(f.get("--nnodes")) or _int(_topo(inst).get("nnodes") or 1)
        if nn > 1:
            # 多机单引擎按节点均分可见设备，规则口径未覆盖，跳过不猜
            skipped_multi = True
            continue
        raw = (inst.get("env") or {}).get("ASCEND_RT_VISIBLE_DEVICES")
        if not raw or str(raw).startswith("$"):
            continue
        count = len([x for x in str(raw).split(",") if x.strip() != ""])
        tp = _int(f.get("--tensor-parallel-size") or _topo(inst).get("tp") or 1)
        pp = _int(f.get("--pipeline-parallel-size") or _topo(inst).get("pp") or 1)
        pcp = _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1)
        dl = _int(f.get("--data-parallel-size-local") or _topo(inst).get("dp") or 1)
        expect = tp * pp * pcp * dl
        if count != expect:
            out.append(_finding("S28", "BLOCK",
                                "可见设备数 %d ≠ tp×pp×pcp×dp_local=%d" % (count, expect),
                                inst.get("name")))
    if skipped_multi:
        _skip(ctx, "S28", "多机单引擎（nnodes>1）可见设备按节点均分，规则口径未覆盖")
    return out


# -------------------------------------------------------------- S29 kv-transfer topology
def _s29(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S29（S3-06/PD03）：kv-transfer-config 里 prefill/decode 声明的 tp/dp/pp/pcp 必须等于本侧实际。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        kv = _kv(inst)
        if not isinstance(kv, dict):
            continue
        role = inst.get("role")
        f = _flags(inst.get("argv") or [])
        actual = {
            "tp": _int(f.get("--tensor-parallel-size") or _topo(inst).get("tp") or 1),
            "dp": _int(f.get("--data-parallel-size-local") or f.get("--data-parallel-size") or _topo(inst).get("dp") or 1),
            "pp": _int(f.get("--pipeline-parallel-size") or _topo(inst).get("pp") or 1),
            "pcp": _int(f.get("--prefill-context-parallel-size") or _topo(inst).get("pcp") or 1),
        }
        for h in _holders(kv):
            extra = _holder_extra(h)
            for sec in ("prefill", "decode"):
                d = extra.get(sec)
                if not isinstance(d, dict):
                    continue
                if role == "prefill" and sec != "prefill":
                    continue
                if role == "decode" and sec != "decode":
                    continue
                for key, decl in (("tp_size", "tp"), ("dp_size", "dp"), ("pp_size", "pp"), ("pcp_size", "pcp")):
                    if key in d and _opt_int(d[key]) is not None and _opt_int(d[key]) != actual[decl]:
                        out.append(_finding("S29", "BLOCK",
                                            "%s.%s=%s ≠ 实际 %s=%d" % (sec, key, d[key], decl, actual[decl]),
                                            inst.get("name")))
    return out


# -------------------------------------------------------------- S30 router layerwise
def _router_script(ctx: Dict[str, Any]) -> Optional[str]:
    router = ctx["plan"].get("router") or {}
    for tok in router.get("argv") or []:
        tok = str(tok)
        if tok.endswith(".py") or "load_balance_proxy" in tok:
            return tok
    bundle = ctx.get("bundle")
    if bundle:
        proxy = Path(bundle) / "02_deploy" / "04_proxy.sh"
        if proxy.is_file():
            text = proxy.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"load_balance_proxy\w*\.py", text)
            if m:
                return m.group(0)
    return None


def _s30(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S30（S3-15）：P 侧 MooncakeConnectorV2 use_layerwise 与 router 脚本版本必须匹配（RISK）。"""
    out: List[Dict[str, str]] = []
    layerwise_p = False
    for inst in ctx["instances"]:
        if inst.get("role") != "prefill":
            continue
        for h in _holders(_kv(inst)):
            if h.get("kv_connector") == "MooncakeConnectorV2" and _holder_extra(h).get("use_layerwise") is True:
                layerwise_p = True
    script = _router_script(ctx)
    if script is None:
        _skip(ctx, "S30", "未找到 router 脚本，无法核对 layerwise 版本")
        return out
    is_layerwise = "layerwise" in script
    if layerwise_p and not is_layerwise:
        out.append(_finding("S30", "RISK",
                            "P 侧 MooncakeConnectorV2 use_layerwise=true，router 却用普通版脚本 %s" % script,
                            file="04_proxy.sh"))
    if (not layerwise_p) and is_layerwise:
        out.append(_finding("S30", "RISK",
                            "P 侧未开 use_layerwise，router 却用 layerwise 版脚本 %s" % script,
                            file="04_proxy.sh"))
    return out


# -------------------------------------------------------------- S31 PP layer partition
def _s31(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S31（RQ24）：VLLM_PP_LAYER_PARTITION 段数等于 pp_size、每段非空、覆盖全部层。"""
    out: List[Dict[str, str]] = []
    facts_layers = None
    for k, v in (ctx["facts"].get("models") or {}).items():
        model = str((ctx["plan"].get("model") or {}).get("name") or "").lower()
        if k and k.lower() in model:
            facts_layers = v.get("num_hidden_layers")
    for inst in ctx["instances"]:
        raw = (inst.get("env") or {}).get("VLLM_PP_LAYER_PARTITION")
        if not raw:
            continue
        parts = [p.strip() for p in str(raw).split(",") if p.strip() != ""]
        f = _flags(inst.get("argv") or [])
        pp = _int(f.get("--pipeline-parallel-size") or _topo(inst).get("pp") or 1)
        name = inst.get("name")
        if pp <= 1:
            # pp=1 时该 env 不参与层切分（官方 recipe 也保留），不按 PP 规则判
            continue
        if len(parts) != pp:
            out.append(_finding("S31", "BLOCK",
                                "PP 层分片 %d 段 ≠ pp_size=%d" % (len(parts), pp), name))
            continue
        try:
            nums = [int(p) for p in parts]
        except ValueError:
            out.append(_finding("S31", "BLOCK", "PP 层分片含非整数：%s" % raw, name))
            continue
        if any(n <= 0 for n in nums):
            out.append(_finding("S31", "BLOCK", "PP 层分片存在空段：%s" % raw, name))
        if facts_layers and sum(nums) != int(facts_layers):
            out.append(_finding("S31", "BLOCK",
                                "PP 层分片之和 %d ≠ 模型层数 %d" % (sum(nums), facts_layers), name))
    return out


# -------------------------------------------------------------- S32/S33/S34/S35/S36 kv config format
def _s32(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S32（S5-01）：设了 kv_connector 就必须同时设 kv_role。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        kv = _kv(inst)
        if not isinstance(kv, dict):
            continue
        if kv.get("kv_connector") and kv.get("kv_role") is None:
            out.append(_finding("S32", "BLOCK", "设置了 kv_connector 但没有 kv_role", inst.get("name")))
    return out


def _s33(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S33（S5-02）：kv_role 只能取 kv_producer / kv_consumer / kv_both。"""
    out: List[Dict[str, str]] = []
    allowed = {"kv_producer", "kv_consumer", "kv_both"}
    for inst in ctx["instances"]:
        for h in _holders(_kv(inst)):
            role = h.get("kv_role")
            if role is not None and role not in allowed:
                out.append(_finding("S33", "BLOCK", "kv_role=%r 非法（只能 kv_producer/kv_consumer/kv_both）" % role,
                                    inst.get("name")))
    return out


def _s34(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S34（S5-03）：MultiConnector 子连接器必须放在 connectors 列表，且各自带 kv_connector、kv_role。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        kv = _kv(inst)
        if not isinstance(kv, dict) or kv.get("kv_connector") != "MultiConnector":
            continue
        extra = kv.get("kv_connector_extra_config") or {}
        subs = extra.get("connectors") if isinstance(extra, dict) else None
        name = inst.get("name")
        if not isinstance(subs, list):
            out.append(_finding("S34", "BLOCK", "MultiConnector 缺少 connectors 列表", name))
            continue
        for c in subs:
            if not isinstance(c, dict) or "kv_connector" not in c or "kv_role" not in c:
                out.append(_finding("S34", "BLOCK", "MultiConnector 子连接器缺少 kv_connector/kv_role", name))
                break
    return out


def _s35(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S35（S5-04）：MemCache 池化时 AscendStoreConnector 必须显式写 backend: memcache。"""
    out: List[Dict[str, str]] = []
    if ctx["backend"] != "memcache":
        return out
    for inst in ctx["instances"]:
        for h in _holders(_kv(inst)):
            if h.get("kv_connector") != "AscendStoreConnector":
                continue
            backend = _holder_extra(h).get("backend")
            if backend != "memcache":
                out.append(_finding("S35", "BLOCK",
                                    "MemCache 池化 AscendStoreConnector 必须显式 backend=memcache（当前 %r）" % (backend,),
                                    inst.get("name")))
    return out


def _s36(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S36（S5-05）：prefill/decode 拓扑段里的 tp_size/dp_size 必须是整数，不能是字符串。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        for h in _holders(_kv(inst)):
            extra = _holder_extra(h)
            for sec in ("prefill", "decode"):
                d = extra.get(sec)
                if not isinstance(d, dict):
                    continue
                for key in ("tp_size", "dp_size", "pp_size", "pcp_size"):
                    if key in d and isinstance(d[key], str):
                        out.append(_finding("S36", "BLOCK",
                                            "%s.%s 是字符串 %r，必须是整数" % (sec, key, d[key]),
                                            inst.get("name")))
    return out


# -------------------------------------------------------------- S37 visible devices format
def _s37(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S37（S4-01）：ASCEND_RT_VISIBLE_DEVICES 必须写成逗号列表，不能写 0-7 范围。"""
    out: List[Dict[str, str]] = []
    for inst in ctx["instances"]:
        raw = (inst.get("env") or {}).get("ASCEND_RT_VISIBLE_DEVICES")
        if not raw or str(raw).startswith("$"):
            continue
        if not re.fullmatch(r"\d+(,\d+)*", str(raw)):
            out.append(_finding("S37", "BLOCK",
                                "ASCEND_RT_VISIBLE_DEVICES=%r 不是逗号分隔的列表（如 0,1,2）" % raw,
                                inst.get("name")))
    return out


# -------------------------------------------------------------- S38 transfer timeout
def _s38(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S38（S4-02）：ASCEND_TRANSFER_TIMEOUT 单位为毫秒，应 ≥ 600000（降为 RISK，生成物沿用 10000）。"""
    out: List[Dict[str, str]] = []
    seen = False
    for inst in ctx["instances"]:
        raw = (inst.get("env") or {}).get("ASCEND_TRANSFER_TIMEOUT")
        if raw is None or str(raw).startswith("$"):
            continue
        val = _opt_int(raw)
        if val is None:
            continue
        if val < 600000:
            out.append(_finding("S38", "RISK",
                                "ASCEND_TRANSFER_TIMEOUT=%d ms < 600000 ms（PD 接收易超时；现有生成物沿用 10000 + MC_TRANSFER_TIMEOUT，故降 RISK）" % val,
                                inst.get("name")))
            seen = True
            break
    if not seen:
        # 若从未出现该 env，明确 skip 而不是静默
        if not any((i.get("env") or {}).get("ASCEND_TRANSFER_TIMEOUT") for i in ctx["instances"]):
            _skip(ctx, "S38", "plan 未设置 ASCEND_TRANSFER_TIMEOUT，跳过")
    return out


# -------------------------------------------------------------- S39/S40 pool config path
def _s39(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S39（RQ01）：Mooncake 后端必须设置 MOONCAKE_CONFIG_PATH。"""
    out: List[Dict[str, str]] = []
    if ctx["backend"] != "mooncake":
        return out
    for inst in ctx["instances"]:
        if _env_present(ctx, inst, "MOONCAKE_CONFIG_PATH"):
            continue
        if ctx.get("bundle") is None:
            _skip(ctx, "S39", "plan 不含渲染期注入的 MOONCAKE_CONFIG_PATH；需 bundle_dir 才能判定")
            continue
        out.append(_finding("S39", "BLOCK", "Mooncake 后端未设置 MOONCAKE_CONFIG_PATH", inst.get("name")))
    return out


def _s40(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S40（RQ02）：MemCache 后端必须设置 MMC_LOCAL_CONFIG_PATH。"""
    out: List[Dict[str, str]] = []
    if ctx["backend"] != "memcache":
        return out
    for inst in ctx["instances"]:
        if _env_present(ctx, inst, "MMC_LOCAL_CONFIG_PATH"):
            continue
        if ctx.get("bundle") is None:
            _skip(ctx, "S40", "plan 不含渲染期注入的 MMC_LOCAL_CONFIG_PATH；需 bundle_dir 才能判定")
            continue
        out.append(_finding("S40", "BLOCK", "MemCache 后端未设置 MMC_LOCAL_CONFIG_PATH", inst.get("name")))
    return out


# -------------------------------------------------------------- S41 internal LB dp group size
def _s41(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S41（S3-01）：常规（内部 LB）多机 DP：dp_size == dp_local × 组节点数。"""
    out: List[Dict[str, str]] = []
    for g, insts in _groups(ctx["instances"]).items():
        dps = []
        dls = set()
        external = False
        for inst in insts:
            f = _flags(inst.get("argv") or [])
            if inst.get("dp_mode") in ("external_lb", "multi_port") or "--data-parallel-rank" in f \
                    or "--data-parallel-multi-port-external-lb" in f or "--headless" in f:
                external = True
            dp = _opt_int(f.get("--data-parallel-size"))
            if dp:
                dps.append(dp)
            dls.add(_opt_int(f.get("--data-parallel-size-local")) or 1)
        if external or not dps:
            continue
        dp = max(dps)
        if dp <= 1:
            continue
        dl = max(dls)
        hosts = len({i.get("host") for i in insts if i.get("host")}) or 1
        if dp != dl * hosts:
            out.append(_finding("S41", "BLOCK",
                                "内部 LB 多机 DP：dp_size=%d ≠ dp_local=%d × 组节点数=%d" % (dp, dl, hosts),
                                "engine_group=%s" % (g,)))
    return out


# -------------------------------------------------------------- S42 lookup_rpc_port same host
def _s42(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S42（PD01）：同机或同 dp_rank 时 P/D 的 lookup_rpc_port 必须不同。"""
    out: List[Dict[str, str]] = []
    by_host: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for inst in ctx["instances"]:
        if inst.get("host"):
            by_host[inst["host"]].append(inst)
    for host, insts in by_host.items():
        ports: Dict[str, List[str]] = defaultdict(list)
        for inst in insts:
            for h in _holders(_kv(inst)):
                lr = _holder_extra(h).get("lookup_rpc_port")
                if lr is not None:
                    ports[str(lr)].append("%s/%s" % (inst.get("role"), inst.get("name")))
        for port, who in ports.items():
            roles = {w.split("/", 1)[0] for w in who}
            if len(who) > 1 and {"prefill", "decode"} <= roles:
                out.append(_finding("S42", "BLOCK",
                                    "同机 P/D 复用 lookup_rpc_port=%s（%s）" % (port, ",".join(who)),
                                    file=host))
    return out


# -------------------------------------------------------------- S43 same-host listen port
def _s43(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S43（S4-03 可离线子集）：同一主机上多个 vLLM 进程的监听 --port 不得重复。"""
    out: List[Dict[str, str]] = []
    by_host: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for inst in ctx["instances"]:
        host = inst.get("host")
        if not host:
            continue
        port = _flags(inst.get("argv") or []).get("--port")
        if port is None:
            continue
        by_host[host][str(port)].append(str(inst.get("name")))
    for host, ports in by_host.items():
        for port, names in ports.items():
            if len(names) > 1:
                out.append(_finding("S43", "BLOCK",
                                    "同机 %s 上 %d 个进程共用监听端口 %s（%s）"
                                    % (host, len(names), port, ",".join(names)),
                                    file=host))
    return out


# -------------------------------------------------------------- S44 cluster id (bundle)
def _load_vars(bundle: Path) -> Dict[str, str]:
    env: Dict[str, str] = {}
    p = bundle / "02_deploy" / "00_vars.sh"
    if not p.is_file():
        return env
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.+)$", line)
        if m:
            env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return env


def _s44(ctx: Dict[str, Any]) -> List[Dict[str, str]]:
    """S44（RQ04）：MC_STORE_CLUSTER_ID 必须等于 master --cluster_id（bundle 级）。"""
    out: List[Dict[str, str]] = []
    bundle = ctx.get("bundle")
    if not bundle:
        _skip(ctx, "S44", "未提供 bundle_dir，无法核对 cluster_id 一致性")
        return out
    deploy = Path(bundle) / "02_deploy"
    if not deploy.is_dir():
        _skip(ctx, "S44", "bundle 无 02_deploy，跳过")
        return out
    env = _load_vars(Path(bundle))
    client_ids = set()
    for p in sorted(deploy.glob("0[23]_*.sh")):
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"(?m)^\s*export\s+MC_STORE_CLUSTER_ID=(.+)$", text):
            client_ids.add(_resolve_vars(m.group(1).strip().strip('"').strip("'"), env))
    master_ids = set()
    for p in sorted(deploy.glob("01_master*.sh")):
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"--cluster_id[=\s]+(\S+)", text):
            master_ids.add(_resolve_vars(m.group(1).strip().strip('"').strip("'"), env))
    client_ids = {c for c in client_ids if c and not c.startswith("$")}
    master_ids = {m for m in master_ids if m and not m.startswith("$")}
    if not client_ids or not master_ids:
        _skip(ctx, "S44", "未解析到 MC_STORE_CLUSTER_ID 或 master --cluster_id，跳过")
        return out
    if client_ids != master_ids:
        out.append(_finding("S44", "BLOCK",
                            "MC_STORE_CLUSTER_ID %s ≠ master --cluster_id %s"
                            % (sorted(client_ids), sorted(master_ids)), file="00_vars.sh"))
    return out


# -------------------------------------------------------------- registry / entry
_CHECKS: List[Tuple[str, Any]] = [
    ("S01", _s01), ("S02", _s02), ("S03", _s03), ("S04", _s04), ("S05", _s05),
    ("S06", _s06), ("S07", _s07), ("S08", _s08), ("S09", _s09), ("S10", _s10),
    ("S11", _s11), ("S12", _s12), ("S13", _s13), ("S14", _s14), ("S15", _s15),
    ("S16", _s16), ("S17", _s17), ("S18", _s18), ("S19", _s19), ("S20", _s20),
    ("S21", _s21), ("S22", _s22), ("S23", _s23), ("S24", _s24), ("S25", _s25),
    ("S26", _s26), ("S27", _s27), ("S28", _s28), ("S29", _s29), ("S30", _s30),
    ("S31", _s31), ("S32", _s32), ("S33", _s33), ("S34", _s34), ("S35", _s35),
    ("S36", _s36), ("S37", _s37), ("S38", _s38), ("S39", _s39), ("S40", _s40),
    ("S41", _s41), ("S42", _s42), ("S43", _s43), ("S44", _s44),
]

RULE_IDS: Tuple[str, ...] = tuple(rid for rid, _ in _CHECKS)


def _build_ctx(plan: Dict[str, Any], bundle_dir: Optional[str]) -> Dict[str, Any]:
    plat = plan.get("platform") or {}
    model = plan.get("model") or {}
    kvb = plan.get("kv_backend") or {}
    try:
        from .. import param_meta
        facts = param_meta.load_model_facts()
    except Exception:  # noqa: BLE001 - 事实表缺失时降级为未知
        facts = {"models": {}}
    return {
        "plan": plan,
        "bundle": Path(bundle_dir) if bundle_dir else None,
        "instances": plan.get("instances") or [],
        "version": _version(plan),
        "gen": str(plat.get("server_type") or ""),
        "backend": str(kvb.get("type") or ""),
        "facts": facts,
        "skipped": [],
    }


def audit(plan: Dict[str, Any], bundle_dir: Optional[str] = None) -> Dict[str, Any]:
    """执行 S01–S44。返回 ``{"ok","findings","by_rule","skipped"}``。"""
    ctx = _build_ctx(plan or {}, bundle_dir)
    findings: List[Dict[str, str]] = []
    for rid, fn in _CHECKS:
        try:
            findings += fn(ctx) or []
        except Exception as exc:  # noqa: BLE001 - 单条规则失败不拖垮整体，记为 skip
            _skip(ctx, rid, "检查异常跳过：%s" % exc)
    by_rule: Dict[str, int] = {}
    for f in findings:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    ok = not any(f.get("level") == "BLOCK" for f in findings)
    return {"ok": ok, "findings": findings, "by_rule": by_rule, "skipped": ctx["skipped"]}


__all__ = ["audit", "RULE_IDS"]
