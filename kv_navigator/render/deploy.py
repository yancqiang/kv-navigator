# -*- coding: utf-8 -*-
"""KV Navigator 1.0 · 02_deploy 部署脚本渲染器。

入口：``render_deploy_bundle(plan, out_dir) -> list[str]``，把 plan.yaml 渲染成可执行的
02_deploy 脚本包（写到 ``out_dir/02_deploy/``），返回写入的相对路径。

约定：
- 池化策略唯一来源是 ``kv_navigator/data/pool_policy.json``（容量、端口、连接器、master 策略、
  配置文件模板、启动顺序）。本模块不写池化常量，只做"把 policy 套到 plan 上"。
- conf/json 里只放 ``@占位符@``，由 ``00_prepare.sh`` 在每台机器上用 sed 换成真实值；
  不得出现 ``${VAR}``。
- 原 recipe 的 serve 参数不改，只把 ``--kv-transfer-config`` 换成 MultiConnector
  （原 P2P 连接器原样保留 + policy 给出的 AscendStoreConnector），并注入池化 env。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import knowledge_base as _kb

DEPLOY_DIR = "02_deploy"
POLICY_FILE = "pool_policy.json"
GIB = 1024 ** 3

# shell 里不需要加引号的字符（沿用已验证的 kb_pool_augment.render.sh_arg 规则）
_SAFE = re.compile(r"^[A-Za-z0-9_@%+=:,./$~^{}-]*$")
_PH = re.compile(r"@([A-Z][A-Z0-9_]*)@")
_IMAGE = re.compile(r"^[a-z0-9][a-z0-9.\-]*(/[A-Za-z0-9._\-]+)+:[A-Za-z0-9._\-]+$")
_VALUE_OPTS = {"-v", "--volume", "-e", "--env", "--mount", "--device", "--name", "-w"}

# 推导实例（plan 未带 docker_argv）的最小容器参数。这些是昇腾容器通用硬件参数，
# 不是池化常量；池化相关的挂载（池目录、hccn.conf、SSD 根）另行按 policy 追加。
# --shm-size 默认档位按系列（Q11/O-16/Q5-10 的规则补齐：recipe 证据——A2 从未出现 1g
# （最小 128g，500g/512g 为主）；A3/A5 大量出现 1g（多数派），A3 另有 128g/100g 档）。
SHM_SIZE_BY_SERIES = {"A2": "500g", "A3": "1g", "A5": "1g"}
MINIMAL_DOCKER_ARGS = [
    "--device", "/dev/davinci_manager",
    "--device", "/dev/hisi_hdc",
    "-v", "/usr/local/Ascend/driver:/usr/local/Ascend/driver",
    "-v", "/etc/ascend_install.info:/etc/ascend_install.info",
    "-v", "/usr/local/dcmi:/usr/local/dcmi",
    "-v", "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi",
    "--privileged", "--net=host", "--shm-size", "1g",
    "--env=ASCEND_RT_VISIBLE_DEVICES",
]

_SERVE_PREFIX = {"prefill": "02", "decode": "03", "single": "02"}


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def sh_arg(value: Any) -> str:
    """shell 参数引用：含 ``$`` 的值用双引号保留展开，其余按需 shlex.quote。"""
    s = str(value)
    if "$" in s:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`") + '"'
    if _SAFE.match(s):
        return s
    return shlex.quote(s)


def format_command(argv: List[str]) -> str:
    """flag + 值同一行，其余单行，行尾反斜杠续行（不改动任何 token 的内容）。"""
    lines: List[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if (isinstance(tok, str) and tok.startswith("-") and len(tok) > 1 and nxt is not None
                and not (isinstance(nxt, str) and nxt.startswith("-"))):
            lines.append(f"{tok} {sh_arg(nxt)}")
            i += 2
            continue
        lines.append(sh_arg(tok))
        i += 1
    return " \\\n  ".join(lines)


def _sanitize(text: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()
    return s[:40] or "kv_navigator"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _pool_dir_lines() -> List[str]:
    return [
        'POOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'source "$POOL_DIR/00_vars.sh"',
    ]


# --------------------------------------------------------------------------
# policy
# --------------------------------------------------------------------------
def load_policy(plan: Optional[dict] = None) -> dict:
    """定位并读取 pool_policy.json：环境变量 > plan.pool_policy_ref > kv_navigator/data/。"""
    base = Path(__file__).resolve().parents[1] / "data"
    cand: List[Path] = []
    env = os.environ.get("KV_NAVIGATOR_POOL_POLICY")
    if env:
        cand.append(Path(env))
    ref = (plan or {}).get("pool_policy_ref")
    if ref:
        cand += [base / str(ref), Path(str(ref))]
    cand.append(base / POLICY_FILE)
    for c in cand:
        if c.is_file():
            return json.loads(c.read_text(encoding="utf-8"))
    raise FileNotFoundError("找不到 pool_policy.json：" + " ; ".join(str(c) for c in cand))


# --------------------------------------------------------------------------
# 连接器
# --------------------------------------------------------------------------
def original_kv(inst: dict) -> Optional[dict]:
    """实例原有的 kv-transfer-config：优先 plan.kv_before，其次解析 argv。

    kv_before 为空 dict 表示"确认无原配置"（I-019 渲染同步时写入）：
    不再回退解析 argv——argv 里可能是上一次渲染注入的 MultiConnector。
    """
    if isinstance(inst.get("kv_before"), dict):
        return copy.deepcopy(inst["kv_before"])
    argv = inst.get("argv") or []
    if "--kv-transfer-config" in argv:
        idx = argv.index("--kv-transfer-config")
        if idx + 1 < len(argv):
            try:
                obj = json.loads(argv[idx + 1])
                if isinstance(obj, dict):
                    return obj
            except (ValueError, TypeError):
                return None
    return None


def connector_side(inst: dict) -> str:
    """prefill / single 取 p 侧参数，decode 取 d 侧。"""
    return "d" if inst.get("role") == "decode" else "p"


def build_kv_transfer(plan: dict, policy: dict, inst: dict) -> Tuple[dict, Optional[dict]]:
    """按 policy 生成 MultiConnector。

    返回 ``(outer, original)``。结构固定为::

        {"kv_connector":"MultiConnector","kv_role":..,"kv_port":..,
         "kv_connector_extra_config":{"connectors":[原连接器..., AscendStoreConnector]},
         "engine_id":..}

    engine_id 只写在外层；子连接器里的 engine_id 一律去掉（R5：子连接器重复传会启动失败）。
    recipe 里已有 AscendStoreConnector 时（已池化 recipe），其 extra_config 字段
    （use_layerwise / lookup_rpc_port / enable_lookup / save_decode_cache /
    layerwise_prefetch_layers 等）以 recipe 为准——官方已有的键保持官方取值，官方没有的
    键不再补 policy 默认（24 号第 6 项 b）；仅 backend 跟随用户选择的后端。官方保留的
    P2P 连接器同样不再补 policy 的 p2p.extra；用户调优参数（kv_tuning）最后套用、
    优先级最高。工具自己加的兜底 P2P 连接器不受影响（p2p.extra 照常套用）。
    """
    bpol = policy["backends"][plan["kv_backend"]["type"]]
    store = _kb.pool_connector(policy, plan["kv_backend"]["type"],
                               str((plan.get("platform") or {}).get("server_type") or ""),
                               connector_side(inst))
    orig = original_kv(inst)
    kept: List[dict] = []
    if orig:
        source = orig
        if orig.get("kv_connector") == "MultiConnector":
            inner = (orig.get("kv_connector_extra_config") or {}).get("connectors") or []
            source = inner[0] if inner else {}
        for sub in (inner if orig.get("kv_connector") == "MultiConnector" else [orig]):
            if not isinstance(sub, dict):
                continue
            if sub.get("kv_connector") == store["kv_connector"]:
                # 已池化 recipe：官方的 store 连接器为准（24 号第 6 项 b）——官方已有的键保持
                # 官方取值，官方没有的键不再补 policy 默认（enable_lookup /
                # layerwise_prefetch_layers / use_scheduler_lookup 等）。
                # backend 键除外：后端是用户选择，recipe 是 memcache 而用户选 mooncake 时
                # 必须保持 policy 的 backend（KV-BACKEND 门禁在 planner 侧提示）。
                r_extra = {k: v for k, v in dict(sub.get("kv_connector_extra_config") or {}).items()
                           if k != "backend"}
                if r_extra:
                    pol_extra = dict(store.get("kv_connector_extra_config") or {})
                    merged = {k: v for k, v in pol_extra.items() if k == "backend"}
                    merged.update(r_extra)
                    store["kv_connector_extra_config"] = merged
                if sub.get("kv_role") and not store.get("kv_role"):
                    store["kv_role"] = sub["kv_role"]
                continue
            item = {k: v for k, v in sub.items() if k != "engine_id"}
            extra = dict(item.get("kv_connector_extra_config") or {})
            # 官方保留的 P2P 连接器以官方为准（24 号第 6 项 b）：不再补 policy 的 p2p.extra
            # （use_layerwise 等）——官方实测时没有这些键；调优参数（kv_tuning）仍最后套用
            extra.update((inst.get("kv_tuning") or {}).get(item.get("kv_connector") or "", {}) or {})
            item["kv_connector_extra_config"] = extra
            kept.append(item)
        if not kept and source:
            # 工具自己加的兜底 P2P 连接器（官方只有池连接器时补一个直传通道）：不受影响，
            # p2p.extra 照常套用
            item = {k: v for k, v in source.items() if k != "engine_id"}
            item["kv_connector"] = bpol["p2p"]["kv_connector"]
            extra = dict(item.get("kv_connector_extra_config") or {})
            extra.update(bpol["p2p"].get("extra") or {})
            item["kv_connector_extra_config"] = extra
            kept.append(item)
    # 池连接器（AscendStoreConnector）上的调优叶子最后套用，覆盖官方配置与策略默认值
    store_extra_tuned = (inst.get("kv_tuning") or {}).get(store["kv_connector"]) or {}
    if store_extra_tuned:
        store["kv_connector_extra_config"] = dict(store.get("kv_connector_extra_config") or {}, **store_extra_tuned)
    store["kv_connector_extra_config"] = rename_version_keys(store.get("kv_connector_extra_config") or {},
                                                            engine_version_of_plan(plan))
    outer: Dict[str, Any] = {"kv_connector": "MultiConnector"}
    kv_role = (orig or {}).get("kv_role") or store["kv_role"]
    outer["kv_role"] = kv_role
    if orig and orig.get("kv_port") not in (None, ""):
        outer["kv_port"] = str(orig["kv_port"])
    outer["kv_connector_extra_config"] = {"connectors": kept + [store]}
    engine_id = inst.get("engine_id")
    if engine_id in (None, ""):
        engine_id = (orig or {}).get("engine_id", "0" if connector_side(inst) == "p" else "1")
    outer["engine_id"] = str(engine_id)
    return outer, orig


# 池连接器里随引擎版本改名的两对键（22 号 L40）：v0.34.0rc1 起用新键名，之前用旧键名
_VERSION_KEY_PAIRS = (("enable_lookup", "consumer_is_to_load"), ("save_decode_cache", "consumer_is_to_put"))
_NEW_KEY_MIN_VERSION = (0, 34, 0)


def engine_version_of_plan(plan: dict) -> str:
    """方案里的引擎版本：优先取 planner 归一好的 model.engine_version，否则按镜像名现算。"""
    v = (plan.get("model") or {}).get("engine_version")
    if v:
        return str(v)
    from .. import planner  # 延迟导入：planner 在函数内才引用本模块
    return planner.engine_version_of(str((plan.get("model") or {}).get("inference_image") or ""))


def _is_old_version(version: str) -> bool:
    nums = [int(x) for x in re.findall(r"\d+", version or "")][:3]
    nums += [0] * (3 - len(nums))
    return tuple(nums) < _NEW_KEY_MIN_VERSION


def rename_version_keys(extra: dict, version: str) -> dict:
    """L40：D 侧读池、写回池的键名按引擎版本给出。早于 v0.34.0rc1 写 consumer_is_to_load /
    consumer_is_to_put；v0.34.0rc1 起写 enable_lookup / save_decode_cache。只改键名，不改取值。"""
    if not isinstance(extra, dict):
        return extra
    out = dict(extra)
    old = _is_old_version(version)
    for new, legacy in _VERSION_KEY_PAIRS:
        src, dst = (legacy, new) if not old else (new, legacy)
        if src in out:
            out[dst] = out.pop(src)
    return out


def replace_kv_in_argv(argv: List[str], kv_json: str) -> List[str]:
    out = list(argv)
    if "--kv-transfer-config" in out:
        idx = out.index("--kv-transfer-config")
        if idx + 1 < len(out):
            out[idx + 1] = kv_json
            return out
        out.insert(idx + 1, kv_json)
        return out
    out += ["--kv-transfer-config", kv_json]
    return out


# --------------------------------------------------------------------------
# 渲染上下文
# --------------------------------------------------------------------------
class _Ctx:
    def __init__(self, plan: dict, policy: dict, no_timestamp: bool = False):
        self.plan = plan
        self.policy = policy
        self.no_timestamp = no_timestamp
        kb = plan["kv_backend"]
        self.backend = kb.get("type") or policy["defaults"]["backend"]
        if self.backend not in policy["backends"]:
            raise ValueError(f"pool_policy.json 不支持后端 {self.backend!r}")
        self.bpol = policy["backends"][self.backend]
        self.defaults = policy["defaults"]
        plat = plan["platform"]
        self.series = str(plat.get("server_type") or "")
        self.logical_npus = int(plat.get("logical_npus_per_node") or 8)
        self.hosts = [str(h) for h in plat.get("hosts") or []]
        self.n = int(plat.get("nodes") or len(self.hosts))
        while len(self.hosts) < self.n:
            self.hosts.append(f"10.0.0.{len(self.hosts) + 1}")
        node_meta = {i: n for i, n in enumerate(kb.get("nodes") or [])}
        self.node_names = [str(node_meta.get(i, {}).get("name") or f"node{i}") for i in range(self.n)]
        self.node_roles = [str(node_meta.get(i, {}).get("role") or "") for i in range(self.n)]
        self.instances = [i for i in (plan.get("instances") or []) if i.get("role") != "router"]
        self.level = int(kb.get("level") or self.defaults["level"])
        self.dram_gib = int(kb.get("per_node_dram_gib") or 0)
        self.ssd_gib = int(kb.get("per_node_ssd_gib") or 0)
        self.ssd_on = self.level >= 3
        self.ha = bool(kb.get("master_ha", self.defaults["master_ha"]))
        self.fabric_on = self.series in (policy.get("fabric_env", {}).get("applies_to_series") or [])
        self.image = plan["model"].get("inference_image")
        self.cluster = str((plan.get("cluster") or {}).get("name") or "kv_navigator")
        self.router_port = self._router_port_from_plan()

        self.files: List[str] = []
        self.gates: List[dict] = []
        self.changes: List[dict] = []
        self.uncovered: List[str] = []
        self.steps: List[Tuple[str, List[int]]] = []
        self.proxy_generated = False
        self.proxy_entry = ""
        # 本地缓冲字节数（调优参数 pool.local_buffer_bytes，1 GiB 的整数倍）：没填时用 policy 默认值
        buf = (kb.get("pool_tuning") or {}).get("pool.local_buffer_bytes")
        self.local_buffer = (f"{int(buf) // GIB}GB" if buf and int(buf) % GIB == 0
                             else str(self.defaults["mooncake_local_buffer"]))

        self._resolve_nodes()
        self._recipe_vars()
        self._effective_ha()

    # ---- gate / change 辅助 ----
    def gate(self, gid: str, level: str, msg: str, source: str = "generator") -> None:
        if not any(g["id"] == gid for g in self.gates):
            self.gates.append({"id": gid, "level": level, "msg": msg, "source": source})

    # ---- 节点 / 角色 ----
    def _resolve_nodes(self) -> None:
        by_name = {i["name"]: i for i in self.instances}
        pre = []
        dec = []
        for inst in self.instances:
            n = self.node_index(inst)
            if inst["role"] == "prefill" and n not in pre:
                pre.append(n)
            if inst["role"] == "decode" and n not in dec:
                dec.append(n)
        self.prefill_nodes = pre
        self.decode_nodes = dec
        self.p0 = self.node_index(by_name["P0"]) if "P0" in by_name else (pre[0] if pre else 0)
        self.p1: Optional[int] = None
        if "P1" in by_name:
            self.p1 = self.node_index(by_name["P1"])
        elif len(pre) > 1:
            self.p1 = pre[1]
        self.proxy_node = self.p1 if (self.p1 is not None) else (pre[0] if pre else 0)
        self.by_name = by_name

    def _effective_ha(self) -> None:
        """主备需要至少 2 台 Prefill（etcd + 两个 master）。不足时退化为单 master，
        并同步 master 地址与启动步骤（否则仍会生成 etcd:// 地址和 01_etcd.sh 调用）。"""
        if self.backend != "mooncake" or not self.ha:
            return
        if self.p1 is None or self.p1 == self.p0:
            self.ha = False
            self.gate("MASTER-HA-DEGRADE", "RISK",
                      "plan.master_ha=true 但可用 Prefill 节点不足 2 台，已退化为单 master（01_master.sh）")

    def node_index(self, inst: dict) -> int:
        try:
            return int(inst.get("node"))
        except (TypeError, ValueError):
            h = str(inst.get("host") or "")
            return self.hosts.index(h) if h in self.hosts else 0

    def host_of(self, inst: dict) -> str:
        return str(inst.get("host") or self.hosts[self.node_index(inst)])

    def insts_on(self, node: int, roles: Optional[Tuple[str, ...]] = None) -> List[dict]:
        return [i for i in self.instances
                if self.node_index(i) == node and (roles is None or i["role"] in roles)]

    def container_name(self, node: int) -> str:
        return f"kv_navigator_{_sanitize(self.cluster)}_{self.node_names[node]}"

    # ---- 原 recipe 用到的 $VAR ----
    # 网卡名变量（24 号第 2 项）：官方配置里网卡名的全部写法，都换成用户填的网卡
    NIC_VAR_NAMES = ("IFACE_NAME", "NIC_NAME", "SERVICE_NIC", "NETWORK_CARD_NAME", "IF_NAME")

    def _recipe_vars(self) -> None:
        used: Dict[str, List[str]] = {}
        pat = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")
        env_values: Dict[str, List[str]] = {}   # 实例 env 的 key → 值清单（自引用判定用）
        for inst in self.instances:
            blobs = list(inst.get("argv") or []) + list(inst.get("docker_argv") or [])
            blobs += [f"{k}={v}" for k, v in (inst.get("env") or {}).items()]
            for k, v in (inst.get("env") or {}).items():
                env_values.setdefault(str(k), []).append(str(v))
            for blob in blobs:
                for m in pat.finditer(str(blob)):
                    used.setdefault(m.group(1), []).append(inst["name"])
        self.recipe_vars: Dict[str, str] = {}
        self.recipe_var_unresolved: List[str] = []
        # 不写进 00_vars.sh 的变量：自引用类（值里引用自己，沿用宿主机的值，24 号第 9 项）
        self.recipe_var_preserved: List[str] = []
        pre_hosts = [self.hosts[n] for n in self.prefill_nodes]
        dec_hosts = [self.hosts[n] for n in self.decode_nodes]
        serve_nodes = sorted({self.node_index(i) for i in self.instances
                              if i.get("role") != "capacity-only"})
        serve_host = self.hosts[serve_nodes[0]] if serve_nodes else (self.hosts[0] if self.hosts else "")
        nic = str((self.plan.get("infra", {}).get("nic") or {}).get("name") or "")
        nic_missing: List[str] = []
        extra_rpc_port = 12982                     # PREFILL/DECODE 之外的 *DP_RPC_PORT 从这里起分配

        def is_self_reference(name: str) -> bool:
            return any(re.search(r"\$\{?" + re.escape(name) + r"\}?", v)
                       for v in env_values.get(name, []))

        for name in sorted(used):
            pm = re.match(r"PREFILL_NODE_(\d+)$", name)
            dm = re.match(r"DECODE_NODE_(\d+)$", name)
            hp = re.match(r"^HOST_P(\d+)$", name)
            hd = re.match(r"^HOST_D(\d+)$", name)
            if name in self.NIC_VAR_NAMES:
                # 网卡名（24 号第 2 项）：NIC_NAME / SERVICE_NIC / NETWORK_CARD_NAME / IF_NAME 同 IFACE_NAME
                self.recipe_vars[name] = nic
                if not nic:
                    nic_missing.append(name)
            elif name == "MODEL_PATH":
                # 用户填的权重路径写入启动脚本的 --model 位置（${MODEL_PATH} 占位）
                self.recipe_vars[name] = str(self.plan.get("model", {}).get("weight_path") or "")
            elif pm and int(pm.group(1)) - 1 < len(pre_hosts):
                self.recipe_vars[name] = pre_hosts[int(pm.group(1)) - 1]
            elif dm and int(dm.group(1)) - 1 < len(dec_hosts):
                self.recipe_vars[name] = dec_hosts[int(dm.group(1)) - 1]
            elif name == "NODE_IP":
                # 按节点变化的值（24 号第 9 项）：00_vars.sh 定不了，_serve 按实例所在主机逐脚本注入
                self.recipe_var_preserved.append(name)
            elif name in ("HOST_P", "HOST_D", "HEAD_IP", "LOCAL_SERVICE_IP") or hp or hd:
                # 机器地址类（24 号第 1 项）：P 系列取 P 侧主机、D 系列取 D 侧，
                # HEAD_IP / LOCAL_SERVICE_IP 取首台服务主机；
                # 编号从 0 和从 1 的都认（先按 0 基，超界再按 1 基回退）
                if name == "HOST_P":
                    val = pre_hosts[0] if pre_hosts else ""
                elif name == "HOST_D":
                    val = dec_hosts[0] if dec_hosts else ""
                elif name in ("HEAD_IP", "LOCAL_SERVICE_IP"):
                    val = serve_host
                elif hp:
                    k = int(hp.group(1))
                    val = pre_hosts[k] if k < len(pre_hosts) else (
                        pre_hosts[k - 1] if 0 < k <= len(pre_hosts) else "")
                else:
                    k = int(hd.group(1))
                    val = dec_hosts[k] if k < len(dec_hosts) else (
                        dec_hosts[k - 1] if 0 < k <= len(dec_hosts) else "")
                if val:
                    self.recipe_vars[name] = val
                else:
                    self.recipe_vars[name] = ""
                    self.recipe_var_unresolved.append(name)
            elif name.endswith("DP_RPC_PORT"):
                # RPC 端口类（24 号第 1 项）：P/D 两侧各分一个互不冲突的端口
                if "PREFILL" in name:
                    self.recipe_vars[name] = "12980"
                elif "DECODE" in name:
                    self.recipe_vars[name] = "12981"
                else:
                    self.recipe_vars[name] = str(extra_rpc_port)
                    extra_rpc_port += 1
            elif is_self_reference(name):
                # 自引用类（ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES 这类）：
                # 不在 00_vars.sh 置空，原样保留宿主机的值（24 号第 9 项）
                self.recipe_var_preserved.append(name)
            else:
                self.recipe_vars[name] = ""
                self.recipe_var_unresolved.append(name)
        if nic_missing:
            names = ", ".join(sorted(set(nic_missing)))
            self.gate("NIC-NAME", "RISK", f"官方配置用到网卡名（{names}），请填写业务网卡")
        if self.recipe_var_unresolved:
            names = ", ".join(sorted(set(self.recipe_var_unresolved)))
            self.gate("RECIPE-VAR", "RISK",
                      f"原 recipe 用到但 plan 无法解析的变量：{names}；00_vars.sh 按 ${{NAME:-}} 保留宿主机的值（未设置时为空），启动前请按现场填写")

    # ---- 占位符 ----
    def ph_literal(self) -> Dict[str, str]:
        """占位符 → 可直接写进配置的静态值。"""
        lit = {
            "PER_NODE_SSD_GB": str(self.ssd_gib if self.ssd_on else 0),
            "PER_NODE_DRAM_BYTES": str(self.dram_gib * GIB),
            "PER_NODE_SSD_BYTES": str(self.ssd_gib * GIB if self.ssd_on else 0),
            "STAGING_BYTES": str(self.defaults["mooncake_staging_bytes"]),
            "LOCAL_BUFFER": self.local_buffer,
            "SSD_ENABLED": "true" if self.ssd_on else "false",
            # 独立 holder 模式：vLLM 客户端不落盘、不预取（N05：SSD 只归 holder；
            # P 侧 prefetch 需要按角色分文件，留待后续，不在这里写 true 以免 D 也预取）
            "SSD_PREFETCH": "false",
            "SSD_ROOT": str(self.defaults["ssd_root"]),
        }
        return lit

    def ph_shell(self) -> Dict[str, str]:
        """占位符 → 脚本里的 shell 表达式（运行期由 00_vars.sh 提供）。"""
        sh = {
            "P0_IP": "$P0_IP", "P1_IP": "$P1_IP", "ETCD_IP": "$ETCD_IP",
            "ETCD_ENDPOINT": "$ETCD_ENDPOINT", "CLUSTER_ID": "$CLUSTER_ID",
            "NODE_IP": "$NODE_IP", "NODE_RANK": "$NODE_RANK",
            "MASTER_ADDR": "$MASTER_ADDR", "POOL_DIR": "$POOL_DIR",
            "SSD_ROOT": "$SSD_ROOT",
            # 现场可改的池参数：00_prepare.sh 用 shell 变量替换，改 00_vars.sh 即生效
            "PER_NODE_DRAM_GB": "$PER_NODE_DRAM_GB",
        }
        sh.update(self.ph_literal())
        if self.backend == "memcache":
            sh["PROTOCOL"] = "$PROTOCOL"
            sh["META_HA"] = "$META_HA"
        return sh

    def shellize(self, text: str) -> str:
        """把文本里的 @占位符@ 换成 shell 表达式；未知占位符记 RISK 并原样保留。"""
        def sub(m: "re.Match[str]") -> str:
            name = m.group(1)
            table = self.ph_shell()
            if name in table:
                return table[name]
            self.gate("PLACEHOLDER", "RISK", f"policy 占位符 @{name}@ 无法解析，已原样保留")
            return m.group(0)
        return _PH.sub(sub, text)

    def master_addr(self) -> str:
        """master 地址，形如 ``etcd://$ETCD_IP:2379``（``$`` 保留，由 00_vars.sh 在双引号内展开）。"""
        if self.backend != "mooncake":
            return ""
        addrs = self.bpol["master_addr"]
        key = "ha" if self.ha else "single"
        text = addrs[key]
        for _ in range(4):
            new = _PH.sub(lambda m: self.ph_shell().get(m.group(1), m.group(0)), text)
            if new == text:
                break
            text = new
        return text

    # ==================================================================
    # 主流程
    # ==================================================================
    def build(self, root: Path) -> None:
        self._clean_previous(root)
        self._config_files(root)
        self._vars(root)
        self._prepare(root)
        self._containers(root)
        self._pool_services(root)
        self._serve(root)
        self._proxy(root)
        # 启动步骤放在路由之后解析：router 是否生成取决于 _proxy 的推导结果
        self._startup_steps()
        self._precheck(root)
        self._runners(root)
        self._plan_dump(root)
        self._readme(root)
        self._manifest(root)

    def _clean_previous(self, root: Path) -> None:
        """重跑时只清理上一次 manifest 记录过的本生成器文件，不碰其它内容。"""
        mf = root / "manifest.json"
        if mf.is_file():
            try:
                for ent in json.loads(mf.read_text(encoding="utf-8")).get("files", []):
                    rel = ent["path"] if isinstance(ent, dict) else ent
                    p = root / rel
                    if p.is_file():
                        p.unlink()
            except (ValueError, KeyError, OSError):
                pass

    def put(self, root: Path, rel: str, text: str) -> str:
        _write(root, rel, text)
        self.files.append(rel)
        return rel

    # ---- 启动步骤（顺序严格取 policy.startup）----
    def _startup_steps(self) -> None:
        startup = list(self.bpol.get("startup") or [])
        # policy.startup 没有 single 角色的步骤：有 single 实例时排在 D* 之后、router 之前
        if any(i["role"] == "single" for i in self.instances):
            idx = next((k for k, s in enumerate(startup) if s.split("@")[0] == "router"), len(startup))
            startup.insert(idx, "single@every-serve-node")
        ha = self.ha
        # policy.startup 里的 "P*" / "D*" / "router" 不带 @目标，按名字识别
        alias = {"P*": "serve_prefill", "D*": "serve_decode"}
        for step in startup:
            name, _, target = str(step).partition("@")
            if name in alias:
                name, target = alias[name], str(step)
            if name == "router":
                target = "router"
            if self.backend == "mooncake" and not ha and name == "etcd":
                continue
            if self.backend == "mooncake" and not ha and name == "master" and target == "P1":
                continue
            if name == "router" and not self.proxy_generated:
                continue
            nodes = self._target_nodes(name, target)
            if nodes is None:
                continue
            self.steps.append((name, nodes))

    def _target_nodes(self, name: str, target: str) -> Optional[List[int]]:
        role_of = {"P": "prefill", "D": "decode"}
        if target == "every-node":
            return list(range(self.n))
        if target == "every-serve-node":
            return sorted({self.node_index(i) for i in self.instances if i["role"] == "single"})
        m = re.match(r"^([PD])(\d+)$", target)
        if m:
            inst = self.by_name.get(target)
            if inst is not None:
                return [self.node_index(inst)]
            lst = self.prefill_nodes if m.group(1) == "P" else self.decode_nodes
            k = int(m.group(2))
            if k < len(lst):
                return [lst[k]]
            if not lst and k == 0 and m.group(1) == "P":
                # I-011：合并部署（single）没有 P 实例，meta@P0 映射不到节点曾被静默丢弃
                #（MetaService 不启动 → Provider 等不到 19002，run_all 卡死）。
                # 首节点步骤落到首池节点 p0。
                return [self.p0]
            self.gate("STARTUP-TARGET", "BLOCK", f"policy.startup 的 {name}@{target} 找不到对应节点")
            return None
        m = re.match(r"^([PD])\*$", target)
        if m:
            return [n for n in range(self.n) if self.insts_on(n, (role_of[m.group(1)],))]
        if target == "router":
            return [self.proxy_node]
        m = re.match(r"^(?:node|N)(\d+)$", target)
        if m and int(m.group(1)) < self.n:
            return [int(m.group(1))]
        self.gate("STARTUP-TARGET", "BLOCK", f"policy.startup 的 {name}@{target} 无法解析")
        return None

    # ---- configs ----
    def _config_files(self, root: Path) -> None:
        for rel, content in self.bpol.get("files", {}).items():
            self.put(root, rel, content)
            self.changes.append({"kind": "config", "file": rel,
                                 "source": f"pool_policy.json backends.{self.backend}.files"})
            if rel.startswith("configs/") and "${" in content:
                self.gate("POLICY-DOLLAR", "BLOCK", f"policy 文件 {rel} 含 ${{}}，违反 policy.forbidden")

    # ---- 00_vars.sh ----
    def _vars(self, root: Path) -> None:
        L = ["#!/bin/bash",
             "# 现场变量：已按 plan 预填，所有脚本 source 本文件；如需覆盖，改这里即可。",
             'POOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"', "",
             "# Python 选择：带 memcache_hybrid 的解释器优先；库路径由它定位（R5 实测在 site-packages）",
             'KV_NAVIGATOR_PY=""',
             'for cand in python3 /usr/local/python3.*/bin/python3; do',
             '  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then',
             '    if "$cand" -c \'import memcache_hybrid\' >/dev/null 2>&1; then',
             '      KV_NAVIGATOR_PY="$cand"',
             '      break',
             '    fi',
             '  fi',
             'done',
             'export KV_NAVIGATOR_PY="${KV_NAVIGATOR_PY:-python3}"',
             'kv_lib_dir() {',
             '  "$KV_NAVIGATOR_PY" -c "import $1, os; print(os.path.dirname(__import__(\'$1\').__file__) + \'/lib\')" 2>/dev/null',
             '}', "",
             "# 内网 endpoint 不走代理：现场 http_proxy 指向企业代理时，curl 会挂住（.20 实测）",
             'export no_proxy="*"',
             'export NO_PROXY="*"', ""]
        for i, h in enumerate(self.hosts):
            L.append(f'export NODE{i}_IP="{h}"')
        for i in range(self.n):
            L.append(f'export NODE{i}_SSH="${{NODE{i}_SSH:-root@$NODE{i}_IP}}"')
        L.append("")
        L.append(f'export P0_IP="${{NODE{self.p0}_IP}}"')
        if self.p1 is not None:
            L.append(f'export P1_IP="${{NODE{self.p1}_IP}}"')
        else:
            L.append('export P1_IP="${P1_IP:-}"')
        L.append('export HEAD_IP="$P0_IP"')
        L.append('export HOST_P="$P0_IP"')
        if self.decode_nodes:
            L.append(f'export HOST_D="$NODE{self.decode_nodes[0]}_IP"')
        else:
            L.append('export HOST_D="$P0_IP"')
        ports = self.bpol.get("ports") or {}
        for key, val in ports.items():
            L.append(f'export PORT_{key.upper()}={val}')
        L += [
            f'export ETCD_IP="$P0_IP"',
        ]
        if "etcd_client" in ports:
            # 只在后端策略定义了 etcd 端口时才导出，避免 set -u 下引用未定义变量
            L.append('export ETCD_ENDPOINT="${ETCD_ENDPOINT:-$ETCD_IP:$PORT_ETCD_CLIENT}"')
        nic = str(((self.plan.get("infra") or {}).get("nic") or {}).get("name") or "").strip()
        iface = str(self.recipe_vars.get("IFACE_NAME") or nic)
        L += [f'export CLUSTER_ID="{self.defaults["cluster_id"]}"']
        if iface:
            L.append(f'export IFACE_NAME="{iface}"')
        else:
            # 未填网卡：运行时按默认路由自动探测，避免空值导致 NODE_IP 推导失败
            L.append('export IFACE_NAME="${IFACE_NAME:-$(ip -o -4 route show default 2>/dev/null | '
                     'awk \'{print $5}\' | head -1)}"')
        if self.backend == "memcache":
            L += [
                f'export PROTOCOL="{self.bpol["protocol_by_series"].get(self.series, "")}"',
                f'export META_HA="{"true" if self.bpol["meta_ha"]["enable"] else "false"}"',
            ]
        if self.backend == "mooncake":
            L.append(f'export MASTER_ADDR="{self.master_addr()}"')
        L += [
            "",
            "# 池容量（每台；字节数按 1GiB=1073741824 换算）",
            f'export PER_NODE_DRAM_GB={self.dram_gib}',
            f'export DRAM_BYTES={self.dram_gib * GIB}',
            f'export SSD_ENABLED={"true" if self.ssd_on else "false"}',
            f'export PER_NODE_SSD_GB={self.ssd_gib if self.ssd_on else 0}',
            f'export SSD_BYTES={self.ssd_gib * GIB if self.ssd_on else 0}',
            f'export STAGING_BYTES={self.defaults["mooncake_staging_bytes"]}',
            f'export LOCAL_BUFFER="{self.local_buffer}"',
            # SSD 根目录随现场变化，允许用环境变量覆盖；未设置时取 policy 默认值
            f'export SSD_ROOT="${{SSD_ROOT:-{self.defaults["ssd_root"]}}}"',
            f'export MOONCAKE_SNAPSHOT_PATH="{self.shellize(self.bpol["master"]["snapshot_path"])}"' if self.backend == "mooncake" else "",
            f'export MOONCAKE_HOLDER_SSD_PATH="{self.shellize(self.bpol["holder"]["ssd_path"])}"' if self.backend == "mooncake" else "",
            "",
            "# 原 recipe 用到的变量（按 plan 节点预填）",
        ]
        weight = self._weight_path()
        if weight:
            # 权重目录是唯一需要现场替换的路径：容器挂载与 serve argv 都引用这个变量
            L.append(f'export MODEL_PATH="${{MODEL_PATH:-{weight}}}"')
        for name in sorted(self.recipe_vars):
            if name in ("IFACE_NAME", "MODEL_PATH", "HEAD_IP", "HOST_P", "HOST_D"):
                continue
            val = self.recipe_vars[name]
            if val:
                L.append(f'export {name}="{val}"')
            else:
                # 无依据赋值的变量（MEMCACHE_CONFIG_DIR / PYTHON_LIB_DIR 等）不再写成空串：
                # 保留宿主机的值（${NAME:-} 兜底空值，set -u 下不报错），24 号第 9 项
                L.append(f'export {name}="${{{name}:-}}"')
        L += ["", "# PD 路由端口（路由跑在 "
              f"$NODE{self.proxy_node}_IP 的容器里）",
              f'export ROUTER_PORT="${{ROUTER_PORT:-{self.router_port}}}"', ""]
        self.put(root, "00_vars.sh", "\n".join(x for x in L if x != "") + "\n")

    # ---- 00_prepare.sh ----
    def _prepare(self, root: Path) -> None:
        L = ["#!/bin/bash",
             "# 现场准备（每台机器执行）：把 configs/*.conf|*.json 里的 @占位符@ 换成真实值。",
             "# 用法：bash 00_prepare.sh [节点序号]；不带参数时按本机 IP 自动识别。",
             "set -euo pipefail"] + _pool_dir_lines()
        detect = ['NODE_IDX="${1:-}"',
                  'if [ -z "$NODE_IDX" ]; then',
                  '  my_ips=" $(hostname -I 2>/dev/null || true) "',
                  '  for i in ' + " ".join(str(k) for k in range(self.n)) + '; do',
                  '    v="NODE${i}_IP"',
                  '    case "$my_ips" in *" ${!v} "*) NODE_IDX="$i" ;; esac',
                  '  done',
                  'fi',
                  '[ -n "$NODE_IDX" ] || { echo "[BLOCK] 无法识别本机是哪个节点，请执行：bash 00_prepare.sh <节点序号>"; exit 1; }',
                  'export NODE_RANK="$NODE_IDX"',
                  'v="NODE${NODE_IDX}_IP"',
                  'export NODE_IP="${!v}"',
                  ""]
        L += detect
        # 权重目录必须先存在：docker -v 会把不存在的宿主路径建成空目录，vLLM 直到 create_model_config
        # 才报 “Invalid repository ID or local directory”，真机上极难定位（2026-12-26 J24 实测）。
        wpath = (self.plan.get("model") or {}).get("weight_path") or ""
        if wpath:
            q = shlex.quote(str(wpath))
            L += ["# 权重路径预检（缺目录/缺 config.json 一律前移到这里报错）",
                  f"WEIGHT_DIR={q}",
                  '[ -d "$WEIGHT_DIR" ] || { echo "[BLOCK] 权重目录不存在：$WEIGHT_DIR（容器挂载会建成空目录，vLLM 起不来）"; exit 1; }',
                  '[ -f "$WEIGHT_DIR/config.json" ] || echo "[WARN] 权重目录缺少 config.json：$WEIGHT_DIR"',
                  ""]
        # 只为配置文件里真正出现的占位符生成 sed 行；变量一律带默认值，避免 set -u 下引用未定义变量
        used = set()
        for rel, content in self.bpol.get("files", {}).items():
            if rel.startswith("configs/"):
                used.update(_PH.findall(content))
        literal = self.ph_literal()
        shell_keys = [k for k in self.ph_shell() if k not in literal]
        table = {k: v.replace("|", "\\|").replace("&", "\\&") for k, v in literal.items()}
        table.update({k: f'"${{{k}:-}}"' for k in shell_keys + list(self.recipe_vars)})
        L += [
            "# configs 下可能只有 .conf 或只有 .json，用数组避免空通配符",
            'shopt -s nullglob',
            'cfgs=("$POOL_DIR"/configs/*.conf "$POOL_DIR"/configs/*.json)',
            'if [ "${#cfgs[@]}" -eq 0 ]; then',
            '  echo "[WARN] configs 下没有 .conf / .json 文件，无需替换"',
            "else",
            "sed -i \\",
        ]
        for name in sorted(used & set(table)):
            L.append(f'  -e "s|@{name}@|{table[name]}|g" \\')
        L += [
            '    "${cfgs[@]}"',
            "",
            "# 替换后不允许残留占位符",
            'if grep -nE \'@[A-Z][A-Z0-9_]*@\' "${cfgs[@]}" >/dev/null 2>&1; then',
            '  grep -nE \'@[A-Z][A-Z0-9_]*@\' "${cfgs[@]}"',
            '  echo "[BLOCK] configs 仍有未替换的占位符（见上）"',
            '  exit 1',
            'fi',
            'fi',
            'echo "[OK] node$NODE_RANK ($NODE_IP) configs 已替换"',
            ""]
        self.put(root, "00_prepare.sh", "\n".join(L))

    # ---- 容器 ----
    def _weight_path(self) -> str:
        """plan 的权重路径（服务器上的绝对路径）；vLLM 容器内必须能见到（I-016）。"""
        return str((self.plan.get("model") or {}).get("weight_path") or "").strip()

    def _docker_prefix(self, node: int) -> Tuple[List[str], str, str]:
        """→ (image 之前的 docker 参数, 镜像, 来源说明)。"""
        for inst in self.insts_on(node):
            argv = inst.get("docker_argv") or []
            if not argv:
                continue
            image, idx = "", -1
            if self.image in argv:
                image, idx = self.image, argv.index(self.image)
            else:
                for k, tok in enumerate(argv):
                    if (k > 0 and _IMAGE.match(tok) and argv[k - 1] not in _VALUE_OPTS
                            and not tok.startswith("-")):
                        image, idx = tok, k
                        break
            if idx < 0:
                continue
            pre = [a for a in argv[:idx] if a not in ("docker", "run", "--rm", "-d", "-it", "-t", "-i")]
            src = f"实例 {inst['name']} 的 docker run 参数"
            if self.image and image != self.image:
                # I-002：生成物一律用 plan（用户）镜像起 vLLM 容器，
                # recipe 原 docker run 里的镜像不采纳（本地无该镜像时 IMAGE-001 会误 BLOCK）。
                image, src = self.image, src + "（镜像按 plan 的用户镜像，I-002）"
            return pre, image, src
        args = list(MINIMAL_DOCKER_ARGS)
        if "--shm-size" in args:
            args[args.index("--shm-size") + 1] = SHM_SIZE_BY_SERIES.get(self.series, "1g")
        for k in range(self.logical_npus):
            args[0:0] = ["--device", f"/dev/davinci{k}"]
        if self.insts_on(node):
            image, src = self.image, "plan 未带 docker_argv，按平台推导的最小 docker run"
        else:
            image = self.policy["tested_images"][self.backend]
            src = "只贡献容量的节点，使用池后端实测镜像起最小容器"
            self.uncovered.append(f"{self.node_names[node]} 没有推理实例，池进程容器使用 policy.tested_images[{self.backend}]")
        return args, image, src

    def _containers(self, root: Path) -> None:
        fabric_mounts = list(self.policy.get("fabric_env", {}).get("docker_mounts_a3") or []) \
            if self.fabric_on else []
        series_mounts = list((self.policy.get("docker_mounts_by_series") or {}).get(self.series) or [])
        fabric_mounts += [m for m in series_mounts if m not in fabric_mounts]
        # 官方 docker_argv 里可能有 `-v "${VAR}:${VAR}"` 这种“变量未提供就变成 -v :”的挂载
        # （A3 包 MEMCACHE_CONFIG_DIR 实证：`-v :` 直接让 docker run 失败）。这类挂载改为运行时
        # 按需追加：变量非空才加进 MOUNT_ARGS，空则整条跳过。
        opt_mount_re = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?(?::.*)?$")
        weight = self._weight_path()
        for node in range(self.n):
            pre, image, src = self._docker_prefix(node)
            guarded_mounts = []
            cleaned = []
            k = 0
            while k < len(pre):
                if pre[k] in ("-v", "--volume") and k + 1 < len(pre) and weight:
                    # 字面权重挂载改为统一的 $MODEL_PATH（见下方），现场只改一处
                    if str(pre[k + 1] or "").split(":", 1)[0] == weight:
                        k += 2
                        continue
                if pre[k] in ("-v", "--volume") and k + 1 < len(pre) and opt_mount_re.match(pre[k + 1] or ""):
                    guarded_mounts.append(pre[k + 1])
                    k += 2
                    continue
                cleaned.append(pre[k])
                k += 1
            if guarded_mounts:
                pre = cleaned
            name = self.container_name(node)
            L = ["#!/bin/bash",
                 f"# 节点 {self.node_names[node]}（{self.hosts[node]}，{self.node_roles[node] or '未标注角色'}）的常驻容器。",
                 f"# 来源：{src}。原 docker run 参数保留，去掉 --rm 与前导 docker/run，",
                 "# 追加池目录挂载、--name、sleep infinity；服务脚本随后用 docker exec 进来执行。",
                 "set -euo pipefail"] + _pool_dir_lines()
            L += [f'NAME="{name}"',
                  "# 只清理本包创建的旧容器；同名但不是本包的一律 BLOCK（避免误删他人容器）",
                  'if docker ps -a --format \'{{.Names}}\' | grep -qx "$NAME"; then',
                  '  LABEL=$(docker inspect -f \'{{ index .Config.Labels "kv_navigator.cluster" }}\' "$NAME" 2>/dev/null || true)',
                  f'  if [ "$LABEL" = "{self.cluster}" ] || [ "${{KV_NAVIGATOR_FORCE_RM:-0}}" = "1" ]; then',
                  '    docker rm -f "$NAME" >/dev/null 2>&1 || true',
                  '  else',
                  '    echo "[BLOCK] 已存在同名容器 $NAME 且非本包（label kv_navigator.cluster=$LABEL）；确认后手工删除，或设 KV_NAVIGATOR_FORCE_RM=1"',
                  '    exit 1',
                  '  fi',
                  'fi']
            if guarded_mounts:
                L.append("# 官方 argv 里依赖变量的挂载：变量为空时跳过，避免 `-v :` 让 docker run 失败")
                L.append("MOUNT_ARGS=()")
                for val in guarded_mounts:
                    var = opt_mount_re.match(val).group(1)
                    L.append(f'if [ -n "${{{var}:-}}" ]; then MOUNT_ARGS+=(-v "{val}"); fi')
                for val in guarded_mounts:
                    self.changes.append({"kind": "container", "target": self.node_names[node],
                                         "removed": [f"-v {val}"],
                                         "source": "该挂载依赖的变量为空时会变成 `-v :`（A3 包 P0-1）；改为运行时按需追加"})
            if self.ssd_on:
                # 宿主机目录要在 docker run 之前准备好；不能插在续行的 docker run 命令中间
                L.append('mkdir -p "$SSD_ROOT"')
            # torch JIT 算子缓存（npu_mega_moe 等）挂到宿主机，后续容器复用，避免每次重编译
            L.append('mkdir -p "$HOME/.cache/torch_extensions"')
            L.append("docker run -d --name \"$NAME\" \\")
            L.append(f"  --label kv_navigator.cluster={sh_arg(self.cluster)} \\")
            L.append("  " + format_command(pre) + " \\")
            if guarded_mounts:
                L.append('  "${MOUNT_ARGS[@]+"${MOUNT_ARGS[@]}"}" \\')
            L.append('  -v "$POOL_DIR:$POOL_DIR" \\')
            L.append('  -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions" \\')
            # 03/04_acceptance 与 02_deploy 是兄弟目录：验收的 BENCH_RESULT_DIR（容器内可见）
            # 必须挂进来，否则 vllm bench --save-result 的 JSON 只落在容器内，99_collect 收不到。
            L.append('  -v "$POOL_DIR/..:$POOL_DIR/.." \\')
            for m in fabric_mounts:
                if m not in pre and not any(a.endswith(m) or a.endswith(m.rsplit(":", 1)[0]) for a in pre):
                    L.append(f"  -v {sh_arg(m)} \\")
            # I-016：weight_path 是服务器上的绝对路径，同路径挂载进容器；
            # 否则 vLLM serve 的 --model 在容器内必然找不到权重。
            # 统一用 $MODEL_PATH：容器挂载与 serve argv 同源，现场只改 00_vars.sh 一处。
            weight_added = ""
            has_weight_mount = any(
                isinstance(a, str) and (a == weight or a.startswith(weight + ":") or a.endswith(":" + weight))
                for a in pre) or any(
                str(g).split(":", 1)[0] in ("${MODEL_PATH}", "$MODEL_PATH") for g in guarded_mounts)
            if weight.startswith("/") and not has_weight_mount:
                L.append('  -v "${MODEL_PATH}:${MODEL_PATH}" \\')
                weight_added = '-v "$MODEL_PATH:$MODEL_PATH"'
            if self.ssd_on:
                L.append('  -v "$SSD_ROOT:$SSD_ROOT" \\')
            L.append(f"  {sh_arg(image)} sleep infinity")
            L += ["",
                  "# 等容器进入运行态",
                  'for i in $(seq 1 30); do',
                  '  [ "$(docker inspect -f \'{{.State.Running}}\' "$NAME" 2>/dev/null)" = "true" ] && break',
                  '  sleep 2',
                  'done',
                  'docker inspect -f \'{{.State.Running}}\' "$NAME" | grep -qx true \\',
                  '  || { echo "[BLOCK] 容器 $NAME 未运行：docker logs $NAME"; exit 1; }',
                  'echo "[OK] 容器 $NAME 已运行（镜像 ' + image + '）"', ""]
            rel = f"00_container_{self.node_names[node]}.sh"
            self.put(root, rel, "\n".join(L))
            self.changes.append({"kind": "container", "target": self.node_names[node], "name": name,
                                 "image": image, "source": src,
                                 "added": ['-v "$POOL_DIR:$POOL_DIR"', '-v "$POOL_DIR/..:$POOL_DIR/.."']
                                 + [f"-v {m}" for m in fabric_mounts]
                                 + ([weight_added] if weight_added else [])
                                 + (['-v "$SSD_ROOT:$SSD_ROOT"'] if self.ssd_on else [])
                                 + ["--name", f"--label kv_navigator.cluster={self.cluster}", "sleep infinity"]})
        tested = self.policy["tested_images"].get(self.backend)
        if tested and tested != self.image:
            self.gate("POOL-IMAGE", "RISK",
                      f"池进程与 vLLM 共用 recipe 容器镜像 {self.image}；池后端的实测镜像是 {tested}。"
                      f"首台启动前请确认该镜像内含 {'memcache_hybrid' if self.backend == 'memcache' else 'mooncake'} 组件")
        if not self._weight_path():
            self.gate("WEIGHT-MOUNT", "RISK",
                      "plan 缺 model.weight_path：容器未挂载权重目录，vLLM 的 --model 在容器内可能找不到权重（I-016）")

    # ---- env 块 ----
    def _env_lines(self, extra: Optional[Dict[str, str]] = None, fabric_listen_port: Optional[int] = None) -> List[str]:
        env: Dict[str, str] = {}
        env.update(self.bpol.get("env") or {})
        env.update((self.bpol.get("env_by_series") or {}).get(self.series) or {})
        if extra:
            env.update(extra)
        if self.fabric_on:
            fx = dict(self.policy["fabric_env"])
            fx.pop("applies_to_series", None)
            fx.pop("docker_mounts_a3", None)
            env.update(fx)
        if fabric_listen_port is not None and "ASCEND_GLOBAL_RESOURCE_CONFIG" in env:
            try:
                # policy 里资源配置用的是扁平点分键；监听端口同样以扁平键加入，与 standalone 包一致
                obj = json.loads(env["ASCEND_GLOBAL_RESOURCE_CONFIG"])
                obj["comm_resource_config.listen_port"] = str(fabric_listen_port)
                env["ASCEND_GLOBAL_RESOURCE_CONFIG"] = json.dumps(obj, separators=(",", ":"))
            except ValueError:
                pass
        return [f"export {k}={sh_arg(self.shellize(v))}" for k, v in env.items()]

    def _tmpl(self, name: str, **kw: str) -> str:
        path = Path(__file__).resolve().parent / "templates" / name
        text = path.read_text(encoding="utf-8")
        def sub(m: "re.Match[str]") -> str:
            if m.group(1) not in kw:
                raise KeyError(f"模板 {name} 需要参数 {m.group(1)}")
            return kw[m.group(1)]
        return re.sub(r"\{\{([A-Z0-9_]+)\}\}", sub, text)

    def _policy_file(self, suffix: str) -> Optional[str]:
        for rel in self.bpol.get("files", {}):
            if rel.endswith(suffix):
                return rel
        return None

    # ---- 池服务脚本 ----
    def _pool_services(self, root: Path) -> None:
        if self.backend == "memcache":
            self._memcache_services(root)
        else:
            self._mooncake_services(root)

    def _hccl_range(self, who: str) -> Dict[str, str]:
        """MemCache Provider 与 vLLM 同容器 / 同 netns：按 policy 显式错开 HCCL 端口段（I-017）。

        部署知识库口径：P/D 两组 HCCL 进程组必须各设
        ``HCCL_NPU_SOCKET_PORT_RANGE``，否则同 netns 内抢默认端口 16666。
        取值来自 pool_policy.json 的 backends.memcache.hccl_port_range（provider / serve）。
        """
        rng = (self.bpol.get("hccl_port_range") or {}).get(who)
        if not rng:
            return {}
        # 只设 NPU 段不够：host nic 的默认端口 16666 若被同机他人占用，会报
        # `host nic listen start failed/return[11]`（.130 实证）。host 段交给 HCCL auto。
        return {"HCCL_NPU_SOCKET_PORT_RANGE": rng, "HCCL_HOST_SOCKET_PORT_RANGE": "auto"}

    def _memcache_services(self, root: Path) -> None:
        env = "\n".join(self._env_lines()) + "\n"
        meta_conf = self._policy_file("mmc-meta.conf")
        self.put(root, "01_meta.sh", self._tmpl(
            "memcache_meta.sh.tmpl", ENV=env,
            META_CONF=meta_conf or "configs/mmc-meta.conf"))
        standalone = self._policy_file("mmc-standalone.conf")
        entry = self._policy_file(".py")
        if not standalone or not entry:
            raise ValueError("policy.backends.memcache.files 缺少 *mmc-standalone.conf 或 *.py 入口")
        # Provider 与 vLLM 同容器：HCCL 端口段与 serve 侧错开（I-017）
        provider_env = "\n".join(self._env_lines(extra=self._hccl_range("provider"))) + "\n"
        self.put(root, "01_provider.sh", self._tmpl(
            "memcache_provider.sh.tmpl", ENV=provider_env,
            PROVIDER_CONF=standalone, PROVIDER_PY=entry,
            DEVICE_COUNT=str(int(re.search(r"device_count\s*=\s*(\d+)", self.bpol["files"][standalone]).group(1)))
            if re.search(r"device_count\s*=\s*(\d+)", self.bpol["files"][standalone]) else "1"))
        hccl = self.bpol.get("hccl_port_range") or {}
        if hccl:
            self.changes.append({"kind": "env", "target": "provider", "file": "01_provider.sh",
                                 "added": [f"HCCL_NPU_SOCKET_PORT_RANGE={hccl.get('provider', '')}"],
                                 "source": "pool_policy.json backends.memcache.hccl_port_range"
                                           "（I-017：Provider 与 vLLM 同容器，HCCL 端口段隔离）"})
        for g in (self.bpol.get("gates") or {}).values():
            if self.level >= 3:
                self.gate("MEMCACHE-LEVEL3", g["level"], g["msg"], "pool_policy.json")
        plan_ha = bool(self.plan["kv_backend"].get("master_ha"))
        pol_ha = bool(self.bpol["meta_ha"]["enable"])
        if plan_ha != pol_ha:
            self.gate("META-HA-POLICY", "RISK",
                      f"plan.master_ha={plan_ha} 但 policy meta_ha.enable={pol_ha}；按 policy 生成"
                      f"（ock.mmc.meta.ha.enable={str(pol_ha).lower()}），主备待真机确认后改 policy", "pool_policy.json")
        if pol_ha:
            # 2026-12-27 真机实锤：只翻 ha.enable 不生效（缺 META_POD_NAME、ConfigStore 不是 HaConfigStore）。
            # 真主备必须有 etcd:// 的 HA ConfigStore + 每实例 META_POD_NAME；缺任一项直接拦，不生成假主备。
            cs = str((self.bpol.get("meta_ha") or {}).get("config_store_url") or "")
            if not cs.startswith("etcd://"):
                self.gate("MEMCACHE-HA-UNWIRED", "BLOCK",
                          "MemCache 主备要求 meta_ha.config_store_url 为 etcd://（HaConfigStore 选举）；"
                          "当前为 tcp:// 单实例配置，只能生成假主备（日志会报 META_POD_NAME 缺失、HA 回调未注册）",
                          "pool_policy.json")

    def _mooncake_services(self, root: Path) -> None:
        etcd = self.bpol["etcd"]
        # 单 master 不需要 etcd：只在主备模式下生成 etcd 脚本
        if self.ha and self.p1 is not None and self.p1 != self.p0:
            self.put(root, "01_etcd.sh", self._tmpl("mooncake_etcd.sh.tmpl",
                                                   ETCD_IMAGE=etcd["image"], DATA_DIR=etcd["data_dir"]))
            if etcd.get("production") and self.n >= 3:
                self.uncovered.append(f"etcd 为单节点（policy：生产建议 {etcd['production']}）；多节点 etcd 未生成")
        masters = []
        if self.ha and self.p1 is not None and self.p1 != self.p0:
            masters = [self.p0, self.p1]
        else:
            masters = [self.p0]
            if self.ha:
                self.gate("MASTER-HA-DEGRADE", "RISK",
                          "plan.master_ha=true 但可用 Prefill 节点不足 2 台，已退化为单 master（01_master.sh）")
        common = [self._flag(t) for t in self.bpol["master"]["common_flags"]]
        # D-03：KV 租约时长默认 60000ms，高级区可改（plan.kv_backend.kv_lease_ttl）
        ttl = int(self.plan.get("kv_backend", {}).get("kv_lease_ttl")
                  or self.defaults.get("kv_lease_ttl") or 60000)
        common = [f"--default_kv_lease_ttl={ttl}" if f.startswith("--default_kv_lease_ttl=") else f
                  for f in common]
        # 驱逐水位、驱逐比例（调优参数，整数百分比 → master 的小数比值）；没填时保持 policy 取值
        tuned = self.plan.get("kv_backend", {}).get("pool_tuning") or {}
        for flag_name, param in (("eviction_high_watermark_ratio", "pool.eviction_high_watermark"),
                                 ("eviction_ratio", "pool.eviction_ratio")):
            val = tuned.get(param)
            if val is not None:
                common = [f"--{flag_name}={self._ratio(val)}" if f.startswith(f"--{flag_name}=") else f
                          for f in common]
                self.changes.append({"kind": "master", "target": "master flags", "script": "01_master*.sh",
                                     "flags": [f"--{flag_name}={self._ratio(val)}"],
                                     "source": f"调优参数 {param}（22 号 L44）"})
        offload = [self._flag(t) for t in self.bpol["master"]["non_ha_offload_flags"]]
        if len(masters) > 1:
            flags = [self._flag(t) for t in self.bpol["master"]["ha_flags"]] + common
            if self.ssd_on:
                # policy.master.rule：HA + SSD 不要 --offload_on_evict=true，只保留 eager offload
                flags += [f for f in offload if not f.startswith("--offload_on_evict")]
            self.put(root, "01_master_ha.sh", self._tmpl(
                "mooncake_master_ha.sh.tmpl",
                FLAGS=" \\\n".join("  " + f for f in flags)))
            self.changes.append({"kind": "master", "target": [self.hosts[m] for m in masters],
                                 "script": "01_master_ha.sh", "ha": True,
                                 "flags": self.bpol["master"]["ha_flags"] + self.bpol["master"]["common_flags"]
                                 + ([t for t in self.bpol["master"]["non_ha_offload_flags"] if not t.startswith("--offload_on_evict")]
                                    if self.ssd_on else [])})
        else:
            flags = common + (offload if self.ssd_on else [])
            self.put(root, "01_master.sh", self._tmpl(
                "mooncake_master.sh.tmpl",
                FLAGS=" \\\n".join("  " + f for f in flags)))
            self.changes.append({"kind": "master", "target": [self.hosts[m] for m in masters],
                                 "script": "01_master.sh", "ha": False, "flags": self.bpol["master"]["common_flags"]
                                 + (self.bpol["master"]["non_ha_offload_flags"] if self.ssd_on else [])})
        # holder
        holder = self.bpol["holder"]
        # holder 与 vLLM 同容器：FabricMem 监听端口错开 vLLM 默认端口（取值见 templates/template_defaults.json）
        tdef = json.loads((Path(__file__).resolve().parent / "templates" / "template_defaults.json")
                          .read_text(encoding="utf-8"))
        env = "\n".join(self._env_lines(extra=holder.get("env"),
                                        fabric_listen_port=int(tdef["holder_fabric_listen_port"]))) + "\n"
        offload_env = ""
        if self.ssd_on:
            offload_env = self._tmpl("mooncake_holder_offload.env.tmpl")
        else:
            self.gate("HOLDER-DRAM-ONLY", "RISK",
                      "level<3 时 holder 不带 SSD offload 参数；该组合未在 standalone 包（DRAM+SSD）验证", "generator")
        vis = ",".join(str(k) for k in range(self.logical_npus))
        self.put(root, "01_holder.sh", self._tmpl(
            "mooncake_holder.sh.tmpl", ENV=env, OFFLOAD_ENV=offload_env,
            SSD_DESC=" + SSD" if self.ssd_on else "",
            VISIBLE_DEVICES=vis, ENABLE_OFFLOAD="true" if self.ssd_on else "false"))
        for g in (self.bpol.get("gates") or {}).values():
            if self.n > 1:
                self.gate("HOLDER-MULTI-NODE", g["level"], g["msg"], "pool_policy.json")
        if self.ssd_on and not (self.plan.get("infra", {}).get("ssd") or {}).get("enabled"):
            self.gate("SSD-NOT-ENABLED", "RISK", "level=3 但 plan.infra.ssd.enabled=false；请确认每台有本地 SSD 可用")
        if self.ssd_on:
            self.gate("MOONCAKE-CLIENT-NO-SSD", "RISK",
                      "standalone 模式：vLLM 客户端 enable_ssd_offload=false、enable_ssd_prefetch=false"
                      "（SSD 只归 holder；P 侧按层预取未单独开）", "generator")

    @staticmethod
    def _ratio(percent: Any) -> str:
        """整数百分比 → master 参数的小数写法（85 → 0.85）。"""
        try:
            return f"{int(percent) / 100:g}"
        except (TypeError, ValueError):
            return str(percent)

    def _flag(self, token: str) -> str:
        """policy 里的 `--k=@X@` → `--k="$X"`（运行期展开）。"""
        if "=" in token:
            k, v = token.split("=", 1)
            if _PH.search(v):
                return k + '="' + self.shellize(v) + '"'
        return sh_arg(token)

    # ---- serve ----
    @staticmethod
    def _uses_node_ip(inst: dict) -> bool:
        """实例的 argv/env 是否引用 $NODE_IP（按节点变化的值，需按实例注入）。"""
        pat = re.compile(r"\$\{?NODE_IP\b")
        blobs = list(inst.get("argv") or []) + [f"{k}={v}" for k, v in (inst.get("env") or {}).items()]
        return any(pat.search(str(b)) for b in blobs)

    def _serve(self, root: Path) -> None:
        pool_env = dict(self.bpol.get("env") or {})
        pool_env.update((self.bpol.get("env_by_series") or {}).get(self.series) or {})
        if self.backend == "mooncake":
            pool_env.update(self.bpol.get("holder", {}).get("env") or {})
        if self.backend == "memcache":
            # I-017：serve 与 Provider 同容器，HCCL 端口段与 Provider 侧错开
            pool_env.update(self._hccl_range("serve"))
        for inst in self.instances:
            if inst["role"] == "capacity-only":
                continue
            node = self.node_index(inst)
            outer, orig = build_kv_transfer(self.plan, self.policy, inst)
            if orig and orig.get("kv_role") and orig["kv_role"] != outer["kv_role"]:
                self.gate("KV-ROLE", "RISK", f"{inst['name']}：原 kv_role={orig['kv_role']} 与 policy {outer['kv_role']} 不一致，已按 policy")
            kv_json = json.dumps(outer, ensure_ascii=False, separators=(",", ":"))
            argv = replace_kv_in_argv(list(inst.get("argv") or []), kv_json)
            # I-019：注入结果同步回 plan（argv 与渲染脚本同源）；kv_before 记录原配置，
            # 同一 plan 重复渲染保持幂等（original_kv 优先取 kv_before，不再二次包裹）。
            if not (isinstance(inst.get("kv_before"), dict) and inst["kv_before"]):
                inst["kv_before"] = copy.deepcopy(orig) if orig else {}
            inst["argv"] = list(argv)
            # 脚本里的权重位置参数写成 $MODEL_PATH（plan.json 仍保留真实路径，供 R22 解析）
            weight = self._weight_path()
            render_argv = [("${MODEL_PATH}" if str(a) == weight else a) for a in argv] if weight else argv
            L = ["#!/bin/bash",
                 f"# 生成：{inst.get('recipe_id') or ''} / {inst['name']}（{inst['role']}，{self.backend} standalone）· 容器内执行",
                 "# 原 serve 参数不改；仅 --kv-transfer-config 换成 MultiConnector，并注入下面的池化 env。",
                 "set -euo pipefail"] + _pool_dir_lines()
            L += ['if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then',
                  '  source /usr/local/Ascend/ascend-toolkit/set_env.sh',
                  'fi']
            # $NODE_IP 这类按节点变化的值（24 号第 9 项）：docker exec 不透传宿主机的 export，
            # 实例 argv/env 引用时在这里按实例所在主机注入（source 00_vars.sh 之后）
            if self._uses_node_ip(inst):
                L.append(f'export NODE_IP="{self.host_of(inst)}"')
            L.append("")
            added = []
            for key, value in (inst.get("env") or {}).items():
                L.append(f"export {key}={sh_arg(value)}")
            # 已池化配置以官方为准（24 号第 6 项 a）：官方 env 里已有的键不注入策略默认值，
            # 策略只补官方没写的键（LD_LIBRARY_PATH / MMC_LOCAL_CONFIG_PATH / HCCL 端口段等）
            official_env = {str(k) for k in (inst.get("env") or {})}
            for line in self._env_lines(extra=pool_env):
                key = line.split("=", 1)[0].replace("export ", "")
                if key in official_env:
                    continue
                L.append(line)
                added.append(key)
            L += ["", "exec " + format_command(render_argv), ""]
            same = self.insts_on(node, (inst["role"],))
            suffix = f"_{inst['name']}" if inst["role"] == "single" and len(same) > 1 else ""
            rel = f"{_SERVE_PREFIX[inst['role']]}_{self.node_names[node]}{suffix}.sh" \
                if inst["role"] == "single" else f"{_SERVE_PREFIX[inst['role']]}_{inst['name']}.sh"
            self.put(root, rel, "\n".join(L))
            self.changes.append({
                "kind": "connector", "target": inst["name"], "file": rel,
                "before": orig, "after": outer,
                "engine_id": outer["engine_id"],
                "source": f"pool_policy.json backends.{self.backend}.connector/p2p"})
            self.changes.append({"kind": "env", "target": inst["name"], "file": rel, "added": added,
                                 "source": "pool_policy.json backends." + self.backend + ".env / fabric_env"})

    # ---- proxy ----
    def _effective_layerwise(self) -> bool:
        """按实际生效的连接器配置判断是否按层传输（24 号第 6 项 c）。

        与 static_gate 的 R13 同口径：MooncakeConnectorV2 子连接器带 use_layerwise 时，
        router 入口必须是按层传输版。不再取 policy 的 p2p.extra 常量——官方保留的 P2P
        连接器现在以官方为准，policy 常量与实际生效配置会不一致。
        """
        for inst in self.instances:
            if inst.get("role") == "capacity-only":
                continue
            try:
                outer, _ = build_kv_transfer(self.plan, self.policy, inst)
            except (KeyError, ValueError, TypeError):
                continue
            for c in (outer.get("kv_connector_extra_config") or {}).get("connectors") or []:
                if isinstance(c, dict) and c.get("kv_connector") == "MooncakeConnectorV2" \
                        and (c.get("kv_connector_extra_config") or {}).get("use_layerwise"):
                    return True
        return False

    def _router_port_from_plan(self) -> int:
        """plan 里 router 的监听端口；没有就用 8000。"""
        for holder in (self.plan.get("router"), (self.plan.get("kv_backend") or {}).get("router"),
                       (self.plan.get("metadata") or {}).get("router")):
            if isinstance(holder, dict):
                argv = holder.get("argv") or []
                if "--port" in argv:
                    try:
                        return int(argv[argv.index("--port") + 1])
                    except (IndexError, ValueError):
                        pass
        return 8000

    @staticmethod
    def _multi_values(argv: List[str], flag: str) -> List[str]:
        if flag not in argv:
            return []
        i = argv.index(flag)
        out = []
        for tok in argv[i + 1:]:
            if str(tok).startswith("--"):
                break
            out.append(str(tok))
        return out

    def _router_endpoints(self, argv: List[str]):
        pre = list(zip(self._multi_values(argv, "--prefiller-hosts"),
                       self._multi_values(argv, "--prefiller-ports")))
        dec = list(zip(self._multi_values(argv, "--decoder-hosts"),
                       self._multi_values(argv, "--decoder-ports")))
        return pre, dec

    @staticmethod
    def _multi_port_count(argv: List[str]) -> int:
        """一个引擎实例暴露的 HTTP 端口数：多端口模式按 dp_local，否则 1。"""
        api = 1
        if "--api-server-count" in argv:
            try:
                api = int(argv[argv.index("--api-server-count") + 1])
            except (IndexError, ValueError):
                api = 1
        if "--data-parallel-multi-port-external-lb" in argv or api > 1:
            if "--data-parallel-size-local" in argv:
                try:
                    return max(1, int(argv[argv.index("--data-parallel-size-local") + 1]))
                except (IndexError, ValueError):
                    return 1
        return 1

    def _actual_router_endpoints(self):
        pre, dec = [], []
        for inst in self.instances:
            argv = inst.get("argv") or []
            if inst["role"] == "prefill" and "--headless" not in argv:
                n = self._multi_port_count(argv)
                port = int(inst.get("port") or 8000)
                for k in range(n):
                    pre.append((self.host_of(inst), str(port + k)))
            elif inst["role"] == "decode":
                n = self._multi_port_count(argv)
                port = int(inst.get("port") or 8000)
                for k in range(n):
                    dec.append((self.host_of(inst), str(port + k)))
        return pre, dec

    def _router_endpoints_match(self, argv: List[str]) -> bool:
        pre, dec = self._router_endpoints(argv)
        if not pre and not dec:
            return True          # 不是 hosts/ports 形式，无法核对，保持官方原样
        actual_pre, actual_dec = self._actual_router_endpoints()
        # router 必须覆盖全部实际端点；多出来的条目（官方 recipe 的扩缩容端口）允许保留，
        # 避免把官方 router 误判成不一致而重建。
        return set(actual_pre) <= set(pre) and set(actual_dec) <= set(dec)

    def _router_source(self) -> Tuple[Optional[List[str]], str, str]:
        """→ (命令 argv, 来源说明, 入口脚本名)。

        plan 里的 router 段来自 recipe；当它描述的 hosts/ports 与实际实例不一致时
        （典型：recipe 按 16 端口多实例写，plan 只起 1 个端口），按实例重建，避免路由打到
        不存在的端口。保持一致时仍用 recipe 原样。
        """
        for holder in (self.plan.get("router"), self.plan["kv_backend"].get("router"),
                       (self.plan.get("metadata") or {}).get("router")):
            if isinstance(holder, dict) and holder.get("argv"):
                argv = list(holder["argv"])
                if self._router_endpoints_match(argv):
                    return argv, str(holder.get("source") or "plan.router"), ""
                self.gate("ROUTER-SYNC", "RISK",
                          "plan router 的 hosts/ports 与实际实例不一致（recipe 可能按多端口描述）；已按实例重建路由参数")
                break
        for inst in (self.plan.get("instances") or []):
            if inst.get("role") == "router" and inst.get("argv"):
                argv = list(inst["argv"])
                if self._router_endpoints_match(argv):
                    return argv, f"实例 {inst['name']}", ""
                self.gate("ROUTER-SYNC", "RISK",
                          "plan router 的 hosts/ports 与实际实例不一致；已按实例重建路由参数")
                break
        entries = json.loads((Path(__file__).resolve().parent / "templates" / "router_entries.json")
                             .read_text(encoding="utf-8"))
        layerwise = self._effective_layerwise()
        kind = "layerwise" if layerwise else "standard"
        pre_h, pre_p, dec_h, dec_p = [], [], [], []
        for inst in self.instances:
            argv = inst.get("argv") or []
            node = self.node_index(inst)
            if inst["role"] == "prefill" and "--headless" not in argv:
                n = self._multi_port_count(argv)
                port = int(inst.get("port") or 8000)
                for k in range(n):
                    pre_h.append(f"$NODE{node}_IP")
                    pre_p.append(str(port + k))
            elif inst["role"] == "decode":
                n = self._multi_port_count(argv)
                port = int(inst.get("port") or 8000)
                for k in range(n):
                    dec_h.append(f"$NODE{node}_IP")
                    dec_p.append(str(port + k))
        if not pre_h or not dec_h:
            return None, "", ""
        argv = (["python", entries[kind], "--host", "0.0.0.0", "--port", "$ROUTER_PORT",
                 "--prefiller-hosts"] + pre_h + ["--prefiller-ports"] + pre_p
                + ["--decoder-hosts"] + dec_h + ["--decoder-ports"] + dec_p)
        return argv, f"plan 无 router 段，按实例推导（入口 {entries[kind]}，取自 standalone 包 / R5）", entries[kind]

    def _proxy(self, root: Path) -> None:
        if not self.insts_on(0) and not self.instances:
            return
        argv, source, entry = self._router_source()
        has_pd = bool(self.prefill_nodes and self.decode_nodes)
        if not argv:
            if has_pd:
                self.uncovered.append("PD 部署但无法确定 router 参数（plan 无 router 段且实例信息不足），未生成 04_proxy.sh / 05_start_proxy.sh")
            return
        if argv and argv[0] == "docker":
            argv = [a for a in argv if a not in ("--rm",)]
            while argv and (argv[0] in ("docker", "run") or argv[0].startswith("--network")
                            or argv[0] == "--entrypoint"):
                argv = argv[1:]
            # 去掉镜像，剩余即容器内命令
            for k, tok in enumerate(argv):
                if _IMAGE.match(tok):
                    argv = argv[k + 1:]
                    break
        # 现场只改 NODE_IPS：把 plan 里的字面 IP 换成 00_vars.sh 的变量
        for i, h in enumerate(self.hosts):
            argv = [f"$NODE{i}_IP" if str(a) == h else a for a in argv]
        L = ["#!/bin/bash",
             "# PD 路由（容器内执行；等所有 P/D 的 /health 返回 200 后再起，见 05_start_proxy.sh）。",
             f"# 参数来源：{source}",
             "set -euo pipefail"] + _pool_dir_lines()
        L += ["", "exec " + format_command(argv), ""]
        self.put(root, "04_proxy.sh", "\n".join(L))
        self.proxy_generated = True
        self.proxy_entry = entry
        self.changes.append({"kind": "router", "target": self.hosts[self.proxy_node],
                             "file": "04_proxy.sh", "argv": argv, "source": source})
        if "推导" in source:
            self.gate("ROUTER-DERIVED", "RISK",
                      f"router 参数为推导值（{os.path.basename(entry)}）；plan 无 router 段，首台确认路由入口与端口")
        targets = []
        for inst in self.instances:
            argv = inst.get("argv") or []
            if inst["role"] in ("prefill", "decode") and "--headless" not in argv:
                node = self.node_index(inst)
                port = int(inst.get("port") or 8000)
                for k in range(self._multi_port_count(argv)):
                    targets.append(f'"http://$NODE{node}_IP:{port + k}/health"')
        name = self.container_name(self.proxy_node)
        S = ["#!/bin/bash",
             "# 启动 PD 路由：先等下面各引擎 /health 返回 200，再在路由节点的容器里执行 04_proxy.sh。",
             "set -euo pipefail"] + _pool_dir_lines()
        S += ["wait_health() {",
              '  local url=$1 tries=${2:-360}',
              '  for ((i = 0; i < tries; i++)); do',
              '    curl --noproxy "*" -sf "$url" >/dev/null 2>&1 && { echo "[OK] $url"; return 0; }',
              '    sleep 10',
              '  done',
              '  echo "[BLOCK] 引擎未就绪：$url"',
              '  return 1',
              '}', ""]
        for t in targets:
            S.append(f"wait_health {t}")
        S += [f'docker exec -d {sh_arg(name)} bash -c "bash $POOL_DIR/04_proxy.sh > $POOL_DIR/logs/04_proxy.log 2>&1"',
              f'echo "[OK] 路由已启动：$NODE{self.proxy_node}_IP:$ROUTER_PORT（容器 {name}）"', ""]
        self.put(root, "05_start_proxy.sh", "\n".join(S))

    # ---- 参数预检 ----
    def _precheck(self, root: Path) -> None:
        self.put(root, "00_precheck_params.sh", self._tmpl("precheck_params.sh.tmpl"))

    # ---- 编排 ----
    def _runners(self, root: Path) -> None:
        for node in range(self.n):
            self.put(root, f"run_node{node}.sh", self._node_runner(node))
        self.put(root, "run_all.sh", self._run_all())

    def _step_impl(self, name: str, node: int) -> Optional[List[str]]:
        """该节点上某一步骤的 shell 实现；返回 None 表示本节点不涉及该步骤。"""
        name_node = self.container_name(node)
        # NODE_IP / NODE_RANK 只在宿主机启动器里导出，docker exec 不会继承；池脚本（master/holder）
        # 依赖它们，必须显式 -e 传进容器，否则会报 “请先 export NODE_IP”。
        ic = ('  docker exec -d -e NODE_IP="$NODE_IP" -e NODE_RANK="$NODE_RANK" "$NAME" '
              'bash -c "bash $POOL_DIR/{script} > $POOL_DIR/logs/{log} 2>&1"')
        metrics_url = self.shellize(self.bpol.get("metrics", {}).get("url") or "")
        if name == "meta" and node == self.p0 and self.backend == "memcache":
            return [ic.format(script="01_meta.sh", log="01_meta.log"),
                    f'  wait_http "{metrics_url}" MetaService || return 1']
        if name == "provider" and self.backend == "memcache":
            # I-013：19002/metrics 由 MetaService 提供，Provider 死活都"就绪"；
            # 改查 Provider 自身的就绪证据（初始化成功日志 + 进程存活）。
            return [ic.format(script="01_provider.sh", log="01_provider.log"),
                    '  wait_provider "$NAME" "$POOL_DIR/logs/01_provider.log" || return 1']
        if name == "etcd" and self.backend == "mooncake" and node == self.p0:
            return ['  bash "$POOL_DIR/01_etcd.sh"']
        if name == "master" and self.backend == "mooncake":
            hosts = [self.hosts[self.p0]]
            if self.ha and self.p1 is not None and self.p1 != self.p0:
                hosts.append(self.hosts[self.p1])
            if self.hosts[node] not in hosts:
                return None
            script = "01_master_ha.sh" if len(hosts) > 1 else "01_master.sh"
            return [ic.format(script=script, log=script.replace(".sh", ".log")),
                    f'  wait_http "http://{self.hosts[node]}:$PORT_MASTER_METRICS/metrics" mooncake_master || return 1']
        if name == "holder" and self.backend == "mooncake":
            return [ic.format(script="01_holder.sh", log="01_holder.log"),
                    '  echo "[..] holder 启动中；段注册完成时间以 master 指标为准（$PER_NODE_DRAM_GB GiB/台 需数分钟）"']
        if name in ("serve_prefill", "serve_decode", "single"):
            role = {"serve_prefill": "prefill", "serve_decode": "decode", "single": "single"}[name]
            insts = self.insts_on(node, (role,))
            if not insts:
                return None
            out = []
            for inst in insts:
                same = self.insts_on(node, (role,))
                suffix = f"_{inst['name']}" if role == "single" and len(same) > 1 else ""
                script = (f"{_SERVE_PREFIX[role]}_{self.node_names[node]}{suffix}.sh" if role == "single"
                          else f"{_SERVE_PREFIX[role]}_{inst['name']}.sh")
                out.append(ic.format(script=script, log=script.replace(".sh", ".log")))
            for inst in insts:
                argv = inst.get("argv") or []
                if "--headless" not in argv:
                    port = int(inst.get("port") or 8000)
                    n = self._multi_port_count(argv)
                    for k in range(n):
                        out.append(f'  wait_health "http://$NODE{node}_IP:{port + k}/health" "{inst["name"]}" || return 1')
            return out
        if name == "router":
            if node != self.proxy_node:
                return None
            return ['  bash "$POOL_DIR/05_start_proxy.sh"']
        return None

    def _node_runner(self, node: int) -> str:
        L = ["#!/bin/bash",
             f"# 节点 {node}（{self.hosts[node]}，{self.node_roles[node] or '未标注角色'}）启动器。",
             "# 用法：bash run_node{N}.sh [步骤...]；不带参数 = 本节点全部步骤（不保证跨机先后，跨机请用 run_all.sh）。",
             "set -euo pipefail"] + _pool_dir_lines()
        L = [x.replace("{N}", str(node)) for x in L]
        L += [f'export NODE_RANK={node}', f'export NODE_IP="$NODE{node}_IP"',
              'mkdir -p "$POOL_DIR/logs"', f'NAME="{self.container_name(node)}"', "",
              'wait_http() {',
              '  local url=$1 what=${2:-service} tries=${3:-360}',
              '  for ((i = 0; i < tries; i++)); do',
              '    curl --noproxy "*" -sf "$url" >/dev/null 2>&1 && { echo "[OK] $what 就绪"; return 0; }',
              '    sleep 10',
              '  done',
              '  echo "[BLOCK] 等待 $what 超时：$url"',
              '  return 1',
              '}',
              'wait_health() {',
              '  local url=$1 what=${2:-engine}',
              '  wait_http "$url" "$what" 360',
              '}',
              '# I-013：Provider 无独立监听端口（19002 是 MetaService 的）；',
              '# 就绪证据 = 初始化成功日志；失败证据 = 报错日志或进程退出。',
              'wait_provider() {',
              '  local name=$1 log=$2 tries=${3:-360}',
              '  for ((i = 0; i < tries; i++)); do',
              '    if grep -q "Successfully initialized Memcache" "$log" 2>/dev/null; then',
              '      echo "[OK] Provider 就绪（$log）"',
              '      return 0',
              '    fi',
              '    if grep -qE "RuntimeError|Assert|Initialize attempt .* failed" "$log" 2>/dev/null; then',
              '      echo "[BLOCK] Provider 启动失败，见 $log"',
              '      return 1',
              '    fi',
              # .129 真机测试 #1：pgrep 竞态——Provider 初始化约 90 秒（mmap 大页 + AICPU 加载），
              # pgrep 单次匹配不到就判退出，实际进程在跑。改为连续 3 次确认才判退出。
              '    alive=$(docker exec "$name" pgrep -f memcache-standalone.py 2>/dev/null | wc -l)',
              '    if [ "$alive" = 0 ]; then',
              '      sleep 10',
              '      alive=$(docker exec "$name" pgrep -f memcache-standalone.py 2>/dev/null | wc -l)',
              '      if [ "$alive" = 0 ]; then',
              '        sleep 10',
              '        alive=$(docker exec "$name" pgrep -f memcache-standalone.py 2>/dev/null | wc -l)',
              '        if [ "$alive" = 0 ]; then',
              '          echo "[BLOCK] Provider 进程已退出（容器 $name，连续 3 次确认），见 $log"',
              '          return 1',
              '        fi',
              '      fi',
              '    fi',
              '    sleep 10',
              '  done',
              '  echo "[BLOCK] 等待 Provider 就绪超时（$log）"',
              '  return 1',
              '}',
              'do_container() {',
              f'  bash "$POOL_DIR/00_prepare.sh" {node}',
              f'  bash "$POOL_DIR/00_container_{self.node_names[node]}.sh"',
              '}', ""]
        names = []
        for name, nodes in self.steps:
            if node in nodes and name not in names:
                names.append(name)
        for name in names:
            impl = self._step_impl(name, node)
            if impl is None:
                continue
            L.append(f"do_{name}() {{")
            L += impl
            L.append("}")
            L.append("")
        L += ['STEP="${1:-all}"', 'case "$STEP" in']
        L.append("  all)")
        L.append("    do_container")
        for name in names:
            impl = self._step_impl(name, node)
            if impl is not None:
                L.append(f"    do_{name}")
        L += ["    ;;"]
        for name in names:
            L.append(f"  {name}) do_{name} ;;")
        L += ['  container) do_container ;;',
              f'  *) echo "用法：bash run_node{node}.sh [all|container|{"|".join(names)}]"; exit 2 ;;',
              "esac", ""]
        self.steps_for_node = getattr(self, "steps_for_node", {})
        self.steps_for_node[node] = names
        return "\n".join(L)

    def _run_all(self) -> str:
        L = ["#!/bin/bash",
             "# 全节点编排：在任一节点（通常 node0）执行；本机直接跑，其它节点 ssh。",
             "# 步骤顺序严格取自 pool_policy.json 的 startup；每一步在所有相关节点完成后才进入下一步。",
             "set -euo pipefail"] + _pool_dir_lines()
        L += ['MY_IPS=" $(hostname -I 2>/dev/null || true) "',
              "run_on() {",
              "  local i=$1 step=$2 ip tgt v",
              '  v="NODE${i}_IP"; ip="${!v}"',
              '  v="NODE${i}_SSH"; tgt="${!v}"',
              '  echo "[..] node$i ($ip) 步骤 $step"',
              '  case "$MY_IPS" in *" $ip "*) bash "$POOL_DIR/run_node${i}.sh" "$step" ;;',
              '    *) ssh "$tgt" "bash \'$POOL_DIR/run_node${i}.sh\' \'$step\'" ;;',
              "  esac",
              "}", ""]
        L.append("# 0) 每台：替换配置占位符 + 起常驻容器")
        for node in range(self.n):
            L.append(f"run_on {node} container")
        for k, (name, nodes) in enumerate(self.steps, 1):
            L.append(f"# {k}) {name}")
            for node in nodes:
                L.append(f"run_on {node} {name}")
            if name in ("provider", "holder"):
                total = (self.bpol.get("metrics") or {}).get("total")
                url = self.shellize((self.bpol.get("metrics") or {}).get("url") or "")
                if total and url:
                    expected = self.dram_gib * GIB * self.n
                    L += ["# 容量层证据：池总量指标应接近 每台容量 × 台数（非阻断，不达标请查 Provider/holder 日志）",
                          f'got=$(curl --noproxy "*" -sf "{url}" | awk \'/^{total}[^ ]*/{{s+=$NF}} END{{printf "%.0f", s}}\')',
                          f'if [ "${{got:-0}}" -lt {int(expected * 0.9)} ]; then',
                          f'  echo "[WARN] 池总量 ${{got:-0}} 字节，低于预期 {expected} 的 90%"',
                          "else",
                          f'  echo "[OK] 池总量 $got 字节（预期 {expected}）"',
                          "fi"]
        L += ['echo "[OK] 全部节点已启动；验收见 README.md 第 5 节"', ""]
        return "\n".join(L)

    # ---- README / manifest ----
    def _plan_dump(self, root: Path) -> None:
        """I-019：随包落一份与渲染脚本同源的 plan（instances[].argv 已含注入后的
        --kv-transfer-config），核对 serve 参数以本文件为准。"""
        self.put(root, "plan.json", json.dumps(self.plan, ensure_ascii=False, indent=2, default=str) + "\n")

    def _readme(self, root: Path) -> None:
        m = self.plan["model"]
        kb = self.plan["kv_backend"]
        title = "MemCache" if self.backend == "memcache" else "Mooncake"
        L = [f"# {self.cluster} · {title} standalone KV POOL 部署包", "",
             "> 由 KV Navigator 1.0 生成。原 recipe 的模型 / 拓扑 / 并行 / 端口参数均未改动，",
             "> 只增加 KV 池：每台一个独立 Provider/holder 贡献容量，vLLM 作为客户端读写共享池。", "",
             "## 1. 来源", "",
             f"- recipe：{', '.join(sorted({str(i.get('recipe_id')) for i in self.instances}))}",
             f"- 模型：{m.get('name')}；镜像：`{self.image}`",
             f"- 池后端：{title} standalone（策略文件 pool_policy.json）；后端实测镜像：`{self.policy['tested_images'].get(self.backend)}`",
             f"- 机型：{self.series}，{self.n} 台，每台 {self.logical_npus} 个逻辑 NPU", "",
             "## 2. 拓扑", "",
             "| 节点 | IP | 角色 | 实例 |", "|---|---|---|---|"]
        for node in range(self.n):
            insts = ", ".join(f"{i['name']}({i['role']})" for i in self.insts_on(node)) or "只贡献池容量"
            L.append(f"| {self.node_names[node]} | {self.hosts[node]} | {self.node_roles[node] or '-'} | {insts} |")
        ssd = f" + {self.ssd_gib} GiB SSD" if self.ssd_on else ""
        L += ["", "## 3. 池容量", "",
              f"- 每台：{self.dram_gib} GiB DRAM{ssd}（{self.dram_gib * GIB} 字节）",
              f"- 整池 DRAM：{kb.get('total_dram_gib', self.dram_gib * self.n)} GiB = {self.dram_gib} GiB × {self.n} 台"
              "（P 和 D 每台都贡献）",
              f"- 容量提供者：{self.bpol.get('capacity_owner', '')}；vLLM 侧配额为 0，只读写共享池",
              "", "## 4. 启动顺序", "",
              "在 node0 上执行 `bash run_all.sh`（需要到各节点的免密 ssh，或先改 00_vars.sh 里的 NODE*_SSH）。",
              "脚本按下列顺序推进，每一步在所有相关节点完成后才进入下一步：", "",
              "```text",
              "0) 每台：00_prepare.sh（替换配置占位符）→ 00_container_<节点>.sh（起常驻容器）"]
        for k, (name, nodes) in enumerate(self.steps, 1):
            script = {"meta": "01_meta.sh", "provider": "01_provider.sh", "etcd": "01_etcd.sh",
                      "master": "01_master_ha.sh / 01_master.sh", "holder": "01_holder.sh",
                      "serve_prefill": "02_P*.sh", "serve_decode": "03_D*.sh", "single": "02_node*.sh",
                      "router": "05_start_proxy.sh → 04_proxy.sh"}.get(name, name)
            L.append(f"{k}) {name}：{', '.join(self.hosts[n] for n in nodes)} → {script}")
        L += ["```", "",
              "只起某台：`bash run_node<N>.sh`（该节点全部步骤），或 `bash run_node<N>.sh <步骤>`。",
              "只贡献容量的节点没有 serve 步骤，只起 Provider/holder。", "",
              "## 5. 验证（三层证据）", "",
              "1. 性能层：有池 / 无池同参数压测，比较平均 TTFT。",
              f"2. 命中层：P 侧 `external_prefix_cache_hits_total / queries_total`（不是本地 `prefix_cache_*`；"
              "D 侧接近 100% 只是传输回显）。",
              f"3. 容量层：`{self.shellize((self.bpol.get('metrics') or {}).get('url') or '')}` 的 "
              f"`{(self.bpol.get('metrics') or {}).get('total', '')}` 应接近整池容量；"
              f"`{(self.bpol.get('metrics') or {}).get('allocated', '')}` 随写入增长。",
              "",
              "硬判据：压测 `Failed requests: 0`；P 日志 `Failed to put=0`、`kvpool hit tokens > 0`；D 日志不应有 `kvpool hit`。", "",
              "## 6. 门禁（生成时）", ""]
        if self.gates:
            for g in self.gates:
                L.append(f"- {g['level']} {g['id']}：{g['msg']}")
        else:
            L.append("- 无")
        for g in self.plan.get("gates") or []:
            L.append(f"- {g.get('level')} {g.get('id')}（plan）：{g.get('msg')}")
        L += ["", "## 7. 注意", "",
              "- configs 里的 `@占位符@` 由 `00_prepare.sh` 在每台机器上替换；不要手改后忘记同步。",
              "- 配置文件里不要写 `${VAR}`（不做 shell 展开）。",
              "- Mooncake standalone：vLLM 客户端 `enable_ssd_offload=false`、`enable_ssd_prefetch=false`，SSD 只归 holder（N05）。",
              "- 起服务前可先在容器里跑 `bash 00_precheck_params.sh` 核对 vLLM 参数是否被当前版本识别。",
              "- 只贡献容量的节点也要先跑 `00_prepare.sh` 和对应的 `00_container_<节点>.sh`。",
              "- `plan.json` 是与脚本同源的最终 plan：`instances[].argv` 已含注入后的 `--kv-transfer-config`（I-019），核对 serve 参数以它为准。",
              "- **排障关键字**：vLLM 报 `MemCache (hybm) store initialization failed ... common cause is Ascend driver version` 时，"
              "先看日志里有没有 `RetireDeviceIp get interface count failed` 或 `Failed to open device transport`——"
              "真因通常是该卡的 RDMA 接口不可用（跨卡通信/网卡配置问题），不是驱动版本。"
              "用 `ls /dev/davinci*` 和 `npu-smi info` 确认卡和进程状态，必要时联系维护侧复位 NPU（.129 真机测试 #5）。", ""]
        if self.uncovered:
            L += ["## 8. 本包未覆盖项", ""] + [f"- {u}" for u in self.uncovered] + [""]
        self.put(root, "README.md", "\n".join(L))

    def _manifest(self, root: Path) -> None:
        files = []
        for rel in sorted(set(self.files)):
            files.append({"path": rel, "sha256": _sha256(root / rel)})
        files.append({"path": "manifest.json", "sha256": None, "note": "本文件不记录自身哈希"})
        manifest = {
            "tool": "KV Navigator 1.0 / kv_navigator.render.deploy",
            "cluster": self.cluster,
            "recipe_ids": sorted({str(i.get("recipe_id")) for i in self.instances}),
            "backend": self.backend,
            "mode": self.plan["kv_backend"].get("mode"),
            "policy_schema": self.policy.get("schema"),
            "image": self.image,
            "tested_image": self.policy["tested_images"].get(self.backend),
            "platform": {"server_type": self.series, "nodes": self.n,
                         "hosts": self.hosts, "logical_npus_per_node": self.logical_npus},
            "capacity": {
                "capacity_owner": self.bpol.get("capacity_owner"),
                "per_node_dram_gib": self.dram_gib,
                "per_node_ssd_gib": self.ssd_gib if self.ssd_on else 0,
                "total_dram_gib": self.dram_gib * self.n,
                "total_ssd_gib": self.ssd_gib * self.n if self.ssd_on else 0,
                "contributing_nodes": self.n,
                "formula": self.policy.get("capacity", {}),
            },
            "startup": [f"{n}@{'+'.join(self.hosts[i] for i in nodes)}" for n, nodes in self.steps],
            "changes": self.changes,
            "gates": self.gates + [dict(g, source="plan") for g in (self.plan.get("gates") or [])],
            "uncovered": self.uncovered,
            "files": files,
        }
        if not self.no_timestamp:
            manifest["generated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        _write(root, "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        self.files.append("manifest.json")


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def render_deploy_bundle(plan: dict, out_dir: Path, no_timestamp: bool = False) -> List[str]:
    """把 plan 渲染成 02_deploy 脚本包，返回写入的相对路径（相对 out_dir）。"""
    out_dir = Path(out_dir)
    policy = load_policy(plan)
    ctx = _Ctx(plan, policy, no_timestamp=no_timestamp)
    root = out_dir / DEPLOY_DIR
    root.mkdir(parents=True, exist_ok=True)
    ctx.build(root)
    return sorted(f"{DEPLOY_DIR}/{rel}" for rel in set(ctx.files))


def derive_backend_variant(plan: dict, backend: str, level: Optional[int] = None,
                           policy: Optional[dict] = None) -> dict:
    """自测辅助：把一份 plan 改写成指定后端 / 级别的样例（不改输入文件）。"""
    policy = policy or load_policy(plan)
    p = copy.deepcopy(plan)
    kb = p["kv_backend"]
    b = policy["backends"][backend]
    kb["type"] = backend
    kb["mode"] = policy["mode"]
    kb["level"] = int(level if level is not None else policy["defaults"]["level"])
    kb["connector"] = {side: _kb.pool_connector(policy, backend, str(p["platform"].get("server_type") or ""), side)
                       for side in ("p", "d")}
    kb["p2p"] = copy.deepcopy(b["p2p"])
    kb["startup"] = list(b["startup"])
    kb["capacity_owner"] = b["capacity_owner"]
    kb["tested_image"] = policy["tested_images"][backend]
    if backend == "mooncake":
        key = "ha" if kb.get("master_ha", policy["defaults"]["master_ha"]) else "single"
        kb["master_addr"] = b["master_addr"][key]
    if kb["level"] >= 3:
        kb["per_node_ssd_gib"] = int(kb.get("per_node_ssd_gib") or policy["defaults"]["mooncake_ssd_per_node_gb"])
        p.setdefault("infra", {}).setdefault("ssd", {})["enabled"] = True
    if "全局唯一" in str(b.get("engine_id_rule", "")):
        for k, inst in enumerate(p.get("instances") or []):
            inst["engine_id"] = str(k)
    return p


def _cli(argv: Optional[List[str]] = None) -> int:
    import argparse
    import yaml
    ap = argparse.ArgumentParser(description="渲染 02_deploy 脚本包（自测用）")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["memcache", "mooncake"])
    ap.add_argument("--level", type=int)
    ap.add_argument("--save-plan", help="改写后的样例 plan 另存路径")
    a = ap.parse_args(argv)
    plan = yaml.safe_load(Path(a.plan).read_text(encoding="utf-8"))
    if a.backend:
        plan = derive_backend_variant(plan, a.backend, a.level)
    if a.save_plan:
        Path(a.save_plan).parent.mkdir(parents=True, exist_ok=True)
        with open(a.save_plan, "w", encoding="utf-8", newline="\n") as fh:
            yaml.safe_dump(plan, fh, allow_unicode=True, sort_keys=False)
    files = render_deploy_bundle(plan, Path(a.out))
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
