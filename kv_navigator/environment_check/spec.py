# -*- coding: utf-8 -*-
"""环境检查规格：plan 字典 → EnvCheckSpec。

渲染层只读取本模块的数据类，不再回头读 plan。

plan 取值以 kv_navigator/contract.py + planner.py 产出的 plan 为准（schema 5.0）：

    platform            server_type(A2/A3/A5) / physical_cards_per_node / hosts[] / nodes
    kv_backend          type(memcache|mooncake) / level(2|3) / per_node_dram_gib
                        / nodes[{name, host, role, container?}]
    infra               ssd{enabled, kind?, path?, devices?} / nic{name}
    model               inference_image
    instances[]         引擎实例：{role(prefill|decode|single|capacity-only), node, host,
                                 container?, kv_transfer_config?}
    param_liveness      params[{name, kind, replaced_by?, renamed_to?}] → expected_params
    cluster.name        与 kv_backend.nodes[].name 一起决定容器名
                        kv_navigator_{cluster}_{node}（与 02 部署包的 00_container_<node>.sh 一致）

可选补充段（plan 目前不产出，由调用方按需附加）：

    envcheck            {skip_heavy, maintenance_window, ports, mongodb}
    kv_transfer_config | pool.kv_transfer_config | instances[].kv_transfer_config
                        dict 或 JSON 字符串；缺省时自补检查改从 serve 脚本里提取

没有 platform.server_type 时按旧形态解读：instances[] / nodes[] 的每一项就是一个节点。

不在上述列表里的键一律忽略，不报错。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

SUPPORTED_HARDWARE = ("A2", "A3", "A5")
SUPPORTED_BACKENDS = ("memcache", "mooncake", "yuanrong")
# capacity-only：只贡献池容量、不起 vLLM 的节点（planner 对多出的节点会这样标）。
SUPPORTED_ROLES = ("prefill", "decode", "single", "capacity-only")

# 上游 rules.json 的链路约束：A2 仅 roce；A3 roce|hccs；A5 仅 ub。
ALLOWED_LINK_TYPES = {
    "A2": ("roce",),
    "A3": ("roce", "hccs"),
    "A5": ("ub",),
}
DEFAULT_LINK_TYPE = {"A2": "roce", "A3": "hccs", "A5": "ub"}

# 每台物理卡数（npu-smi info 第一张表里的 NPU 行数；A3 每卡 2 个 die）。
DEFAULT_NPUS_PER_NODE = {"A2": 8, "A3": 8, "A5": 8}

# 重检查：A3 的 MEM-001 走 mem_scan.py（单次最长 600s，最多扫两遍）；
# HCCS-002 需要 NPU 空闲并起 HCCL all-to-all。其余规则都是秒级只读探测。
HEAVY_RULES = ("MEM-001", "HCCS-002")

# 宿主机预检默认关注的端口：池化 master/meta(50099/9003/19000-19002)、etcd(2379/2380)、
# holder(16600)、serve 与代理端口段(8000-8007)。
DEFAULT_PORTS = (
    50099,
    9003,
    19000,
    19001,
    19002,
    2379,
    2380,
    16600,
    8000,
    8001,
    8002,
    8003,
    8004,
    8005,
    8006,
    8007,
)

# 兜底推导参数（GB / NPU worker），仅在 plan 既没有 per_node_dram_gib 也没有 per_npu_dram_gb 时使用。
DEFAULT_PER_WORKER_GB = 40

# 角色容量系数：P、D 与只贡献容量的节点都按“每台配额”计入（总体设计 12.1 B3）。
ROLE_CAPACITY_FACTOR = {"prefill": 1.0, "decode": 1.0, "single": 1.0, "capacity-only": 1.0}

_HARDWARE_ALIASES = {
    "A2": "A2",
    "910B": "A2",
    "A3": "A3",
    "910": "A3",
    "910C": "A3",
    "A5": "A5",
    "950": "A5",
    "950DT": "A5",
    "950PR": "A5",
}
_BACKEND_ALIASES = {
    "memcache": "memcache",
    "memcache-hybrid": "memcache",
    "mmc": "memcache",
    "mooncake": "mooncake",
    "yuanrong": "yuanrong",
}
_ROLE_ALIASES = {
    "prefill": "prefill",
    "p": "prefill",
    "producer": "prefill",
    "kv_producer": "prefill",
    "decode": "decode",
    "d": "decode",
    "consumer": "decode",
    "kv_consumer": "decode",
    "single": "single",
    "merged": "single",
    "combined": "single",
    "colocated": "single",
    "kv_both": "single",
    "capacity-only": "capacity-only",
    "capacity_only": "capacity-only",
    "capacity": "capacity-only",
}

_CONTAINER_SANITIZE_RE = re.compile(r"[^0-9a-zA-Z]+")


class SpecError(ValueError):
    """plan 缺字段、取值非法或自相矛盾。"""


def _first(mapping: Any, *keys, default=None):
    """按顺序取第一个存在且非 None 的键。"""
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return default


def _section(plan: dict, key: str) -> dict:
    value = plan.get(key)
    return value if isinstance(value, dict) else {}


def _as_bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "y", "on"):
            return True
        if text in ("0", "false", "no", "n", "off"):
            return False
    raise SpecError(f"{label}: 无法识别的布尔值 {value!r}")


def _as_int(value: Any, label: str, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise SpecError(f"{label}: 需要整数，得到 {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str):
        text = value.strip().lower().rstrip("gmb _")
        if not text.isdigit():
            raise SpecError(f"{label}: 需要整数，得到 {value!r}")
        value = int(text)
    if not isinstance(value, int):
        raise SpecError(f"{label}: 需要整数，得到 {value!r}")
    if minimum is not None and value < minimum:
        raise SpecError(f"{label}: {value} 小于下限 {minimum}")
    return value


def normalize_hardware(value: Any) -> str:
    text = str(value if value is not None else "").strip().upper().replace(" ", "")
    if text in _HARDWARE_ALIASES:
        return _HARDWARE_ALIASES[text]
    for prefix in ("910B", "910C", "910", "950DT", "950PR", "950", "A2", "A3", "A5"):
        if text.startswith(prefix):
            return _HARDWARE_ALIASES[prefix]
    return ""


def normalize_backend(value: Any) -> str:
    text = str(value if value is not None else "").strip().lower().replace("_", "-")
    return _BACKEND_ALIASES.get(text, "")


def normalize_role(value: Any) -> str:
    text = str(value if value is not None else "").strip().lower().replace("-", "_")
    if text == "capacity_only":
        return "capacity-only"
    return _ROLE_ALIASES.get(text, "")


def _json_text(value: Any, label: str) -> str:
    """dict → 紧凑 JSON；str → 校验后原样返回；None → ""。"""
    if value is None:
        return ""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SpecError(f"{label}: 不是合法 JSON（{exc.msg}）") from None
        if not isinstance(parsed, dict):
            raise SpecError(f"{label}: 顶层必须是 JSON 对象")
        return text
    raise SpecError(f"{label}: 需要 dict 或 JSON 字符串，得到 {type(value).__name__}")


def container_name(cluster: str, node_name: str) -> str:
    """与 02 部署包一致的容器名：kv_navigator_{cluster}_{node}。"""
    cleaned = _CONTAINER_SANITIZE_RE.sub("_", str(cluster or "")).strip("_").lower()[:40] or "kv_navigator"
    return f"kv_navigator_{cleaned}_{node_name}"


@dataclass
class ExpectedParam:
    """plan 期望出现在 serve 命令行（cli）或启动环境（env）中的一个参数。"""

    name: str
    kind: str = "cli"  # cli | env
    replaced_by: str | None = None  # 版本矩阵给出的替代参数，仅作提示位

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        self.kind = str(self.kind or "cli").strip().lower()
        if self.kind not in ("cli", "env"):
            raise SpecError(f"expected_params[{self.name!r}]: kind 只能是 cli 或 env，得到 {self.kind!r}")
        if not self.name:
            raise SpecError("expected_params: name 不能为空")
        if self.replaced_by is not None:
            self.replaced_by = str(self.replaced_by).strip() or None

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["replaced_by"] is None:
            data.pop("replaced_by")
        return data


@dataclass
class NodeSpec:
    name: str
    role: str
    host: str
    npus: int
    physical_cards: int | None = None  # npu-smi 看到的物理卡数（A3=8，逻辑 NPU=16）
    managed_memory_mb: int | None = None  # None = 渲染时按角色推导
    container: str = ""
    image: str | None = None
    kv_transfer_config_json: str | None = None  # None = 用 spec 级配置
    env: dict = field(default_factory=dict)  # 该节点 serve 的启动环境变量（来自 instances[].env）
    instances: list[str] = field(default_factory=list)  # 该节点上的引擎实例名（用于定位 02 部署包的 serve 脚本）

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SsdSpec:
    enabled: bool = False
    kind: str = "dir"  # dir | device
    path: str = ""
    devices: list[str] = field(default_factory=list)

    def vendor_path(self) -> str:
        """传给上游 --ssd-path 的路径。"""
        return self.path or (self.devices[0] if self.devices else "")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EnvCheckSpec:
    hardware: str
    backend: str
    deployment_mode: str
    link_type: str
    nodes: list[NodeSpec]
    ssd: SsdSpec = field(default_factory=SsdSpec)
    image: str = ""
    expected_params: list[ExpectedParam] = field(default_factory=list)
    nic: str | None = None
    skip_heavy: bool = False
    maintenance_window: bool = False
    kv_transfer_config_json: str = ""
    ports: tuple[int, ...] = DEFAULT_PORTS
    mongodb: dict | None = None
    per_worker_gb: float = DEFAULT_PER_WORKER_GB

    def validate(self) -> "EnvCheckSpec":
        if self.hardware not in SUPPORTED_HARDWARE:
            raise SpecError(f"hardware: 只支持 {SUPPORTED_HARDWARE}，得到 {self.hardware!r}")
        if self.backend not in SUPPORTED_BACKENDS:
            raise SpecError(f"backend: 只支持 {SUPPORTED_BACKENDS}，得到 {self.backend!r}")
        allowed_links = ALLOWED_LINK_TYPES[self.hardware]
        if self.link_type not in allowed_links:
            raise SpecError(f"link_type: {self.hardware} 只支持 {allowed_links}，得到 {self.link_type!r}")
        if self.deployment_mode not in ("single-node", "multi-node"):
            raise SpecError(f"deployment_mode: 只能是 single-node 或 multi-node，得到 {self.deployment_mode!r}")
        if not self.nodes:
            raise SpecError("nodes: 至少需要一个节点")
        names = [node.name for node in self.nodes]
        if len(set(names)) != len(names):
            raise SpecError(f"nodes: 节点名重复 {sorted(name for name in names if names.count(name) > 1)}")
        for node in self.nodes:
            if node.role not in SUPPORTED_ROLES:
                raise SpecError(f"nodes[{node.name}]: role 只能是 {SUPPORTED_ROLES}，得到 {node.role!r}")
            if not node.host:
                raise SpecError(f"nodes[{node.name}]: host 不能为空")
            if node.npus <= 0:
                raise SpecError(f"nodes[{node.name}]: npus 必须大于 0，得到 {node.npus}")
            if managed_memory_mb_for(node, self) <= 0:
                raise SpecError(f"nodes[{node.name}]: managed_memory_mb 必须大于 0")
        if self.deployment_mode == "single-node" and len(self.nodes) != 1:
            raise SpecError("deployment_mode=single-node 时只能有一个节点")
        if self.deployment_mode == "multi-node" and len(self.nodes) < 2:
            raise SpecError("deployment_mode=multi-node 时至少要有两个节点")
        if self.maintenance_window and self.skip_heavy:
            # 维护窗口已批，就没有理由再推迟重检查；以维护窗口为准。
            self.skip_heavy = False
        if self.ssd.enabled:
            if self.backend == "yuanrong":
                raise SpecError("ssd: 上游不支持 --backend yuanrong 搭配 SSD Offload")
            if self.ssd.kind not in ("dir", "device"):
                raise SpecError(f"ssd.kind: 只能是 dir 或 device，得到 {self.ssd.kind!r}")
            if not self.ssd.vendor_path():
                raise SpecError("ssd.enabled=true 时必须给出 ssd.path 或 ssd.devices[0]")
            if self.backend == "memcache" and self.ssd.kind == "dir":
                raise SpecError("ssd: MemCache 的 SSD 路径必须是未挂载的裸设备（kind=device），不接受目录")
        for node in self.nodes:
            _json_text(node.kv_transfer_config_json, f"nodes[{node.name}].kv_transfer_config")
        return self

    def heavy_rules(self) -> tuple[str, ...]:
        return heavy_rules_for(self)

    def node(self, name: str) -> NodeSpec:
        for node in self.nodes:
            if node.name == name:
                return node
        raise SpecError(f"nodes: 没有名为 {name!r} 的节点")

    def to_dict(self) -> dict:
        """写入 envcheck_spec.json 的内容（脚本唯一读取的规格文件）。"""
        data = asdict(self)
        data["ports"] = list(self.ports)
        data["heavy_rules"] = list(self.heavy_rules())
        data["nodes"] = []
        for node in self.nodes:
            item = node.to_dict()
            item["managed_memory_mb"] = managed_memory_mb_for(node, self)
            item["kv_transfer_config_json"] = node.kv_transfer_config_json or self.kv_transfer_config_json
            data["nodes"].append(item)
        data["expected_params"] = [param.to_dict() for param in self.expected_params]
        return data

    @classmethod
    def from_plan(cls, plan: dict) -> "EnvCheckSpec":
        """由 plan 字典构造并校验；任何缺项或矛盾都抛 SpecError。"""
        return from_plan(plan)


def managed_memory_mb_for(node: NodeSpec, spec: EnvCheckSpec) -> int:
    """节点传给上游 --managed-memory-mb 的托管内存。

    优先级：节点显式值（plan 的 per_node_dram_gib）> 角色推导（per_worker_gb × NPU 数 × 角色系数）。
    """
    if node.managed_memory_mb is not None:
        return int(node.managed_memory_mb)
    per_worker_gb = float(spec.per_worker_gb or DEFAULT_PER_WORKER_GB)
    factor = ROLE_CAPACITY_FACTOR.get(node.role, 1.0)
    return int(round(per_worker_gb * 1024 * node.npus * factor))


def heavy_rules_for(spec: EnvCheckSpec | dict) -> tuple[str, ...]:
    """当前规格下会真正变重的上游规则。"""
    hardware = spec["hardware"] if isinstance(spec, dict) else spec.hardware
    link_type = spec["link_type"] if isinstance(spec, dict) else spec.link_type
    heavy = []
    if hardware == "A3":
        heavy.append("MEM-001")  # mem_scan.py，单次最长 600s
    if hardware == "A3" and link_type == "hccs":
        heavy.append("HCCS-002")  # 需 NPU 空闲 + HCCL all-to-all
    return tuple(rule for rule in HEAVY_RULES if rule in heavy)


def node_role(instances: list[dict]) -> str:
    """由节点上的引擎实例推出节点角色。

    single > prefill 与 decode 同机（按合并部署处理）> prefill > decode > capacity-only。
    """
    roles = {str(item.get("role") or "") for item in instances}
    roles.discard("")
    roles.discard("router")
    if "single" in roles or ("prefill" in roles and "decode" in roles):
        return "single"
    for role in ("prefill", "decode"):
        if role in roles:
            return role
    return "capacity-only"


# ---------------------------------------------------------------------------
# plan → spec
# ---------------------------------------------------------------------------


def _plan_hardware(plan: dict) -> tuple[str, str | None]:
    platform = _section(plan, "platform")
    raw = _first(platform, "server_type", "generation", "gen")
    link = _first(platform, "link_type", "link")
    if raw is None:
        raw = plan.get("hardware")
        if isinstance(raw, dict):
            link = link or _first(raw, "link_type", "link")
            raw = _first(raw, "generation", "gen", "hardware", "name")
    hardware = normalize_hardware(raw)
    if not hardware:
        raise SpecError(f"hardware: 缺少或无法识别的代次 {raw!r}（支持 A2/A3/A5、910B、910、950DT/950PR）")
    return hardware, (str(link).strip().lower() if link else None)


def _plan_backend(plan: dict) -> str:
    raw = _first(_section(plan, "kv_backend"), "type", "backend")
    if raw is None:
        raw = plan.get("backend")
        if isinstance(raw, dict):
            raw = _first(raw, "type", "backend")
    backend = normalize_backend(raw)
    if not backend:
        raise SpecError(f"backend: 缺少或无法识别的后端 {raw!r}（支持 memcache/mooncake/yuanrong）")
    return backend


def _plan_nodes_current(plan: dict, hardware: str) -> list[NodeSpec]:
    """schema 5.0：platform + kv_backend.nodes + instances。"""
    platform = _section(plan, "platform")
    kb = _section(plan, "kv_backend")
    hosts = [str(host) for host in (platform.get("hosts") or [])]
    count = _as_int(platform.get("nodes") or len(hosts), "platform.nodes", minimum=1)
    meta_by_index = {index: item for index, item in enumerate(kb.get("nodes") or []) if isinstance(item, dict)}
    physical = _as_int(
        platform.get("physical_cards_per_node") or DEFAULT_NPUS_PER_NODE[hardware], "platform.physical_cards_per_node", minimum=1
    )

    # A3 一台 8 张物理卡 = 16 个逻辑 NPU（npu-smi 也按 16 个 die 报）；envcheck 比的是
    # npu-smi 的可见 NPU 数，所以 NodeSpec.npus 必须用逻辑数，不能用物理卡数。
    logical = _as_int(platform.get("logical_npus_per_node") or physical, "platform.logical_npus_per_node", minimum=1)
    per_node_gib = kb.get("per_node_dram_gib")
    if not per_node_gib:
        per_node_gib = float(kb.get("per_npu_dram_gb") or 0) * logical
    memory_mb = int(float(per_node_gib) * 1024) if per_node_gib else None

    by_index: dict[int, list[dict]] = {}
    for item in plan.get("instances") or []:
        if not isinstance(item, dict):
            continue
        index = item.get("node")
        if not isinstance(index, int):
            host = str(item.get("host") or "")
            index = hosts.index(host) if host in hosts else 0
        by_index.setdefault(index, []).append(item)

    cluster = str(_section(plan, "cluster").get("name") or "kv_navigator")
    nodes: list[NodeSpec] = []
    for index in range(count):
        meta = meta_by_index.get(index, {})
        on_node = by_index.get(index, [])
        name = str(meta.get("name") or f"node{index}").strip()
        host = meta.get("host") or (hosts[index] if index < len(hosts) else None)
        if host is None and on_node:
            host = on_node[0].get("host")
        host = str(host or "").strip()
        container = str(meta.get("container") or meta.get("container_name") or "").strip() or container_name(cluster, name)
        kv_json = None
        env: dict = {}
        instance_names: list[str] = []
        for item in on_node:
            if item.get("name") and item.get("role") != "capacity-only":
                instance_names.append(str(item["name"]))
            if kv_json is None and item.get("kv_transfer_config") is not None:
                kv_json = _json_text(item["kv_transfer_config"], f"instances[{item.get('name', index)}].kv_transfer_config")
            if isinstance(item.get("env"), dict):
                env.update({str(key): str(value) for key, value in item["env"].items()})
        nodes.append(
            NodeSpec(
                name=name,
                role=meta.get("role") if normalize_role(meta.get("role")) else node_role(on_node),
                host=host,
                npus=logical,
                physical_cards=physical,
                managed_memory_mb=memory_mb,
                container=container,
                image=None,
                kv_transfer_config_json=kv_json,
                env=env,
                instances=instance_names,
            )
        )
    return nodes


def _plan_nodes_legacy(plan: dict, hardware: str) -> list[NodeSpec]:
    """旧形态：instances[] / nodes[] 的每一项就是一个节点。"""
    items = plan.get("instances")
    if items is None:
        items = plan.get("nodes")
    if not isinstance(items, list) or not items:
        raise SpecError("instances: 缺少节点列表（instances[] 或 nodes[]）")
    nodes: list[NodeSpec] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise SpecError(f"instances[{index}]: 必须是对象，得到 {type(item).__name__}")
        label = f"instances[{index}]"
        role = normalize_role(item.get("role") if item.get("role") is not None else item.get("kv_role"))
        if not role:
            raise SpecError(f"{label}: role 只能是 prefill/decode/single/capacity-only，得到 {item.get('role')!r}")
        name = str(item.get("name") or item.get("id") or f"{role}-{index}").strip()
        nodes.append(
            NodeSpec(
                name=name,
                role=role,
                host=str(item.get("host") or item.get("ip") or "").strip(),
                npus=_as_int(item.get("npus") or DEFAULT_NPUS_PER_NODE[hardware], f"{label}.npus", minimum=1),
                managed_memory_mb=None if item.get("managed_memory_mb") is None else _as_int(item["managed_memory_mb"], f"{label}.managed_memory_mb", minimum=1),
                container=str(item.get("container") or item.get("container_name") or f"kv-navigator-{name}").strip(),
                image=str(item["image"]).strip() if item.get("image") else None,
                kv_transfer_config_json=None if item.get("kv_transfer_config") is None else _json_text(item["kv_transfer_config"], f"{label}.kv_transfer_config"),
                env={str(key): str(value) for key, value in (item.get("env") or {}).items()},
                instances=[name] if role != "capacity-only" else [],
            )
        )
    return nodes


def _plan_ssd(plan: dict, backend: str) -> SsdSpec:
    raw = _first(_section(plan, "infra"), "ssd")
    if raw is None:
        raw = _first(_section(plan, "storage"), "l3_ssd", "ssd")
    if raw is None:
        raw = plan.get("ssd")
    ssd = SsdSpec()
    if isinstance(raw, dict):
        ssd.enabled = _as_bool(_first(raw, "enabled", "enable", default=False), "ssd.enabled")
        ssd.kind = str(_first(raw, "kind", "type", default="") or "").strip().lower()
        # K1：接受 P/D 分开的落盘路径（path_p / path_d，UI level=3 时提交）；
        # SsdSpec 目前单一 path，PD 两路径不同时取 P 侧（envcheck 在两侧都跑）
        ssd.path = str(_first(raw, "path", "mount_path", "path_p", "path_d", default="") or "").strip()
        devices = _first(raw, "devices", "device", "disks", default=[]) or []
        ssd.devices = [str(device) for device in devices] if isinstance(devices, list) else [str(devices)]
    else:
        ssd.enabled = False
    # 三级池（kv_backend.level == 3）一定需要 SSD，即使 infra.ssd 段没有显式打开。
    level = str(_section(plan, "kv_backend").get("level", "")).strip()
    if level in ("3", "l3", "三级"):
        ssd.enabled = True
    if not ssd.enabled:
        return ssd
    if not ssd.kind:
        # 上游：Mooncake 接受目录或块设备；MemCache 只接受未挂载的裸设备。
        ssd.kind = "device" if backend == "memcache" else "dir"
    if ssd.devices and ssd.kind == "dir" and not ssd.path:
        ssd.kind = "device"
    if not ssd.path and not ssd.devices and ssd.kind == "dir":
        ssd.path = "/data2/mooncake_kv"  # Mooncake 三级默认目录（总体设计 §4）
    return ssd


def _plan_expected_params(plan: dict) -> list[ExpectedParam]:
    raw = plan.get("expected_params")
    if raw is None:
        raw = _section(plan, "param_liveness").get("params")
    if raw is None:
        raw = _first(_section(plan, "pool"), "expected_params")
    params: list[ExpectedParam] = []
    for index, item in enumerate(raw or [], start=1):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            raise SpecError(f"expected_params[{index}]: 需要 {{name, kind}} 或字符串，得到 {type(item).__name__}")
        try:
            params.append(
                ExpectedParam(
                    name=str(item.get("name") or ""),
                    kind=str(item.get("kind") or "cli"),
                    replaced_by=_first(item, "replaced_by", "replacement", "renamed_to"),
                )
            )
        except SpecError as exc:
            raise SpecError(f"expected_params[{index}]: {exc}") from None
    return params


def from_plan(plan: dict) -> EnvCheckSpec:
    """由 plan 字典构造并校验 EnvCheckSpec；任何缺项或矛盾都抛 SpecError。"""
    if not isinstance(plan, dict):
        raise SpecError(f"plan: 需要字典，得到 {type(plan).__name__}")
    hardware, plan_link = _plan_hardware(plan)
    backend = _plan_backend(plan)
    platform = _section(plan, "platform")
    kb = _section(plan, "kv_backend")
    infra = _section(plan, "infra")
    envcheck = _section(plan, "envcheck")
    nodes = _plan_nodes_current(plan, hardware) if platform.get("server_type") is not None else _plan_nodes_legacy(plan, hardware)

    raw_mode = _first(plan, "deployment_mode", "deploy_mode") or _first(envcheck, "deployment_mode")
    if raw_mode is None:
        deployment_mode = "multi-node" if len(nodes) > 1 else "single-node"
    else:
        deployment_mode = str(raw_mode).strip().lower().replace("_", "-")
        deployment_mode = {"single": "single-node", "one-node": "single-node", "multi": "multi-node", "pd": "multi-node"}.get(
            deployment_mode, deployment_mode
        )
    link_type = (plan_link or "").strip().lower() or DEFAULT_LINK_TYPE[hardware]

    image = _first(_section(plan, "model"), "inference_image") or kb.get("tested_image") or plan.get("image") or infra.get("image")
    image = str(image).strip() if image else ""

    def _nic_name(value):
        """plan 里的 nic 可能是 {name, source} 结构或它的字符串形式；只取真实网卡名。"""
        if isinstance(value, dict):
            value = value.get("name")
        if isinstance(value, str) and value.strip().startswith("{"):
            try:
                import ast
                value = ast.literal_eval(value).get("name")
            except (ValueError, SyntaxError, AttributeError):
                value = None
        return str(value).strip() if value else None

    nic = _nic_name(_first(_section(infra, "nic"), "name")) or _nic_name(_section(infra, "nic"))
    if nic is None:
        nic = _nic_name(_first(plan, "nic", "ifname", "iface_name"))
    if nic is None:
        nic = _nic_name(_first(infra, "nic", "ifname"))

    ports = envcheck.get("ports")  # 显式给出空列表同样报错，不悄悄退回默认
    if ports is None:
        ports = DEFAULT_PORTS
    if not isinstance(ports, (list, tuple)) or not ports:
        raise SpecError("envcheck.ports: 需要非空端口列表")
    ports_tuple = tuple(_as_int(port, f"envcheck.ports[{index}]", minimum=1) for index, port in enumerate(ports))

    mongodb = _first(plan, "mongodb") or _first(envcheck, "mongodb") or _first(_section(plan, "pool"), "mongodb")
    if mongodb is not None and not isinstance(mongodb, dict):
        raise SpecError("mongodb: 需要 {enabled, host, port} 对象")
    if isinstance(mongodb, dict) and mongodb.get("enabled") is None:
        mongodb = dict(mongodb, enabled=True)

    kv_json = _json_text(
        _first(plan, "kv_transfer_config") or _first(_section(plan, "pool"), "kv_transfer_config", "kv_connector_config") or kb.get("kv_transfer_config"),
        "kv_transfer_config",
    )

    return EnvCheckSpec(
        hardware=hardware,
        backend=backend,
        deployment_mode=deployment_mode,
        link_type=link_type,
        nodes=nodes,
        ssd=_plan_ssd(plan, backend),
        image=image,
        expected_params=_plan_expected_params(plan),
        nic=nic,
        skip_heavy=_as_bool(_first(envcheck, "skip_heavy", default=plan.get("skip_heavy", False)), "envcheck.skip_heavy"),
        maintenance_window=_as_bool(
            _first(envcheck, "maintenance_window", default=plan.get("maintenance_window", False)), "envcheck.maintenance_window"
        ),
        kv_transfer_config_json=kv_json,
        ports=ports_tuple,
        mongodb=mongodb,
    ).validate()
