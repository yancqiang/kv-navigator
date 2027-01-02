# -*- coding: utf-8 -*-
"""池化配置审计（离线、确定性）：把 legacy mutex.yaml 中 pending_review 的池类规则迁成可执行检查。

入口：``audit(bundle_dir) -> {"ok", "findings", "by_rule", "skipped"}``。

设计原则（与 ``script_audit`` 保持一致，但互不依赖）：
- 只读 ``<bundle>/02_deploy`` 下的生成物：``configs/mmc-*.conf``、``configs/mooncake_*.json``、
  ``00_vars.sh``、``01_master*.sh`` / ``01_holder.sh`` / ``01_etcd.sh`` / ``01_meta.sh`` /
  ``01_provider.sh``、``02_*.sh`` / ``03_*.sh``（serve 脚本）、``00_container_*.sh``、``run_all.sh``。
- **只报 BLOCK 的证据要硬**（字段缺失 / 值不一致）；软约束报 RISK。
- **没有证据就 skip**：模型架构未知、配置键不存在、语义无法从 bundle 判定时一律不猜，
  宁可漏拦也不误拦官方 recipe。skip 的 legacy_id 与原因见 ``SKIPPED``，并与
  ``audit/agent_pool_mapping.yaml`` 一一对应（由 pytest 交叉校验）。
- 规则编号从 **R60** 起，避免与 ``script_audit`` 的 R19–R45 冲突。
- 所有 ``@PLACEHOLDER@`` / ``$VAR`` 都按 ``00_vars.sh`` 解析后再比较，避免把占位符误判成不一致。

legacy_id -> R 编号的映射见 ``audit/agent_pool_mapping.yaml``。
"""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# legacy_id 映射：implemented -> R 编号；skipped -> 原因（无证据/不适用）
# ---------------------------------------------------------------------------

# legacy_id -> (R 编号, 级别, 摘要)
RULE_MAP: Dict[str, Tuple[str, str, str]] = {
    "C17": ("R60", "RISK", "use_layerwise / layerwise_prefetch_layers 不得写在 --additional-config"),
    "C28": ("R61", "RISK", "master_server_address 跨文件一致；tenant_id 多处须逐字一致"),
    "C31": ("R62", "RISK", "Mooncake 水位比例 eviction_high_watermark_ratio ∈ (0,1)"),
    "C39": ("R63", "RISK", "enable_ssd_offload=true 时必须显式设 MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"),
    "C43": ("R64", "RISK", "AscendStoreConnector 的 backend 只能有一种；memcache/mooncake 配置不得并存"),
    "MX03": ("R65", "RISK", "FabricMem 开启时 MC_STORE_USE_HUGEPAGE 无效（设了也白设）"),
    "MX45": ("R66", "RISK", "storage.enabled 与 SSD/ubsio 变量必须一致；纯 DRAM 池应 storage.enabled=false"),
    "RQ01": ("R67", "BLOCK", "backend=mooncake 时必须设置 MOONCAKE_CONFIG_PATH 且文件存在"),
    "RQ04": ("R68", "BLOCK", "MC_STORE_CLUSTER_ID 必须等于 master --cluster_id"),
    "RQ06": ("R69", "BLOCK", "A3：P/D 与 store client 都开 FabricMem，容器挂载 hccn.conf"),
    "RQ11": ("R70", "RISK", "ascend 协议下 local_buffer_size 不得按 DRAM 总量设置"),
    "RQ13": ("R71", "BLOCK", "standalone：vLLM 不贡献容量(global_segment_size=0)，holder 先于 vLLM 启动"),
    "RQ16": ("R72", "RISK", "D 读池必须显式开启；默认 D 不读池(enable_lookup=false)"),
    "RQ17": ("R73", "RISK", "只有 D 也 lookup 时 save_decode_cache 才有意义"),
    "RQ30": ("R74", "RISK", "meta_service_url 与 config_store_url 全集群同址，D 也指向 P"),
    "RQ32": ("R75", "BLOCK", "standalone provider 的 dram.size 必须 > 0（否则空 mediaType 被旧 MetaService 拒 -3004）"),
    "RQ35": ("R76", "RISK", "MemCache 每节点 dram.size > 680GiB 时提示 A3 未打补丁的 HCCS 交织限制（仅 WARN）"),
    "RQ37": ("R77", "RISK", "MultiConnector 中直传 child 必须排在池连接器之前"),
    "PD01": ("R78", "BLOCK", "同机 P/D 的 lookup_rpc_port 必须不同（IPC 路径按端口+dp_rank 生成）"),
    "PD05": ("R79", "BLOCK", "MemCache 各配置的 max.dram.size 必须一致"),
}

# legacy_id -> 原因（无证据 / 不适用，不实现）
SKIPPED: Dict[str, str] = {
    "C11": "需要模型权重大小与卡总显存/显存余量，bundle 无法可靠计算（依赖模型架构），不实现",
    "C13": "tiered_pooling_mode 键在本仓库配置/模板中不存在，无法定位",
    "C35": "ssd_offload_path / MOONCAKE_OFFLOAD_FILE_STORAGE_PATH 不在生成物（纯 DRAM 池），且无法从 bundle 判定物理盘归属",
    "MX13": "HiSparse 开关不在 bundle 中，无法识别该场景",
    "MX29": "未指明具体被弃用的连接器名，无法定位检查对象",
    "MX34": "连接器版本注册已由 render/script_audit.py 的 R33（连接器注册表）覆盖，避免重复",
    "MX44": "与 23 号池化 SOP『官方 recipe 参数不动』冲突；MemCache 典配 D 关 prefix caching 非普适口径",
    "RQ03": "MemCache 池 + MooncakeConnectorV2(P2P) 生成物未起 mooncake_master（既有设计），与规则冲突、证据不足，避免误拦",
    "RQ08": "SSD 关闭，ssd_offload_path 不在生成物；已装 Mooncake 是否支持 setup() 的 SSD offload 无法从 bundle 判定",
    "RQ09": "SSD 关闭，MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE 等键不在生成物",
    "RQ14": "embedded 模式（vLLM 贡献容量）本仓库默认不生成；standalone 下不适用",
    "RQ15": "A2 专用（store client 单独卡避开 vLLM）；A3 standalone holder 设计为与 vLLM 共卡；跨节点 RoCE 无法从 bundle 判定",
    "RQ19": "HiSparse 场景无法从 bundle 识别",
    "RQ20": "shared pool 标记不在 bundle 中",
    "RQ22": "SFA 标记不在 bundle 中",
    "RQ25": "无权威 MemCache 依赖库版本下限数值，bundle 也不记录库版本",
    "RQ26": "无权威 Mooncake 依赖版本下限数值，bundle 也不记录库版本",
    "RQ29": "A2 专用；bundle 无大页配置项，无法判定",
    "PD08": "『三项』具体内容未定义，无法实现",
    "PD09": "与 RQ16（R72，D 默认不读池）重复，避免重复计数",
}

# ---------------------------------------------------------------------------
# 基础 IO / 解析
# ---------------------------------------------------------------------------

def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _deploy(root: Path) -> Path:
    return root / "02_deploy"


def _configs(root: Path) -> Path:
    return _deploy(root) / "configs"


def _vars(root: Path) -> Dict[str, str]:
    """解析 00_vars.sh 的 ``export KEY=VALUE``（去引号，保留原值）。"""
    out: Dict[str, str] = {}
    for m in re.finditer(r"(?m)^\s*export\s+([A-Z_][A-Z0-9_]*)=(.*)$",
                         _read(_deploy(root) / "00_vars.sh")):
        out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def _resolve(value: Any, vars_: Dict[str, str]) -> str:
    """把 ``@VAR@`` / ``${VAR}`` / ``$VAR`` 按 vars 展开（多轮，处理链式引用）。"""
    s = str(value).strip().strip('"').strip("'")
    for _ in range(10):
        new = re.sub(r"@([A-Z0-9_]+)@", lambda m: vars_.get(m.group(1), m.group(0)), s)
        new = re.sub(r"\$\{([A-Z0-9_]+)\}", lambda m: vars_.get(m.group(1), m.group(0)), new)
        new = re.sub(r"\$([A-Z0-9_]+)", lambda m: vars_.get(m.group(1), m.group(0)), new)
        if new == s:
            break
        s = new
    return s


def _to_bytes(text: Any) -> Optional[int]:
    m = re.match(r"^\s*([0-9.]+)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)?\s*$", str(text), re.I)
    if not m:
        return None
    mult = {"B": 1, "KB": 1 << 10, "KIB": 1 << 10, "MB": 1 << 20, "MIB": 1 << 20,
            "GB": 1 << 30, "GIB": 1 << 30, "TB": 1 << 40, "TIB": 1 << 40}.get(
                (m.group(2) or "B").upper(), 1)
    return int(float(m.group(1)) * mult)


def _parse_conf(text: str) -> Dict[str, str]:
    """解析 ``key = value`` 形式的 MemCache conf（key 含点，值去空白）。"""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def _conf_get(conf: Dict[str, str], suffix: str) -> Optional[str]:
    """按 key 后缀取值（``local_service.dram.size`` 等）。"""
    for k, v in conf.items():
        if k == suffix or k.endswith("." + suffix):
            return v
    return None


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(_read(path))
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# serve 脚本 / argv 解析
# ---------------------------------------------------------------------------

def _logical(text: str) -> str:
    return text.replace("\\\r\n", " ").replace("\\\n", " ")


def _exec_argv(text: str) -> List[str]:
    m = re.search(r"(?m)^\s*exec\s+(.+)$", _logical(text))
    if not m:
        return []
    try:
        return shlex.split(m.group(1))
    except ValueError:
        return []


def _flags(argv: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    i = 0
    while i < len(argv):
        a = str(argv[i])
        if a.startswith("--"):
            if "=" in a:
                k, v = a.split("=", 1)
                out[k] = v
                i += 1
            elif i + 1 < len(argv) and not str(argv[i + 1]).startswith("--"):
                out[a] = str(argv[i + 1])
                i += 2
            else:
                out[a] = "<on>"
                i += 1
        else:
            i += 1
    return out


def _env(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for m in re.finditer(r"(?m)^\s*export\s+([A-Z_][A-Z0-9_]*)=(.*)$", text):
        out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def _serves(root: Path) -> List[Tuple[Path, Dict[str, str]]]:
    out: List[Tuple[Path, Dict[str, str]]] = []
    d = _deploy(root)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("0[23]_*.sh")):
        text = _read(p)
        if "exec vllm" not in text:
            continue
        out.append((p, _flags(_exec_argv(text))))
    return out


def _kvcfg(flags: Dict[str, str]) -> Optional[Dict[str, Any]]:
    raw = flags.get("--kv-transfer-config")
    if not raw or raw == "<on>":
        return None
    try:
        cfg = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return cfg if isinstance(cfg, dict) else None


def _children(cfg: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """MultiConnector 的子连接器（保持数组顺序）。"""
    if not isinstance(cfg, dict):
        return []
    extra = cfg.get("kv_connector_extra_config")
    if not isinstance(extra, dict):
        return []
    return [c for c in extra.get("connectors") or [] if isinstance(c, dict)]


def _store_holders(cfg: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """所有 AscendStoreConnector 连接器（含 MultiConnector 内嵌与顶层单连接器）。"""
    out = []
    if not isinstance(cfg, dict):
        return out
    for h in [cfg] + _children(cfg):
        if str(h.get("kv_connector")) == "AscendStoreConnector":
            out.append(h)
    return out


def _extra(holder: Dict[str, Any]) -> Dict[str, Any]:
    e = holder.get("kv_connector_extra_config")
    return e if isinstance(e, dict) else {}


def _backends(cfg: Optional[Dict[str, Any]]) -> set:
    return {str(_extra(h).get("backend")) for h in _store_holders(cfg)
            if _extra(h).get("backend")}


def _series_of(root: Path) -> Optional[str]:
    """从容器名/label 或 serve 头注释识别代次（A2/A3/A5）。"""
    d = _deploy(root)
    for p in sorted(d.glob("00_container_*.sh")):
        m = re.search(r"kv[_-]navigator[_-]*(?:kv[_-]navigator[_-])?(a[235])[_-]", _read(p), re.I)
        if m:
            return m.group(1).upper()
    for p in sorted(d.glob("0[23]_*.sh")):
        m = re.search(r"ascend_(a[235])_", _read(p), re.I)
        if m:
            return m.group(1).upper()
    return None


def _finding(rule: str, level: str, file: str, msg: str) -> Dict[str, str]:
    return {"rule": rule, "level": level, "file": file, "msg": msg}


# ---------------------------------------------------------------------------
# 各项检查（返回 findings 列表）
# ---------------------------------------------------------------------------

def _check_additional_config(serves, root: Path) -> List[Dict[str, str]]:
    """R60 / C17：use_layerwise / layerwise_prefetch_layers 只能出现在 kv-transfer-config。"""
    out = []
    banned = ("use_layerwise", "layerwise_prefetch_layers")
    for path, flags in serves:
        raw = flags.get("--additional-config")
        if not raw or raw == "<on>":
            continue
        try:
            obj = json.loads(raw)
        except (ValueError, TypeError):
            continue
        hit = sorted({k for k in banned if k in _all_json_keys(obj)})
        if hit:
            out.append(_finding("R60", "RISK", path.name,
                                "additional-config 出现 %s，应只在 --kv-transfer-config 的 AscendStoreConnector 内" % ",".join(hit)))
    return out


def _all_json_keys(obj: Any) -> set:
    keys: set = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _all_json_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            keys |= _all_json_keys(v)
    return keys


def _check_master_consistency(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R61 / C28：master_server_address（或 meta/config_store 地址）跨文件一致；tenant 多处须一致。"""
    out = []
    cfgs = _configs(root)
    # MemCache：meta_service_url 在 local/standalone/meta 三份里必须一致（按 var 解析后比较）
    mc_files = [cfgs / "mmc-local.conf", cfgs / "mmc-standalone.conf", cfgs / "mmc-meta.conf"]
    meta_vals = []
    for p in mc_files:
        if p.is_file():
            v = _conf_get(_parse_conf(_read(p)), "meta_service_url")
            if v:
                meta_vals.append((p.name, _resolve(v, vars_)))
    if len({v for _, v in meta_vals}) > 1:
        out.append(_finding("R61", "RISK", "configs",
                            "MemCache meta_service_url 跨文件不一致：%s" %
                            "; ".join("%s=%s" % (n, v) for n, v in meta_vals)))
    # Mooncake：client json / holder json / holder.sh 的 master_server_address 必须一致
    mk = []
    cj = _load_json(cfgs / "mooncake_client.json")
    hj = _load_json(cfgs / "mooncake_holder.json")
    if cj and cj.get("master_server_address"):
        mk.append(("mooncake_client.json", _resolve(cj["master_server_address"], vars_)))
    if hj and hj.get("master_server_address"):
        mk.append(("mooncake_holder.json", _resolve(hj["master_server_address"], vars_)))
    holder = _deploy(root) / "01_holder.sh"
    if holder.is_file():
        f = _flags(_exec_argv(_read(holder)))
        if f.get("--master_server_address") and f["--master_server_address"] != "<on>":
            mk.append(("01_holder.sh", _resolve(f["--master_server_address"], vars_)))
    if len({v for _, v in mk}) > 1:
        out.append(_finding("R61", "RISK", "configs",
                            "Mooncake master_server_address 跨文件不一致：%s" %
                            "; ".join("%s=%s" % (n, v) for n, v in mk)))
    # tenant_id：若在多个脚本里出现且取值不同 → RISK
    tenants = []
    d = _deploy(root)
    for p in sorted(d.glob("01_*.sh")) + sorted(d.glob("0[23]_*.sh")):
        t = _read(p)
        for m in re.finditer(r"--tenant_id[= ]+([^\s\"']+)", t):
            tenants.append((p.name, m.group(1)))
    if len({v for _, v in tenants}) > 1:
        out.append(_finding("R61", "RISK", "configs",
                            "tenant_id 取值不一致：%s" % "; ".join("%s=%s" % (n, v) for n, v in tenants)))
    return out


def _master_script(root: Path) -> Optional[Path]:
    d = _deploy(root)
    for pat in ("01_master_ha.sh", "01_master.sh", "01_master*.sh"):
        hits = sorted(d.glob(pat)) if "*" in pat else ([d / pat] if (d / pat).is_file() else [])
        if hits:
            return hits[0]
    return None


def _check_watermark(root: Path) -> List[Dict[str, str]]:
    """R62 / C31：Mooncake 水位比例必须是 (0,1) 浮点。"""
    out = []
    master = _master_script(root)
    if not master:
        return out
    f = _flags(_exec_argv(_read(master)))
    raw = f.get("--eviction_high_watermark_ratio")
    if not raw or raw == "<on>":
        return out
    try:
        ratio = float(raw)
    except (TypeError, ValueError):
        return out
    if not (0.0 < ratio < 1.0):
        out.append(_finding("R62", "RISK", master.name,
                            "eviction_high_watermark_ratio=%s 不在 (0,1) 区间（Mooncake 用 0~1 浮点）" % raw))
    return out


def _check_ssd_local_buffer(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R63 / C39：Mooncake 开 SSD offload 时必须显式设 MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES。"""
    out = []
    cj = _load_json(_configs(root) / "mooncake_client.json")
    if not cj or cj.get("enable_ssd_offload") is not True:
        return out
    d = _deploy(root)
    blob = ""
    for p in [d / "01_holder.sh"] + sorted(d.glob("0[23]_*.sh")):
        if p.is_file():
            blob += _read(p)
    if "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES" not in blob:
        out.append(_finding("R63", "RISK", "mooncake_client.json",
                            "enable_ssd_offload=true 但未显式设置 MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"))
    return out


def _check_backend_mix(root: Path, serves) -> List[Dict[str, str]]:
    """R64 / C43：同一池 backend 只能一种；memcache 与 mooncake 配置不得并存。"""
    out = []
    backends: set = set()
    for _, flags in serves:
        backends |= _backends(_kvcfg(flags))
    if len(backends) > 1:
        out.append(_finding("R64", "RISK", "02_deploy",
                            "AscendStoreConnector 出现多种 backend：%s" % ",".join(sorted(backends))))
    cfgs = _configs(root)
    has_mc = (cfgs / "mmc-local.conf").is_file() or (cfgs / "mmc-standalone.conf").is_file()
    has_mk = (cfgs / "mooncake_client.json").is_file() or (cfgs / "mooncake_holder.json").is_file()
    if has_mc and has_mk:
        out.append(_finding("R64", "RISK", "configs",
                            "configs 下同时存在 MemCache(.conf) 与 Mooncake(.json) 池配置，疑似后端混用"))
    return out


def _check_fabric_hugepage(root: Path) -> List[Dict[str, str]]:
    """R65 / MX03：FabricMem 开启时 MC_STORE_USE_HUGEPAGE 无效。"""
    out = []
    d = _deploy(root)
    for p in sorted(d.glob("01_*.sh")) + sorted(d.glob("0[23]_*.sh")):
        env = _env(_read(p))
        fab = env.get("ASCEND_ENABLE_USE_FABRIC_MEM", "")
        hp = env.get("MC_STORE_USE_HUGEPAGE", "")
        if _truthy(fab) and _truthy(hp):
            out.append(_finding("R65", "RISK", p.name,
                                "ASCEND_ENABLE_USE_FABRIC_MEM=1 时 MC_STORE_USE_HUGEPAGE 无效"))
            break
    return out


def _truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _check_storage_enabled(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R66 / MX45：storage.enabled 与 SSD/ubsio 变量一致。"""
    out = []
    cfgs = _configs(root)
    confs = {}
    for name in ("mmc-local.conf", "mmc-standalone.conf"):
        p = cfgs / name
        if p.is_file():
            confs[name] = _parse_conf(_read(p))
    if not confs:
        return out
    storage_on = {n: _truthy(_conf_get(c, "storage.enabled") or "false") for n, c in confs.items()}
    ssd_on = _truthy(vars_.get("SSD_ENABLED", "false"))
    has_ubsio = any(_conf_get(c, "ubsio.standalone.device_count") or _conf_get(c, "ubsio.disk.path")
                    for c in confs.values())
    if any(storage_on.values()):
        if not ssd_on:
            out.append(_finding("R66", "RISK", "configs",
                                "storage.enabled=true 但 00_vars.sh SSD_ENABLED=false，三级缓存配置不一致"))
        if not has_ubsio:
            out.append(_finding("R66", "RISK", "configs",
                                "storage.enabled=true 但缺少 ubsio.* 设备配置，三级缓存无法落地"))
    elif ssd_on:
        out.append(_finding("R66", "RISK", "configs",
                            "SSD_ENABLED=true 但 storage.enabled=false，SSD 配置未生效"))
    return out


def _check_mooncake_config_path(root: Path, serves) -> List[Dict[str, str]]:
    """R67 / RQ01：backend=mooncake 时必须设 MOONCAKE_CONFIG_PATH 且文件存在。"""
    out = []
    uses_mooncake = any("mooncake" in _backends(_kvcfg(flags)) for _, flags in serves)
    if not uses_mooncake:
        return out
    d = _deploy(root)
    targets = [(p, _read(p)) for p, _ in serves]
    holder = d / "01_holder.sh"
    if holder.is_file():
        targets.append((holder, _read(holder)))
    cfgs = _configs(root)
    for p, text in targets:
        env = _env(text)
        val = env.get("MOONCAKE_CONFIG_PATH")
        if not val:
            out.append(_finding("R67", "BLOCK", p.name,
                                "backend=mooncake 但未设置 MOONCAKE_CONFIG_PATH"))
            continue
        rel = val.split("configs/", 1)[-1].strip('"').strip("'")
        if not (cfgs / rel).is_file() and not any(cfgs.glob("mooncake_*.json")):
            out.append(_finding("R67", "BLOCK", p.name,
                                "MOONCAKE_CONFIG_PATH 指向的 %s 不存在" % rel))
    return out


def _check_cluster_id(root: Path, serves, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R68 / RQ04：MC_STORE_CLUSTER_ID == master --cluster_id。"""
    out = []
    master = _master_script(root)
    if not master:
        return out
    mflags = _flags(_exec_argv(_read(master)))
    cluster = mflags.get("--cluster_id")
    if not cluster or cluster == "<on>":
        return out
    cluster = _resolve(cluster, vars_)
    d = _deploy(root)
    scripts = [(p, _read(p)) for p, _ in serves]
    holder = d / "01_holder.sh"
    if holder.is_file():
        scripts.append((holder, _read(holder)))
    for p, text in scripts:
        env = _env(text)
        cid = env.get("MC_STORE_CLUSTER_ID")
        if cid is None:
            continue
        cid = _resolve(cid, vars_)
        if cid != cluster:
            out.append(_finding("R68", "BLOCK", p.name,
                                "MC_STORE_CLUSTER_ID=%s ≠ master --cluster_id=%s" % (cid, cluster)))
    return out


def _check_fabricmem_a3(root: Path, serves) -> List[Dict[str, str]]:
    """R69 / RQ06：A3 下 P/D 与 store client 都开 FabricMem，容器挂载 hccn.conf。"""
    out = []
    if _series_of(root) != "A3":
        return out
    d = _deploy(root)
    for p, text in [(p, _read(p)) for p, _ in serves]:
        if not _truthy(_env(text).get("ASCEND_ENABLE_USE_FABRIC_MEM", "")):
            out.append(_finding("R69", "BLOCK", p.name,
                                "A3 池化需 P/D 开 ASCEND_ENABLE_USE_FABRIC_MEM=1，本脚本未设置"))
    for name in ("01_holder.sh", "01_provider.sh"):
        p = d / name
        if p.is_file() and not _truthy(_env(_read(p)).get("ASCEND_ENABLE_USE_FABRIC_MEM", "")):
            out.append(_finding("R69", "BLOCK", name,
                                "A3 池化需 store client 开 ASCEND_ENABLE_USE_FABRIC_MEM=1"))
    containers = sorted(d.glob("00_container_*.sh"))
    if containers and not any("/etc/hccn.conf" in _read(p) for p in containers):
        out.append(_finding("R69", "BLOCK", "00_container_*.sh",
                            "A3 FabricMem 需容器挂载 /etc/hccn.conf，容器脚本未挂载"))
    return out


def _check_local_buffer(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R70 / RQ11：ascend 协议下 local_buffer_size 不得 ≥ 每节点 DRAM 总量。"""
    out = []
    cfgs = _configs(root)
    cj = _load_json(cfgs / "mooncake_client.json")
    if not cj or str(cj.get("protocol")) != "ascend":
        return out
    lb = _to_bytes(_resolve(cj.get("local_buffer_size", ""), vars_))
    if lb is None:
        return out
    holder = _load_json(cfgs / "mooncake_holder.json") or {}
    seg = _to_bytes(_resolve(holder.get("global_segment_size", ""), vars_))
    if seg is None:
        seg = _to_bytes(_resolve("%sGB" % vars_.get("PER_NODE_DRAM_GB", ""), vars_))
    if seg is not None and seg > 0 and lb >= seg:
        out.append(_finding("R70", "RISK", "mooncake_client.json",
                            "ascend 协议下 local_buffer_size(%s) ≥ 每节点 DRAM(%s)，不应按 DRAM 总量设置"
                            % (cj.get("local_buffer_size"), holder.get("global_segment_size"))))
    return out


def _check_standalone_contrib(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R71 / RQ13：standalone 下 vLLM 不贡献容量；holder 先于 vLLM 启动。"""
    out = []
    d = _deploy(root)
    holder = d / "01_holder.sh"
    cj = _load_json(_configs(root) / "mooncake_client.json")
    if not holder.is_file() or not cj:
        return out
    # vLLM 客户端（共享 mooncake_client.json）的 global_segment_size 必须为 0
    gs = str(cj.get("global_segment_size", "")).strip().strip('"').strip("'")
    if gs not in ("0", "0GB", "0GiB"):
        out.append(_finding("R71", "BLOCK", "mooncake_client.json",
                            "standalone 下 vLLM 不贡献容量，global_segment_size 应为 0，实际 %s" % gs))
    # holder 必须先于 vLLM（run_all.sh 步骤顺序）
    run_all = d / "run_all.sh"
    if run_all.is_file():
        lines = _read(run_all).splitlines()
        holder_idx = _first_step_line(lines, ("holder",))
        serve_idx = _first_step_line(lines, ("serve_prefill", "serve_decode", "serve_p", "serve_d"))
        if holder_idx is not None and serve_idx is not None and holder_idx > serve_idx:
            out.append(_finding("R71", "BLOCK", "run_all.sh",
                                "holder 步骤排在 serve 之后；holder 必须先于同设备 vLLM 启动"))
    return out


def _first_step_line(lines: List[str], needles) -> Optional[int]:
    for i, ln in enumerate(lines):
        if any(n in ln for n in needles) and "run_on" in ln:
            return i
    return None


def _check_d_lookup(serves) -> List[Dict[str, str]]:
    """R72 / RQ16：D 读池必须显式开启，默认 D 不读池（enable_lookup=false）。"""
    out = []
    for path, flags in serves:
        if not path.name.startswith("03_"):
            continue
        cfg = _kvcfg(flags)
        for h in _store_holders(cfg):
            extra = _extra(h)
            if str(extra.get("enable_lookup")).lower() == "true":
                out.append(_finding("R72", "RISK", path.name,
                                    "D 侧 AscendStoreConnector enable_lookup=true：D 读池需显式确认（默认 D 不读池）"))
    return out


def _check_save_decode_cache(serves) -> List[Dict[str, str]]:
    """R73 / RQ17：save_decode_cache=true 但 enable_lookup=false 时无意义。"""
    out = []
    for path, flags in serves:
        if not path.name.startswith("03_"):
            continue
        cfg = _kvcfg(flags)
        for h in _store_holders(cfg):
            extra = _extra(h)
            if str(extra.get("save_decode_cache")).lower() == "true" and \
                    str(extra.get("enable_lookup")).lower() != "true":
                out.append(_finding("R73", "RISK", path.name,
                                    "save_decode_cache=true 但 enable_lookup=false，该配置无意义"))
    return out


def _host_of(url: str) -> str:
    s = url.strip()
    s = re.sub(r"^[a-z0-9]+://", "", s, flags=re.I)
    # 去掉 tcp:// / http:// 后取 host:port 的 host 段
    if ":" in s:
        s = s.rsplit(":", 1)[0]
    return s


def _check_memcache_urls(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R74 / RQ30：meta_service_url 与 config_store_url 同址，D 也指向 P。"""
    out = []
    cfgs = _configs(root)
    local = cfgs / "mmc-local.conf"
    meta = cfgs / "mmc-meta.conf"
    if not local.is_file():
        return out
    lconf = _parse_conf(_read(local))
    meta_url = _conf_get(lconf, "meta_service_url")
    store_url = _conf_get(lconf, "config_store_url")
    if not meta_url or not store_url:
        return out
    mh = _host_of(_resolve(meta_url, vars_))
    sh = _host_of(_resolve(store_url, vars_))
    if mh != sh:
        out.append(_finding("R74", "RISK", "mmc-local.conf",
                            "meta_service_url host=%s 与 config_store_url host=%s 不同址" % (mh, sh)))
    # D 客户端应指向 P（与 meta 同址）
    if meta.is_file():
        mconf = _parse_conf(_read(meta))
        pm = _conf_get(mconf, "meta_service_url")
        if pm and _host_of(_resolve(pm, vars_)) != mh:
            out.append(_finding("R74", "RISK", "mmc-local.conf",
                                "客户端(D) meta_service_url host=%s 未指向 MetaService(P) host=%s" % (mh, _host_of(_resolve(pm, vars_)))))
    return out


def _check_provider_dram(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R75 / RQ32：standalone provider 的 dram.size 必须 > 0。"""
    out = []
    standalone = _configs(root) / "mmc-standalone.conf"
    if not standalone.is_file():
        return out
    conf = _parse_conf(_read(standalone))
    raw = _conf_get(conf, "dram.size")
    if raw is None:
        return out
    val = _to_bytes(_resolve(raw, vars_))
    if val is not None and val <= 0:
        out.append(_finding("R75", "BLOCK", "mmc-standalone.conf",
                            "standalone provider dram.size=%s ≤ 0，空 mediaType 会被旧 MetaService 拒(-3004)" % raw))
    return out


def _check_memcache_dram_warn(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R76 / RQ35：MemCache 每节点 dram.size > 680GiB 时提示 A3 未打补丁 HCCS 交织限制（仅 WARN）。"""
    out = []
    if _series_of(root) != "A3":
        return out
    standalone = _configs(root) / "mmc-standalone.conf"
    if not standalone.is_file():
        return out
    raw = _conf_get(_parse_conf(_read(standalone)), "dram.size")
    if raw is None:
        return out
    val = _to_bytes(_resolve(raw, vars_))
    if val is not None and val > 680 * (1 << 30):
        out.append(_finding("R76", "RISK", "mmc-standalone.conf",
                            "每节点 dram.size=%s > 680GiB：A3 未打补丁时受 HCCS 地址交织限制（680GB 非通用上限，仅提示）" % raw))
    return out


def _check_connector_order(serves) -> List[Dict[str, str]]:
    """R77 / RQ37：MultiConnector 中直传 child 必须排在池连接器之前。"""
    out = []
    for path, flags in serves:
        children = _children(_kvcfg(flags))
        if len(children) < 2:
            continue
        names = [str(c.get("kv_connector")) for c in children]
        store = [i for i, n in enumerate(names) if n == "AscendStoreConnector"]
        direct = [i for i, n in enumerate(names) if n not in ("AscendStoreConnector", "MultiConnector")]
        if store and direct and min(store) < min(direct):
            out.append(_finding("R77", "RISK", path.name,
                                "池连接器(AscendStoreConnector)排在直传连接器之前，请求会被池先接管"))
    return out


def _check_pd_lookup_port(root: Path, serves, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R78 / PD01：同机 P/D 的 lookup_rpc_port 必须不同（跨机不冲突，不拦）。"""
    out = []
    p_hosts = {vars_.get("HOST_P0"), vars_.get("HOST_P1")} - {None, ""}
    d_hosts = {vars_.get("HOST_D0"), vars_.get("HOST_D1")} - {None, ""}
    if not (p_hosts & d_hosts):
        return out  # P/D 不在同一台机器，IPC 路径不冲突
    p_ports, d_ports = set(), set()
    for path, flags in serves:
        for h in _store_holders(_kvcfg(flags)):
            port = str(_extra(h).get("lookup_rpc_port", "0"))
            (p_ports if path.name.startswith("02_") else d_ports).add(port)
    if p_ports & d_ports:
        out.append(_finding("R78", "BLOCK", "02_deploy",
                            "P/D 同机且 lookup_rpc_port 相同(%s)，IPC 路径冲突" % ",".join(sorted(p_ports & d_ports))))
    return out


def _check_max_dram(root: Path, vars_: Dict[str, str]) -> List[Dict[str, str]]:
    """R79 / PD05：MemCache 各配置的 max.dram.size 必须一致。"""
    out = []
    cfgs = _configs(root)
    vals = []
    for name in ("mmc-local.conf", "mmc-standalone.conf"):
        p = cfgs / name
        if p.is_file():
            raw = _conf_get(_parse_conf(_read(p)), "max.dram.size")
            if raw is not None:
                vals.append((name, _to_bytes(_resolve(raw, vars_)) or raw))
    if len(vals) >= 2 and len({v for _, v in vals}) > 1:
        out.append(_finding("R79", "BLOCK", "configs",
                            "max.dram.size 不一致：%s" % "; ".join("%s=%s" % (n, v) for n, v in vals)))
    return out


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def audit(bundle_dir: str | Path) -> Dict[str, Any]:
    root = Path(bundle_dir)
    vars_ = _vars(root)
    serves = _serves(root)

    findings: List[Dict[str, str]] = []
    findings += _check_additional_config(serves, root)
    findings += _check_master_consistency(root, vars_)
    findings += _check_watermark(root)
    findings += _check_ssd_local_buffer(root, vars_)
    findings += _check_backend_mix(root, serves)
    findings += _check_fabric_hugepage(root)
    findings += _check_storage_enabled(root, vars_)
    findings += _check_mooncake_config_path(root, serves)
    findings += _check_cluster_id(root, serves, vars_)
    findings += _check_fabricmem_a3(root, serves)
    findings += _check_local_buffer(root, vars_)
    findings += _check_standalone_contrib(root, vars_)
    findings += _check_d_lookup(serves)
    findings += _check_save_decode_cache(serves)
    findings += _check_memcache_urls(root, vars_)
    findings += _check_provider_dram(root, vars_)
    findings += _check_memcache_dram_warn(root, vars_)
    findings += _check_connector_order(serves)
    findings += _check_pd_lookup_port(root, serves, vars_)
    findings += _check_max_dram(root, vars_)

    by_rule: Dict[str, int] = {}
    for f in findings:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1

    skipped = [{"id": lid, "reason": reason} for lid, reason in SKIPPED.items()]
    return {
        "ok": not any(f["level"] == "BLOCK" for f in findings),
        "findings": findings,
        "by_rule": by_rule,
        "skipped": skipped,
    }
