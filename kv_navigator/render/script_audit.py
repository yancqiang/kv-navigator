# -*- coding: utf-8 -*-
"""生成后脚本审计（离线、确定性）：检查渲染/池化注入之后的部署脚本。

覆盖 19 号/24 号实证缺口：
- R19 连接器拓扑声明（prefill/decode 的 tp/dp/pp/pcp）与实际命令行一致；
- R20 注入后版本存活（flag 在镜像版本里 absent → BLOCK）；
- R21 占位符/关键变量不能为空；
- R22 容器必需设备/挂载/网络参数；
- R24 JSON 参数类型（enable_fused_mc2 必须是 2/3 整数，不是 bool）；
- R26 router 的 prefiller/decoder 端口必须在对应 serve 脚本里存在。

入口：`kernel.audit_bundle(dir)` 会先跑 static_gate，再跑本模块并合并结果。
"""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import knowledge_base as kb

_VERSION = re.compile(r"(v\d+\.\d+\.\d+(?:rc\d+)?(?:\.post\d+)?)")
_PLACEHOLDER = re.compile(r"@[A-Z0-9_]+@|\{\{[A-Z0-9_]+\}\}|__[A-Z0-9_]{3,}__")
_CONTAINER_REQUIRED = ("/dev/davinci_manager", "/dev/hisi_hdc", "--net=host",
                       "/usr/local/Ascend/driver")


def _logical(text: str) -> str:
    return text.replace("\\\r\n", " ").replace("\\\n", " ")


def _exec_argv(text: str) -> List[str]:
    m = re.search(r"(?m)^\s*exec\s+(.+)$", _logical(text))
    if not m:
        return []
    try:
        argv = shlex.split(m.group(1))
    except ValueError:
        return []
    return argv[1:] if argv and argv[0] == "exec" else argv


def _flags(argv: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    i = 0
    while i < len(argv):
        a = str(argv[i])
        if a.startswith("--"):
            flag = a.split("=", 1)[0]
            if "=" in a:
                out[flag] = a.split("=", 1)[1]
                i += 1
            elif i + 1 < len(argv) and not str(argv[i + 1]).startswith("--"):
                out[flag] = str(argv[i + 1])
                i += 2
            else:
                out[flag] = "<on>"
                i += 1
        else:
            i += 1
    return out


def _multi(argv: List[str], flag: str) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(argv):
        if str(argv[i]) == flag:
            i += 1
            while i < len(argv) and not str(argv[i]).startswith("--"):
                out.append(str(argv[i]))
                i += 1
            continue
        i += 1
    return out


def _int(value: Any, default: int = 1) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def _serve_scripts(root: Path) -> List[Tuple[Path, Dict[str, str]]]:
    out = []
    deploy = root / "02_deploy"
    if not deploy.is_dir():
        return out
    for p in sorted(deploy.glob("*.sh")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "exec vllm" not in text:
            continue
        out.append((p, _flags(_exec_argv(text))))
    return out


def _image_of(root: Path) -> str:
    plan = root / "02_deploy" / "plan.json"
    if plan.is_file():
        try:
            doc = json.loads(plan.read_text(encoding="utf-8"))
            return str((doc.get("model") or {}).get("inference_image") or "")
        except (ValueError, OSError):
            pass
    vars_ = root / "02_deploy" / "00_vars.sh"
    if vars_.is_file():
        m = re.search(r"(?m)^\s*export\s+IMAGE=['\"]?([^'\"\s]+)", vars_.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
    return ""


def _finding(rule: str, level: str, file: str, msg: str) -> Dict[str, str]:
    return {"rule": rule, "level": level, "file": file, "msg": msg}


def _check_connector(path: Path, flags: Dict[str, str]) -> List[Dict[str, str]]:
    raw = flags.get("--kv-transfer-config")
    if not raw or raw == "<on>":
        return []
    try:
        cfg = json.loads(raw)
    except (ValueError, TypeError):
        return [_finding("R19", "BLOCK", path.name, "kv-transfer-config 不是合法 JSON")]
    actual = {
        "tp": _int(flags.get("--tensor-parallel-size")),
        "dp": _int(flags.get("--data-parallel-size-local") or flags.get("--data-parallel-size")),
        "pp": _int(flags.get("--pipeline-parallel-size")),
        "pcp": _int(flags.get("--prefill-context-parallel-size")),
    }
    holders = [cfg] + [c for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
                       if isinstance(c, dict)]
    # 只核对本脚本角色对应的那一段：P 脚本（kv_producer）对 prefill 声明，D 脚本（kv_consumer）对 decode；
    # kv_both/未知才两段都核对。此前两段都核对，P 脚本会被 decode 声明误判（DS4.1 1P1D 实测）。
    role = str(cfg.get("kv_role") or "")
    sides = (("decode",) if role == "kv_consumer" else
             ("prefill",) if role == "kv_producer" else ("prefill", "decode"))
    out = []
    for holder in holders:
        extra = holder.get("kv_connector_extra_config")
        if not isinstance(extra, dict):
            continue
        for sec in sides:
            d = extra.get(sec)
            if not isinstance(d, dict):
                continue
            for key, decl in (("tp_size", "tp"), ("dp_size", "dp"), ("pp_size", "pp"), ("pcp_size", "pcp")):
                if key in d and _int(d[key]) != actual[decl]:
                    out.append(_finding("R19", "BLOCK", path.name,
                                        "%s.%s=%s，实际 %s=%s" % (sec, key, d[key], decl, actual[decl])))
    return out


def _check_json_types(path: Path, flags: Dict[str, str]) -> List[Dict[str, str]]:
    out = []
    add = flags.get("--additional-config")
    if add and add != "<on>":
        try:
            obj = json.loads(add)
            if "enable_fused_mc2" in obj and isinstance(obj["enable_fused_mc2"], bool):
                out.append(_finding("R24", "BLOCK", path.name,
                                    "additional-config.enable_fused_mc2 是 bool，官方取值为 2/3 整数"))
        except (ValueError, TypeError):
            out.append(_finding("R24", "BLOCK", path.name, "additional-config 不是合法 JSON"))
    for flag, key in (("--speculative-config", "num_speculative_tokens"),
                      ("--eplb-config", "num_redundant_experts")):
        raw = flags.get(flag)
        if not raw or raw == "<on>":
            continue
        try:
            obj = json.loads(raw)
            if key in obj and not isinstance(obj[key], int):
                out.append(_finding("R24", "BLOCK", path.name, "%s.%s 不是整数" % (flag, key)))
        except (ValueError, TypeError):
            out.append(_finding("R24", "BLOCK", path.name, "%s 不是合法 JSON" % flag))
    return out


def _check_version(path: Path, flags: Dict[str, str], image: str) -> List[Dict[str, str]]:
    m = _VERSION.search(image or "")
    if not m:
        return []
    ver = m.group(1)
    out = []
    for flag in flags:
        rec = kb.matrix_lookup("vllm_ascend_params", flag)
        if not rec:
            continue
        state = (rec.get("versions") or {}).get(ver)
        if state == "absent":
            out.append(_finding("R20", "BLOCK", path.name, "%s 在 %s 不存在" % (flag, ver)))
    return out


def _check_containers(root: Path) -> List[Dict[str, str]]:
    out = []
    deploy = root / "02_deploy"
    if not deploy.is_dir():
        return out
    for p in sorted(deploy.glob("00_container_*.sh")):
        text = p.read_text(encoding="utf-8", errors="replace")
        for token in _CONTAINER_REQUIRED:
            if token not in text:
                out.append(_finding("R22", "BLOCK", p.name, "容器脚本缺少 %s" % token))
    return out


def _check_placeholders(root: Path) -> List[Dict[str, str]]:
    """configs 里的 @VAR@ 由 00_prepare.sh 在运行时替换：只查“有没有对应替换规则”，
    不把 00_prepare.sh 自己的 sed 模式当成残留。"""
    out = []
    deploy = root / "02_deploy"
    prepare = deploy / "00_prepare.sh"
    prepare_text = prepare.read_text(encoding="utf-8", errors="replace") if prepare.is_file() else ""
    cfg_dir = deploy / "configs"
    if cfg_dir.is_dir():
        for p in sorted(cfg_dir.iterdir()):
            if p.suffix not in (".conf", ".json") or not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for name in sorted(set(re.findall(r"@([A-Z][A-Z0-9_]*)@", text))):
                if "@%s@" % name not in prepare_text:
                    out.append(_finding("R21", "BLOCK", p.name,
                                        "占位符 @%s@ 没有对应的替换规则（00_prepare.sh）" % name))
    for sub in ("02_deploy", "01_envcheck"):
        d = root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.sh")):
            text = p.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(r"\{\{[A-Z0-9_]+\}\}", text):
                out.append(_finding("R21", "BLOCK", p.name, "未替换占位符 %s" % m.group(0)))
            for key in ("IMAGE", "IFACE_NAME", "MODEL_PATH"):
                if re.search(r"(?m)^\s*export\s+%s=(['\"])\1\s*$" % key, text):
                    out.append(_finding("R21", "BLOCK", p.name, "%s 为空" % key))
    return out


def _check_router(root: Path, serves: List[Tuple[Path, Dict[str, str]]]) -> List[Dict[str, str]]:
    proxy = root / "02_deploy" / "04_proxy.sh"
    if not proxy.is_file():
        return []
    argv = _exec_argv(proxy.read_text(encoding="utf-8", errors="replace"))
    pf_ports = _multi(argv, "--prefiller-ports")
    dc_ports = _multi(argv, "--decoder-ports")

    def _ports(f: Dict[str, str]) -> set:
        try:
            port = int(f.get("--port") or 0)
        except ValueError:
            return set()
        if not port:
            return set()
        n = 1
        try:
            api = int(f.get("--api-server-count") or 1)
        except ValueError:
            api = 1
        if f.get("--data-parallel-multi-port-external-lb") is not None or api > 1:
            try:
                n = max(1, int(f.get("--data-parallel-size-local") or 1))
            except ValueError:
                n = 1
        return {str(port + k) for k in range(n)}

    p_ports = set().union(*[_ports(f) for p, f in serves if p.name.startswith("02_")]) \
        if any(p.name.startswith("02_") for p, _ in serves) else set()
    d_ports = set().union(*[_ports(f) for p, f in serves if p.name.startswith("03_")]) \
        if any(p.name.startswith("03_") for p, _ in serves) else set()
    out = []
    for port in pf_ports:
        if port not in p_ports:
            out.append(_finding("R26", "BLOCK", proxy.name, "prefiller 端口 %s 在 P serve 脚本里不存在" % port))
    for port in dc_ports:
        if port not in d_ports:
            out.append(_finding("R26", "BLOCK", proxy.name, "decoder 端口 %s 在 D serve 脚本里不存在" % port))
    return out


def _json_keys(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _json_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _json_keys(v)


def _check_connector_registry(path: Path, flags: Dict[str, str], image: str) -> List[Dict[str, str]]:
    from .. import data_assets
    m = _VERSION.search(image or "")
    if not m:
        return []
    allowed = data_assets.connectors_of(m.group(1))
    if allowed is None:
        return []
    raw = flags.get("--kv-transfer-config")
    if not raw or raw == "<on>":
        return []
    try:
        cfg = json.loads(raw)
    except (ValueError, TypeError):
        return [_finding("R33", "BLOCK", path.name, "kv-transfer-config 不是合法 JSON")]
    names = []
    if cfg.get("kv_connector"):
        names.append(str(cfg["kv_connector"]))
    for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []:
        if isinstance(c, dict) and c.get("kv_connector"):
            names.append(str(c["kv_connector"]))
    return [_finding("R33", "BLOCK", path.name, "连接器 %s 未在 %s 注册" % (n, m.group(1)))
            for n in names if n not in allowed]


def _check_forbidden(path: Path, flags: Dict[str, str], image: str) -> List[Dict[str, str]]:
    from .. import data_assets
    m = _VERSION.search(image or "")
    if not m:
        return []
    forbid = set(data_assets.forbidden_of(m.group(1)))
    if not forbid:
        return []
    repl = data_assets.key_replacements()
    out = []
    for flag, raw in flags.items():
        if not raw or raw == "<on>" or not str(raw).lstrip().startswith("{"):
            continue
        try:
            obj = json.loads(raw)
        except (ValueError, TypeError):
            continue
        for key in sorted(set(_json_keys(obj))):
            if key in forbid:
                out.append(_finding("R34", "BLOCK", path.name,
                                    "%s 在 %s 禁止%s" % (key, m.group(1),
                                                          "，替代 %s" % repl[key] if key in repl else "")))
    return out


def _check_pd_transfer(serves: List[Tuple[Path, Dict[str, str]]]) -> List[Dict[str, str]]:
    """C16：PD 两侧都必须写 --kv-transfer-config（注入后检查，plan 期太早）。"""
    p = [f for path, f in serves if path.name.startswith("02_")]
    d = [f for path, f in serves if path.name.startswith("03_")]
    if not p or not d:
        return []
    out = []
    for label, flags in (("P", p[0]), ("D", d[0])):
        if not flags.get("--kv-transfer-config"):
            out.append(_finding("R36", "BLOCK", "02_deploy",
                                "%s 侧没有 --kv-transfer-config（C16）" % label))
    return out


def _check_master_port(root: Path) -> List[Dict[str, str]]:
    """C27：master 端口与 client 的 master_server_address 一致（HA 走 etcd 时跳过）。"""
    vars_ = root / "02_deploy" / "00_vars.sh"
    if not vars_.is_file():
        return []
    text = vars_.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"(?m)^\s*export\s+PORT_MASTER_RPC=(\d+)", text)
    a = re.search(r"(?m)^\s*export\s+MASTER_ADDR=[\"']?([^\"'\s]+)", text)
    if not m or not a:
        return []
    addr = a.group(1)
    if addr.startswith("etcd://") or ":" not in addr:
        return []
    port = addr.rsplit(":", 1)[-1]
    if port != m.group(1):
        return [_finding("R37", "BLOCK", "00_vars.sh",
                         "MASTER_ADDR 端口 %s ≠ PORT_MASTER_RPC %s（C27）" % (port, m.group(1)))]
    return []


def _check_pool_switches(root: Path) -> List[Dict[str, str]]:
    """C12：client 开 SSD offload 时，holder 必须同时 --enable_offload=true。"""
    client = root / "02_deploy" / "configs" / "mooncake_client.json"
    holder = root / "02_deploy" / "01_holder.sh"
    if not client.is_file() or not holder.is_file():
        return []
    text = client.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'"enable_ssd_offload"\s*:\s*(true|false)', text)
    if not m or m.group(1) != "true":
        return []
    if "--enable_offload=false" in holder.read_text(encoding="utf-8", errors="replace"):
        return [_finding("R38", "BLOCK", "01_holder.sh",
                         "client enable_ssd_offload=true，但 holder --enable_offload=false（C12）")]
    return []


def _gb(text: str, key: str) -> Optional[float]:
    m = re.search(r"%s\s*=\s*([0-9.]+)\s*GB" % re.escape(key), text)
    return float(m.group(1)) if m else None


def _check_memcache_capacity(root: Path) -> List[Dict[str, str]]:
    """C33/C34：MemCache max.dram.size ≥ holder dram.size；world_size ≥ 节点数。"""
    deploy = root / "02_deploy"
    client = deploy / "configs" / "mmc-local.conf"
    holder = deploy / "configs" / "mmc-standalone.conf"
    if not client.is_file() or not holder.is_file():
        return []
    ctext = client.read_text(encoding="utf-8", errors="replace")
    htext = holder.read_text(encoding="utf-8", errors="replace")
    max_dram = _gb(ctext, "max.dram.size") or _gb(htext, "max.dram.size")
    holder_dram = _gb(htext, "dram.size")
    if holder_dram is None and "@PER_NODE_DRAM_GB@" in htext:
        vars_ = deploy / "00_vars.sh"
        if vars_.is_file():
            m = re.search(r"(?m)^\s*export\s+PER_NODE_DRAM_GB=(\d+)",
                          vars_.read_text(encoding="utf-8", errors="replace"))
            if m:
                holder_dram = float(m.group(1))
    out = []
    if max_dram is not None and holder_dram is not None and max_dram < holder_dram:
        out.append(_finding("R41", "BLOCK", "mmc-local.conf",
                            "max.dram.size=%gGB < holder dram.size=%gGB（C33）" % (max_dram, holder_dram)))
    wm = re.search(r"world_size\s*=\s*(\d+)", ctext)
    nodes = len(list(deploy.glob("00_container_*.sh")))
    if wm and nodes and int(wm.group(1)) < nodes:
        out.append(_finding("R42", "BLOCK", "mmc-local.conf",
                            "world_size=%s < 节点数 %d（C34）" % (wm.group(1), nodes)))
    return out


def _check_memcache_urls(root: Path) -> List[Dict[str, str]]:
    """C30：MemCache meta/config_store/metrics 三个 URL 必须成组配置。"""
    d = root / "02_deploy" / "configs"
    client = d / "mmc-local.conf"
    meta = d / "mmc-meta.conf"
    if not client.is_file():
        return []
    blob = client.read_text(encoding="utf-8", errors="replace")
    if meta.is_file():
        blob += meta.read_text(encoding="utf-8", errors="replace")
    missing = [k for k in ("meta_service_url", "config_store_url", "metrics_url") if k not in blob]
    return [_finding("R43", "BLOCK", "mmc-local.conf",
                     "MemCache 三 URL 未成组配置，缺 %s（C30）" % ",".join(missing))] if missing else []


def _check_ssd_path(root: Path) -> List[Dict[str, str]]:
    """C32：enable_ssd_offload=true 时必须配 ssd_offload_path。"""
    client = root / "02_deploy" / "configs" / "mooncake_client.json"
    if not client.is_file():
        return []
    text = client.read_text(encoding="utf-8", errors="replace")
    if re.search(r'"enable_ssd_offload"\s*:\s*true', text) and "ssd_offload_path" not in text:
        return [_finding("R44", "BLOCK", "mooncake_client.json",
                         "enable_ssd_offload=true 但没有 ssd_offload_path（C32）")]
    return []


def _to_bytes(text: str) -> Optional[int]:
    m = re.match(r"^\s*([0-9.]+)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)?\s*$", str(text), re.I)
    if not m:
        return None
    mult = {"B": 1, "KB": 1 << 10, "KIB": 1 << 10, "MB": 1 << 20, "MIB": 1 << 20,
            "GB": 1 << 30, "GIB": 1 << 30, "TB": 1 << 40, "TIB": 1 << 40}.get((m.group(2) or "B").upper(), 1)
    return int(float(m.group(1)) * mult)


def _check_local_buffer(root: Path, serves: List[Tuple[Path, Dict[str, str]]]) -> List[Dict[str, str]]:
    """C10：Mooncake client local_buffer_size 与 env MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES 一致。"""
    client = root / "02_deploy" / "configs" / "mooncake_client.json"
    if not client.is_file():
        return []
    text = client.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'"local_buffer_size"\s*:\s*"([^"]+)"', text)
    if not m:
        return []
    val = m.group(1)
    if val.startswith("@"):
        vars_ = root / "02_deploy" / "00_vars.sh"
        if vars_.is_file():
            vm = re.search(r"(?m)^\s*export\s+LOCAL_BUFFER=\"?([^\"\s]+)",
                           vars_.read_text(encoding="utf-8", errors="replace"))
            if vm:
                val = vm.group(1)
    lb = _to_bytes(val)
    if lb is None:
        return []
    for path, _ in serves:
        t = path.read_text(encoding="utf-8", errors="replace")
        em = re.search(r"(?m)^\s*export\s+MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=(\d+)", t)
        if em:
            eb = _to_bytes(em.group(1))
            if eb is not None and eb != lb:
                return [_finding("R45", "BLOCK", path.name,
                                 "local_buffer_size=%s 与 env=%s 不一致（C10）" % (lb, eb))]
    return []


def _check_hashseed(serves: List[Tuple[Path, Dict[str, str]]]) -> List[Dict[str, str]]:
    """RQ21：PYTHONHASHSEED 必须为 0。"""
    out = []
    for path, _ in serves:
        t = path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"(?m)^\s*export\s+PYTHONHASHSEED=(\S+)", t)
        if m and m.group(1).strip("\"'") != "0":
            out.append(_finding("R46", "BLOCK", path.name,
                                "PYTHONHASHSEED=%s，必须为 0（RQ21）" % m.group(1)))
    return out


def _check_master_ha_offload(root: Path) -> List[Dict[str, str]]:
    """MX01：HA + oplog 下禁止 --offload_on_evict=true。"""
    out = []
    for p in sorted((root / "02_deploy").glob("01_master*.sh")):
        t = "\n".join(line for line in p.read_text(encoding="utf-8", errors="replace").splitlines()
                      if not line.lstrip().startswith("#"))
        if "--enable_ha=true" in t and "--offload_on_evict=true" in t:
            out.append(_finding("R47", "BLOCK", p.name,
                                "HA+oplog 下禁止 --offload_on_evict=true（MX01）"))
    return out


def _check_master_root_fs(root: Path) -> List[Dict[str, str]]:
    """MX02：开 offload 时不要带 --root_fs_dir。"""
    out = []
    for p in sorted((root / "02_deploy").glob("01_master*.sh")):
        t = "\n".join(line for line in p.read_text(encoding="utf-8", errors="replace").splitlines()
                      if not line.lstrip().startswith("#"))
        if "--enable_offload=true" in t and "--root_fs_dir" in t:
            out.append(_finding("R48", "BLOCK", p.name,
                                "开 offload 时不要带 --root_fs_dir（MX02）"))
    return out


def audit(bundle_dir: str | Path) -> Dict[str, Any]:
    root = Path(bundle_dir)
    serves = _serve_scripts(root)
    image = _image_of(root)
    findings: List[Dict[str, str]] = []
    for path, flags in serves:
        findings += _check_connector(path, flags)
        findings += _check_json_types(path, flags)
        findings += _check_version(path, flags, image)
        findings += _check_connector_registry(path, flags, image)
        findings += _check_forbidden(path, flags, image)
    findings += _check_containers(root)
    findings += _check_placeholders(root)
    findings += _check_router(root, serves)
    findings += _check_pd_transfer(serves)
    findings += _check_master_port(root)
    findings += _check_pool_switches(root)
    findings += _check_memcache_capacity(root)
    findings += _check_memcache_urls(root)
    findings += _check_ssd_path(root)
    findings += _check_local_buffer(root, serves)
    findings += _check_hashseed(serves)
    findings += _check_master_ha_offload(root)
    findings += _check_master_root_fs(root)
    by_rule: Dict[str, int] = {}
    for f in findings:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1
    return {"ok": not findings, "findings": findings, "by_rule": by_rule,
            "scripts": len(serves), "image": image}
