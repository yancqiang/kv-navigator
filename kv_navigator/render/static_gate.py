# -*- coding: utf-8 -*-
"""KV Navigator 1.0 · 02_deploy 静态门禁。

入口：``run(out_dir, plan=None) -> dict``，返回::

    {"ok": bool,
     "checks": {检查名: {"ok": bool, "detail": str, "failures": [str, ...]}},   # 语法检查，6 项
     "semantic": {"ok": bool,
                  "items": {编号: {"ok": bool, "level": "BLOCK" 或 "RISK", "detail": str,
                                   "failures": [str, ...]}},                  # 语义核对，R01–R22
                  "warnings": [str, ...]},
     "failures": [str, ...]}

检查项（语法，原有）：
- ``bash_n``          所有 .sh 通过 ``bash -n``（在文件所在目录用相对路径调用；Windows 绝对路径会出错）
- ``json_parse``      所有 .json 可解析
- ``yaml_parse``      所有 .yaml / .yml 可解析
- ``encoding``        所有文本文件 UTF-8 无 BOM 且只用 LF（不得出现 CRLF）
- ``no_dollar_brace`` configs/*.conf、configs/*.json 里没有 ``${VAR}``
- ``manifest_files``  manifest.json 的文件清单与实际文件一致，sha256 相符

语义核对（第 4 层渲染后终检，19 号 §2.2 的 R01–R22）：输入是落盘后的 02_deploy 目录和渲染后的方案
（随包落盘的 plan.json，或调用方传入的 plan）。出现拦截级（BLOCK）问题时 ``ok`` 为 false，
调用方不输出压缩包；提示级（RISK）问题只列入 ``semantic.warnings``。
- R01、R02  连接器拓扑声明与本侧、对侧实际并行度一致，两侧脚本里的声明逐项相等
- R04、R05、R06、R08  连接器角色、池底座、连接器名在当前引擎版本已注册、engine_id 只在外层
- R07       JSON 参数的全部叶子键按引擎版本查版本矩阵；不认识拦截，未核实提示
- R09、R10、R11  子连接器顺序；写回池与按层传输；按层传输与图模式
- R12       router 条目与实例端口双向一致（缺失拦截，多余提示）
- R13       P2P 按层传输时 router 入口必须是按层传输版脚本
- R14、R15  同一主机上全部监听端口两两不同；HCCL 端口段不重叠
- R16、R17  池配置文件之间的地址、协议、集群标识、SSD 开关一致
- R18       JSON 字段类型（拓扑段 *_size 为整数，附加配置的布尔字段为布尔值）
- R19       验收脚本的截断长度不超过两侧最大长度中较小者
- R20、R21  健康检查目标与实例清单一致；PYTHONHASHSEED 为 0
- R22       启动脚本里的命令与 plan.json 逐项相等
- RAW-SCRIPT  逃生口 raw_args 的参数名确实出现在脚本里
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEPLOY_DIR = "02_deploy"
TEXT_SUFFIXES = {".sh", ".json", ".yaml", ".yml", ".conf", ".md", ".py", ".txt", ".env", ".csv", ""}
_PH = re.compile(r"@[A-Z][A-Z0-9_]*@")

# --noconsole GUI 进程里调子进程会弹新 cmd 窗口（生成三件套时狂闪）：Windows 统一 CREATE_NO_WINDOW
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _find_bash() -> Optional[str]:
    """优先 Git Bash（MSYS），避免落到 WSL 的 bash.exe。"""
    cands: List[str] = []
    if os.environ.get("KV_NAVIGATOR_BASH"):
        cands.append(os.environ["KV_NAVIGATOR_BASH"])
    which = shutil.which("bash")
    if which:
        cands.append(which)
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), "C:/Program Files", "C:/Program Files (x86)"):
        if root:
            cands += [f"{root}/Git/bin/bash.exe", f"{root}/Git/usr/bin/bash.exe"]
    for c in cands:
        try:
            r = subprocess.run([c, "-c", "uname -s"], capture_output=True, text=True,
                               errors="replace", timeout=20, creationflags=_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and ("MSYS" in r.stdout or "MINGW" in r.stdout or "NT-"):
            return c
    return cands[0] if cands else None


def _deploy_root(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    if not (out_dir / "manifest.json").exists() and (out_dir / DEPLOY_DIR).is_dir():
        return out_dir / DEPLOY_DIR
    return out_dir


def run(out_dir: Path, plan: Optional[Dict] = None) -> Dict:
    """语法检查（6 项）+ 语义核对（R01–R22）。``plan`` 不给时读随包落盘的 plan.json。"""
    root = _deploy_root(Path(out_dir))
    checks: Dict[str, Dict] = {}

    def record(name: str, ok: bool, detail: str, failures: Optional[List[str]] = None) -> None:
        checks[name] = {"ok": ok, "detail": detail, "failures": failures or []}

    if not root.is_dir():
        record("exists", False, f"目录不存在：{root}", [f"目录不存在：{root}"])
        failures = [f"exists: 目录不存在：{root}"]
        return {"ok": False, "checks": checks, "failures": failures,
                "semantic": {"ok": True, "items": {}, "warnings": [], "skipped": "目录不存在"}}

    files = sorted(p for p in root.rglob("*") if p.is_file())
    rels = [p.relative_to(root).as_posix() for p in files]
    sh_files = [p for p in files if p.suffix == ".sh"]

    # 1) bash -n
    bash = _find_bash()
    fails: List[str] = []
    if not bash:
        fails.append("找不到 bash（可设置环境变量 KV_NAVIGATOR_BASH 指向 Git Bash 的 bash.exe）")
    else:
        for p in sh_files:
            try:
                r = subprocess.run([bash, "-n", p.name], cwd=str(p.parent), capture_output=True,
                                   text=True, errors="replace", timeout=60, creationflags=_NO_WINDOW)
            except (OSError, subprocess.SubprocessError) as exc:
                fails.append(f"{p.relative_to(root).as_posix()}: 无法执行 bash -n（{exc}）")
                continue
            if r.returncode != 0:
                fails.append(f"{p.relative_to(root).as_posix()}: {r.stderr.strip()}")
    record("bash_n", not fails, f"{len(sh_files)} 个 .sh，bash={bash}", fails)

    # 2) JSON
    # configs/ 下的 JSON 是带 @占位符@ 的模板（如 "enable_ssd_offload": @SSD_ENABLED@，
    # 不带引号才能替换成布尔值），未替换状态下不是合法 JSON；这类文件按"占位符替换后"的形态校验，
    # 即 00_prepare.sh 执行后的真实内容。其它 .json 必须原样可解析。
    fails = []
    js = [p for p in files if p.suffix == ".json"]
    templated = 0
    for p in js:
        text = p.read_text(encoding="utf-8")
        try:
            json.loads(text)
            continue
        except ValueError as exc:
            rel = p.relative_to(root).as_posix()
            if p.parent.name == "configs" and _PH.search(text):
                templated += 1
                try:
                    json.loads(_PH.sub("0", text))
                    continue
                except ValueError as exc2:
                    fails.append(f"{rel}: 占位符替换后仍无法解析（{exc2}）")
            else:
                fails.append(f"{rel}: {exc}")
    detail = f"{len(js)} 个 .json"
    if templated:
        detail += f"，其中 {templated} 个 configs 模板按占位符替换后校验"
    record("json_parse", not fails, detail, fails)

    # 3) YAML
    fails = []
    ys = [p for p in files if p.suffix in (".yaml", ".yml")]
    try:
        import yaml  # PyYAML
        for p in ys:
            try:
                yaml.safe_load(p.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                fails.append(f"{p.relative_to(root).as_posix()}: {exc}")
        record("yaml_parse", not fails, f"{len(ys)} 个 .yaml/.yml", fails)
    except ImportError:
        record("yaml_parse", not ys, "未安装 PyYAML，跳过（无 .yaml 文件则视为通过）",
               [] if not ys else ["未安装 PyYAML，无法校验 .yaml"])

    # 4) 编码：UTF-8 无 BOM、仅 LF
    fails = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        data = p.read_bytes()
        if data.startswith(b"\xef\xbb\xbf"):
            fails.append(f"{rel}: 带 BOM")
        if b"\r" in data:
            fails.append(f"{rel}: 含 CR（应为 LF）")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            fails.append(f"{rel}: 不是合法 UTF-8（{exc}）")
    record("encoding", not fails, f"{len(files)} 个文件", fails)

    # 5) configs 里不得有 ${VAR}
    fails = []
    cfg = [p for p in files if p.parent.name == "configs" and p.suffix in (".conf", ".json")]
    for p in cfg:
        for no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "${" in line:
                fails.append(f"{p.relative_to(root).as_posix()}:{no}: 含 ${{")
    record("no_dollar_brace", not fails, f"{len(cfg)} 个 configs/*.conf|*.json", fails)

    # 6) manifest 清单
    fails = []
    mf = root / "manifest.json"
    if not mf.is_file():
        fails.append("manifest.json 不存在")
        record("manifest_files", False, "manifest.json 不存在", fails)
    else:
        try:
            manifest = json.loads(mf.read_text(encoding="utf-8"))
            entries = manifest.get("files") or []
            listed = {}
            for ent in entries:
                rel = ent["path"] if isinstance(ent, dict) else str(ent)
                listed[rel] = ent.get("sha256") if isinstance(ent, dict) else None
            missing = sorted(set(listed) - set(rels))
            extra = sorted(set(rels) - set(listed))
            for rel in missing:
                fails.append(f"manifest 列出但实际不存在：{rel}")
            for rel in extra:
                fails.append(f"实际存在但 manifest 未列出：{rel}")
            for rel, sha in listed.items():
                p = root / rel
                if sha and p.is_file():
                    actual = hashlib.sha256(p.read_bytes()).hexdigest()
                    if actual != sha:
                        fails.append(f"sha256 不符：{rel}")
            record("manifest_files", not fails, f"manifest {len(listed)} 项 / 实际 {len(rels)} 个文件", fails)
        except (ValueError, KeyError, TypeError) as exc:
            fails.append(f"manifest.json 无法解析：{exc}")
            record("manifest_files", False, "manifest.json 无法解析", fails)

    failures = [f"{name}: {msg}" for name, chk in checks.items() for msg in chk["failures"]]
    sem = semantic(root, plan, Path(out_dir))
    failures += [f"semantic/{rid}: {msg}" for rid, item in sorted(sem["items"].items())
                 if item["level"] == "BLOCK" for msg in item["failures"]]
    return {"ok": all(c["ok"] for c in checks.values()) and sem["ok"] and not failures,
            "checks": checks, "semantic": sem, "failures": failures}


# ---------------------------------------------------------------------------
# 语义核对（第 4 层渲染后终检，19 号 §2.2 的 R01–R22）
# ---------------------------------------------------------------------------
_SERVE_RE = re.compile(r"^0[23]_[^.]+\.sh$")
_STORE_CONNECTORS = ("AscendStoreConnector", "AscendMemConnector")
_LEGAL_ROLES = ("kv_producer", "kv_consumer", "kv_both")
_DECL_KEYS = {"tp_size": "tp", "dp_size": "dp", "pp_size": "pp", "pcp_size": "pcp", "dcp_size": "dcp"}
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_HEALTH_RE = re.compile(r'wait_health\s+"http://([^"/]+):(\d+)/health"')
_CONF_LINE = re.compile(r"^\s*([A-Za-z0-9_.]+)\s*=\s*(.*?)\s*$")


class _Items:
    """语义核对结果的收集器：每个编号一项，级别取该项里最重的问题。"""

    def __init__(self) -> None:
        self.items: Dict[str, Dict[str, Any]] = {}

    def add(self, rid: str, level: str, msg: str, detail: str = "") -> None:
        it = self.items.setdefault(rid, {"ok": True, "level": "RISK", "detail": detail, "failures": []})
        it["failures"].append(msg)
        if detail and not it["detail"]:
            it["detail"] = detail
        if level == "BLOCK":
            it["level"], it["ok"] = "BLOCK", False

    def note(self, rid: str, detail: str) -> None:
        it = self.items.setdefault(rid, {"ok": True, "level": "RISK", "detail": "", "failures": []})
        it["detail"] = detail


def _find(root: Path, rel: str) -> Optional[Path]:
    """部署目录两种布局：out_dir/02_deploy/…（三件套临时目录）或 out_dir/…（集群工作目录，部署件在子目录）。"""
    for cand in (root / rel, *sorted(root.glob(f"*/{rel}"))):
        if cand.is_file():
            return cand
    return None


def _find_all(root: Path, pattern: str) -> List[Path]:
    out = [p for p in root.glob(pattern) if p.is_file()]
    return out or [p for p in root.glob(f"*/{pattern}") if p.is_file()]


def _exec_argv(script: Path) -> List[str]:
    """启动脚本里 exec 行的参数（续行合并后按 shell 规则切分）。"""
    text = script.read_text(encoding="utf-8")
    idx = text.find("\nexec ")
    if idx < 0:
        return []
    cmd = text[idx + len("\nexec "):].strip().replace(" \\\n  ", " ")
    return shlex.split(cmd, posix=True)


def _flag(argv: List[str], flag: str) -> Optional[str]:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _flag_int(argv: List[str], flag: str, default: Optional[int] = None) -> Optional[int]:
    v = _flag(argv, flag)
    try:
        return int(str(v)) if v is not None else default
    except ValueError:
        return default


def _json(argv: List[str], flag: str) -> Any:
    v = _flag(argv, flag)
    if v is None:
        return None
    try:
        return json.loads(v)
    except ValueError:
        return "<unparsable>"


def _geo(argv: List[str]) -> Dict[str, int]:
    return {"tp": _flag_int(argv, "--tensor-parallel-size", 1) or 1, "pp": _flag_int(argv, "--pipeline-parallel-size", 1) or 1,
            "pcp": _flag_int(argv, "--prefill-context-parallel-size", 1) or 1,
            "dcp": _flag_int(argv, "--decode-context-parallel-size", 1) or 1,
            "dp": _flag_int(argv, "--data-parallel-size", 1) or 1}


def _resolve_plan_vars(argv: List[str], plan: Optional[Dict[str, Any]]) -> List[str]:
    """脚本里的 $MODEL_PATH 还原成 plan 的权重路径，供 R22 与 plan.json 比较。"""
    weight = str(((plan or {}).get("model") or {}).get("weight_path") or "")
    if not weight:
        return list(argv)
    return [weight if a in ("${MODEL_PATH}", "$MODEL_PATH") else a for a in argv]


def _canon_argv(argv: List[str]) -> List[str]:
    """把 --kv-transfer-config 的取值规范化（解析后按固定顺序输出），其余原样。"""
    out = list(argv)
    for flag in ("--kv-transfer-config",):
        for i, a in enumerate(out):
            if a == flag and i + 1 < len(out):
                try:
                    out[i + 1] = json.dumps(json.loads(out[i + 1]), sort_keys=True, ensure_ascii=False)
                except (ValueError, TypeError):
                    pass
    return out


def _http_ports(inst: Dict[str, Any]) -> List[int]:
    port = inst.get("port")
    if not port:
        return []
    argv = inst.get("argv") or []
    if inst.get("dp_mode") == "multi_port" or "--data-parallel-multi-port-external-lb" in argv:
        n = _flag_int(argv, "--data-parallel-size-local", 1) or 1
        return [int(port) + k for k in range(n)]
    return [int(port)]


def _graph_conflict(argv: List[str]) -> Optional[str]:
    """R11：--enforce-eager 与 cudagraph_mode 同时设置。"""
    if "--enforce-eager" in argv and isinstance(_json(argv, "--compilation-config"), dict) and \
            "cudagraph_mode" in _json(argv, "--compilation-config"):
        return "同时设置了 --enforce-eager 和 cudagraph_mode，两者互斥"
    return None


def _script_root(root: Path) -> Path:
    """脚本所在的目录：部署脚本（00_vars.sh）与 plan.json 必须取自同一个目录。

    集群工作目录里有两份 plan.json：01_plan/ 是生成方案时落盘的（启动命令还没有套上池化连接器），
    03_deploy/ 是渲染时随包落盘的（与脚本同源）。按字母序会先碰到 01_plan，所以这里先定位
    脚本目录，再在脚本目录里取 plan.json。
    """
    if (root / "00_vars.sh").is_file():
        return root
    for cand in sorted(p for p in root.iterdir() if p.is_dir()):
        if (cand / "00_vars.sh").is_file():
            return cand
    return root


def semantic(root: Path, plan: Optional[Dict], out_dir: Path) -> Dict[str, Any]:
    """按 R01–R22 核对落盘后的脚本与方案。返回 {"ok", "items", "warnings"}。"""
    items = _Items()
    root = _script_root(root)
    if plan is None:
        pf = _find(root, "plan.json")
        if pf is None:
            return {"ok": True, "items": {}, "warnings": [], "skipped": "没有找到随包落盘的 plan.json，跳过语义核对"}
        try:
            plan = json.loads(pf.read_text(encoding="utf-8"))
        except ValueError as exc:
            items.add("R22", "BLOCK", f"plan.json 无法解析：{exc}")
            return _finish(items)
    if not isinstance(plan, dict) or not plan.get("instances"):
        return {"ok": True, "items": {}, "warnings": [], "skipped": "方案里没有实例，跳过语义核对"}
    _semantic(root, out_dir, plan, items)
    return _finish(items)


def _finish(items: _Items) -> Dict[str, Any]:
    warnings = [f"{rid}: {msg}" for rid, it in sorted(items.items.items()) for msg in it["failures"]
                if it["level"] != "BLOCK"]
    ok = all(it["ok"] for it in items.items.values())
    return {"ok": ok, "items": items.items, "warnings": warnings}


def _semantic(root: Path, out_dir: Path, plan: Dict[str, Any], items: _Items) -> None:
    from .. import knowledge_base as kb, planner  # 延迟导入：语义核对要复用内核的版本矩阵查询

    backend = (plan.get("kv_backend") or {}).get("type")
    version = str((plan.get("model") or {}).get("engine_version") or planner.engine_version_of(
        str((plan.get("model") or {}).get("inference_image") or "")))
    policy = kb.load_policy()
    bpol = policy["backends"][backend] if backend in policy.get("backends", {}) else {}
    live = [i for i in plan.get("instances") or [] if i.get("role") != "capacity-only"]
    by_role = {r: [i for i in live if i.get("role") == r] for r in ("prefill", "decode", "single")}

    def geo_of(role: str) -> Dict[str, int]:
        insts = by_role.get(role)
        return _geo((insts[0].get("argv") or [])) if insts else {}

    act = {"prefill": geo_of("prefill") or geo_of("single"), "decode": geo_of("decode")}

    # ---- 启动脚本 ↔ 方案实例（R22），并建立脚本与实例的对应关系 ----
    plan_argv: Dict[int, List[str]] = {}
    for inst in live:
        plan_argv[id(inst)] = _canon_argv(_resolve_plan_vars(inst.get("argv") or [], plan))
    scripts: List[Tuple[Path, List[str], Dict[str, Any]]] = []
    used: set = set()
    serve_files = [p for p in _find_all(root, "0[23]_*.sh") if _SERVE_RE.match(p.name)]
    for p in sorted(serve_files):
        argv = _exec_argv(p)
        resolved = _canon_argv(_resolve_plan_vars(argv, plan))
        match = next((i for i in live if id(i) not in used and plan_argv[id(i)] == resolved), None)
        if match is None:
            items.add("R22", "BLOCK", f"{p.name}：启动脚本里的命令与 plan.json 里任何一个实例的启动命令都不相等")
            role = "decode" if p.name.startswith("03_") else "prefill"
            match = {"role": role, "name": p.stem, "argv": argv, "port": _flag_int(argv, "--port"), "host": "",
                     "engine_id": None}
        else:
            used.add(id(match))
        scripts.append((p, argv, match))
    for inst in live:
        if id(inst) not in used:
            items.add("R22", "BLOCK", f"实例 {inst.get('name')}：没有找到与 plan.json 里启动命令相等的启动脚本")

    # ---- 逐个脚本：R01、R04–R06、R08–R11、R18、R21、逃生口落盘核对 ----
    decls: Dict[str, List[Dict[str, Any]]] = {"prefill": [], "decode": []}
    p2p_layerwise = False
    leaf_risk: Dict[str, set] = {}
    for p, argv, inst in scripts:
        name = p.name
        role = inst.get("role")
        side = "d" if role == "decode" else "p"
        cfg = _json(argv, "--kv-transfer-config")
        if not isinstance(cfg, dict):
            items.add("R04", "BLOCK", f"{name}：--kv-transfer-config 缺失或不是合法 JSON")
            cfg = {}
        subs = [c for c in ((cfg.get("kv_connector_extra_config") or {}).get("connectors") or []) if isinstance(c, dict)]
        # R04：角色合法；P 为生产者，D 为消费者
        want = "kv_consumer" if side == "d" else "kv_producer"
        if cfg.get("kv_role") not in _LEGAL_ROLES:
            items.add("R04", "BLOCK", f"{name}：kv_role={cfg.get('kv_role')!r} 缺失或不合法")
        elif cfg["kv_role"] != want:
            items.add("R04", "BLOCK", f"{name}：{'D 侧须为 kv_consumer' if side == 'd' else 'P 侧须为 kv_producer'}，现为 {cfg['kv_role']}")
        for c in subs:
            conn = c.get("kv_connector")
            if conn and c.get("kv_role") not in _LEGAL_ROLES:
                items.add("R04", "BLOCK", f"{name}：子连接器 {conn} 的 kv_role={c.get('kv_role')!r} 缺失或不合法")
            # R08：engine_id 只出现在外层，且与方案一致
            if "engine_id" in c:
                items.add("R08", "BLOCK", f"{name}：子连接器 {conn} 里写了 engine_id，只能写在外层")
            # R05：池底座与方案一致
            extra = c.get("kv_connector_extra_config") or {}
            if conn in _STORE_CONNECTORS:
                b = extra.get("backend")
                if b != backend:
                    items.add("R05", "BLOCK", f"{name}：池连接器 backend={b!r} 与方案池底座 {backend} 不一致"
                              + ("" if b else "（MemCache 必须显式写 backend）"))
            if conn == "MooncakeConnectorV2" and extra.get("use_layerwise"):
                p2p_layerwise = True
            # R18：拓扑段的 *_size 必须是整数
            for sec in ("prefill", "decode"):
                d = extra.get(sec)
                if isinstance(d, dict):
                    for k, v in d.items():
                        if k.endswith("_size") and (isinstance(v, bool) or not isinstance(v, int)):
                            items.add("R18", "BLOCK", f"{name}：拓扑声明 {sec}.{k}={v!r} 不是整数")
                    decls[sec].append(dict(d))
            # R01：连接器拓扑声明与本侧、对侧实际并行度一致
            for sec in ("prefill", "decode"):
                d = extra.get(sec)
                if not isinstance(d, dict) or not act.get(sec):
                    continue
                bad = [f"{sec}.{k}={d[k]}（实际 {act[sec][v]}）" for k, v in _DECL_KEYS.items()
                       if k in d and d[k] != act[sec][v]]
                if bad:
                    items.add("R01", "BLOCK", f"{name}：连接器 {conn} 的拓扑声明与实际并行度不一致：{'、'.join(bad)}")
        if cfg.get("engine_id") is not None and inst.get("engine_id") is not None \
                and str(cfg["engine_id"]) != str(inst["engine_id"]):
            items.add("R08", "BLOCK", f"{name}：engine_id={cfg['engine_id']!r} 与方案里的 {inst['engine_id']!r} 不一致")
        # R06：连接器名在当前引擎版本已注册
        for conn in ["MultiConnector"] + [c.get("kv_connector") for c in subs]:
            if not conn:
                continue
            rec, status = planner._matrix_status(str(conn), "connector_key", version)
            if status in ("absent", "renamed"):
                msg = f"{name}：连接器 {conn} 在引擎版本 {version} 未注册"
                recipe_conn = any(x.startswith(f"{conn}.") for x in ((plan.get("metadata") or {}).get("recipe_usage") or {}).get("kv", []))
                items.add("R06", "RISK" if recipe_conn else "BLOCK", msg + ("（来自命中的官方配置，只提示）" if recipe_conn else ""))
            elif status in ("unknown", "not_in_matrix"):
                items.add("R06", "RISK", f"{name}：连接器 {conn} 在版本矩阵中为 {status}")
        # R07：内层键版本（与生成时检查共用同一个展开函数）
        if any(i is inst for i in live):
            for it in planner._leaf_version_items(plan, inst):
                    rec, status = planner._matrix_status(it["name"], None if it["kind"] == "json_leaf" else "connector_key", version)
                    if status in ("absent", "renamed"):
                        hint = rec.get("replaced_by") or rec.get("renamed_to")
                        msg = f"{name}：{it['where']}里的 {it['name']} 在引擎版本 {version} 不存在" + (f"；替代键：{hint}" if hint else "")
                        items.add("R07", "RISK" if it["origin"] == "recipe" else "BLOCK",
                                  msg + ("（来自命中的官方配置，只提示）" if it["origin"] == "recipe" else ""))
                    elif status in ("unknown", "not_in_matrix"):
                        leaf_risk.setdefault(status, set()).add(it["name"])
        # R09：P2P 直传子连接器排在池连接器之前
        names = [c.get("kv_connector") for c in subs]
        store_idx = [k for k, n in enumerate(names) if n in _STORE_CONNECTORS]
        if store_idx and any(n not in _STORE_CONNECTORS and k > store_idx[0] for k, n in enumerate(names)):
            items.add("R09", "RISK", f"{name}：P2P 直传子连接器没有排在池连接器之前")
        # R10、R11：参数组合
        store = next((c for c in subs if c.get("kv_connector") in _STORE_CONNECTORS), {})
        s_extra = store.get("kv_connector_extra_config") or {}
        layer = bool(s_extra.get("use_layerwise"))
        save = s_extra.get("save_decode_cache", s_extra.get("consumer_is_to_put"))
        lookup = s_extra.get("enable_lookup", s_extra.get("consumer_is_to_load"))
        if side == "d" and save and layer:
            items.add("R10", "BLOCK", f"{name}：D 侧写回池（save_decode_cache）与按层传输同时开启")
        if side == "d" and save and lookup is False:
            items.add("R10", "RISK", f"{name}：D 侧写回池已开而读池关闭")
        mode = (_json(argv, "--compilation-config") or {}).get("cudagraph_mode") if isinstance(_json(argv, "--compilation-config"), dict) else None
        if layer and mode is not None and str(mode).upper() != "PIECEWISE":
            # 官方配置里存在"按层传输 + 仅解码整图"的组合（N01）：涉及取值都等于官方配置原值时只提示
            tuned = {d.get("key") for d in ((plan.get("diff") or {}).get("user") or [])}
            level = "BLOCK" if tuned & {"engine.graph_mode", "kv.layerwise", "kv.p2p_layerwise"} else "RISK"
            items.add("R11", level, f"{name}：开启按层传输时图模式必须为分段模式（现为 {mode}）"
                      + ("（取值与官方配置相同，只提示）" if level == "RISK" else ""))
        if _graph_conflict(argv):
            items.add("R11", "BLOCK", f"{name}：{_graph_conflict(argv)}")
        # R18：附加配置里的布尔字段必须是布尔值
        for flag in ("--additional-config",):
            obj = _json(argv, flag)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
                        items.add("R18", "BLOCK", f"{name}：--additional-config 的 {k}={v!r} 是字符串，应为布尔值")
        # R21：PYTHONHASHSEED 为 0
        text = p.read_text(encoding="utf-8")
        m = re.search(r'^export PYTHONHASHSEED=(.*)$', text, re.M)
        if m and m.group(1).strip().strip("'\"") != "0":
            items.add("R21", "RISK", f"{name}：PYTHONHASHSEED={m.group(1).strip()}，应为 0")
        # 逃生口参数落盘核对
        for raw in (inst.get("raw_args") or []) if isinstance(inst.get("raw_args"), list) else []:
            if raw.get("op") == "remove":
                continue
            if raw.get("op") == "env":
                present = re.search(rf'^export {re.escape(str(raw.get("flag")))}=', text, re.M) is not None
            else:
                present = str(raw.get("flag")) in argv
            if not present:
                items.add("RAW-SCRIPT", "BLOCK", f"{name}：逃生口参数 {raw.get('flag')} 没有出现在脚本里")
    # R07 的提示按整个包汇总（未核实、不在矩阵的键只提示，逐个脚本各报一次没有意义）
    for status, names in sorted(leaf_risk.items()):
        ordered = sorted(names)
        items.add("R07", "RISK", f"{len(ordered)} 个内层键在版本矩阵中为 {status}：{', '.join(ordered[:8])}"
                  + ("…" if len(ordered) > 8 else ""))
    # R02：P、D 两侧脚本里的同名拓扑段逐项相等
    for sec, group in decls.items():
        base = [d for d in group if "pp_layer_partition" not in d]
        if base and any(d != base[0] for d in base[1:]):
            items.add("R02", "BLOCK", f"两侧脚本里连接器的 {sec} 段不相等：" + "；".join(json.dumps(d, sort_keys=True) for d in group[:4]))
    # R03：P 侧 TP 与 D 侧 TP 的关系（非 MLA 模型；模型事实表没有该模型时不核对）
    facts = (planner.param_meta.load_model_facts().get("models") or {})
    mname = str((plan.get("model") or {}).get("name") or "").lower()
    is_mla = next((bool(f.get("is_mla")) for n, f in facts.items() if n and n.lower() in mname and f.get("is_mla") is not None), None)
    if is_mla is False and act["prefill"].get("tp") and act["decode"].get("tp"):
        pt, dt = act["prefill"]["tp"], act["decode"]["tp"]
        if pt % dt or pt < dt:
            items.add("R03", "RISK", f"P 侧 TP={pt} 须能被 D 侧 TP={dt} 整除且不小于它（未实测）")

    # ---- router：R12、R13 ----
    router_script = _find(root, "04_proxy.sh")
    rargv = _exec_argv(router_script) if router_script else []
    if rargv:
        def lst(flag: str) -> List[str]:
            if flag not in rargv:
                return []
            out = []
            for t in rargv[rargv.index(flag) + 1:]:
                if t.startswith("--"):
                    break
                out.append(t)
            return out
        topo_modified = bool((plan.get("metadata") or {}).get("topology_modified")) or any(
            isinstance(i.get("raw_args"), list) for i in live)
        for hflag, pflag, prole in (("--prefiller-hosts", "--prefiller-ports", "prefill"), ("--decoder-hosts", "--decoder-ports", "decode")):
            hosts_l, ports_l = lst(hflag), lst(pflag)
            if not ports_l:
                continue
            want: List[Tuple[str, int]] = []
            for inst in live:
                if inst.get("role") == prole and "--headless" not in (inst.get("argv") or []):
                    want += [(str(inst.get("host") or ""), q) for q in _http_ports(inst)]
            try:
                rports = [int(x) for x in ports_l]
            except ValueError:
                items.add("R12", "BLOCK", f"router {pflag} 含非整数端口：{ports_l[:4]}")
                continue
            have_pairs = list(zip(hosts_l, rports)) if len(hosts_l) == len(rports) else []
            # 主机名是方案里的 IP 时按（主机, 端口）比较；是变量占位符时只比端口
            by_host = bool(have_pairs) and all(_IP_RE.match(h) for h, _ in have_pairs)
            missing = [f"{h}:{q}" for h, q in want if (h, q) not in have_pairs] if by_host else \
                [str(q) for q in sorted({q for _, q in want}) if q not in rports]
            if len(hosts_l) != len(ports_l):
                items.add("R12", "BLOCK", f"router {hflag}（{len(hosts_l)}）与 {pflag}（{len(ports_l)}）个数不等")
            if missing:
                level = "BLOCK" if topo_modified else "RISK"
                items.add("R12", level, f"router {pflag} 缺少实例的端点：{missing[:6]}" + ("（取值与官方配置相同，只提示）" if level == "RISK" else ""))
            extra = [f"{h}:{q}" for h, q in have_pairs if (h, q) not in want] if by_host else \
                [str(q) for q in sorted(set(rports)) if q not in {q for _, q in want}]
            if extra:
                items.add("R12", "RISK", f"router {pflag} 多出实例没有的端口：{extra[:6]}")
    if p2p_layerwise and rargv:
        entry = " ".join(rargv[:3])
        if "layerwise" not in entry.lower():
            items.add("R13", "RISK", "P2P 子连接器开启了按层传输，router 入口脚本应为按层传输版（文件名含 layerwise）")

    # ---- 端口：R14、R15 ----
    # 同一引擎的多个进程（外部负载均衡组、多机单引擎）共用 kv_port、DP RPC 端口和查询端口，
    # 所以这三类按"引擎"计：同一主机上同一端口被两个不同引擎（或引擎与池进程）占用才是冲突。
    used_ports: Dict[Tuple[str, int], Dict[str, List[str]]] = {}
    hosts_all = [str(h) for h in (plan.get("platform") or {}).get("hosts") or []]

    def use(host: str, port: Any, what: str, group: Optional[str] = None) -> None:
        if port in (None, "", 0, "0"):
            return
        try:
            q = int(port)
        except (TypeError, ValueError):
            return
        slot = used_ports.setdefault((host, q), {})
        slot.setdefault(group if group is not None else what, []).append(what)

    for inst in live:
        host = str(inst.get("host") or "")
        name = str(inst.get("name"))
        group = f"引擎 {inst.get('engine_group') if inst.get('engine_group') is not None else name}"
        for q in _http_ports(inst):
            use(host, q, f"{name} HTTP")
        argv = inst.get("argv") or []
        cfg = _json(argv, "--kv-transfer-config")
        if isinstance(cfg, dict):
            for c in [cfg] + [x for x in ((cfg.get("kv_connector_extra_config") or {}).get("connectors") or []) if isinstance(x, dict)]:
                use(host, (c.get("kv_connector_extra_config") or {}).get("lookup_rpc_port"), f"{name} lookup_rpc_port", group)
            use(host, cfg.get("kv_port"), f"{name} kv_port", group)
        use(host, _flag(argv, "--data-parallel-rpc-port"), f"{name} DP RPC", group)
    pre = by_role.get("prefill") or by_role.get("single") or []
    p_hosts = list(dict.fromkeys(str(i.get("host")) for i in pre))
    ports = bpol.get("ports") or {}
    if backend == "memcache":
        for k in ("meta", "config_store", "metrics"):
            use(p_hosts[0] if p_hosts else (hosts_all[0] if hosts_all else ""), ports.get(k), f"池 {k} 端口", "pool")
    elif backend == "mooncake":
        masters = p_hosts[:2] if (plan.get("kv_backend") or {}).get("master_ha") and len(p_hosts) > 1 else p_hosts[:1]
        for h in masters:
            use(h, ports.get("master_rpc"), "master RPC", "pool")
            use(h, ports.get("master_metrics"), "master metrics", "pool")
        if (plan.get("kv_backend") or {}).get("master_ha") and p_hosts:
            use(p_hosts[0], ports.get("etcd_client"), "etcd client", "pool")
            use(p_hosts[0], ports.get("etcd_peer"), "etcd peer", "pool")
        for h in hosts_all or p_hosts:
            use(h, ports.get("holder"), "holder", "pool")
    for (host, q), groups in sorted(used_ports.items()):
        if len(groups) > 1:
            whats = sorted({w for lst_ in groups.values() for w in lst_})
            items.add("R14", "BLOCK", f"同一主机 {host} 上的端口 {q} 被 {len(groups)} 个不同对象占用：{'、'.join(whats[:6])}")
    if backend == "memcache":
        rng = bpol.get("hccl_port_range") or {}

        def span(v: Any) -> Optional[Tuple[int, int]]:
            try:
                a, b = str(v).split("-")
                return int(a), int(b)
            except (ValueError, AttributeError):
                return None
        s, pr = span(rng.get("serve")), span(rng.get("provider"))
        if s and pr and not (s[1] < pr[0] or pr[1] < s[0]):
            items.add("R15", "BLOCK", f"MemCache serve 段 HCCL 端口段 {rng.get('serve')} 与 Provider 段 {rng.get('provider')} 重叠")
        if s:
            for inst in live:
                try:
                    kp = int(_json(inst.get("argv") or [], "--kv-transfer-config").get("kv_port") or 0)
                except (ValueError, TypeError, AttributeError):
                    continue
                if s[0] <= kp <= s[1]:
                    items.add("R15", "RISK", f"{inst.get('name')}：kv_port={kp} 落在 serve 段 HCCL 端口段 {rng.get('serve')} 内（后果待实测）")

    # ---- 池配置文件：R16、R17 ----
    if backend == "memcache":
        confs = {}
        for p in sorted(_find_all(root, "configs/mmc-*.conf")):
            kv: Dict[str, str] = {}
            dup: List[str] = []
            for line in p.read_text(encoding="utf-8").splitlines():
                m = _CONF_LINE.match(line)
                if not m:
                    continue
                if m.group(1) in kv:
                    dup.append(m.group(1))
                kv[m.group(1)] = m.group(2)
            confs[p.name] = kv
            if dup:
                items.add("R16", "BLOCK", f"{p.name}：键重复：{sorted(set(dup))}")
        urls = {n: kv.get("ock.mmc.meta_service_url") for n, kv in confs.items()}
        if len(set(urls.values())) > 1:
            items.add("R16", "BLOCK", f"MemCache 各配置文件的 meta_service_url 不一致：{urls}")
        protocol = (bpol.get("protocol_by_series") or {}).get(str((plan.get("platform") or {}).get("server_type")))
        for n, kv in confs.items():
            # 配置文件在 00_prepare.sh 执行前是模板：@占位符@ 会被换成按机型取好的值，带占位符的项按该值核对
            prot = kv.get("ock.mmc.local_service.protocol")
            if prot is not None and prot.startswith("@") and prot.endswith("@"):
                prot = protocol
            if prot is not None and protocol and prot != protocol:
                items.add("R16", "BLOCK", f"{n}：protocol={kv['ock.mmc.local_service.protocol']} 应为 {protocol}")
            storage = kv.get("ock.mmc.local_service.storage.enabled")
            if n.endswith("standalone.conf") and storage is not None and storage != "false" and not storage.startswith("@"):
                items.add("R16", "BLOCK", f"{n}：二级池的 storage.enabled 应为 false，现为 {storage}")
    elif backend == "mooncake":
        level3 = int((plan.get("kv_backend") or {}).get("level") or 0) >= 3

        def cfg_json(rel: str) -> Any:
            p = _find(root, rel)
            if p is None:
                return None
            try:
                # 配置文件在 00_prepare.sh 执行前是模板：SSD 开关占位符按方案层级代入，其余占位符代入 0
                text = p.read_text(encoding="utf-8").replace("@SSD_ENABLED@", "true" if level3 else "false") \
                    .replace("@SSD_PREFETCH@", "true" if level3 else "false")
                return json.loads(re.sub(r"@[A-Z][A-Z0-9_]*@", "0", text))
            except ValueError:
                return "<unparsable>"
        client, holder = cfg_json("configs/mooncake_client.json"), cfg_json("configs/mooncake_holder.json")
        if isinstance(client, dict) and isinstance(holder, dict) and client.get("master_server_address") != holder.get("master_server_address"):
            items.add("R17", "BLOCK", "mooncake_client.json 与 mooncake_holder.json 的 master_server_address 不一致")
        vars_sh = _find(root, "00_vars.sh")
        cluster_id = None
        if vars_sh:
            m = re.search(r'^export CLUSTER_ID="(.*)"$', vars_sh.read_text(encoding="utf-8"), re.M)
            cluster_id = m.group(1) if m else None
        for p in sorted(_find_all(root, "01_master*.sh")):
            m = re.search(r"--cluster_id=(\S+)", p.read_text(encoding="utf-8"))
            if m and cluster_id:
                # 写成 "$CLUSTER_ID" 的在运行期取 00_vars.sh 的值，与该值相等即一致
                val = m.group(1).strip("'\"")
                same = val == cluster_id or re.fullmatch(r"\$\{?CLUSTER_ID\}?", val) is not None
                if not same:
                    items.add("R17", "BLOCK", f"{p.name}：--cluster_id={m.group(1)} 与 00_vars.sh 的 CLUSTER_ID={cluster_id} 不一致")
        # standalone（有独立 holder/provider）时 SSD 只归持仓进程，vLLM 客户端 offload 必须为 false；
        # 只有 embedded 形态才要求客户端随缓存层级开启（N05）。
        bundle_root = Path(root)
        standalone = (bundle_root / "01_holder.sh").is_file() or (bundle_root / "01_provider.sh").is_file()
        if isinstance(client, dict) and isinstance(client.get("enable_ssd_offload"), bool):
            if standalone and level3:
                if client["enable_ssd_offload"] is not False:
                    items.add("R17", "BLOCK", "mooncake_client.json：standalone 模式的 vLLM 客户端必须 enable_ssd_offload=false（SSD 只归 holder）")
            elif client["enable_ssd_offload"] != level3:
                items.add("R17", "BLOCK", f"mooncake_client.json：enable_ssd_offload={client['enable_ssd_offload']} 与缓存层级（{'3' if level3 else '2'} 级）不一致")
        for p in sorted(_find_all(root, "01_holder*.sh")):
            m = re.search(r"--enable_offload=(\w+)", p.read_text(encoding="utf-8"))
            if m and (m.group(1) == "true") != level3:
                items.add("R17", "BLOCK", f"{p.name}：--enable_offload={m.group(1)} 与缓存层级（{'3' if level3 else '2'} 级）不一致")

    # ---- 验收脚本：R19 ----
    envf = next(iter(sorted(Path(out_dir).rglob("00_accept_env.sh"))), None)
    if envf:
        vals = {k: int(v) for k, v in re.findall(r"^export (PREFIX_LEN|SUFFIX_LEN|OUTPUT_LEN)=(\d+)$", envf.read_text(encoding="utf-8"), re.M)}
        lens = [x for x in (_flag_int(i.get("argv") or [], "--max-model-len") for i in live) if x]
        total = vals.get("PREFIX_LEN", 0) + vals.get("SUFFIX_LEN", 0) + vals.get("OUTPUT_LEN", 0)
        if lens and total and total > min(lens):
            items.add("R19", "RISK", f"验收脚本的截断长度 {total} 超过两侧最大长度中较小者 {min(lens)}")

    # ---- 健康检查目标：R20 ----
    targets: set = set()
    for p in sorted(set(_find_all(root, "05_start_proxy.sh")) | set(_find_all(root, "run_node*.sh"))):
        for h, q in _HEALTH_RE.findall(p.read_text(encoding="utf-8")):
            targets.add((h, int(q)))
    want = {(str(i.get("host") or ""), q) for i in live if "--headless" not in (i.get("argv") or []) for q in _http_ports(i)}
    if targets and want and targets != want:
        diff = sorted(targets ^ want)[:6]
        items.add("R20", "RISK", "健康检查目标与实例清单不一致：" + "、".join(f"{h}:{q}" for h, q in diff))
    items.note("R22", f"{len(used)}/{len(live)} 个实例的启动脚本与 plan.json 逐项相等")
    items.note("R14", f"同一主机上核对了 {len(used_ports)} 个（主机, 端口）")
