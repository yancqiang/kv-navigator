#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自补检查（在节点容器内运行，由 run_envcheck.sh 调用）。

上游 kvpool_envcheck 的 24 条规则不覆盖以下 5 项，这里补齐：

  ENV-001    启动环境变量存在（按后端）
  KVCFG-001  kv_transfer_config 三层 JSON 合法且 P/D 角色语义正确
  MDB-001    MongoDB 可达（仅当 plan 要求，否则 NOT_APPLICABLE）
  PLAN-001   plan 的 --hardware 与 npu-smi 识别一致
  PLAN-002   plan 的每台 NPU 数与 npu-smi 一致
  PORT-001   端口空闲
  NPU-001    NPU 空闲（无残留 vllm 进程、NPU 上无进程）

用法：
    python extra_checks.py --spec envcheck_spec.json --node <节点名> [--env-file serve_env.txt]
                           [--output extra_checks.json]

输出：每项一行 [PASS]/[WARN]/[BLOCK]/[N/A] <编号> <消息>，并写 JSON。
退出码：20 = 有 BLOCK；10 = 只有 WARN；0 = 全部通过。
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import re
import socket
import subprocess
import sys
from pathlib import Path

CONNECT_TIMEOUT_S = 3

# 启动环境变量：required 缺失即 BLOCK；recommended 缺失记 WARN。
#   (后端, 代次或 None=全部代次) -> {"required": [...], "recommended": [...]}
# 启动环境变量：required 缺失即 BLOCK；recommended 缺失记 WARN。
# 取值与 kv_navigator/data/pool_policy.json 的 backends[*].env、fabric_env 一致。
#   (后端, 代次或 None=全部代次) -> {"required": [...], "recommended": [...]}
# .129 真机测试 #2：MEMCACHE_HYBRID_HOME_PATH 降为 recommended——.129 实测 Provider 在同容器内
#   实际初始化成功，该路径仅作占位（LD_LIBRARY_PATH 有回退），按"不存在则 WARN"的文案会误导现场以为要手工拷目录。
LAUNCH_ENV = {
    ("memcache", None): {
        "required": ["MMC_LOCAL_CONFIG_PATH"],
        "recommended": ["MEMCACHE_HYBRID_HOME_PATH", "LD_LIBRARY_PATH"],
    },
    ("mooncake", None): {"required": ["MOONCAKE_CONFIG_PATH"], "recommended": []},
    ("yuanrong", None): {"required": [], "recommended": ["DS_ENABLE_REMOTE_H2D"]},
}
# fabric memory 两个变量只对 A3 的两种后端必需（policy fabric_env.applies_to_series；D-12：A5 不注入）。
for _series in ("A3",):
    LAUNCH_ENV[("memcache", _series)] = {"required": ["ASCEND_ENABLE_USE_FABRIC_MEM", "ASCEND_GLOBAL_RESOURCE_CONFIG"], "recommended": []}
    LAUNCH_ENV[("mooncake", _series)] = {"required": ["ASCEND_ENABLE_USE_FABRIC_MEM", "ASCEND_GLOBAL_RESOURCE_CONFIG"], "recommended": []}

# 取值是容器内路径的变量：路径不存在记 WARN（配置文件通常在 serve 前才拷入容器）。
PATH_ENV = {"MMC_LOCAL_CONFIG_PATH": "file", "MEMCACHE_HYBRID_HOME_PATH": "dir", "MOONCAKE_CONFIG_PATH": "file"}

POOL_CONNECTOR = "AscendStoreConnector"
KV_ROLES = ("kv_producer", "kv_consumer", "kv_both")
# 角色对应的 kv_role 与 AscendStore 连接器语义（总体设计 / 加池规则）。
ROLE_KV_ROLE = {"prefill": "kv_producer", "decode": "kv_consumer", "single": "kv_both"}
# I-007：合并部署（single，P/D 同体）的合法 kv_role。
#   kv_both 字面即"生产+消费同体"；policy p 侧注入的 kv_producer 配 enable_lookup=true
#   也是同体（只写池不读池才是问题）。只 kv_consumer（不生产）不合法——池永远写不进。
ROLE_KV_ROLE_ALLOWED = {"prefill": ("kv_producer",), "decode": ("kv_consumer",), "single": ("kv_both", "kv_producer")}


class Item(dict):
    """一条检查结果：id / status / msg。status ∈ PASS|WARN|BLOCK|NOT_APPLICABLE|NOT_EXECUTED。"""


def item(item_id: str, status: str, msg: str) -> Item:
    return Item(id=item_id, status=status, msg=msg)


def run_cmd(argv: list[str], timeout: int = 20) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def parse_env_file(text: str) -> dict:
    """解析 KEY=VALUE（每行一条，允许 export 前缀、行尾注释、空行）。"""
    values = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def launch_env_rules(backend: str, hardware: str) -> tuple[list[str], list[str]]:
    required = list(LAUNCH_ENV.get((backend, None), {}).get("required", []))
    recommended = list(LAUNCH_ENV.get((backend, None), {}).get("recommended", []))
    extra = LAUNCH_ENV.get((backend, hardware))
    if extra:
        required += [name for name in extra.get("required", []) if name not in required]
        recommended += [name for name in extra.get("recommended", []) if name not in recommended]
    return required, recommended


def check_launch_env(backend: str, hardware: str, environ: dict, env_file: dict | None) -> Item:
    required, recommended = launch_env_rules(backend, hardware)
    if not required and not recommended:
        return item("ENV-001", "NOT_APPLICABLE", f"后端 {backend} 没有登记启动环境变量")
    merged = dict(env_file or {})
    merged.update({key: value for key, value in environ.items() if key in set(required) | set(recommended)})
    supplied = env_file is not None
    if not supplied and not any(name in environ for name in required + recommended):
        return item(
            "ENV-001",
            "NOT_EXECUTED",
            "未提供 serve 启动环境（run_envcheck.sh 的 KV_NAVIGATOR_SERVE_ENV_FILE），无法核对启动环境变量；请提供后复跑",
        )
    missing = [name for name in required if not merged.get(name)]
    warnings = []
    for name in recommended:
        if not merged.get(name):
            warnings.append(f"{name} 未设置")
    for name in list(dict.fromkeys(required + recommended)):
        kind = PATH_ENV.get(name)
        value = merged.get(name)
        if kind and value and ("$" not in value and "@" not in value):  # 含占位符的路径留到部署替换后再看
            path = Path(value)
            exists = path.is_dir() if kind == "dir" else path.is_file()
            if not exists:
                warnings.append(f"{name}={value} 在容器内不存在（serve 前需拷入）")
    if missing:
        return item("ENV-001", "BLOCK", f"启动环境变量缺失：{', '.join(missing)}")
    if warnings:
        return item("ENV-001", "WARN", "; ".join(warnings))
    return item("ENV-001", "PASS", f"启动环境变量齐全：{', '.join(dict.fromkeys(required + recommended))}")


def find_ascend_store_entry(config: dict) -> tuple[dict | None, str]:
    """返回 AscendStore 连接器的 extra_config 与说明。"""
    connector = config.get("kv_connector")
    if connector == POOL_CONNECTOR:
        return config.get("kv_connector_extra_config"), "顶层 AscendStoreConnector"
    if connector == "MultiConnector":
        extra = config.get("kv_connector_extra_config")
        connectors = extra.get("connectors") if isinstance(extra, dict) else None
        if not isinstance(connectors, list) or not connectors:
            return None, "MultiConnector 的 kv_connector_extra_config.connectors 为空"
        for entry in connectors:
            if isinstance(entry, dict) and entry.get("kv_connector") == POOL_CONNECTOR:
                return entry.get("kv_connector_extra_config"), "MultiConnector 内的 AscendStoreConnector"
        return None, "MultiConnector 的 connectors 中没有 AscendStoreConnector"
    return None, f"kv_connector={connector} 不是池化连接器"


STRICT_ROLE_BACKENDS = ("mooncake",)


def validate_kv_transfer_config(text: str, role: str, backend: str) -> list[str]:
    """校验 kv_transfer_config，返回错误列表（空 = 通过）。

    角色语义（P：enable_lookup=true；D：enable_lookup=false 且 save_decode_cache=false）：
      - 连接器自身的 backend 为 mooncake 时这两个字段必须存在且取值正确；
      - 连接器为 memcache 时按 R5 实测形态可以不带这两个字段，带了才核对取值。
    """
    if not text or not text.strip():
        return []
    try:
        config = json.loads(text)
    except json.JSONDecodeError as exc:
        return [f"不是合法 JSON：{exc.msg}（第 {exc.lineno} 行）"]
    if not isinstance(config, dict):
        return ["顶层必须是 JSON 对象"]
    errors = []
    connector = config.get("kv_connector")
    if not isinstance(connector, str) or not connector:
        errors.append("缺少 kv_connector")
    kv_role = config.get("kv_role")
    if kv_role not in KV_ROLES:
        errors.append(f"kv_role={kv_role!r} 不在 {KV_ROLES}")
    elif role in ROLE_KV_ROLE_ALLOWED:
        allowed = ROLE_KV_ROLE_ALLOWED[role]
        if kv_role not in allowed:
            hint = ""
            if role == "single":
                hint = "（合并部署 P/D 同体：kv_both，或 policy p 侧注入的 kv_producer + enable_lookup=true）"
            errors.append(f"角色 {role} 的 kv_role 应为 {'/'.join(allowed)}{hint}，实际为 {kv_role}")
    extra = config.get("kv_connector_extra_config")
    if extra is not None and not isinstance(extra, dict):
        errors.append("kv_connector_extra_config 必须是对象")
    if connector == "MultiConnector":
        connectors = extra.get("connectors") if isinstance(extra, dict) else None
        if not isinstance(connectors, list) or not connectors:
            errors.append("MultiConnector 的 connectors 不能为空")
        elif not any(isinstance(entry, dict) and entry.get("kv_connector") == POOL_CONNECTOR for entry in connectors):
            errors.append(f"MultiConnector 的 connectors 必须包含 {POOL_CONNECTOR}")
    if backend in ("memcache", "mooncake"):
        store_extra, problem = find_ascend_store_entry(config)
        if store_extra is None:
            errors.append(problem)
        else:
            store_backend = str(store_extra.get("backend") or backend).lower()
            strict = store_backend in STRICT_ROLE_BACKENDS
            lookup = store_extra.get("enable_lookup")
            save = store_extra.get("save_decode_cache")
            if role == "decode":
                if lookup is not False and (strict or "enable_lookup" in store_extra):
                    errors.append(f"D 节点的 AscendStore enable_lookup 应为 false，实际为 {lookup!r}")
                if save is not False and (strict or "save_decode_cache" in store_extra):
                    errors.append(f"D 节点的 AscendStore save_decode_cache 应为 false，实际为 {save!r}")
            elif role in ("prefill", "single"):
                if lookup is not True and (strict or "enable_lookup" in store_extra):
                    errors.append(f"{role} 节点的 AscendStore enable_lookup 应为 true，实际为 {lookup!r}")
    return errors


HEREDOC_RE = re.compile(r"\$\(cat\s+<<\s*['\"]?(\w+)['\"]?\n(.*?)\n\1\s*\)", re.S)


def extract_kv_transfer(text: str) -> list[str]:
    """从 serve 脚本提取 kv_transfer_config 的 JSON 文本（可能有多份，全部返回）。

    支持 02 部署包的两种写法：
      --kv-transfer-config '{"kv_connector":...}'          （单引号包裹的单行 JSON）
      KV_TRANSFER=$(cat <<'JSON' ... JSON) 且参数写作 "$KV_TRANSFER"
    """
    found: list[str] = []
    for match in HEREDOC_RE.finditer(text):
        body = match.group(2).strip()
        if body.startswith("{") and '"kv_connector"' in body:
            found.append(body)
    joined = text.replace("\\\n", " ")
    try:
        tokens = shlex.split(joined, posix=True)
    except ValueError:
        tokens = []
    for index, token in enumerate(tokens[:-1]):
        if token == "--kv-transfer-config" and tokens[index + 1].lstrip().startswith("{"):
            found.append(tokens[index + 1].strip())
    for token in tokens:
        if token.startswith("--kv-transfer-config={"):
            found.append(token.split("=", 1)[1].strip())
    return list(dict.fromkeys(found))


def classify_npu_smi(output: str) -> dict:
    """从 npu-smi info 文本识别 NPU 行数、型号与代次（A2/A3/A5，识别不出为空串）。

    兼容两种表格格式（I-010）：
      旧格式（<=26.1）：编号、型号、健康状态分列 —— ``| 0 | 910B3 | OK | ...``
        （每卡另有一行 Chip 行，健康列是数字，不计入）
      新格式（26.3）：编号+型号同列、健康状态在第 3 列 —— ``| 0     910B3 | OK | ...``
        （第 2 列里型号部分必须含字母；纯数字是 Chip 行，不计入）
    """
    count = 0
    models: list[str] = []
    for line in output.splitlines():
        if "process id" in line.lower():
            break
        cells = [cell.strip() for cell in line.split("|")]
        # 旧格式（<=26.1）：NPU 行 = 编号列纯数字 + 健康列（第 4 列）为文字；Chip 行健康列是数字。
        if len(cells) >= 4 and cells[1].isdigit() and cells[3] and not cells[3][0].isdigit():
            count += 1
            if cells[2] not in models:
                models.append(cells[2])
            continue
        # 新格式（26.3）：编号+型号同列（如 "0     910B3"），健康列在第 3 列。
        merged = re.fullmatch(r"(\d+)\s+(\S+)", cells[1]) if len(cells) >= 3 else None
        if (merged and not merged.group(2).isdigit() and cells[2] and not cells[2][0].isdigit()):
            count += 1
            if merged.group(2) not in models:
                models.append(merged.group(2))
    hardware = ""
    if models:
        names = " ".join(models).upper()
        if "910B" in names:
            hardware = "A2"
        elif "950" in names:
            hardware = "A5"
        elif "910" in names:
            hardware = "A3"
    return {"count": count, "models": models, "hardware": hardware}


def npu_processes(output: str) -> list[str]:
    """返回 NPU 进程表中形如 'pid process' 的条目。"""
    entries = []
    in_process_table = False
    for line in output.splitlines():
        if "process id" in line.lower():
            in_process_table = True
            continue
        if not in_process_table:
            continue
        # 进程表列序：NPU 编号 | 进程号 | 进程名
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[1].isdigit():
            entries.append(f"{cells[1]} {cells[2]}")
        elif len(cells) == 2 and cells[0].isdigit():
            entries.append(f"{cells[0]} {cells[1]}")
    return entries


def check_ports(ports, bind=None) -> Item:
    ports = list(ports)
    if not ports:
        return item("PORT-001", "NOT_APPLICABLE", "plan 未配置端口")
    occupied = []
    for port in ports:
        if bind is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", int(port)))
            except OSError:
                occupied.append(port)
            finally:
                sock.close()
        elif not bind(port):
            occupied.append(port)
    if occupied:
        return item("PORT-001", "BLOCK", f"端口已被占用：{', '.join(str(port) for port in occupied)}")
    return item("PORT-001", "PASS", f"端口空闲：{', '.join(str(port) for port in ports)}")


def check_mongodb(mongodb: dict | None, connect=None) -> Item:
    if not mongodb or not mongodb.get("enabled"):
        return item("MDB-001", "NOT_APPLICABLE", "plan 未要求 MongoDB")
    host = mongodb.get("host")
    port = int(mongodb.get("port") or 27017)
    if not host:
        return item("MDB-001", "BLOCK", "plan 要求 MongoDB 但未给出 host")
    connect = connect or (lambda host, port: socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_S))
    try:
        connect(host, port)
    except OSError as exc:
        return item("MDB-001", "BLOCK", f"MongoDB {host}:{port} 不可达：{exc}")
    return item("MDB-001", "PASS", f"MongoDB {host}:{port} 可达")


def vllm_process_ids(ps_output: str) -> list[str]:
    pids = []
    for line in ps_output.splitlines()[1:]:
        cells = line.split(None, 1)
        if len(cells) < 2:
            continue
        command = cells[1]
        if "vllm" in command and "extra_checks.py" not in command and "param_precheck" not in command:
            pids.append(cells[0])
    return pids


def run_checks(
    spec: dict,
    node: dict,
    environ: dict,
    env_file: dict | None,
    npu_smi: str,
    ps: str,
    bind=None,
    serve_scripts: list[str] | None = None,
) -> list[Item]:
    hardware = spec["hardware"]
    backend = spec["backend"]
    role = node.get("role", "single")
    items: list[Item] = []

    # 启动环境来源：serve 脚本里的 export（部署包生成时注入了池化变量）> 运行时提供的 env 文件
    # > plan 里的 instances[].env。只有前两者才能证明“启动环境完整”，因此都没有提供时记为未执行。
    script_env: dict = {}
    for script in serve_scripts or []:
        script_env.update(parse_env_file(script))
    serve_env = dict(node.get("env") or {})
    serve_env.update(env_file or {})
    serve_env.update(script_env)
    if serve_scripts or env_file is not None:
        items = [check_launch_env(backend, hardware, environ, serve_env)]
    else:
        missing = [name for name in launch_env_rules(backend, hardware)[0] if not serve_env.get(name)]
        hint = ("；plan 的 serve env 缺少 " + ", ".join(missing)) if missing else ""
        items.append(
            item(
                "ENV-001",
                "NOT_EXECUTED",
                "未提供 serve 脚本或启动环境文件，未核对池化启动环境变量" + hint + "；请用 run_envcheck.sh 指向 02_deploy 目录后复跑",
            )
        )

    # kv_transfer_config 来源：serve 脚本里实际写入的配置优先，其次 plan 里的配置。
    if role == "capacity-only":
        items.append(item("KVCFG-001", "NOT_APPLICABLE", "该节点只贡献池容量、不起 vLLM，没有 kv_transfer_config"))
    else:
        configs = []
        for script in serve_scripts or []:
            configs.extend(extract_kv_transfer(script))
        plan_config = (node.get("kv_transfer_config_json") or "").strip()
        if plan_config:
            configs.append(plan_config)
        if not configs:
            items.append(item("KVCFG-001", "NOT_APPLICABLE", "未提供 kv_transfer_config（plan 与 serve 脚本中都没有）"))
        else:
            errors = []
            for index, config in enumerate(configs, start=1):
                errors.extend(f"第 {index} 份：" + error for error in validate_kv_transfer_config(config, role, backend))
            if errors:
                items.append(item("KVCFG-001", "BLOCK", "kv_transfer_config 不合格：" + "；".join(errors)))
            else:
                items.append(item("KVCFG-001", "PASS", f"kv_transfer_config 合法（{len(configs)} 份），角色 {role} 的 AscendStore 语义正确"))

    items.append(check_mongodb(spec.get("mongodb")))

    if not npu_smi.strip():
        items.append(item("PLAN-001", "BLOCK", "npu-smi info 无输出，无法识别硬件"))
        items.append(item("PLAN-002", "NOT_EXECUTED", "npu-smi info 无输出，无法核对 NPU 数"))
    else:
        info = classify_npu_smi(npu_smi)
        if not info["hardware"]:
            items.append(item("PLAN-001", "BLOCK", f"无法识别 NPU 型号 {info['models']}"))
        elif info["hardware"] == hardware:
            items.append(item("PLAN-001", "PASS", f"npu-smi 识别为 {info['hardware']}（{', '.join(info['models'])}），与 plan 一致"))
        else:
            items.append(item("PLAN-001", "BLOCK", f"npu-smi 识别为 {info['hardware']}（{', '.join(info['models'])}），与 plan 的 {hardware} 不一致"))
        want = int(node.get("npus") or 0)
        if info["count"] == want:
            suffix = "（每卡 2 个 die）" if hardware == "A3" else ""
            items.append(item("PLAN-002", "PASS", f"NPU 数 {info['count']}{suffix}，与 plan 一致"))
        else:
            items.append(item("PLAN-002", "BLOCK", f"NPU 数 {info['count']}，与 plan 的 {want} 不一致"))

    items.append(check_ports(spec.get("ports") or [], bind=bind))

    processes = npu_processes(npu_smi)
    vllm_pids = vllm_process_ids(ps)
    if processes or vllm_pids:
        parts = []
        if processes:
            parts.append("NPU 上有进程：" + ", ".join(processes))
        if vllm_pids:
            parts.append("残留 vllm 进程 pid：" + ", ".join(vllm_pids))
        items.append(item("NPU-001", "BLOCK", "NPU 未空闲（" + "；".join(parts) + "），请清理后重跑"))
    else:
        items.append(item("NPU-001", "PASS", "NPU 空闲，无残留 vllm 进程"))
    return items


def overall_status(items: list[Item]) -> str:
    statuses = {entry["status"] for entry in items}
    if "BLOCK" in statuses:
        return "BLOCK"
    if "NOT_EXECUTED" in statuses:
        return "NOT_EXECUTED"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KV Navigator supplementary environment checks")
    parser.add_argument("--spec", required=True, help="envcheck_spec.json")
    parser.add_argument("--node", required=True, help="node name in the spec")
    parser.add_argument("--env-file", help="serve environment file (KEY=VALUE per line)")
    parser.add_argument("--output", help="write JSON results here")
    parser.add_argument("--serve-script", action="append", default=[], help="serve script to read kv_transfer_config from (repeatable)")
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    node = next((entry for entry in spec.get("nodes", []) if entry.get("name") == args.node), None)
    if node is None:
        print(f"Error: node {args.node!r} not found in {args.spec}", file=sys.stderr)
        return 2
    env_file = None
    if args.env_file:
        env_file = parse_env_file(Path(args.env_file).read_text(encoding="utf-8"))

    serve_scripts = [Path(path).read_text(encoding="utf-8") for path in args.serve_script if Path(path).is_file()]

    rc, npu_smi, err = run_cmd(["npu-smi", "info"])
    if rc != 0 and not npu_smi.strip():
        print(f"npu-smi info failed: {shlex.join(['npu-smi', 'info'])} rc={rc} {err.strip()}", file=sys.stderr)
    rc_ps, ps, _ = run_cmd(["ps", "-eo", "pid,args"])

    items = run_checks(spec, node, dict(os.environ), env_file, npu_smi, ps, serve_scripts=serve_scripts)
    result = {
        "node": args.node,
        "hardware": spec.get("hardware"),
        "backend": spec.get("backend"),
        "role": node.get("role"),
        "items": items,
        "overall": overall_status(items),
    }
    for entry in items:
        tag = {"NOT_APPLICABLE": "N/A", "NOT_EXECUTED": "SKIP"}.get(entry["status"], entry["status"])
        print(f"[{tag}] {entry['id']} {entry['msg']}")
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result["overall"] == "BLOCK":
        return 20
    if result["overall"] in ("WARN", "NOT_EXECUTED"):
        return 10
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
