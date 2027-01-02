# -*- coding: utf-8 -*-
"""EnvCheckSpec → 01_envcheck/ 脚本包。

模板只做替换，不含业务判断；所有判断都在 spec.py（生成时）与容器内脚本（运行时）。
占位符形如 @@NAME@@，渲染后不允许残留。
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from .spec import EnvCheckSpec, managed_memory_mb_for

PLACEHOLDER_RE = re.compile(r"@@[A-Z_]+@@")

MODULE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = MODULE_DIR / "templates"
VENDOR_DIR = MODULE_DIR / "vendor"

BUNDLE_NAME = "01_envcheck"
VENDOR_SUBDIR = "vendor/kvpool_envcheck"

# 宿主机预检阈值（可被运行时的 KV_NAVIGATOR_MIN_DISK_GB / KV_NAVIGATOR_MIN_MEM_MARGIN_MB 覆盖）。
MIN_DISK_GB = 50
MIN_MEM_MARGIN_MB = 32 * 1024
DATA_DIR = "/data2"


def sh_quote(value: object) -> str:
    """POSIX shell 单引号转义；空串转成 ''。"""
    text = str(value)
    return "'" + text.replace("'", "'\"'\"'") + "'"


def _default_value(value: str) -> str:
    """shell 参数展开默认值位置使用的裸值：只接受不含空白与 shell 元字符的简单路径。"""
    if not re.fullmatch(r"[/\w.\-]+", value):
        raise ValueError(f"不能作为 shell 默认值的裸值：{value!r}")
    return value


def _node_lines(spec: EnvCheckSpec, fields) -> list[str]:
    lines = []
    for node in spec.nodes:
        # 整行加单引号：逐格加引号会让分隔符 | 变成 shell 管道。
        lines.append("  " + sh_quote("|".join(str(value) for value in fields(node))))
    return lines


def ssd_args(spec: EnvCheckSpec) -> list[str]:
    """上游 SSD Offload 参数；未启用时为空。"""
    if not spec.ssd.enabled:
        return []
    return ["--ssd-offload", "--ssd-path", spec.ssd.vendor_path()]


def _fill(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace(f"@@{key}@@", value)
    return template


def _ports_text(spec: EnvCheckSpec) -> str:
    return " ".join(str(port) for port in spec.ports)


def render_envcheck_bundle(spec: EnvCheckSpec, out_dir: str | Path) -> list[str]:
    """把环境检查脚本包渲染到 out_dir/01_envcheck/，返回写入的相对路径（相对 out_dir）。

    out_dir 是三件套的根目录；已存在的同名文件会被覆盖。
    """
    spec.validate()
    bundle = Path(out_dir) / BUNDLE_NAME
    bundle.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    # 1. vendor 副本（整目录拷贝，含 rules.json 与 artifacts/；不拷 __pycache__ 等本地编译产物）。
    vendor_dst = bundle / VENDOR_SUBDIR
    # 覆盖式拷贝（不删除输出目录里已有的其他内容）。
    shutil.copytree(VENDOR_DIR / "kvpool_envcheck", vendor_dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in sorted(vendor_dst.rglob("*")):
        if path.is_file():
            files[path.relative_to(bundle).as_posix()] = path

    # 2. 规格 + 容器内脚本（原样拷贝）。
    spec_path = bundle / "envcheck_spec.json"
    spec_path.write_bytes((json.dumps(spec.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    files[spec_path.name] = spec_path
    for name in ("extra_checks.py", "param_precheck.py", "heavy_skip_launcher.py"):
        target = bundle / name
        shutil.copyfile(TEMPLATE_DIR / name, target)
        target.chmod(0o755)
        files[name] = target
    # I-008：脚本注释让现场用 gate_map.py 判定门禁，必须随包提供（自包含，仅标准库）。
    gate_map_dst = bundle / "gate_map.py"
    shutil.copyfile(MODULE_DIR / "gate_map.py", gate_map_dst)
    gate_map_dst.chmod(0o755)
    files[gate_map_dst.name] = gate_map_dst

    # 3. 宿主机侧脚本（模板替换）。
    image = spec.image or ""  # 为空时宿主机预检的镜像项会 BLOCK，并提示补 plan.image
    host_values = {
        "IMAGE": sh_quote(image),
        "HARDWARE": sh_quote(spec.hardware),
        "BACKEND": sh_quote(spec.backend),
        # 业务网卡（P0-4）：空值会让 HCCL_SOCKET_IFNAME 为空，启动即失败；多机直接拦，单机提示
        "NIC_NAME": sh_quote(spec.nic or ""),
        "DEPLOYMENT_MODE": sh_quote(spec.deployment_mode),
        "MIN_DISK_GB": str(MIN_DISK_GB),
        "MIN_MEM_MARGIN_MB": str(MIN_MEM_MARGIN_MB),
        # 位于 ${KV_NAVIGATOR_DATA_DIR:-...} 默认值位置，不能加引号（引号会进入变量值）；仅允许简单路径。
        "DATA_DIR": _default_value(DATA_DIR),
        "PORTS": _ports_text(spec),
        "NODE_LINES": "\n".join(
            _node_lines(
                spec,
                lambda node: (
                    node.name,
                    node.role,
                    node.container,
                    node.host,
                    node.npus,
                    managed_memory_mb_for(node, spec),
                    node.image or image,
                ),
            )
        ),
    }
    run_values = {
        "HARDWARE": sh_quote(spec.hardware),
        "BACKEND": sh_quote(spec.backend),
        "DEPLOYMENT_MODE": sh_quote(spec.deployment_mode),
        "LINK_TYPE": sh_quote(spec.link_type),
        "SKIP_HEAVY": "1" if spec.skip_heavy else "0",
        "MAINTENANCE_WINDOW": "1" if spec.maintenance_window else "0",
        "HEAVY_RULES": " ".join(sh_quote(rule) for rule in spec.heavy_rules()),
        "SSD_ARGS": " ".join(sh_quote(arg) for arg in ssd_args(spec)),
        "RUN_NODE_LINES": "\n".join(
            _node_lines(
                spec,
                lambda node: (node.name, node.role, node.container, managed_memory_mb_for(node, spec), ",".join(node.instances)),
            )
        ),
    }
    param_values = {
        "PARAM_NODE_LINES": "\n".join(_node_lines(spec, lambda node: (node.name, node.role, node.container))),
    }
    rendered = {
        "00_host_precheck.sh": host_values,
        "run_envcheck.sh": run_values,
        "param_precheck.sh": param_values,
    }
    for name, values in rendered.items():
        template = (TEMPLATE_DIR / name).read_text(encoding="utf-8")
        content = _fill(template, values)
        target = bundle / name
        target.write_bytes(content.encode("utf-8"))
        target.chmod(0o755)
        files[name] = target

    # 3.5 顶层 README（E01：02_deploy/04_acceptance 已有，01_envcheck 原先只有 vendor README）
    node_lines = "\n".join(
        f"| {node.name} | {node.role} | {node.host} | {node.container} | {node.npus} | "
        f"{managed_memory_mb_for(node, spec)} |" for node in spec.nodes
    )
    readme = f"""# 01_envcheck — 环境检查包（KV Navigator 1.0 生成）

> 机型：{spec.hardware}｜后端：{spec.backend}｜部署：{spec.deployment_mode}｜链路：{spec.link_type}
> 镜像：{image or '（plan 未填 image，宿主机预检会 BLOCK）'}
> 能力边界：本包只服务 `memcache|mooncake` standalone 池；不支持 UCM / TQ4 / OceanStor A800 / K8s 部署。

## 节点

| 节点 | 角色 | 主机 | 容器 | NPU（物理卡） | 托管内存 MB |
|---|---|---|---|---|---|
{node_lines}

## 用法（每台节点各跑一次）

```bash
# 0) 宿主机预检：必须 HOST_PRECHECK_OK（退出码 0）
bash 01_envcheck/00_host_precheck.sh
#    可选：KV_NAVIGATOR_PRECHECK_LOG=<汇总目录>/host_precheck_<节点>.log

# 1) 起常驻容器（检查器在运行中的容器里跑）
bash 02_deploy/00_container_<节点>.sh
#    或本机：bash 02_deploy/run_all.sh container

# 2) 容器内检查（只检查本机存在的容器）
bash 01_envcheck/run_envcheck.sh
#    只查一个节点：KV_NAVIGATOR_NODE=N0 bash 01_envcheck/run_envcheck.sh

# 3) 可选：serve 参数预检（容器内要有 vllm）
KV_NAVIGATOR_NODE=N0 KV_NAVIGATOR_SERVE_ARGV_FILE=02_deploy/02_N0.sh bash 01_envcheck/param_precheck.sh
```

## 产物

- `results/<节点>/kvpool_envcheck_*.report.txt`：上游 24 条规则的人读报告。
- `results/<节点>/kvpool_envcheck_*.result.json`：机读结果与证据。
- `results/<节点>/extra_checks.json`：自补检查（ENV/KVCFG/MDB/PLAN/PORT/NPU）。
- `results/<节点>/param_precheck.json`：可选参数预检结果。
- `results/<节点>/exit_code`：上游退出码。

## 门禁（汇总机）

```bash
python3 01_envcheck/gate_map.py 01_envcheck/results --expect {','.join(n.name for n in spec.nodes)} \\
  --output 01_envcheck/results/gate.json
# 0=PASS 10=RISK 20=BLOCK
```

## 已知边界

- 检查器是**本机/本容器**执行，没有跨机 SSH 编排；要把各台收齐须逐台跑并手工汇总 results。
- `gate_map.py` 只读 results 根目录固定的 `host_precheck.log|txt`；多机日志请分别命名后合并（E02）。
- 上游只读，默认不修复环境；`--deployment-mode multi-node` 只用于规则筛选，不会连其它机器。
- 输入里的测试占位（如 11.11.11.x / NIC=sss）会触发 HOST-001/NIC 相关提示，验收请用真实输入重新生成。
"""
    readme_path = bundle / "README.md"
    readme_path.write_bytes(readme.encode("utf-8"))
    files[readme_path.name] = readme_path

    # 4. 清单：记录规格摘要与重检查处理方式，供回传与审计。
    manifest = {
        "bundle": BUNDLE_NAME,
        "hardware": spec.hardware,
        "backend": spec.backend,
        "deployment_mode": spec.deployment_mode,
        "link_type": spec.link_type,
        "image": image,
        "nodes": [node.name for node in spec.nodes],
        "heavy_rules": list(spec.heavy_rules()),
        "skip_heavy": spec.skip_heavy,
        "maintenance_window": spec.maintenance_window,
        "ssd": spec.ssd.to_dict(),
        "ports": list(spec.ports),
        "vendor": {"name": "kvpool_envcheck", "commit": "d74134525104d95262a61d1970d44152cb2c281a", "license": "Apache-2.0"},
        "files": sorted(files),
    }
    manifest_path = bundle / "envcheck_manifest.json"
    manifest_path.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    files[manifest_path.name] = manifest_path

    # 5. 渲染自检：宿主机侧脚本不允许残留占位符，且必须是 LF、无 BOM。
    for name in rendered:
        raw = (bundle / name).read_bytes()
        if raw.startswith(bytes([0xEF, 0xBB, 0xBF])) or bytes([13]) in raw:
            raise ValueError(f"{name}: 必须是 UTF-8 无 BOM、LF 行尾")
        leftover = PLACEHOLDER_RE.findall(raw.decode("utf-8"))
        if leftover:
            raise ValueError(f"{name}: 渲染残留占位符 {sorted(set(leftover))}")
    return sorted(f"{BUNDLE_NAME}/{relative}" for relative in files)
