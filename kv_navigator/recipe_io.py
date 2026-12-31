# -*- coding: utf-8 -*-
"""recipe preset.json / 官方文档 → 统一 Recipe（源自原型）。

88/88 recipe 都有 preset.json，shell 解析仅作兜底。
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional

from .recipe_schema import Instance, Recipe, series_of

_VLLM = "vllm"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_point(preset: Dict[str, Any]) -> Dict[str, Any]:
    points = preset.get("points") or {}
    if not points:
        raise ValueError("preset.json 无 points")
    key = preset.get("default_point")
    if key and key in points:
        return points[key]
    for k in ("default", "standard"):
        if k in points:
            return points[k]
    return points[next(iter(points))]


def _model_of(argv: List[str]) -> str:
    if len(argv) >= 3 and argv[0] == _VLLM and argv[1] == "serve":
        return argv[2]
    return ""


def _topology_from_argv(argv: List[str]) -> Dict[str, int]:
    def flag(name: str) -> int:
        if name in argv:
            idx = argv.index(name)
            if idx + 1 < len(argv):
                try:
                    return int(argv[idx + 1])
                except ValueError:
                    return 1
        return 1

    return {
        "tp": flag("--tensor-parallel-size"),
        "dp": flag("--data-parallel-size-local") or flag("--data-parallel-size"),
        "pp": flag("--pipeline-parallel-size"),
        "pcp": flag("--prefill-context-parallel-size"),
        "per_node": 0,
        # 多机单引擎：每进程只承担 product / nnodes 个 worker（S3-09/S3-12）
        "nnodes": max(1, flag("--nnodes")),
    }


def _is_empty_topology(topo: Dict[str, int]) -> bool:
    return not topo.get("per_node") and all(
        int(topo.get(k, 1) or 1) == 1 for k in ("tp", "dp", "pp", "pcp"))


def _topology_of(src: Dict[str, Any]) -> Dict[str, int]:
    topo = src.get("instance_topology") or {}
    per_node = int(topo.get("devicesPerNodeUsed") or 0)
    if not per_node:
        pool_gpus = int(src.get("poolGpus") or 0)
        nodes = int(src.get("nodes") or 0)
        if pool_gpus and nodes:
            per_node = pool_gpus // nodes
    return {
        "tp": int(topo.get("tp") or src.get("tp") or 1),
        # 多机时 dpSize 是全局 DP，dpLocal 才是本节点；优先 dpLocal
        "dp": int(src.get("dpLocal") or topo.get("dp") or src.get("dpSize") or 1),
        "pp": int(topo.get("pp") or src.get("pp") or 1),
        "pcp": int(topo.get("pcp") or src.get("pcp") or 1),
        "per_node": per_node,
    }


def load_recipe(recipe_dir: Path) -> Recipe:
    """读一个 recipe 目录（必须含 preset.json）。"""
    recipe_dir = Path(recipe_dir)
    preset_path = recipe_dir / "preset.json"
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    point = _pick_point(preset)

    hardware = str(point.get("hardware") or "")
    if not hardware:
        # 从目录名兜底，如 ascend_a3_w8a8c8_pd / ascend_910c / a3_single_node
        hardware = recipe_dir.name
    image = str(point.get("docker_image") or "")
    deploy_type = str(point.get("deploy_type") or "")
    base_env = {str(k): str(v) for k, v in (point.get("env") or {}).items()}

    recipe_id = f"{recipe_dir.parent.name}/{recipe_dir.name}"
    router = None
    if "prefill" in point and "decode" in point:
        instances, router = _load_pd(point, base_env)
        deploy = "pd"
    else:
        instances = _load_single(point, base_env)
        deploy = "multi_node" if len(instances) > 1 else "single"

    model = _model_of(instances[0].argv) if instances else ""
    if model.startswith("$") or model.startswith("-"):
        model = ""            # 占位符（${MODEL_PATH}）/flag 不是模型标识，走 fallback
    if not model:
        # 已池化 recipe 的 argv 是 `bash -c '<脚本>'` 或按进程展开的 serve_argv：
        # 第 3 位是 ${MODEL_PATH} 占位符——从 preset 字段里取模型名。
        # preset 字段是 recipe 目录名（如 ascend_a2_w8a8_memcache_pd），不是模型标识，
        # 只作最后兜底；优先 checkpoint_url / hf_id（模型仓库 id，与用户输入可比）。
        import re as _re
        blob = " ".join(str(a) for inst in instances for a in inst.argv)
        m = _re.search(r"vllm\s+serve\s+[\"\']?([^\s\'\"\$\\]+)", blob)
        if m and not m.group(1).startswith("-"):
            model = m.group(1)
        if not model:
            for key in ("hf_id", "checkpoint_url", "preset"):
                val = point.get(key)
                if isinstance(val, str) and val and not val.startswith("http"):
                    model = val.split("/")[-1]
                    break
                if isinstance(val, str) and val.startswith("http"):
                    # checkpoint_url 形如 https://modelscope.cn/models/<org>/<model>
                    seg = val.rstrip("/").split("/")[-1]
                    seg = seg[:-4] if seg.endswith(".git") else seg
                    if seg:
                        model = seg
                        break
    recipe = Recipe(
        recipe_id=recipe_id,
        source_path=str(preset_path),
        model=model,
        image=image,
        hardware=hardware,
        series=series_of(hardware),
        deploy=deploy,
        instances=instances,
        router=router,
        raw={"preset_sha256": _sha256(preset_path)},
    )
    if not image:
        recipe.warnings.append("preset 未给 docker_image")
    return recipe


def _load_single(point: Dict[str, Any], base_env: Dict[str, str]) -> List[Instance]:
    # 单机 preset 直接给 argv/docker_argv；多机给 head_argv/worker_argv
    head_argv = list(point.get("head_argv") or point.get("argv") or [])
    head_docker = _docker_argv_of(point.get("head_docker_argv") or point.get("docker_argv") or [])
    env = {**base_env, **{str(k): str(v) for k, v in (point.get("env") or {}).items()}}
    topo = _topology_of(point)
    if _is_empty_topology(topo) and head_argv:
        topo = _topology_from_argv(head_argv)
    instances = [
        Instance(
            name="node0",
            role="single",
            node=0,
            argv=head_argv,
            docker_argv=head_docker,
            env=env,
            topology=topo,
        )
    ]
    worker_argvs = list(point.get("worker_argvs") or [])
    # worker_docker_commands 的条目是整行 "docker run …" 文字（24 号第 5 项 b）：按命令行切分
    worker_dockers = [_docker_argv_of(w) for w in (point.get("worker_docker_commands") or [])]
    if not worker_argvs and point.get("worker_argv"):
        worker_argvs = [list(point["worker_argv"])]
    if not worker_dockers and point.get("worker_docker_argv"):
        worker_dockers = [list(point["worker_docker_argv"])]
    for idx, argv in enumerate(worker_argvs):
        docker = worker_dockers[idx] if idx < len(worker_dockers) else (
            worker_dockers[0] if worker_dockers else [])
        instances.append(
            Instance(
                name=f"node{idx + 1}",
                role="single",
                node=idx + 1,
                argv=list(argv),
                docker_argv=list(docker),
                env=dict(env),
                topology=topo,
            )
        )
    return instances


def _env_exports_of_script(script: str) -> Dict[str, str]:
    """bash 脚本里的 ``export VAR=..`` / ``VAR=..`` 行 → 环境变量表（进程展开时保留脚本级 export）。"""
    env: Dict[str, str] = {}
    for m in re.finditer(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(\"[^\"]*\"|'[^']*'|\S+)",
                         script, re.M):
        env[m.group(1)] = m.group(2).strip("'\"")
    return env


def _split_docker_command(text: str) -> List[str]:
    """整行 docker run 文本 → argv：去注释行、拼续行、shlex 切分（沿用 from_doc 的做法）。"""
    joined = ""
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        joined += (line[:-1] + " ") if line.endswith("\\") else (line + " ")
    try:
        return shlex.split(joined, posix=True)
    except ValueError:
        return []


def _docker_argv_of(value: Any) -> List[str]:
    """docker 参数归一：列表原样；整行字符串按命令行切分。

    24 号第 5 项 b：多机配置第 2 台起的 docker 命令（worker_docker_commands 等）是一整段
    文字，按单字符拆开会变成 ['d','o','c','k','e','r',...]——这里统一切成参数列表。
    """
    if isinstance(value, str):
        return _split_docker_command(value)
    if isinstance(value, (list, tuple)):
        return [str(t) for t in value]
    return []


def _subst_shell_vars(token: str, exports: Dict[str, str]) -> str:
    """脚本里 export 过的变量（``$IMAGE`` / ``${NAME}``）替换为导出值；未导出的占位符原样保留。"""
    for var, val in exports.items():
        if not val or "$" in val:
            continue
        token = re.sub(r"\$\{?" + re.escape(var) + r"\}?", lambda _m, v=val: v, token)
    return token


def _docker_image_end(tokens: List[str]) -> int:
    """docker run 参数里镜像 token 的下一个位置（镜像之后的容器命令不属于 docker 参数）。

    镜像 = 第 3 个 token 起第一个"非 flag 且非 flag 取值"的 token；flag 带 = 号的取值在
    同一 token 里，分开写的（-v /e/x:/e/y）按"flag 后跟非 - 开头 token"跳过一对。
    """
    k = 2
    while k < len(tokens):
        tok = tokens[k]
        if tok.startswith("-") and "=" not in tok \
                and k + 1 < len(tokens) and not tokens[k + 1].startswith("-"):
            k += 2
            continue
        if not tok.startswith("-") and "/" in tok and ":" in tok:
            return k + 1
        k += 1
    return len(tokens)


def _docker_argv_from_script(script: str) -> List[str]:
    """bash 脚本文本里第一条 docker run → 参数列表（24 号第 5 项 a）。

    - 脚本级 export（IMAGE/NAME）替换进参数，镜像解析得到的是真实值；
    - 截到镜像为止（镜像之后的 ``bash`` 等容器命令不带出）；
    - 官方的 ``--name`` 不带入（部署包统一命名，重复 --name 会让 docker 取后者导致脚本失效）。
    """
    exports = _env_exports_of_script(script)
    for line in _join_continuations(script):
        if not re.match(r"^docker\s+run\b", line):
            continue
        try:
            tokens = shlex.split(line, posix=True)
        except ValueError:
            continue
        tokens = [_subst_shell_vars(t, exports) for t in tokens]
        trimmed = tokens[:_docker_image_end(tokens)]
        out: List[str] = []
        k = 2
        while k < len(trimmed):
            if trimmed[k] == "--name" and k + 1 < len(trimmed):
                k += 2                    # 官方 --name 不带入（部署包统一命名）
                continue
            out.append(trimmed[k])
            k += 1
        return out
    return []


def _pd_launch_dockers(pd_launch: Any) -> Dict[str, List[List[str]]]:
    """已池化脚本型官方配置的 docker run（point.pd_launch.steps.container.hosts）→ {"p": […], "d": […]}。

    每台一个 host 条目：``host`` 是 p/p0/…/d/d0/…（proxy/meta 不是推理实例，跳过），
    ``command`` 是一段 bash（export IMAGE/NAME + docker run …）。24 号第 5 项 a：读取
    程序原先没取这里，导致这批配置的容器参数全部按平台最小参数推导。
    """
    out: Dict[str, List[List[str]]] = {}
    if not isinstance(pd_launch, dict):
        return out
    steps = pd_launch.get("steps")
    hosts = None
    if isinstance(steps, dict) and isinstance(steps.get("container"), dict):
        hosts = steps["container"].get("hosts")
    if not isinstance(hosts, list):
        return out
    for h in hosts:
        if not isinstance(h, dict):
            continue
        m = re.match(r"^([pd])(\d*)$", str(h.get("host") or "").lower())
        if not m:
            continue
        argv = _docker_argv_from_script(str(h.get("command") or ""))
        if not argv:
            continue
        idx = int(m.group(2)) if m.group(2) else 0
        side = out.setdefault(m.group(1), [])
        if idx >= len(side):
            side.extend([] for _ in range(idx + 1 - len(side)))
        side[idx] = argv
    return out


def _script_env_of_argv(argv: List[str]) -> Dict[str, str]:
    """脚本型 argv（bash -c / python3 -c launcher）里全部脚本文本的 export。"""
    out: Dict[str, str] = {}
    if not argv:
        return out
    if argv[0] == "bash":
        for a in argv[1:]:
            if not str(a).startswith("-") and "\n" in str(a):
                out.update(_env_exports_of_script(str(a)))
    elif argv[0] in ("python3", "python") and len(argv) >= 3 and argv[1] == "-c":
        for tok in argv[3:]:
            if "\n" in str(tok):
                out.update(_env_exports_of_script(str(tok)))
    return out


def _load_pd(point: Dict[str, Any], base_env: Dict[str, str]):
    """P/D 各自 node_rank 从 0 起，必须映射到全局节点号（P 先、D 后）。"""
    instances: List[Instance] = []
    node_offset = 0
    for role in ("prefill", "decode"):
        rp = point.get(role) or {}
        # 角色级脚本 argv（bash 脚本）里的 export 也算本侧环境（如 D 侧 HCCL_BUFFSIZE）
        role_env = {**base_env, **_script_env_of_argv(list(rp.get("argv") or [])),
                    **{str(k): str(v) for k, v in (rp.get("env") or {}).items()}}
        node_cmds = list(rp.get("node_commands") or [])
        topo = _topology_of(rp)
        if _is_empty_topology(topo):
            sample = (node_cmds[0].get("argv") if node_cmds else rp.get("argv")) or []
            if sample:
                topo = _topology_from_argv(sample)
        if node_cmds:
            used_names: set = set()
            for cmd in node_cmds:
                node_rank = int(cmd.get("node_rank") or 0)
                argv = list(cmd.get("argv") or [])
                docker = _docker_argv_of(cmd.get("docker_argv") or [])
                cmd_env = {**role_env, **{str(k): str(v) for k, v in (cmd.get("env") or {}).items()}}
                # 脚本型 argv（bash -c / python3 -c launcher）：真正的 vLLM serve 在
                # processes[*].serve_argv 里（对拍发现的注入缺口：在脚本 argv 末尾追加
                # --kv-transfer-config 是位置参数，不生效）→ 按进程展开为独立实例。
                procs = [p for p in (cmd.get("processes") or []) if p.get("serve_argv")]
                script_env = _script_env_of_argv(argv)
                if argv and argv[0] != "vllm" and procs:
                    for k, pr in enumerate(procs):
                        sa = list(pr["serve_argv"])
                        # 脚本级 export（HCCL_BUFFSIZE 等）保留；进程级 env 优先
                        env = {**cmd_env, **script_env,
                               **{str(a): str(b) for a, b in (pr.get("env") or {}).items()}}
                        topo_p = _topology_from_argv(sa)
                        if _is_empty_topology(topo_p):
                            topo_p = topo
                        name = str(pr.get("id") or f"{role[0].upper()}{node_rank}-{k}")
                        if name in used_names:
                            name = f"{name}-{node_rank}-{k}"
                        used_names.add(name)
                        instances.append(
                            Instance(
                                name=name,
                                role=role,
                                node=node_offset + node_rank,
                                argv=sa,
                                docker_argv=docker,
                                env=env,
                                topology=topo_p,
                            )
                        )
                else:
                    env = {**cmd_env, **_script_env_of_argv(argv)}
                    name = f"{role[0].upper()}{node_rank}"
                    instances.append(
                        Instance(
                            name=name,
                            role=role,
                            node=node_offset + node_rank,
                            argv=argv,
                            docker_argv=docker,
                            env=env,
                            topology=topo,
                        )
                    )
            node_offset += len(node_cmds)
        else:
            instances.append(
                Instance(
                    name=role[0].upper() + "0",
                    role=role,
                    node=node_offset,
                    argv=list(rp.get("argv") or []),
                    docker_argv=_docker_argv_of(rp.get("docker_argv") or []),
                    env=role_env,
                    topology=topo,
                )
            )
            node_offset += 1

    # 已池化脚本型配置的 docker run 在 pd_launch（24 号第 5 项 a）：按节点补到
    # 没带 docker_argv 的实例上（每台一份；同台多进程共用同一容器）。
    pd_doc = _pd_launch_dockers(point.get("pd_launch"))
    for role, side in (("prefill", "p"), ("decode", "d")):
        argvs = pd_doc.get(side) or []
        if not argvs:
            continue
        seen: List[int] = []
        for i in instances:
            if i.role == role and i.node not in seen:
                seen.append(i.node)
        for k, node in enumerate(seen):
            if k >= len(argvs) or not argvs[k]:
                continue
            for i in instances:
                if i.role == role and i.node == node and not i.docker_argv:
                    i.docker_argv = list(argvs[k])

    router = None
    r = point.get("router") or {}
    if r.get("argv"):
        router = Instance(
            name="router",
            role="router",
            node=0,
            argv=list(r["argv"]),
            docker_argv=_docker_argv_of(point.get("docker_argv") or []),
            env=dict(base_env),
        )
    return instances, router


# ---------------------------------------------------------------------------
# 官方文档适配（二期能力，先支持"文档里有可执行命令块"的情况）
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:bash|sh|shell)?\s*\n(.*?)```", re.S)


def _join_continuations(block: str) -> List[str]:
    lines = []
    buf = ""
    for raw in block.splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        lines.append(buf)
        buf = ""
    if buf:
        lines.append(buf)
    return lines


def from_doc(md_path: Path) -> Optional[Recipe]:
    """从官方文档抽取第一条 docker run / vllm serve 命令。

    返回 None 表示文档没有可执行命令（调用方记 doc_no_command）。
    """
    md_path = Path(md_path)
    text = md_path.read_text(encoding="utf-8", errors="replace")
    argv: List[str] = []
    docker: List[str] = []
    for block in _FENCE.findall(text):
        for line in _join_continuations(block):
            try:
                tokens = shlex.split(line, posix=True)
            except ValueError:
                continue
            if not tokens:
                continue
            if tokens[0] == "docker" and "run" in tokens[:3] and _VLLM in tokens:
                idx = tokens.index(_VLLM)
                docker, argv = tokens[:idx], tokens[idx:]
                break
            if tokens[0] == _VLLM and len(tokens) > 1 and tokens[1] == "serve":
                docker, argv = [], tokens
                break
        if argv:
            break
    if not argv:
        return None

    image = ""
    if docker:
        for tok in docker:
            if "/" in tok and ":" in tok and not tok.startswith("-"):
                image = tok
                break
    inst = Instance(
        name="node0",
        role="single",
        node=0,
        argv=argv,
        docker_argv=docker,
        env={},
        topology=_doc_topology(argv),
    )
    return Recipe(
        recipe_id=md_path.stem,
        source_path=str(md_path),
        model=_model_of(argv),
        image=image,
        hardware="",
        series="UNKNOWN",
        deploy="single",
        instances=[inst],
        raw={"doc_sha256": _sha256(md_path)},
    )


def _doc_topology(argv: List[str]) -> Dict[str, int]:
    def flag(name: str) -> int:
        if name in argv:
            idx = argv.index(name)
            if idx + 1 < len(argv):
                try:
                    return int(argv[idx + 1])
                except ValueError:
                    return 1
        return 1

    return {
        "tp": flag("--tensor-parallel-size"),
        "dp": flag("--data-parallel-size"),
        "pp": flag("--pipeline-parallel-size"),
        "pcp": flag("--prefill-context-parallel-size"),
    }
