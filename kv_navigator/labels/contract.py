# -*- coding: utf-8 -*-
"""标签契约（kv_label/v1）与等价级别。

设计口径（30 轮计划 R2）：

- **银标签** = `ci/03_候选` 的候选用例；**金标签** = `ci/04_验收/A3_recipes_accept`
  的验收用例（与候选逐字节一致 + `_verified/verified.json`）。
- 每个标签 = 身份 + 参数向量 + 产物树哈希 + 来源；参数向量是"精确模式"的检索键。
- 等价级别 L0–L3：L0 逐字节 / L1 规范化 / L2 语义 / L3 行为；允许差异集把
  "可以不一样但等价"的差异显式登记成编号（AD-xx），避免"看起来不一样就判失败"。

本模块只读：不写 03/04，不修改任何标签产物。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

KV_LABEL_SCHEMA = "kv_label/v1"
VECTOR_SCHEMA = "kv_label_vector/v1"

# 等价级别（由严到宽）
LEVELS: Tuple[str, ...] = ("L0", "L1", "L2", "L3")
LEVEL_DESC = {
    "L0": "逐字节一致（整棵用例树）",
    "L1": "规范化一致（换行/空白/时间戳/IP 字面量/绝对路径等易变项屏蔽后）",
    "L2": "语义一致（身份/拓扑/镜像/池参数/端口/环境变量集合解析后相等）",
    "L3": "行为兼容（默认值或顺序不同，但运行时行为按契约等价）",
    "FAIL": "不一致且不能归入允许差异集",
}

# 标签等级
GRADES = ("gold", "silver", "stale")

# 允许差异集：编号 → 说明与最低可接受级别
ALLOWED_DIFFS: Dict[str, Dict[str, str]] = {
    "AD-01": {"code": "line-ending", "min_level": "L1", "desc": "CRLF/CR 与 LF 混用、尾随空白"},
    "AD-02": {"code": "trailing-blank", "min_level": "L1", "desc": "文件末尾空行数量不同"},
    "AD-03": {"code": "volatile-timestamp", "min_level": "L1", "desc": "生成时间戳/日期注释"},
    "AD-04": {"code": "ip-literal", "min_level": "L1", "desc": "IP 字面量不同（占位符 vs 实值）"},
    "AD-05": {"code": "abs-path", "min_level": "L1", "desc": "权重/日志/配置的绝对路径不同"},
    "AD-06": {"code": "section-comment", "min_level": "L1", "desc": "分节注释行差异"},
    "AD-07": {"code": "argv-order", "min_level": "L2", "desc": "命令行 flag 顺序不同"},
    "AD-08": {"code": "env-order", "min_level": "L2", "desc": "环境变量/export 顺序不同"},
    "AD-09": {"code": "container-name", "min_level": "L2", "desc": "容器名/标签前缀不同（OWNER 前缀）"},
    "AD-10": {"code": "log-path", "min_level": "L2", "desc": "日志目录/文件名不同"},
    "AD-11": {"code": "equivalent-default", "min_level": "L3", "desc": "显式写出与默认值等价（如 --max-model-len 默认）"},
    "AD-12": {"code": "extra-comment", "min_level": "L3", "desc": "额外的说明性注释（不影响执行）"},
}

# 硬件字符串 → 代次
GENERATION_BY_HARDWARE = {
    "ascend_910b": "A2", "ascend_a2": "A2", "910b": "A2",
    "ascend_910c": "A3", "ascend_a3": "A3", "910c": "A3",
    "ascend_950dt": "A5", "ascend_950pr": "A5", "ascend_950": "A5", "950": "A5",
}

CANDIDATE_ROOT = Path("ci") / "03_候选"
ACCEPTANCE_ROOT = Path("ci") / "04_验收" / "A3_recipes_accept"

_POOL_TOKENS = ("memcache", "mooncake")
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_TS_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b")
# 绝对路径（/mnt/weight2/xxx、/data3/kvpool/xxx）→ 统一占位；但保留 /usr、/dev、/etc 等系统路径
_VOLATILE_PATH_RE = re.compile(r"(?<![\w.-])/(?:mnt|data\d*|home|opt|root|var/tmp|tmp)(?:/[\w.@%+-]+)+")
_ENV_ASSIGN_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_ENV_DEFAULT_RE = re.compile(r"^:?\s*\"?\$\{([A-Za-z_][A-Za-z0-9_]*)(?::?=)([^}\"]*)\}\"?\s*$")
# NODE_IPS=("a" "b") 后面常跟注释，不能锚到行尾
_NODE_IPS_RE = re.compile(r"^\s*NODE_IPS=\(([^)]*)\)", re.M)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def candidate_root(root: Optional[Path] = None) -> Path:
    return Path(root) if root else repo_root() / CANDIDATE_ROOT


def acceptance_root(root: Optional[Path] = None) -> Path:
    return Path(root) if root else repo_root() / ACCEPTANCE_ROOT


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIX = {".pyc", ".pyo"}


def case_files(case_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(Path(case_dir).rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_PARTS for part in p.parts) or p.suffix in SKIP_SUFFIX:
            continue
        if p.name == ".DS_Store":
            continue
        out.append(p)
    return out


def tree_hashes(case_dir: Path) -> Dict[str, str]:
    root = Path(case_dir)
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in case_files(root)}


def tree_digest(case_dir: Path) -> str:
    h = hashlib.sha256()
    for rel, sha in tree_hashes(case_dir).items():
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# 用例读取与身份识别
# ---------------------------------------------------------------------------
def classify(rel: Path) -> Dict[str, Any]:
    """从相对路径推断身份（代次/模型/recipe/池/层级/形态）。

    rel 形如 `A3_recipes/DeepSeek-V4.1-Flash/ascend_a3_w4a8_pd_memcache`；
    04 验收的 rel 从模型开始（没有代次层）。
    """
    parts = Path(rel).parts
    generation = ""
    model = ""
    recipe = ""
    if parts and parts[0].endswith("_recipes"):
        generation = parts[0][: -len("_recipes")]
        model = parts[1] if len(parts) > 1 else ""
        recipe = parts[2] if len(parts) > 2 else ""
    else:
        model = parts[0] if parts else ""
        recipe = parts[1] if len(parts) > 1 else ""
    low = "/".join(parts).lower()
    pool = ""
    for token in _POOL_TOKENS:
        if token in recipe.lower() or token in low:
            pool = token
            break
    level = 2
    if "ssd" in recipe.lower() or "/points/ssd/" in ("/" + low):
        level = 3
    return {"generation": generation, "model": model, "recipe": recipe, "pool": pool, "level": level}


def read_delta(case_dir: Path) -> Dict[str, Any]:
    """`_delta.json`：候选变体的派生来源（derived_from / pool / launch_form）。"""
    p = Path(case_dir) / "_delta.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(read_text(p) or "{}")
    except ValueError:
        return {}


def base_recipe_of(case_dir: Path) -> str:
    """候选变体 → 基线 recipe_id（`<model>/<recipe>`，与 knowledge_base 的 recipe_id 同构）。

    405 个候选全部有 `_delta.json.derived_from`，且都能在 202 条基线 recipe 里解析到；
    这是"候选 = 基线 recipe × 池后端"的派生链，也是精确模式选模板的入口。
    """
    return str(read_delta(case_dir).get("derived_from") or "")


def source_revision(preset: Dict[str, Any]) -> str:
    """preset.source.revision（上游文档/配方的版本锚点）。"""
    src = preset.get("source") if isinstance(preset, dict) else None
    if isinstance(src, dict):
        return str(src.get("revision") or "")
    return ""


def base_recipe_preset(generation: str, base_recipe: str) -> Dict[str, Any]:
    p = repo_root() / "recipes" / generation / Path(base_recipe) / "preset.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(read_text(p) or "{}")
    except ValueError:
        return {}


def freshness(case_dir: Path, generation: str = "", base_recipe: str = "") -> Dict[str, Any]:
    """标签新鲜度：候选 preset 的上游 revision vs 当前基线 recipe 的 revision。

    另记两个"生成器 vintage"标记（TODO 兜底块 / router source 注入），
    用于识别标签语料是否由多个生成器版本混合产出。
    """
    case_dir = Path(case_dir)
    preset = {}
    p = case_dir / "preset.json"
    if p.is_file():
        try:
            preset = json.loads(read_text(p) or "{}")
        except ValueError:
            preset = {}
    base = base_recipe or base_recipe_of(case_dir)
    gen = generation or (base_recipe_of(case_dir).split("/")[0] and "")
    if not gen:
        # 由目录结构推断：ci/03_候选/<gen>_recipes/<model>/<recipe>
        parts = case_dir.parts
        for part in parts:
            if part.endswith("_recipes"):
                gen = part[: -len("_recipes")]
                break
    base_preset = base_recipe_preset(gen, base) if (gen and base) else {}
    cand_rev = source_revision(preset)
    base_rev = source_revision(base_preset)
    env_text = read_text(case_dir / "00_env.sh")
    router_text = read_text(case_dir / "router.sh")
    markers = {
        "undefined_todo_block": "TODO 生成器未给默认值" in env_text,
        "router_source_injected": bool(router_text) and "00_env.sh" in router_text.split("\n")[0],
    }
    # 判据：候选 preset 的上游 revision 与当前基线 recipe 的 revision 是否一致。
    # 注意：引擎脚本不能直接比——生成器会往候选的 P*/D* 里注入池 env/connector，
    # 逐字节必然不同；"能否复现"由 tools/label_diff.py 重新生成后判定。
    if cand_rev and base_rev:
        state = "fresh" if cand_rev == base_rev else "stale"
    else:
        state = "unknown"
    return {"state": state, "candidate_revision": cand_rev, "base_revision": base_rev,
            "base_recipe": base, "markers": markers}


def _point_of(preset: Dict[str, Any]) -> Dict[str, Any]:
    points = preset.get("points") or {}
    if not isinstance(points, dict) or not points:
        return {}
    for key in (preset.get("default_point"), preset.get("default"), "default", "standard"):
        if isinstance(key, str) and key in points:
            pt = points[key]
            if isinstance(pt, dict):
                return pt
    for value in points.values():
        if isinstance(value, dict) and value:
            return value
    return {}


def _preset_hardware(preset: Dict[str, Any], point: Dict[str, Any]) -> str:
    for src in (point, preset):
        value = src.get("hardware")
        if isinstance(value, str) and value:
            return value
    return ""


def parse_env_sh(text: str) -> Dict[str, str]:
    """解析 00_env.sh 的变量：`: "${VAR:=v}"`、`VAR=v`、`export VAR=...`（只取可静态读出的）。"""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _ENV_DEFAULT_RE.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
            continue
        m = _ENV_ASSIGN_RE.match(line)
        if m:
            value = m.group(2).strip()
            if value.startswith("("):
                continue
            value = value.strip("\"'")
            # 含命令替换/引用的不静态解析
            if "$(" in value or "${" in value:
                continue
            out[m.group(1)] = value
    return out


def parse_node_ips(text: str) -> List[str]:
    """`NODE_IPS=("<NODE0_IP>" "<NODE1_IP>")` → ["<NODE0_IP>", "<NODE1_IP>"]。"""
    m = _NODE_IPS_RE.search(text)
    if not m:
        return []
    return [(a or b) for a, b in re.findall(r"\"([^\"]*)\"|'([^']*)'", m.group(1))]


def flag_value(text: str, flag: str) -> Optional[int]:
    """在脚本文本里找 `--flag N` / `--flag=N`。"""
    for pat in (re.escape(flag) + r"[=\s]+(\d+)",):
        m = re.search(pat, text)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                return None
    return None


def read_case(case_dir: Path, rel: Optional[Path] = None) -> Dict[str, Any]:
    """读一个用例目录 → 标签素材（身份、preset、脚本、产物哈希）。"""
    case_dir = Path(case_dir)
    rel = Path(rel) if rel is not None else case_dir
    identity = classify(rel)
    preset: Dict[str, Any] = {}
    preset_path = case_dir / "preset.json"
    if preset_path.is_file():
        try:
            preset = json.loads(read_text(preset_path) or "{}")
        except ValueError:
            preset = {}
    point = _point_of(preset)
    env_text = read_text(case_dir / "00_env.sh")
    env = parse_env_sh(env_text)
    node_ips = parse_node_ips(env_text)
    scripts: Dict[str, str] = {}
    # 引擎脚本数量就是 P/D 台数（P0..P7 / D0..D7 / node0..N / single_node）
    engine_files: List[str] = []
    for p in sorted(case_dir.glob("*.sh")):
        name = p.name
        if name == "router.sh":
            continue
        if re.match(r"^(?:P|D)\d*\.sh$|^node\d+\.sh$|^single_node\.sh$", name):
            scripts[name] = read_text(p)
            engine_files.append(name)
    has_p = "P0.sh" in scripts or any(k.startswith("P") and k.endswith(".sh") for k in scripts)
    has_d = "D0.sh" in scripts or any(k.startswith("D") and k.endswith(".sh") for k in scripts)
    deploy = "pd" if (has_p and has_d) else "colocated"
    deploy_type = str(point.get("deploy_type") or "")
    if deploy_type in ("pd_cluster", "pd"):
        deploy = "pd"
    hardware = _preset_hardware(preset, point) or identity["generation"]
    generation = GENERATION_BY_HARDWARE.get(str(hardware).lower(), identity["generation"] or "")
    pool = identity["pool"] or str(preset.get("kv_offload") or "")
    if isinstance(preset.get("kv_offload"), dict):
        pool = str(preset["kv_offload"].get("pool") or preset["kv_offload"].get("backend") or pool)
    return {
        "path": case_dir,
        "rel": rel.as_posix(),
        "identity": {**identity, "generation": generation or identity["generation"],
                     "pool": pool, "deploy": deploy},
        "preset": preset,
        "point": point,
        "env": env,
        "node_ips": node_ips,
        "scripts": scripts,
        "engine_files": engine_files,
        "files": tree_hashes(case_dir),
    }


def _flag_in(argv: List[Any], name: str) -> int:
    try:
        idx = list(argv).index(name)
    except ValueError:
        return 0
    if idx + 1 < len(argv):
        try:
            return int(argv[idx + 1])
        except (TypeError, ValueError):
            return 0
    return 0


def _side_topology(point: Dict[str, Any], side: str, script_text: str) -> Dict[str, int]:
    sub = point.get(side) or {}
    if not sub and side == "prefill":
        # 多机合并部署：preset 用 head_argv/worker_argv 而不是 prefill/decode
        head = list(point.get("head_argv") or [])
        if head:
            sub = {
                "nodes": int(point.get("node_count") or 0),
                "tp": _flag_in(head, "--tensor-parallel-size"),
                "dpLocal": _flag_in(head, "--data-parallel-size-local") or _flag_in(head, "--data-parallel-size"),
                "pp": _flag_in(head, "--pipeline-parallel-size"),
                "pcp": _flag_in(head, "--prefill-context-parallel-size"),
            }
    topo = sub.get("instance_topology") or {}
    per_node = int(topo.get("devicesPerNodeUsed") or 0) or int(sub.get("poolGpus") or 0) // max(1, int(sub.get("nodes") or 1))
    out = {
        "nodes": int(sub.get("nodes") or 0),
        "tp": int(topo.get("tp") or sub.get("tp") or 0),
        "dp": int(sub.get("dpLocal") or topo.get("dp") or 0),
        "pp": int(topo.get("pp") or sub.get("pp") or 0),
        "pcp": int(topo.get("pcp") or sub.get("pcp") or 0),
        "per_node": per_node,
    }
    # preset 缺失时从脚本 argv 兜底
    if script_text:
        out["tp"] = out["tp"] or (flag_value(script_text, "--tensor-parallel-size") or 0)
        out["dp"] = out["dp"] or (flag_value(script_text, "--data-parallel-size-local") or 0)
        out["pp"] = out["pp"] or (flag_value(script_text, "--pipeline-parallel-size") or 0)
        out["pcp"] = out["pcp"] or (flag_value(script_text, "--prefill-context-parallel-size") or 0)
    return out


def extract_vector(case: Dict[str, Any]) -> Dict[str, Any]:
    """用例 → 参数向量（精确模式的检索键）。缺失字段用 0/"" 表示未知，不猜。"""
    ident = case["identity"]
    point = case["point"] or {}
    env = case["env"] or {}
    scripts = case["scripts"] or {}
    # 每侧脚本内容拼起来做 flag 兜底；脚本数量就是台数
    p_files = [n for n in (case.get("engine_files") or []) if re.match(r"^P\d*\.sh$", n)]
    d_files = [n for n in (case.get("engine_files") or []) if re.match(r"^D\d*\.sh$", n)]
    single_files = [n for n in (case.get("engine_files") or []) if n == "single_node.sh"]
    p_text = "\n".join(scripts.get(n, "") for n in p_files)
    d_text = "\n".join(scripts.get(n, "") for n in d_files)
    single_text = "\n".join(scripts.get(n, "") for n in single_files)
    if ident["deploy"] != "pd":
        p_text = p_text or single_text
    nodes_total = len(case["node_ips"] or [])
    p_side = _side_topology(point, "prefill", p_text)
    d_side = _side_topology(point, "decode", d_text)
    if ident["deploy"] != "pd":
        p_side = {**p_side,
                  "nodes": len(p_files) or len(single_files) or p_side["nodes"] or nodes_total}
        d_side = {"nodes": 0, "tp": 0, "dp": 0, "pp": 0, "pcp": 0, "per_node": 0}
    else:
        # P/D 台数：以引擎脚本数量为准（P0..P7 / D0..D7 就是物理台数）；
        # preset 的 prefill.nodes 常是"每 rank 组节点数"，不能当台数用。
        p_side = {**p_side, "nodes": len(p_files) or p_side["nodes"]}
        d_side = {**d_side, "nodes": len(d_files) or d_side["nodes"]}
    image = str(point.get("docker_image") or env.get("IMAGE") or case["preset"].get("image") or "")
    connector = str(point.get("pd_connector") or "")
    vector = {
        "schema": VECTOR_SCHEMA,
        "generation": ident["generation"],
        "model": ident["model"],
        "recipe": ident["recipe"],
        "pool": ident["pool"],
        "deploy": ident["deploy"],
        "level": int(ident["level"]),
        # preset 的 node_count 是"每 rank 组节点数"，不能当总台数；总台数取
        # max(NODE_IPS 条数, P+D 脚本数之和)，两者不一致时以更大的物理台数为准
        "nodes": max(nodes_total, int(p_side.get("nodes") or 0) + int(d_side.get("nodes") or 0))
        or int(point.get("node_count") or 0),
        "nodes_p": int(p_side.get("nodes") or 0),
        "nodes_d": int(d_side.get("nodes") or 0),
        "image": image,
        "connector": connector,
        "p": {k: int(p_side.get(k) or 0) for k in ("tp", "dp", "pp", "pcp", "per_node")},
        "d": {k: int(d_side.get(k) or 0) for k in ("tp", "dp", "pp", "pcp", "per_node")},
        "iface": str(env.get("IFACE_NAME") or ""),
        "model_path": str(env.get("MODEL_PATH") or ""),
        "master_ha": "MASTER" in " ".join(env.keys()).upper() or "P1" in scripts,
        "ports": _ports_of(env, p_text, d_text),
    }
    return vector


def _ports_of(env: Dict[str, str], p_text: str, d_text: str) -> Dict[str, int]:
    def first_int(*values: Any) -> int:
        for v in values:
            try:
                n = int(str(v).strip())
                if n:
                    return n
            except (TypeError, ValueError):
                continue
        return 0

    return {
        "p": first_int(env.get("P_PORT"), flag_value(p_text, "--port")),
        "d": first_int(env.get("D_PORT"), flag_value(d_text, "--port")),
        "router": first_int(env.get("ROUTER_PORT")),
        "master": first_int(env.get("MASTER_PORT"), env.get("MOONCAKE_MASTER_PORT")),
        "holder": first_int(env.get("HOLDER_PORT"), env.get("MOONCAKE_HOLDER_PORT")),
    }


def vector_key(vector: Dict[str, Any]) -> Tuple[Any, ...]:
    """精确匹配键：身份 + 拓扑 + 池 + 镜像（端口/路径不参与，属 AD-04/AD-05）。"""
    def pair(side: str) -> Tuple[int, ...]:
        d = vector.get(side) or {}
        return tuple(int(d.get(k) or 0) for k in ("tp", "dp", "pp", "pcp", "per_node"))

    return (
        vector.get("generation"), vector.get("model"), vector.get("recipe"),
        vector.get("pool"), int(vector.get("level") or 0), vector.get("deploy"),
        int(vector.get("nodes") or 0), int(vector.get("nodes_p") or 0), int(vector.get("nodes_d") or 0),
        vector.get("image"), vector.get("connector"), pair("p"), pair("d"),
    )


def vector_hash(vector: Dict[str, Any]) -> str:
    blob = json.dumps(vector_key(vector), ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(blob.encode("utf-8"))[:32]


# ---------------------------------------------------------------------------
# L0 / L1 / L2 比较
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """L1 规范化：换行/尾随空白/时间戳/IP/易变绝对路径/末尾空行。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _TS_RE.sub("<TS>", text)
    text = _IP_RE.sub("<IP>", text)
    text = _VOLATILE_PATH_RE.sub("<PATH>", text)
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def _semantic_argv(argv: List[str]) -> List[str]:
    """argv → 规范化序列：保留 flag 与值，值里的 IP/路径屏蔽，排序后再比。"""
    out: List[str] = []
    for tok in argv:
        tok = _IP_RE.sub("<IP>", str(tok))
        tok = _VOLATILE_PATH_RE.sub("<PATH>", tok)
        out.append(tok)
    return sorted(out)


def semantic_of(case: Dict[str, Any]) -> Dict[str, Any]:
    """L2 语义：身份 + 每侧拓扑/argv/env + 池参数 + 端口（屏蔽易变项后）。"""
    point = case["point"] or {}
    sides: Dict[str, Any] = {}
    for side in ("prefill", "decode"):
        sub = point.get(side) or {}
        if not sub:
            continue
        sides[side] = {
            "nodes": int(sub.get("nodes") or 0),
            "tp": int(sub.get("tp") or 0),
            "dp_local": int(sub.get("dpLocal") or 0),
            "pp": int(sub.get("pp") or 0),
            "pcp": int(sub.get("pcp") or 0),
            "argv": _semantic_argv(list(sub.get("argv") or [])),
            "env": sorted((str(k), normalize_text(str(v)).strip())
                          for k, v in (sub.get("env") or {}).items()),
        }
    router = point.get("router") or {}
    return {
        "identity": case["identity"],
        "image": str(point.get("docker_image") or case["env"].get("IMAGE") or ""),
        "deploy_type": str(point.get("deploy_type") or case["identity"]["deploy"]),
        "connector": str(point.get("pd_connector") or ""),
        "sides": sides,
        "router_argv": _semantic_argv(list(router.get("argv") or [])) if router else [],
        "env": sorted((str(k), normalize_text(str(v)).strip())
                      for k, v in (case["env"] or {}).items()),
        "files": sorted(case["files"]),
    }


def _level_of_diff(code: str) -> str:
    return ALLOWED_DIFFS.get(code, {}).get("min_level", "FAIL")


def compare_cases(left_dir: Path, right_dir: Path) -> Dict[str, Any]:
    """比较两个用例目录：返回最高等价级别 + 差异清单（带允许差异编号）。"""
    left = Path(left_dir)
    right = Path(right_dir)
    lh = tree_hashes(left)
    rh = tree_hashes(right)
    diffs: List[Dict[str, str]] = []
    if lh == rh:
        return {"level": "L0", "diffs": [], "files_left": len(lh), "files_right": len(rh)}

    only_left = sorted(set(lh) - set(rh))
    only_right = sorted(set(rh) - set(lh))
    for name in only_left:
        diffs.append({"code": "AD-06", "path": name, "detail": "仅左侧存在"})
    for name in only_right:
        diffs.append({"code": "AD-06", "path": name, "detail": "仅右侧存在"})
    changed = [n for n in sorted(set(lh) & set(rh)) if lh[n] != rh[n]]
    l1_ok = True
    for name in changed:
        a = normalize_text(read_text(left / name))
        b = normalize_text(read_text(right / name))
        if a != b:
            l1_ok = False
            diffs.append({"code": "AD-07", "path": name, "detail": "L1 规范化后仍不同"})
        else:
            diffs.append({"code": "AD-01", "path": name, "detail": "仅规范化差异（换行/空白/时间戳/IP/路径）"})
    if l1_ok and not only_left and not only_right:
        return {"level": "L1", "diffs": diffs, "files_left": len(lh), "files_right": len(rh)}

    # 身份从目录名（model/recipe）取，避免把"临时目录 vs 03_候选"的路径差异误判成身份差异
    lc = read_case(left, Path(*left.parts[-2:]))
    rc = read_case(right, Path(*right.parts[-2:]))
    ls = semantic_of(lc)
    rs = semantic_of(rc)
    l2_ok = ls == rs
    if l2_ok:
        return {"level": "L2", "diffs": diffs, "files_left": len(lh), "files_right": len(rh)}

    for key in ("identity", "image", "deploy_type", "connector", "router_argv", "env", "sides", "files"):
        if ls.get(key) != rs.get(key):
            diffs.append({"code": "AD-07", "path": f"semantic:{key}", "detail": "语义不同"})
    return {"level": "FAIL", "diffs": diffs, "files_left": len(lh), "files_right": len(rh)}


def compare_dirs(left_dir: Path, right_dir: Path, mask_paths: Iterable[str] = ()) -> Dict[str, Any]:
    """按显式掩码比较（掩码文件只比存在性），用于"生成器输出 vs 标签"的对拍。"""
    masks = set(mask_paths)
    left = Path(left_dir)
    right = Path(right_dir)
    lh = tree_hashes(left)
    rh = tree_hashes(right)
    diffs: List[Dict[str, str]] = []
    for name in sorted(set(lh) | set(rh)):
        if name in masks:
            continue
        if name not in lh:
            diffs.append({"code": "AD-06", "path": name, "detail": "仅右侧存在"})
            continue
        if name not in rh:
            diffs.append({"code": "AD-06", "path": name, "detail": "仅左侧存在"})
            continue
        if lh[name] == rh[name]:
            continue
        if normalize_text(read_text(left / name)) == normalize_text(read_text(right / name)):
            diffs.append({"code": "AD-01", "path": name, "detail": "仅规范化差异"})
        else:
            diffs.append({"code": "AD-07", "path": name, "detail": "内容不同"})
    if not diffs:
        return {"level": "L0" if lh == rh else "L1", "diffs": [], "files_left": len(lh), "files_right": len(rh)}
    worst = "L1"
    for d in diffs:
        lv = _level_of_diff(d["code"])
        if lv == "FAIL":
            worst = "FAIL"
            break
        if LEVELS.index(lv) > LEVELS.index(worst):
            worst = lv
    return {"level": worst, "diffs": diffs, "files_left": len(lh), "files_right": len(rh)}


# ---------------------------------------------------------------------------
# 标签对象
# ---------------------------------------------------------------------------
def label_of(case_dir: Path, *, grade: str = "silver", rel: Optional[Path] = None,
             verified: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """构造 kv_label/v1 标签对象。"""
    if grade not in GRADES:
        raise ValueError(f"未知标签等级: {grade}")
    case = read_case(case_dir, rel)
    vector = extract_vector(case)
    label_id = f"{grade}:{case['rel']}"
    out = {
        "schema": KV_LABEL_SCHEMA,
        "label_id": label_id,
        "grade": grade,
        "source": {
            "kind": "acceptance" if grade == "gold" else "candidate",
            "path": case["rel"],
            "tree_sha256": tree_digest(case_dir),
            "files": len(case["files"]),
        },
        "identity": case["identity"],
        "vector": vector,
        "vector_hash": vector_hash(vector),
        "equivalence": {"baseline": "L0", "levels": list(LEVELS),
                        "allowed_diffs": sorted(ALLOWED_DIFFS)},
        "provenance": {
            "preset": bool(case["preset"]),
            "point": bool(case["point"]),
            "scripts": sorted(case["scripts"]),
            "node_ips": len(case["node_ips"]),
            "derived_from": base_recipe_of(case_dir),
        },
    }
    if verified is not None:
        out["verified"] = verified
    return out


def load_verified(accept_dir: Path) -> Dict[str, Any]:
    p = Path(accept_dir) / "verified.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(read_text(p) or "{}")
    except ValueError:
        return {"status": "INVALID_JSON"}


def iter_candidate_dirs(root: Optional[Path] = None) -> List[Path]:
    base = candidate_root(root)
    return [p.parent for p in sorted(base.rglob("preset.json"))]


def iter_acceptance_dirs(root: Optional[Path] = None) -> List[Path]:
    base = acceptance_root(root)
    if not base.is_dir():
        return []
    out: List[Path] = []
    for case in sorted(base.glob("*/*")):
        if case.is_dir() and case.parent.name != "_verified":
            out.append(case)
    return out
