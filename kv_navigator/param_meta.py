# -*- coding: utf-8 -*-
"""参数定义表（kv_navigator/data/param_meta.json）与模型事实表（model_facts.json）的读取、
取值范围解析、类型/范围校验、子键级读写、出现条件判断。

规格：00_设计/参数分析/22_性能高级参数三方案_三轮优化定稿_20261226.md 第 4.1 节。
本模块不依赖 kv_navigator 的其它模块（contract 会反向调用它），只依赖标准库。
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PARAM_META_VERSION = "1.1.0"
MACHINE_MODELS = ("950DT", "950PR")
DP_MODES = {"external_lb": "外部负载均衡", "multi_port": "多端口模式",
            "multi_node": "多机单引擎", "internal": "内部负载均衡"}
TOPOLOGY_KEYS = ("engine.tp", "engine.pp", "engine.pcp", "engine.dcp", "engine.dp", "engine.dp_local")
FRAMEWORK_ALIASES = {"vllm": "vllm", "vllm-ascend": "vllm", "sglang": "sglang"}

_META: Optional[Dict[str, Any]] = None
_FACTS: Optional[Dict[str, Any]] = None


def _data_path(name: str) -> Path:
    return Path(__file__).with_name("data") / name


def load_meta(path: Optional[Path] = None, reload: bool = False) -> Dict[str, Any]:
    global _META
    if _META is None or reload or path is not None:
        p = path or _data_path("param_meta.json")
        _META = json.loads(Path(p).read_text(encoding="utf-8"))
    return _META


def load_model_facts(path: Optional[Path] = None, reload: bool = False) -> Dict[str, Any]:
    global _FACTS
    if _FACTS is None or reload or path is not None:
        p = path or _data_path("model_facts.json")
        _FACTS = json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else {"models": {}}
    return _FACTS


def records(meta: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    return (meta or load_meta())["records"]


def record_by_key(key: str, meta: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    for rec in records(meta):
        if rec["key"] == key:
            return rec
    return None


def registered_flags(meta: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """启动参数名 → 内部键（含 JSON 类参数的外层参数名和带点的子键写法）。"""
    out: Dict[str, str] = {}
    for rec in records(meta):
        for t in rec["target"]:
            if t.get("flag"):
                out.setdefault(t["flag"], rec["key"])
    return out


def registered_envs(meta: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rec in records(meta):
        for t in rec["target"]:
            if t.get("kind") == "env" and t.get("env"):
                out.setdefault(t["env"], rec["key"])
    return out


# ---------------------------------------------------------------------------
# 子键级读写（19 号 §6.2 第 3 条）
# ---------------------------------------------------------------------------
def get_json_leaf(obj: Any, path: str) -> Any:
    """按点分路径取叶子；不存在返回 None。"""
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def has_json_leaf(obj: Any, path: str) -> bool:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return True


def set_json_leaf(obj: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    """按点分路径写叶子（返回新对象，不改入参）；中间层不存在则建。"""
    out = copy.deepcopy(obj) if isinstance(obj, dict) else {}
    cur = out
    parts = path.split(".")
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value
    return out


# ---------------------------------------------------------------------------
# 适用范围 / 出现条件
# ---------------------------------------------------------------------------
def norm_framework(engine: Any) -> str:
    return FRAMEWORK_ALIASES.get(str(engine or "").strip().lower(), str(engine or "").strip().lower())


def applies(rec: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """记录是否适用于当前场景（框架 × 代次 × 模型族 × 池底座 × 引擎版本）。"""
    fw = ctx.get("framework")
    if fw is not None and fw not in (rec.get("frameworks") or []):
        return False, f"当前推理框架 {fw} 没有登记该参数"
    ap = rec.get("applies") or {}
    for field, label, val in (("generations", "代次", ctx.get("generation")),
                              ("model_families", "模型族", ctx.get("model_family")),
                              ("pool_backends", "池底座", ctx.get("pool_backend"))):
        want = ap.get(field)
        if want and val is not None and val not in want:
            return False, f"不适用于当前{label} {val}"
    return True, None


def recipe_has(ctx: Dict[str, Any], name: str) -> bool:
    """命中的官方配置里是否出现该参数：启动参数（可带点分子键）、环境变量、连接器叶子。"""
    names = ctx.get("recipe_names") or {}
    if name in names:
        return True
    if "." in name and name.startswith("--"):
        flag, _, sub = name.partition(".")
        leaves = (ctx.get("recipe_json_leaves") or {}).get(flag) or set()
        return sub in leaves
    return False


def appears(rec: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """出现条件是否满足；返回 (是否出现, 不出现的原因)。"""
    for cond in rec.get("appears_when") or []:
        c = str(cond).strip()
        if c.startswith("any(") and c.endswith(")"):
            # 多个条件是"或"的关系时写成 any(条件 1, 条件 2)
            subs = [x.strip() for x in _split_top(c[4:-1])]
            if not any(appears({"appears_when": [x]}, ctx)[0] for x in subs):
                return False, "；".join(x for x in subs if x.startswith("recipe_has")) + "（且模型族也不满足）"                     if any(x.startswith("recipe_has") for x in subs) else "不满足任一出现条件"
            continue
        if c.startswith("deploy_mode =="):
            if ctx.get("deploy_mode") != c.split("==", 1)[1].strip().strip('"'):
                return False, "只在另一种部署形态下出现"
        elif c.startswith("pool_selected =="):
            if not ctx.get("pool_selected"):
                return False, "未选择 KV 池"
        elif c.startswith("pool_backend =="):
            if str(ctx.get("pool_backend")) != c.split("==", 1)[1].strip().strip('"'):
                return False, "不属于当前池底座的连接器"
        elif c.startswith("level =="):
            if str(ctx.get("level")) != c.split("==", 1)[1].strip():
                return False, f"只在缓存层级为 {c.split('==', 1)[1].strip()} 时出现"
        elif c.startswith("recipe_has "):
            if not recipe_has(ctx, c[len("recipe_has "):].strip()):
                return False, "命中的官方配置没有该参数"
        elif c.startswith("model_family in"):
            fams = [x.strip().strip('"\'') for x in c[c.index("[") + 1:c.index("]")].split(",")]
            if ctx.get("model_family") not in fams:
                return False, f"只对模型族 {','.join(fams)} 出现"
        else:
            m = _KEY_OP.match(c)
            if m and ctx.get("values"):
                cur = (ctx["values"] or {}).get(m.group(1))
                cur = cur.get("p", cur.get("d")) if isinstance(cur, dict) else cur
                try:
                    ok = _cmp(cur, m.group(2), int(m.group(3)))
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    return False, f"只在 {c} 时出现"
    return True, None


_KEY_OP = re.compile(r"^\s*([a-zA-Z0-9_.]+)\s*(>=|<=|>|<|==)\s*(\d+)\s*$")


def _cmp(a: Any, op: str, b: int) -> bool:
    if a is None:
        return False
    a = int(a)
    return {"==": a == b, ">": a > b, "<": a < b, ">=": a >= b, "<=": a <= b}[op]


def sides_of(rec: Dict[str, Any]) -> List[str]:
    return {"same": ["p"], "split": ["p", "d"], "p_only": ["p"], "d_only": ["d"]}[rec["pd"]]


def split_sides(rec: Dict[str, Any]) -> List[str]:
    """可以分别填写的那几侧。"""
    if rec["pd"] == "split" or (rec["key"] == "engine.max_len"):
        return ["p", "d"]
    return sides_of(rec)


# ---------------------------------------------------------------------------
# 取值范围
# ---------------------------------------------------------------------------
def resolve_domain(rec: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    """按代次、模型族、池底座合并出当前场景的取值范围。"""
    vd = rec.get("value_domain") or {}
    dom: Dict[str, Any] = {k: copy.deepcopy(v) for k, v in vd.items()
                           if k not in ("by_generation", "by_model_family", "by_pool_backend")}
    for field, key in (("by_generation", "generation"), ("by_model_family", "model_family"),
                       ("by_pool_backend", "pool_backend")):
        over = (vd.get(field) or {}).get(str(ctx.get(key))) if ctx.get(key) is not None else None
        if isinstance(over, dict):
            dom.update(copy.deepcopy(over))
    return dom


def check_value(value: Any, dom: Dict[str, Any]) -> Optional[str]:
    """单个值是否在取值范围内；合法返回 None，否则返回原因。"""
    typ = dom.get("type", "str")
    if typ == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return "应为整数"
    elif typ == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "应为数值"
    elif typ == "bool":
        if not isinstance(value, bool):
            return "应为开关（true/false）"
    elif typ == "int_list":
        if not isinstance(value, list) or not value or any(isinstance(x, bool) or not isinstance(x, int) for x in value):
            return "应为整数列表"
    elif typ == "enum":
        allowed = [str(x) for x in dom.get("values") or []]
        if allowed and str(value) not in allowed:
            return f"取值应为 {', '.join(allowed)} 之一"
    elif typ == "str":
        if not isinstance(value, str):
            return "应为字符串"
    if typ in ("int", "float") and isinstance(value, (int, float)) and not isinstance(value, bool):
        if dom.get("min") is not None and value < dom["min"]:
            return f"不能小于 {dom['min']}"
        if dom.get("max") is not None and value > dom["max"]:
            return f"不能大于 {dom['max']}"
        if dom.get("multiple_of") and value % dom["multiple_of"] != 0:
            return f"须为 {dom['multiple_of']} 的整数倍"
    return None


def validate_tuning(tuning: Any, ctx: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """按参数定义表校验 tuning 的类型和取值范围。

    返回 (规范化后的 tuning, 问题列表)。问题：{"key", "id", "level", "msg"}；
    level 为 BLOCK 的由调用方转成输入错误。只做登记、适用范围、类型、范围四项；
    是否只读、是否被隐藏由 planner 在生成时判断。
    """
    issues: List[Dict[str, Any]] = []
    if tuning in (None, {}, ""):
        return {}, []
    if not isinstance(tuning, dict):
        return {}, [{"key": "tuning", "id": "TUNE-TYPE", "level": "BLOCK", "msg": "tuning 必须是对象"}]
    out: Dict[str, Any] = {}
    for key, val in tuning.items():
        rec = record_by_key(key, meta)
        if rec is None:
            issues.append({"key": key, "id": "NO-TARGET", "level": "BLOCK",
                           "msg": f"{key} 不在参数定义表里，没有写入目标"})
            continue
        ok, why = applies(rec, ctx)
        if not ok:
            issues.append({"key": key, "id": "NO-TARGET", "level": "BLOCK", "msg": f"{key} {why}"})
            continue
        dom = resolve_domain(rec, ctx)
        sides = split_sides(rec)
        if isinstance(val, dict):
            # 某一侧的值为 null 表示"这一侧不写"（预览接口对单侧存在的参数给的另一侧就是 null），
            # 原样提交必须被接受：跳过 null 侧，不按"应为开关/整数"拒绝（24 号比对第 8 项）
            if not val:
                issues.append({"key": key, "id": "TUNE-TYPE", "level": "BLOCK",
                               "msg": f"{key} 的取值只能是单值，或 {{\"p\": …, \"d\": …}}"})
                continue
            val = {s: v for s, v in val.items() if v is not None}
            if not val:
                continue
            bad = [s for s in val if s not in ("p", "d")]
            if bad:
                issues.append({"key": key, "id": "TUNE-TYPE", "level": "BLOCK",
                               "msg": f"{key} 的取值只能是单值，或 {{\"p\": …, \"d\": …}}"})
                continue
            ok_all = True
            for s, v in val.items():
                if s not in sides:
                    issues.append({"key": key, "id": "NO-TARGET", "level": "BLOCK",
                                   "msg": f"{key} 不能按 {'P' if s == 'p' else 'D'} 侧填写"})
                    ok_all = False
                    continue
                why = check_value(v, dom)
                if why:
                    issues.append({"key": key, "id": "TUNE-RANGE", "level": "BLOCK",
                                   "msg": f"{key}（{'P' if s == 'p' else 'D'} 侧）{why}"})
                    ok_all = False
            if ok_all:
                out[key] = dict(val)
        else:
            why = check_value(val, dom)
            if why:
                issues.append({"key": key, "id": "TUNE-RANGE", "level": "BLOCK", "msg": f"{key} {why}"})
                continue
            out[key] = val
    return out, issues


def normalize_raw_args(raw_args: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """结构校验 raw_args；拦截规则（禁改名单等）在 planner 里做。"""
    if raw_args in (None, [], ""):
        return [], []
    if not isinstance(raw_args, list):
        return [], [{"id": "RAW-TYPE", "level": "BLOCK", "msg": "raw_args 必须是列表"}]
    out: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    for n, item in enumerate(raw_args):
        if not isinstance(item, dict):
            issues.append({"id": "RAW-TYPE", "level": "BLOCK", "msg": f"raw_args 第 {n + 1} 项不是对象"})
            continue
        scope = str(item.get("scope") or "all")
        op = str(item.get("op") or "set")
        flag = str(item.get("flag") or "").strip()
        if scope not in ("p", "d", "all", "router"):
            issues.append({"id": "RAW-TYPE", "level": "BLOCK", "msg": f"raw_args 第 {n + 1} 项 scope 只能是 p/d/all/router"})
            continue
        if op not in ("set", "append", "remove", "env"):
            issues.append({"id": "RAW-TYPE", "level": "BLOCK", "msg": f"raw_args 第 {n + 1} 项 op 只能是 set/append/remove/env"})
            continue
        if not flag or (op != "env" and not flag.startswith("--")):
            issues.append({"id": "RAW-TYPE", "level": "BLOCK",
                           "msg": f"raw_args 第 {n + 1} 项的参数名 {flag!r} 不合法（应为 --xxx 或环境变量名）"})
            continue
        out.append({"scope": scope, "op": op, "flag": flag, "value": item.get("value")})
    return out, issues


# ---------------------------------------------------------------------------
# 从实例读取某个参数的取值（预填值、与官方配置比差异都用它）
# ---------------------------------------------------------------------------
def _argv_flag(argv: List[str], flag: str) -> Tuple[bool, Optional[str]]:
    for i, a in enumerate(argv):
        if a == flag:
            return True, (argv[i + 1] if i + 1 < len(argv) and not str(argv[i + 1]).startswith("--") else None)
        if isinstance(a, str) and a.startswith(flag + "="):
            return True, a.split("=", 1)[1]
    return False, None


def _convert(raw: Any, typ: str) -> Any:
    """按声明类型把命令行 / 环境变量里的字符串转成数值；转换不了（占位符等）返回 None。"""
    if raw is None:
        return None
    try:
        if typ == "int":
            return int(str(raw).replace(",", ""))
        if typ == "float":
            return float(str(raw).replace(",", ""))
        if typ == "int_list":
            if isinstance(raw, (list, tuple)):
                return [int(x) for x in raw] or None
            return [int(x) for x in str(raw).replace(" ", "").split(",") if x != ""] or None
    except (ValueError, TypeError):
        return None
    if typ == "bool":
        return str(raw).strip().lower() not in ("0", "false", "off", "")
    return raw


def _connectors(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    subs = [c for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or [] if isinstance(c, dict)]
    return [cfg] + subs


def read_value(rec: Dict[str, Any], inst: Dict[str, Any]) -> Any:
    """按记录的写入目标，从实例（argv / env / kv_before）读出当前取值；读不到返回 None。"""
    for t in rec["target"]:
        kind = t.get("kind")
        typ = t.get("type", "str")
        if kind == "flag":
            present, raw = _argv_flag(inst.get("argv") or [], t["flag"])
            if t.get("store_true"):
                if present or raw is not None:
                    return True
                neg = t.get("neg_flag")
                if neg:
                    p2, _ = _argv_flag(inst.get("argv") or [], neg)
                    if p2:
                        return False
                if t.get("tri_state"):
                    return None
                return False
            if present and raw is not None:
                return _convert(raw, typ)
        elif kind == "env":
            v = (inst.get("env") or {}).get(t["env"])
            if v is not None:
                return _convert(v, typ)
        elif kind == "json_leaf":
            present, raw = _argv_flag(inst.get("argv") or [], t["flag"])
            if present and raw is not None:
                try:
                    obj = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                leaf = get_json_leaf(obj, t.get("path", ""))
                if leaf is not None:
                    return leaf if typ in ("str", "enum") else _convert(leaf, typ)
        elif kind == "kv_leaf":
            cfg = inst.get("kv_before") or {}
            name = t.get("connector")
            for c in _connectors(cfg) if cfg else []:
                if name == "outer" or c.get("kv_connector") == name:
                    holder = c if name == "outer" else (c.get("kv_connector_extra_config") or {})
                    leaf = holder.get(t.get("path"))
                    if leaf is not None:
                        return leaf if typ in ("str", "enum") else _convert(leaf, typ)
    return None


def role_side(role: str) -> str:
    return "d" if role == "decode" else "p"


def _split_top(text: str) -> List[str]:
    """按顶层逗号切分（方括号、引号里的逗号不切）。"""
    out, buf, depth, quote = [], "", 0, ""
    for ch in text:
        if quote:
            buf += ch
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
            buf += ch
        elif ch == "[":
            depth += 1
            buf += ch
        elif ch == "]":
            depth -= 1
            buf += ch
        elif ch == "," and depth == 0:
            out.append(buf)
            buf = ""
        else:
            buf += ch
    if buf.strip():
        out.append(buf)
    return out
