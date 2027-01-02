# -*- coding: utf-8 -*-
"""本地界面服务：仅绑定 127.0.0.1，带随机 token；只调用内核，不含业务判断。

路由：
- `/`              方案选择页（记住上次选中的方案，默认 A）
- `/a` `/b` `/c`   三个 UI 方案（分步向导 / 智能单页 / 工作台）
- `/api/meta`      模型列表 / 硬件 / 场景 / 默认值
- `/api/plan`      无集群的一次性方案生成（旧入口，保留兼容）
- `/api/plan.yaml` 下载当前方案 YAML（旧入口）
- `/api/bundle`    下载三件套 ZIP（旧入口）
- `/api/clusters`            集群列表 / 新建
- `/api/clusters/{id}`       集群详情 / 归档（DELETE）
- `/api/clusters/{id}/plan`   集群方案生成（POST，表单输入）
- `/api/clusters/{id}/bundle  渲染三件套到集群工作目录（POST）
- `/api/clusters/{id}/plan.json` / `plan.yaml` / `file?p=` / `download`
"""
from __future__ import annotations

import copy
import io
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .. import catalog, match

from .. import __version__, contract, planner, param_meta
from .clusters import ClusterError, ClusterStore, STATE_LABELS, STEP_DIRS, STEP_LABELS

STATIC = Path(__file__).with_name("static")
_SERVE_SCHEME: dict = {}
_MAX_BODY = 1 << 20
_CLUSTER_RE = re.compile(r"^/api/clusters/([^/?]+)(?:/([^/?]+))?")

# 非 Windows 平台没有 CREATE_NO_WINDOW 概念
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_IP_RE = re.compile(
    r"^(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$")

# 模型名 → 厂家/模型代次/量化变体 三级分组的拆分规则
_VARIANT_TOKEN_RE = re.compile(
    r"^(w4a8|w8a8c8|w8a8|w4a16|w8a16|bf16|fp8|mxfp8|mxfp4|mxfp|tq4|int8|int4|qua[mr]ot|\d{4}|mtp)$",
    re.I)
_VENDOR_LABEL = {
    "Eco-Tech": "Eco-Tech（昇腾社区量化版）",
    "zai-org": "zai-org（智谱官方仓）",
    "Qwen": "Qwen（阿里官方仓）",
    "deepseek-ai": "deepseek-ai（DeepSeek 官方仓）",
}
_FAMILY_LABEL = [
    ("deepseek", "DeepSeek（社区仓）"), ("glm", "GLM（智谱系）"),
    ("qwen", "Qwen（阿里系）"), ("kimi", "Kimi（月之暗面）"),
    ("minimax", "MiniMax"), ("llama", "Llama"), ("gpt", "GPT-OSS"),
]


def _ip_errors(raw: dict) -> list:
    """表单 IP 文本字段的行级校验：返回 "服务器 IP 第 N 行不是合法 IPv4：xxx" 列表。"""
    errs: list = []

    def check_text(text: Any, label: str) -> None:
        lines = [x.strip() for x in str(text or "").replace("\r", "\n").split("\n") if x.strip()]
        for i, ln in enumerate(lines, 1):
            parts = [p.strip() for p in ln.replace("，", ",").split(",") if p.strip()]
            if len(parts) == 2 and _IP_RE.match(parts[0]) and parts[1].isdigit():
                continue  # 「IP,内存GB」一行一台的合法写法
            bad = [p for p in parts if not _IP_RE.match(p)]
            if bad:
                errs.append(f"{label}第 {i} 行不是合法 IPv4：{'、'.join(bad[:3])}")

    check_text(raw.get("nodes_text"), "服务器 IP ")
    check_text(raw.get("pd_p_text"), "P 节点 IP ")
    check_text(raw.get("pd_d_text"), "D 节点 IP ")
    for part in str(raw.get("bench_host") or "").replace("，", ",").split(","):
        part = part.strip()
        if part and not _IP_RE.match(part):
            errs.append(f"压测机 IP 不是合法 IPv4：{part}")
    return errs


def _model_tree(recipes) -> list:
    """recipe 模型名 → 厂家 → 模型（代次）→ 量化变体 三级树（显示名不带目录前缀，提交值仍用全名）。"""
    vendors: dict = {}
    for r in recipes:
        name = getattr(r, "model", "") or ""
        if not name:
            continue
        if "/" in name:
            vendor, base = name.split("/", 1)
        else:
            vendor, base = "", name
            low = base.lower()
            vendor = next((lbl for key, lbl in _FAMILY_LABEL if low.startswith(key)), "其他")
        core, var = [], []
        for tok in base.split("-"):
            if var or _VARIANT_TOKEN_RE.match(tok):
                var.append(tok)
            else:
                core.append(tok)
        core_s = "-".join(core) or base
        entries = vendors.setdefault(vendor, {}).setdefault(core_s, {})
        ent = entries.setdefault(name, ["-".join(var), 0])
        ent[1] += 1
    out = []
    for vendor in sorted(vendors):
        models = []
        for core, entries in sorted(vendors[vendor].items(), key=lambda kv: kv[0].lower()):
            variants = [{"name": n, "display": e[0] or "bf16/原版", "recipes": e[1]}
                        for n, e in sorted(entries.items())]
            models.append({"display": core, "variants": variants,
                           "recipes": sum(x["recipes"] for x in variants)})
        out.append({"vendor": vendor, "label": _VENDOR_LABEL.get(vendor, vendor),
                    "models": models, "recipes": sum(m["recipes"] for m in models)})
    return out


# ---------------------------------------------------------------- 单实例锁
class _InstanceLock:
    """OS 级文件锁（Windows msvcrt / POSIX flock）：进程死亡（含 taskkill /F、崩溃）
    由操作系统自动释放，锁文件永不残留、无 PID 复用误判——此前"强杀残留锁 + PID 被复用
    误判存活"导致关了网页还提示已在运行。"""

    def __init__(self, home: Path) -> None:
        home.mkdir(parents=True, exist_ok=True)
        self.path = home / "kv_navigator.lock"
        self._fh = None  # 句柄由本进程持有；进程退出（无论何种方式）OS 自动解锁

    def acquire(self) -> bool:
        try:
            self._fh = open(self.path, "a+", encoding="utf-8")
            try:
                if os.name == "nt":
                    import msvcrt
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._fh.close()
                self._fh = None
                return False  # 已有实例持锁
            try:
                self._fh.seek(0)
                self._fh.truncate()
                self._fh.write(str(os.getpid()))
                self._fh.flush()
            except OSError:
                pass  # PID 只是信息；锁的本体是句柄
            return True
        except OSError:
            return False

    def release(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()  # 关句柄即解锁；文件留在原地（下个实例 a+ 打开重锁）
            except OSError:
                pass
            self._fh = None


def _release_lock(lock) -> None:
    if lock is not None:
        lock.release()


def _already_running_alert() -> None:
    msg = "KV Navigator 已在运行。\n\n请从任务栏 / 已打开的浏览器页面继续使用；找不到页面时，双击程序 _data 目录里的「打开界面.url」。"
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, msg, "KV Navigator", 0x40)  # --noconsole 下无控制台，原生弹窗
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        print(msg, file=sys.stderr or sys.__stderr__)
    except Exception:  # noqa: BLE001
        pass

# 方案页路由：URL → 静态文件
_SCHEME_PAGES = {"/a": "wizard.html", "/b": "smart.html", "/c": "workbench.html",
                 "/d": "labels.html"}

# `/`：记住上次选中的方案（localStorage），默认 A
_CHOOSER_HTML = b"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>KV Navigator</title></head>
<body style="background:#10141a;color:#dbe2ec;font:14px/1.6 sans-serif;margin:0;display:flex;
align-items:center;justify-content:center;height:100vh">
<div style="text-align:center"><p id="m">\xe6\xad\xa3\xe5\x9c\xa8\xe6\x89\x93\xe5\xbc\x80\xe7\x95\x8c\xe9\x9d\xa2\xe2\x80\xa6</p></div>
<script>
var s=localStorage.getItem('kv_navigator_scheme')||'a';
if(!['a','b','c'].includes(s))s='a';
location.replace('/'+s+'?token='+encodeURIComponent(new URLSearchParams(location.search).get('token')||''));
</script></body></html>"""


class _State:
    def __init__(self, home: Path | None = None) -> None:
        self.token = secrets.token_urlsafe(18)
        self.lock = threading.Lock()
        self.plan = None
        self.bundle: dict = {}
        self.store = ClusterStore(home or Path(os.environ.get("KV_NAVIGATOR_HOME", "kv_navigator_home")))
        self.last_seen = time.time()  # 心跳：页面每 30 秒调一次 /api/heartbeat


# ---------------------------------------------------------------- 性能高级参数接口（22 号 §4.3）
_PROFILE_SCHEMA = "kv-navigator-tuning-profile/1"
# 属于第 2 层（表单联动）的规则编号；其余带规则编号的生成结果归第 3 层
_LAYER2_RULES = {"L02", "L03", "L04", "L05", "L09", "L10", "L14", "L15", "L16", "L17", "L21", "L22", "L23", "L24",
                 "L25", "L26", "L27", "L28", "L29", "L31", "L32", "L33", "L34", "L43", "L44"}


def _tuning_plan(raw: dict) -> tuple:
    """界面原始输入 → (方案, 输入错误)。失败时方案为空。"""
    raw = copy.deepcopy(raw or {})
    ip_errs = _ip_errors(raw)
    _normalize_raw(raw)
    plan, errors = planner.build_plan(raw)
    return plan, ip_errs + list(errors or [])


def _group_open(meta: dict, group: str) -> bool:
    return any(r.get("group") == group and r.get("default_open") for r in param_meta.records(meta))


def _tuning_preview(raw: dict) -> dict:
    """预览命中：基础信息（可带当前 tuning）→ 命中的官方配置、每个参数的预填值、可见性、是否只读、校验提示。"""
    from .. import param_meta
    meta = param_meta.load_meta()
    plan, errors = _tuning_plan(raw)
    if errors or not plan:
        return {"ok": False, "errors": errors, "recipe": None, "dp_mode": {"p": None, "d": None}, "params": [],
                "groups": [], "hidden": [], "issues": []}
    tm = plan.get("tuning_meta") or {}
    ctx = tm.get("ctx") or {}
    recipe_values, values = tm.get("recipe_values") or {}, tm.get("param_values") or {}
    no_recipe = not tm.get("recipe_id")
    params, hidden, groups = [], [], {}
    for rec in param_meta.records(meta):
        ok, why = param_meta.applies(rec, ctx)
        if not ok:
            hidden.append({"key": rec["key"], "reason": why})
            continue
        vis, why = param_meta.appears(rec, ctx)
        if not vis:
            hidden.append({"key": rec["key"], "reason": why})
            continue
        tier = rec["tier"]
        readonly_reason = rec.get("readonly_reason", "")
        if no_recipe and rec["key"] not in ("engine.tp", "engine.dp") and tier == "editable":
            tier = "readonly"           # 未命中官方配置：只有 TP、DP 可改
            readonly_reason = readonly_reason or "未匹配到官方配置，仅 TP 和 DP 可修改"
        # L04：外部负载均衡方式下每节点 DP 固定为 1，只读。哪一侧是该方式就只读哪一侧；各侧都是时整个参数只读
        readonly_sides = []
        if rec["key"] == "engine.dp_local":
            readonly_sides = [s_ for s_ in param_meta.split_sides(rec) if tm.get("dp_mode", {}).get(s_) == "external_lb"]
            if readonly_sides and len(readonly_sides) == len(param_meta.split_sides(rec)):
                tier, readonly_reason = "readonly", "外部负载均衡下每节点 DP 固定为 1（L04）"
        val, rv = values.get(rec["key"]), recipe_values.get(rec["key"])
        dom = param_meta.resolve_domain(rec, ctx)
        options = list(dom.get("values") or []) if dom.get("type") == "enum" else \
            (list(dom.get("measured_values") or []) if dom.get("measured_values") else None)
        params.append({"key": rec["key"], "label": rec.get("label"), "group": rec["group"], "visible": True,
                       "tier": tier, "readonly_reason": readonly_reason, "readonly_sides": readonly_sides,
                       "value": val, "recipe_value": rv, "options": options, "pd": rec["pd"],
                       "modified": val != rv})
        g = groups.setdefault(rec["group"], {"id": rec["group"], "visible": True, "open": False})
        g["open"] = g["open"] or bool(rec.get("default_open"))
    order = sorted(groups, key=lambda g: "ABCDEFGHIJKL".index(g) if g in "ABCDEFGHIJKL" else 99)
    sel = plan["metadata"]["recipe"].get("selected")
    hits = plan["metadata"]["recipe"].get("hits") or []
    top = hits[0].get("score") if hits else None
    # 并列候选（24 号比对第 7 项）：几条官方配置的基础信息完全同分时，界面让用户在并列里点选
    tied = [h["recipe_id"] for h in hits if top is not None and h.get("score") == top] if sel else []
    insts = plan["instances"]
    need = {"p": len({i["node"] for i in insts if i.get("role") in ("prefill", "single")}),
            "d": len({i["node"] for i in insts if i.get("role") == "decode"})}
    return {"ok": True,
            "recipe": {"recipe_id": sel, "need_nodes": need, "engine_version": plan["model"].get("engine_version"),
                       "image": plan["model"].get("inference_image"),
                       "tied": [t for t in tied if t != sel] or None} if sel else None,
            "dp_mode": dict(tm.get("dp_mode") or {}),
            "params": params, "groups": [groups[g] for g in order], "hidden": hidden,
            "issues": _layer_issues(plan, param_meta, raw)}


def _layer_issues(plan: dict, param_meta, raw: dict) -> list:
    """把生成结果里的检查结果整理成带层号的问题列表（第 1、2、3 层）。"""
    issues = []
    ctx = (plan.get("tuning_meta") or {}).get("ctx") or {}
    _, errs = param_meta.validate_tuning((raw or {}).get("tuning"), ctx)
    for e in errs:
        issues.append({"id": e["id"], "layer": 1, "level": e["level"], "keys": [e["key"]], "group": None, "rules": [], "msg": e["msg"]})
    for g in plan.get("gates") or []:
        if g.get("level") not in ("BLOCK", "RISK"):
            continue
        rules = list(g.get("rules") or [])
        layer = 2 if rules and set(rules) & _LAYER2_RULES else 3
        keys = list(g.get("keys") or [])
        grp = next((r["group"] for r in param_meta.records() if r["key"] in keys), None)
        issues.append({"id": g["id"], "layer": layer, "level": g["level"], "keys": keys, "group": grp,
                       "rules": rules, "msg": g.get("msg", "")})
    return issues


def _tuning_validate(raw: dict) -> dict:
    """校验：与 /api/plan 相同的输入 → 生成前能算出的四层校验结果（第 1、2、3 层）和联动自动改写的值。"""
    from .. import param_meta
    plan, errors = _tuning_plan(raw)
    if errors or not plan:
        return {"ok": False, "can_generate": False,
                "issues": [{"id": "INPUT", "layer": 1, "level": "BLOCK", "keys": [], "group": None, "rules": [], "msg": e}
                           for e in errors],
                "auto_applied": []}
    issues = _layer_issues(plan, param_meta, raw)
    # 每条记录带侧别（p / d）和实例名，界面据此说明是哪一侧的值被自动改了
    auto = [{"key": d.get("key"), "side": d.get("side"), "instance": d.get("instance"), "target": d.get("target"),
             "from": d.get("from"), "to": d.get("to"), "reason": d.get("reason")}
            for d in (plan.get("diff") or {}).get("auto") or []]
    ok = not any(i["level"] == "BLOCK" for i in issues)
    return {"ok": ok, "can_generate": ok, "issues": issues, "auto_applied": auto}


def _profile_context(raw: dict) -> dict:
    return {"engine": raw.get("engine") or contract.DEFAULTS.get("engine"), "server_type": raw.get("server_type"),
            "machine_model": raw.get("machine_model"), "cards_per_node": raw.get("cards_per_node") or contract.DEFAULTS["cards_per_node"],
            "model": raw.get("model"), "deploy_mode": raw.get("deploy_mode") or "colocated",
            "pool_backend": raw.get("backend"), "image": raw.get("image")}


def _tuning_export(raw: dict) -> dict:
    """导出配置：当前完整输入 → 配置文件内容（22 号第 3 轮 b 节的 JSON 格式）。"""
    from datetime import datetime
    from .. import param_meta
    raw = copy.deepcopy(raw or {})
    _normalize_raw(raw)
    plan, _ = _tuning_plan(raw)
    sel = (plan or {}).get("metadata", {}).get("recipe", {}).get("selected") if plan else None
    image = raw.get("image") or ((plan or {}).get("model") or {}).get("inference_image")
    profile = {"schema": _PROFILE_SCHEMA,
               "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "app_version": __version__,
               "param_meta_version": param_meta.load_meta().get("param_meta_version"),
               "context": dict(_profile_context(raw), image=image),
               "recipe_id": sel,
               "tuning": copy.deepcopy(raw.get("tuning") or {}),
               "raw_args": copy.deepcopy(raw.get("raw_args") or [])}
    if raw.get("quant_tag"):
        profile["quant_tag"] = raw["quant_tag"]
    return profile


def _tuning_import(raw: dict) -> dict:
    """导入配置：{"profile": 配置文件内容, "input": 当前基础信息} → 与官方配置相同的、不同的、已拒绝的参数和应用后的输入。"""
    from .. import param_meta
    profile = (raw or {}).get("profile")
    if not isinstance(profile, dict) or profile.get("schema") != _PROFILE_SCHEMA:
        return {"ok": False, "error": "不是本工具导出的调优配置", "same": [], "diff": [], "rejected": [], "warnings": [], "input": None}
    cur = copy.deepcopy((raw or {}).get("input") or {})
    _normalize_raw(cur)
    pc = profile.get("context") or {}
    warnings = []
    if profile.get("param_meta_version") != param_meta.load_meta().get("param_meta_version"):
        warnings.append("配置文件由另一版参数表导出，请核对")
    if pc.get("server_type") == cur.get("server_type"):
        if pc.get("machine_model") is not None:
            cur["machine_model"] = pc.get("machine_model")
        if pc.get("cards_per_node"):
            cur["cards_per_node"] = pc.get("cards_per_node")
    # 导出时记了 recipe_id 就必须随导入恢复，否则会静默回落到另一条配方；
    # 但配方与当前模型/代次不符时只提示、不硬塞（否则 pin 门禁会让整次导入失败）
    if profile.get("recipe_id"):
        from .. import knowledge_base as kb
        rec = next((r for r in kb.load_recipes() if r.recipe_id == profile.get("recipe_id")), None)
        cur_model = kb.norm_model_core(cur.get("model"))
        if rec and cur_model and kb.norm_model_core(rec.model) == cur_model \
                and rec.series == cur.get("server_type"):
            cur["recipe_id"] = profile.get("recipe_id")
        else:
            warnings.append("配方 %s 与当前模型/代次不符，未导入" % profile.get("recipe_id"))
    if profile.get("quant_tag"):
        cur["quant_tag"] = profile.get("quant_tag")
    plan, errors = _tuning_plan(cur)
    if errors or not plan:
        return {"ok": False, "error": "；".join(str(e) for e in errors), "same": [], "diff": [], "rejected": [], "warnings": warnings, "input": None}
    meta = param_meta.load_meta()
    ctx = (plan.get("tuning_meta") or {}).get("ctx") or {}
    rv = (plan.get("tuning_meta") or {}).get("recipe_values") or {}
    dim_of = {"generations": (pc.get("server_type"), cur.get("server_type")),
              "model_families": (kb_family(pc.get("model")), plan["model"].get("family")),
              "pool_backends": (pc.get("pool_backend"), cur.get("backend")),
              "frameworks": (param_meta.norm_framework(pc.get("engine")), ctx.get("framework"))}
    same, diff, rejected, applied = [], [], [], {}
    for key, val in (profile.get("tuning") or {}).items():
        rec = param_meta.record_by_key(key, meta)
        if rec is None:
            rejected.append({"key": key, "reason": "不在参数定义表里"})
            continue
        bad = next((f for f in ("frameworks", "generations", "model_families", "pool_backends")
                    if (rec.get("frameworks") if f == "frameworks" else (rec.get("applies") or {}).get(f))
                    and dim_of[f][0] != dim_of[f][1]), None)
        if bad:
            rejected.append({"key": key, "reason": f"不适用于当前{_DIM_LABEL[bad]}"})
            continue
        ok, why = param_meta.applies(rec, ctx)
        if not ok:
            rejected.append({"key": key, "reason": why})
            continue
        # 出现条件里属于"适用范围"的三种（模型族、池底座、部署形态）同样逐个核对；其余出现条件（层级、官方配置是否带该参数）不作为拒绝依据
        scope = [c for c in rec.get("appears_when") or []
                 if str(c).strip().startswith(("model_family in", "pool_backend ==", "deploy_mode =="))]
        ok, why = param_meta.appears({"appears_when": scope}, ctx)
        if not ok:
            rejected.append({"key": key, "reason": why})
            continue
        # 取值范围也要核对（D4）：跨代次/模型族的取值（如 A5 的 fp8 导入 A2）列为"已拒绝"，
        # 不能只列进"与官方配置不同"——界面上会显示成已选值，用户以为改成功了，生成时又被内核静默丢回原值
        dom = param_meta.resolve_domain(rec, ctx)
        val_bad = None
        if isinstance(val, dict):
            sides_ok = True
            for s, v in val.items():
                if s not in ("p", "d"):
                    val_bad = "取值只能是单值，或 {\"p\": …, \"d\": …}"
                    sides_ok = False
                    break
                if s not in param_meta.split_sides(rec):
                    rejected.append({"key": key, "reason": f"不能按 {'P' if s == 'p' else 'D'} 侧填写（该参数在当前场景不按这一侧填写）"})
                    sides_ok = False
                    continue
                w = param_meta.check_value(v, dom)
                if w:
                    val_bad = f"（{'P' if s == 'p' else 'D'} 侧）取值 {v!r} 不在当前场景的取值范围内：{w}"
                    sides_ok = False
            if not sides_ok:
                if val_bad:
                    rejected.append({"key": key, "reason": val_bad})
                continue
        else:
            w = param_meta.check_value(val, dom)
            if w:
                rejected.append({"key": key, "reason": f"取值 {val!r} 不在当前场景的取值范围内：{w}"})
                continue
        applied[key] = val
        base = rv.get(key)
        if val == base:
            same.append(key)
        else:
            diff.append({"key": key, "recipe_value": base, "value": val})
    cur["tuning"] = applied
    cur["raw_args"] = copy.deepcopy(profile.get("raw_args") or [])
    return {"ok": True, "same": same, "diff": diff, "rejected": rejected, "warnings": warnings, "input": cur}


_DIM_LABEL = {"frameworks": "推理框架", "generations": "代次", "model_families": "模型族", "pool_backends": "池底座"}


def kb_family(model: Any) -> Any:
    from .. import knowledge_base as kb
    return kb.family_of(str(model or ""))


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n").encode("utf-8")


def _normalize_raw(raw: dict) -> dict:
    """界面表单原始输入 → planner.build_plan 的输入（把 *_text 文本字段解析成列表）。"""
    def _hosts_text(text_key: str, out_key: str) -> None:
        lines = [x.strip() for x in str(raw.pop(text_key, "")).replace("\r", "\n").split("\n") if x.strip()]
        out = []
        for ln in lines:
            for p in ln.replace("，", ",").split(","):
                p = p.strip()
                if p:
                    out.append(p)
        if out:
            raw[out_key] = out
    lines = [x.strip() for x in str(raw.pop("nodes_text", "")).replace("\r", "\n").split("\n") if x.strip()]
    nodes = []
    for ln in lines:
        parts = [p.strip() for p in ln.replace("，", ",").split(",")]
        node = {"host": parts[0]}
        if len(parts) > 1 and parts[1].isdigit():
            node["memory_gb"] = int(parts[1])
        nodes.append(node)
    if nodes:
        raw["nodes"] = nodes
    _hosts_text("pd_p_text", "p_nodes")
    _hosts_text("pd_d_text", "d_nodes")
    return raw


def _q_int(qs: dict, key: str, default=None):
    try:
        raw = (qs.get(key) or [""])[0]
        return int(raw) if str(raw).strip() else default
    except (TypeError, ValueError):
        return default


def _template_summary() -> dict:
    from .. import template_registry as tr
    reg = tr.registry()
    if not reg:
        return {"ok": False, "error": "模板注册表缺失；先跑 tools/build_template_registry.py"}
    return {"ok": True, "counts": reg.get("counts"), "files": reg.get("files"),
            "built_from": reg.get("built_from")}


def _template_serve(qs: dict) -> dict:
    from .. import template_registry as tr
    def one(key):
        return str((qs.get(key) or [""])[0] or "").strip()[:120]
    gen, model = one("gen").upper(), one("model")
    shape, side = one("shape"), one("side").upper()
    t = tr.serve_template(gen, model, shape, side) if (gen and model and shape and side) else None
    b = tr.borrow_template(gen, model, shape, side) if (gen and model and shape and side) else None
    return {"ok": bool(t or b), "template": t, "borrow": b}


def _plan_explain(plan: dict) -> dict:
    meta = plan.get("metadata") or {}
    origins = meta.get("origins") or {}
    by_prefix = {}
    for v in origins.values():
        p = str(v).split(":", 1)[0]
        by_prefix[p] = by_prefix.get(p, 0) + 1
    return {"template": meta.get("template"), "repair_log": meta.get("repair_log") or [],
            "origins": {"total": len(origins), "by_prefix": by_prefix},
            "gates": [{"id": g.get("id"), "level": g.get("level"), "msg": g.get("msg")}
                      for g in plan.get("gates") or [] if g.get("level") in ("RISK", "BLOCK")]}


def _recipe_candidates(qs: dict) -> dict:
    def one(key):
        return str((qs.get(key) or [""])[0] or "").strip()[:120]

    doc = catalog.load()
    if not doc:
        return {"ok": False, "error": "recipe catalog 不可用", "candidates": [],
                "counts": {"total": 0, "eligible": 0, "direct": 0}}
    return match.evaluate(
        doc,
        family=one("family") or None, model=one("model") or None, base=one("base") or None,
        series=one("series") or None, nodes=_q_int(qs, "nodes"), backend=one("backend") or None,
        deploy=one("deploy") or None, machine_model=one("machine_model") or None,
        cards_per_node=_q_int(qs, "cards_per_node"), limit=_q_int(qs, "limit", 80))


def _bundle_zip(plan: dict, workdir: Path | None = None) -> tuple[bytes, dict]:
    """在临时目录里真实渲染三件套 + 静态门禁，再打成 zip（根目录即三件套 + manifest）。"""
    import shutil
    import tempfile
    from ..cli import _accept_ctx
    from ..render.deploy import render_deploy_bundle
    from ..environment_check.spec import EnvCheckSpec
    from ..environment_check.render import render_envcheck_bundle
    from ..acceptance.render import render_accept_bundle
    from ..render import static_gate

    base = workdir or Path(tempfile.gettempdir()) / "kv_navigator"
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="bundle_", dir=str(base)))
    try:
        files = []
        files += render_deploy_bundle(plan, tmp)
        files += render_envcheck_bundle(EnvCheckSpec.from_plan(plan), tmp)
        files += render_accept_bundle(_accept_ctx(plan), tmp)
        # 渲染时的方案对象（I-019 已写回注入后的启动命令）直接传给静态门禁，不按目录布局另找 plan.json（D17）
        report = static_gate.run(tmp, plan)
        manifest = {"plan": plan["cluster"]["name"], "tool_version": __version__,
                    "files": sorted(set(files)), "static_gate": report,
                    "gates": plan.get("gates", [])}
        if not report.get("ok"):
            # 第 4 层（脚本生成后的语义核对）或语法检查有拦截级问题：不输出压缩包
            return None, manifest
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(tmp.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    zf.write(f, f.relative_to(tmp).as_posix())
        return buf.getvalue(), manifest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_handler(state: _State):
    class H(BaseHTTPRequestHandler):
        server_version = f"kv-navigator/{__version__}"

        def log_message(self, fmt, *args):  # 安静：只记录错误
            if sys.stderr and args and str(args[1]) not in ("200", "304"):
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8",
                  extra: dict | None = None, cache_control: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            # Cache-Control 可覆盖（共享脚本路由带版本号参数，用 no-cache）；不再叠加 extra 里同名头
            self.send_header("Cache-Control", cache_control)
            for k, v in (extra or {}).items():
                if k.lower() != "cache-control":
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _auth_ok(self, qs: dict) -> bool:
            tok = (qs.get("token") or [""])[0]
            return bool(tok) and tok == state.token

        # ------------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            # 页面路由不带 token 校验（页面自己从 URL 取 token 调 API）
            if u.path in ("/", "/index.html"):
                sc = _SERVE_SCHEME.get("v")
                page = _SCHEME_PAGES.get("/" + sc if sc else "") or _SCHEME_PAGES.get(sc or "")
                if page:
                    body = (STATIC / page).read_bytes().replace(b"__KV_NAVIGATOR_VERSION__", __version__.encode())
                else:
                    body = (STATIC / "index.html").read_bytes().replace(b"__KV_NAVIGATOR_VERSION__", __version__.encode())
                return self._send(200, body, "text/html; charset=utf-8")
            if u.path in _SCHEME_PAGES:
                body = (STATIC / _SCHEME_PAGES[u.path]).read_bytes().replace(b"__KV_NAVIGATOR_VERSION__", __version__.encode())
                return self._send(200, body, "text/html; charset=utf-8")
            if u.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if u.path in ("/static/tuning.js", "/static/model_picker.js"):
                # 共享脚本：页面级路由，不校验 token；带版本号 ?v= 防缓存
                js = STATIC / Path(u.path).name
                if not js.is_file():
                    return self._send(404, _json_bytes({"error": "共享脚本 %s 不存在" % js.name}))
                return self._send(200, js.read_bytes(), "application/javascript; charset=utf-8",
                                  cache_control="no-store")
            if not self._auth_ok(qs):
                return self._send(403, _json_bytes(
                    {"error": "token 无效：请双击程序目录 _data 里的「打开界面.url」重新打开"}))
            try:
                state.last_seen = time.time()  # 任何已认证请求都算心跳
                if u.path == "/api/heartbeat":
                    return self._send(200, _json_bytes({"ok": True}))
                if u.path == "/api/meta":
                    return self._send(200, _json_bytes(self._meta()))
                if u.path == "/api/recipes/candidates":
                    return self._send(200, _json_bytes(_recipe_candidates(qs)))
                if u.path == "/api/templates/summary":
                    return self._send(200, _json_bytes(_template_summary()))
                if u.path == "/api/templates/serve":
                    return self._send(200, _json_bytes(_template_serve(qs)))
                if u.path == "/api/plan/explain":
                    with state.lock:
                        plan = state.plan
                    return self._send(200 if plan else 404,
                                      _json_bytes(_plan_explain(plan) if plan else {"error": "尚未生成方案"}))
                if u.path == "/api/recipes/detail":
                    rid = str((qs.get("recipe_id") or [""])[0] or "")[:200]
                    return self._send(200, _json_bytes(catalog.detail(rid)))
                if u.path.startswith("/api/labels"):
                    return self._labels(u.path, qs)
                if u.path == "/api/cockpit/stages":
                    from . import cockpit_api
                    with state.lock:
                        plan = state.plan
                    bundle = str((qs.get("bundle") or [""])[0] or "") or None
                    return self._send(200, _json_bytes(cockpit_api.stages(plan, bundle)))
                if u.path == "/api/plan":
                    with state.lock:
                        plan = state.plan
                    return self._send(200 if plan else 404, _json_bytes(plan or {"error": "尚未生成方案"}))
                if u.path == "/api/plan.yaml":
                    with state.lock:
                        plan = state.plan
                    if not plan:
                        return self._send(404, _json_bytes({"error": "尚未生成方案"}))
                    return self._send(200, planner.plan_to_yaml(plan).encode("utf-8"), "text/yaml; charset=utf-8")
                if u.path == "/api/clusters":
                    return self._send(200, _json_bytes({"clusters": state.store.list()}))
                if u.path == "/api/open-dir":
                    return self._open_dir(qs)
                m = _CLUSTER_RE.match(u.path)
                if m:
                    return self._cluster_get(m.group(1), m.group(2), qs)
            except ClusterError as exc:
                return self._send(404, _json_bytes({"error": str(exc)}))
            except Exception as exc:  # noqa: BLE001 - 界面不能因内核异常崩溃
                return self._send(500, _json_bytes({"error": f"{type(exc).__name__}: {exc}",
                                                    "trace": traceback.format_exc(limit=6)}))
            return self._send(404, _json_bytes({"error": "not found"}))

        def _labels(self, path: str, qs: dict) -> None:
            """标签浏览 / 匹配 / 对拍 / 套用（只读 03/04）。"""
            from . import labels_api
            if path == "/api/labels":
                return self._send(200, _json_bytes(labels_api.list_labels(qs)))
            if path == "/api/labels/stats":
                return self._send(200, _json_bytes(labels_api.stats()))
            if path == "/api/labels/detail":
                lid = str((qs.get("label_id") or [""])[0] or "")
                return self._send(200, _json_bytes(labels_api.label_detail(lid)))
            if path == "/api/labels/nearest":
                return self._send(200, _json_bytes(labels_api.nearest(qs)))
            if path == "/api/labels/diff":
                lid = str((qs.get("label_id") or [""])[0] or "")
                compat = str((qs.get("compat") or [""])[0] or "")
                return self._send(200, _json_bytes(labels_api.diff_label(lid, compat)))
            if path == "/api/labels/apply":
                lid = str((qs.get("label_id") or [""])[0] or "")
                return self._send(200, _json_bytes(labels_api.apply_label(lid)))
            return self._send(404, _json_bytes({"error": "not found"}))

        def _meta(self) -> dict:
            models = []
            model_tree = []
            try:
                from .. import knowledge_base as kb
                recipes = kb.load_recipes()
                model_tree = _model_tree(recipes)
                seen = set()
                for r in recipes:
                    key = kb.norm_model(r.model)
                    if r.model and key not in seen:
                        seen.add(key)
                        models.append({"model": r.model, "series": sorted({x.series for x in recipes if kb.norm_model(x.model) == key}), "recipes": sum(1 for x in recipes if kb.norm_model(x.model) == key)})
            except Exception as exc:  # noqa: BLE001
                models = [{"error": str(exc)}]
            from .. import param_meta
            pm = param_meta.load_meta()
            cat = catalog.load()
            return {"version": __version__, "hardware": contract.HARDWARE,
                    "scenes": {k: v["name"] for k, v in contract.SCENES.items()},
                    "defaults": contract.DEFAULTS, "models": models, "model_tree": model_tree,
                    "recipe_catalog": catalog.tree(cat) if cat else [],
                    "recipe_catalog_version": (cat or {}).get("generated_at"),
                    "model_picker_js": "/static/model_picker.js?v=%s" % (
                        (cat or {}).get("generated_at") or "0"),
                    "state_labels": STATE_LABELS, "step_dirs": STEP_DIRS, "step_labels": STEP_LABELS,
                    # 性能高级参数内核（22 号 §4.3）：参数定义表与版本号、机型取值、负载均衡方式中文名、共享脚本地址
                    "param_meta": pm, "param_meta_version": pm.get("param_meta_version"),
                    "machine_models": list(param_meta.MACHINE_MODELS), "dp_modes": dict(param_meta.DP_MODES),
                    "tuning_js": f"/static/tuning.js?v={pm.get('param_meta_version')}"}

        def _open_dir(self, qs: dict) -> None:
            """在资源管理器里打开集群工作目录（仅本机 127.0.0.1 服务；路径必须限制在 clusters 根下）。"""
            cid = (qs.get("cid") or [""])[0]
            p = (qs.get("path") or [""])[0]
            if cid:
                det = state.store.get(cid)  # 非法 ID / 不存在 → ClusterError → 404
                target = Path(det["workdir"])
            elif p:
                cand = Path(p).resolve()
                root = state.store.root.resolve()
                if cand != root and root not in cand.parents:
                    return self._send(403, _json_bytes({"error": "只能打开集群工作目录内的路径"}))
                target = cand
            else:
                return self._send(400, _json_bytes({"error": "缺少参数 cid 或 path"}))
            if not target.is_dir():
                return self._send(404, _json_bytes({"error": f"目录不存在：{target}"}))
            try:
                if os.name == "nt":
                    os.startfile(str(target))  # noqa: S606 - 仅本机服务、路径已限制
                else:
                    import subprocess
                    subprocess.Popen(["xdg-open", str(target)], creationflags=_NO_WINDOW)
            except OSError as exc:
                return self._send(500, _json_bytes({"error": f"打开目录失败：{exc}"}))
            return self._send(200, _json_bytes({"ok": True, "path": str(target)}))

        def _cluster_get(self, cid: str, action: str | None, qs: dict) -> None:
            if action is None:
                return self._send(200, _json_bytes({"cluster": state.store.get(cid)}))
            if action == "plan.json":
                return self._send(200, _json_bytes({"plan": state.store.load_plan(cid)}))
            if action == "plan.yaml":
                return self._send(200, state.store.plan_yaml(cid).encode("utf-8"), "text/yaml; charset=utf-8")
            if action == "file":
                rel = (qs.get("p") or [""])[0]
                return self._send(200, state.store.read_file(cid, rel).encode("utf-8"),
                                  "text/plain; charset=utf-8")
            if action == "download":
                data, fname = state.store.zip_bytes(cid)
                return self._send(200, data, "application/zip",
                                  {"Content-Disposition": f'attachment; filename="{fname}"'})
            return self._send(404, _json_bytes({"error": "not found"}))

        # ------------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if not self._auth_ok(parse_qs(u.query)):
                return self._send(403, _json_bytes(
                    {"error": "token 无效：请双击程序目录 _data 里的「打开界面.url」重新打开"}))
            n = int(self.headers.get("Content-Length") or 0)
            if n > _MAX_BODY:
                return self._send(413, _json_bytes({"error": "请求体过大"}))
            try:
                raw = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except ValueError:
                return self._send(400, _json_bytes({"error": "JSON 解析失败"}))
            try:
                if u.path == "/api/plan":
                    return self._post_plan(raw)
                if u.path == "/api/tuning/preview":
                    return self._send(200, _json_bytes(_tuning_preview(raw)))
                if u.path == "/api/tuning/validate":
                    return self._send(200, _json_bytes(_tuning_validate(raw)))
                if u.path == "/api/tuning/import":
                    return self._send(200, _json_bytes(_tuning_import(raw)))
                if u.path == "/api/tuning/export":
                    return self._send(200, _json_bytes(_tuning_export(raw)))
                if u.path == "/api/shutdown":
                    # 界面「退出程序」入口：noconsole 下关浏览器≠关程序，给用户一个正常退出途径
                    self._send(200, _json_bytes({"ok": True}))
                    threading.Timer(0.6, os._exit, args=(0,)).start()  # 锁是 OS 级句柄，进程退出自动释放
                    return None
                if u.path == "/api/bundle":
                    with state.lock:
                        plan = state.plan
                    if not plan:
                        return self._send(404, _json_bytes({"error": "请先生成方案"}))
                    data, manifest = _bundle_zip(plan)
                    state.bundle = manifest
                    if data is None:
                        return self._send(409, _json_bytes(
                            {"ok": False, "error": "静态检查或脚本生成后的语义核对有拦截级问题，未生成压缩包",
                             "static_gate": manifest.get("static_gate")}))
                    return self._send(200, data, "application/zip",
                                      {"Content-Disposition": f'attachment; filename="{plan["cluster"]["name"]}_bundle.zip"'})
                if u.path == "/api/clusters":
                    # 重名查重：已存在同名活跃集群时先返回 duplicate，前端确认「复用 / 仍新建」后再带 confirm 建
                    if not raw.get("confirm"):
                        dup = state.store.find_active_by_name(raw.get("name"))
                        if dup:
                            return self._send(200, _json_bytes(
                                {"ok": False, "duplicate": dup,
                                 "error": f"已存在同名活跃集群「{dup['name']}」，可复用或确认后仍新建"}))
                    det = state.store.create(raw.get("name"))
                    return self._send(200, _json_bytes({"ok": True, "cluster": det}))
                m = _CLUSTER_RE.match(u.path)
                if m:
                    return self._cluster_post(m.group(1), m.group(2), raw)
                return self._send(404, _json_bytes({"error": "not found"}))
            except ClusterError as exc:
                return self._send(404, _json_bytes({"ok": False, "error": str(exc)}))
            except Exception as exc:  # noqa: BLE001 - 界面不能因内核异常崩溃
                return self._send(500, _json_bytes({"error": f"{type(exc).__name__}: {exc}",
                                                    "trace": traceback.format_exc(limit=6)}))

        def _post_plan(self, raw: dict) -> None:
            ip_errs = _ip_errors(raw)
            _normalize_raw(raw)
            plan, errors = planner.build_plan(raw)
            errors = ip_errs + list(errors or [])
            if errors or not plan:
                return self._send(200, _json_bytes({"ok": False, "errors": errors}))
            with state.lock:
                state.plan = plan
            return self._send(200, _json_bytes({"ok": True, "summary": contract.plan_summary(plan), "plan": plan}))

        def _cluster_post(self, cid: str, action: str | None, raw: dict) -> None:
            if action is None:
                return self._send(404, _json_bytes({"ok": False, "error": "not found"}))
            if action == "plan":
                raw_in = copy.deepcopy(raw)
                ip_errs = _ip_errors(raw)
                _normalize_raw(raw)
                state.store.save_inputs(cid, raw_in)
                plan, errors = planner.build_plan(raw)
                errors = ip_errs + list(errors or [])
                if errors or not plan:
                    return self._send(200, _json_bytes(
                        {"ok": False, "errors": errors, "cluster": state.store.get(cid)}))
                state.store.save_plan(cid, plan)
                return self._send(200, _json_bytes(
                    {"ok": True, "summary": contract.plan_summary(plan), "plan": plan,
                     "cluster": state.store.get(cid)}))
            if action == "bundle":
                det, report = state.store.render_bundle(cid)
                return self._send(200, _json_bytes(
                    {"ok": bool(report.get("ok")), "cluster": det, "static_gate": report}))
            return self._send(404, _json_bytes({"error": "not found"}))

        # ------------------------------------------------------------- DELETE
        def do_DELETE(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if not self._auth_ok(parse_qs(u.query)):
                return self._send(403, _json_bytes({"error": "token 无效"}))
            m = _CLUSTER_RE.match(u.path)
            if not m or m.group(2):
                return self._send(404, _json_bytes({"error": "not found"}))
            try:
                det = state.store.archive(m.group(1))
                return self._send(200, _json_bytes({"ok": True, "cluster": det}))
            except ClusterError as exc:
                return self._send(404, _json_bytes({"ok": False, "error": str(exc)}))
            except Exception as exc:  # noqa: BLE001
                return self._send(500, _json_bytes({"error": f"{type(exc).__name__}: {exc}"}))

    return H


class _SoloHTTPServer(ThreadingHTTPServer):
    """禁 SO_REUSEADDR：Windows 下它允许两个进程绑同一端口且互抢连接（不报错），
    正是「token 无效 / 新建集群看不到」的根因；关掉后端口被占会抛 OSError，
    serve() 借此自动换端口。"""
    allow_reuse_address = False
    daemon_threads = True


def serve(port: int = 18765, open_browser: bool = None, scheme: str = None) -> None:
    if open_browser is None:  # KV_NAVIGATOR_NO_BROWSER=1 供构建冒烟等场景禁自动开浏览器
        open_browser = os.environ.get("KV_NAVIGATOR_NO_BROWSER", "") not in ("1", "true", "yes")
    state = _State()
    # 单实例锁：双击 exe 多次时，第二个实例共用同一 KV_NAVIGATOR_HOME 会并发写同一集群
    # state.json 触发 Windows 文件锁冲突（PermissionError）——直接弹窗退出。
    lock = _InstanceLock(state.store.home)
    if not lock.acquire():
        _already_running_alert()
        raise SystemExit("KV Navigator 已在运行：请从任务栏/浏览器使用已打开的界面，"
                         "或双击程序 _data 目录里的「打开界面.url」")
    # 端口被占（例如另一个 KV_NAVIGATOR 实例还在跑）时自动 +1 找空闲端口，
    # 避免 Windows 下 SO_REUSEADDR 双绑定导致 token/集群数据串到另一个实例。
    httpd = None
    try:
        for p in range(port, port + 20):
            try:
                httpd = _SoloHTTPServer(("127.0.0.1", p), make_handler(state))
                port = p
                break
            except OSError:
                continue
        if httpd is None:
            raise SystemExit(f"端口 {port}~{port + 19} 均被占用，无法启动界面服务；请先关掉已在运行的 KV_NAVIGATOR")
        _SERVE_SCHEME["v"] = scheme
        url = f"http://127.0.0.1:{port}/?token={state.token}"
        # 无控制台窗口（--noconsole）：把带 token 的界面地址落盘，浏览器没自动弹开时可双击找回
        try:
            state.store.home.mkdir(parents=True, exist_ok=True)
            (state.store.home / "打开界面.url").write_text(
                "[InternetShortcut]\r\nURL=" + url + "\r\n", encoding="utf-8")
        except OSError:
            pass
        if sys.stdout:  # --noconsole 下 stdout 为 None
            print(f"KV Navigator {__version__}  界面：{url}", flush=True)
            print(f"集群工作目录：{state.store.root.resolve()}（三方案共用；/a 向导 · /b 单页 · /c 工作台）", flush=True)
            print("仅本机可访问（127.0.0.1 + token）。关闭此窗口即退出。", flush=True)
        if open_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()

        # 心跳自动退出：页面每 5 秒发一次 /api/heartbeat，关页面时 beforeunload 立即发告别请求。
        # 关浏览器页面（所有标签都关闭）→ 最多 15 秒后工具自动退出（告别请求到达则近乎即时）。
        # 启动后的前 60 秒是宽限期（等浏览器打开），之后开始严格判定。
        _start_t = time.time()

        def _heartbeat_watch():
            while True:
                time.sleep(5)
                if time.time() - _start_t < 60:  # 1 分钟宽限期
                    continue
                if time.time() - state.last_seen > 15:
                    if sys.stdout:
                        print(f"{time.strftime('%H:%M:%S')} 页面已关闭（15 秒无心跳），自动退出", flush=True)
                    os._exit(0)

        threading.Thread(target=_heartbeat_watch, daemon=True).start()
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            httpd.server_close()
        except Exception:  # noqa: BLE001
            pass
        _release_lock(lock)
