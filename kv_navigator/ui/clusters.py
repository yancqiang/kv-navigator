# -*- coding: utf-8 -*-
"""集群工作目录管理（概念来自早期实现）。

- 每次部署任务 = 一个"集群"，有独立工作目录 ``kv_navigator_home/clusters/{cluster_id}/``
- 工作目录按产出物分四步子目录：``01_plan/`` ``02_envcheck/`` ``03_deploy/`` ``04_acceptance/``
- 状态机 S0–S7（每一步只有前一步产出落盘后才能进入下一步）：
  S0 已创建 → S1 信息录入 → S2 方案生成 → S3 环境检查就绪 → S4 部署脚本就绪
  → S5 验收脚本就绪 → S6 交付完成 → S7 已归档
- 每个业务步骤（plan/envcheck/deploy/acceptance）有 PASS / WARN / BLOCK 状态：
  - plan      来自方案门禁（BLOCK 优先，其次 RISK→WARN）
  - 其余三步  来自静态门禁（该目录下的检查失败 → BLOCK；验收缺压测机 IP → WARN）
"""
from __future__ import annotations

import io
import json
import os
import re
import secrets
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ID_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_.-]{0,63}$")
_NAME_BAD = re.compile(r"[\x00-\x1f<>:\"/\\|?*]")

STATE_LABELS = {
    "S0": "已创建", "S1": "信息录入", "S2": "方案生成", "S3": "环境检查就绪",
    "S4": "部署脚本就绪", "S5": "验收脚本就绪", "S6": "交付完成", "S7": "已归档",
}
STATE_ORDER = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")

STEP_ORDER = ("plan", "envcheck", "deploy", "acceptance")
STEP_DIRS = {"plan": "01_plan", "envcheck": "02_envcheck", "deploy": "03_deploy", "acceptance": "04_acceptance"}
STEP_LABELS = {"plan": "方案", "envcheck": "环境检查", "deploy": "部署", "acceptance": "验收"}

# 渲染器写死的子目录名 → 集群工作目录里的目标子目录
_RENDER_DIR_OF = {"envcheck": "01_envcheck", "deploy": "02_deploy", "acceptance": "03_acceptance"}


class ClusterError(ValueError):
    pass


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_id() -> str:
    return datetime.now().strftime("c%Y%m%d_%H%M%S") + "_" + secrets.token_hex(2)


def _safe_name(name: Any) -> str:
    s = _NAME_BAD.sub("", str(name or "")).strip()
    return (s[:48] or "kv-navigator-" + datetime.now().strftime("%m%d-%H%M"))


def _gate_status(plan: Dict[str, Any]) -> Tuple[str, str]:
    g = plan.get("gates") or []
    nb = sum(1 for x in g if x.get("level") == "BLOCK")
    nr = sum(1 for x in g if x.get("level") == "RISK")
    if nb:
        return "BLOCK", f"{nb} BLOCK / {nr} RISK"
    if nr:
        return "WARN", f"{nr} RISK"
    return "PASS", "无风险项"


def _blank_state(name: str) -> Dict[str, Any]:
    return {
        "name": name, "state": "S0", "created": _now(), "updated": _now(),
        "archived": False, "inputs": None,
        "steps": {k: {"status": "—", "note": "未开始", "updated": None} for k in STEP_ORDER},
    }


class ClusterStore:
    """线程安全的集群工作目录仓库。所有读写都落盘到 kv_navigator_home/clusters/。"""

    def __init__(self, home: Path | str) -> None:
        self.home = Path(home)
        self.root = self.home / "clusters"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ 基础
    def _dir(self, cid: str, *, must_exist: bool = True) -> Path:
        if not _ID_RE.match(str(cid or "")):
            raise ClusterError(f"非法集群 ID: {cid!r}")
        d = self.root / cid
        if must_exist and not (d / "state.json").is_file():
            raise ClusterError(f"集群不存在: {cid}")
        return d

    def _read(self, cid: str) -> Dict[str, Any]:
        d = self._dir(cid)
        # Windows 上 state.json 可能被杀毒/索引服务瞬时占用，read_text 抛 PermissionError。
        # 原来直接当「损坏」返回 404，界面表现为「点生成三件套偶尔 404」（2026-12-27 J32 实证），
        # 这里重试 6 次再接住；真正缺失/结构错误仍照旧报错。
        last: Exception | None = None
        for attempt in range(6):
            try:
                st = json.loads((d / "state.json").read_text(encoding="utf-8"))
                break
            except (ValueError, OSError) as exc:
                last = exc
                time.sleep(0.1 + 0.05 * attempt)
        else:
            raise ClusterError(f"state.json 读取失败（已重试 6 次；可能被占用或内容损坏）：{last}")
        if not isinstance(st, dict):
            raise ClusterError("state.json 结构错误")
        st.setdefault("id", cid)
        st.setdefault("steps", {})
        return st

    def _write(self, cid: str, st: Dict[str, Any]) -> None:
        d = self._dir(cid, must_exist=False)
        st["id"] = cid
        st["updated"] = _now()
        data = json.dumps(st, ensure_ascii=False, indent=2) + "\n"
        # 多进程共用同一 KV_NAVIGATOR_HOME 时 Windows 文件锁可能瞬时报 PermissionError：1 秒内重试 3 次兜底。
        # 先写同目录临时文件再 os.replace 原子替换，避免并发读读到半截 JSON（表现为「state.json 损坏」404）。
        tmp = d.parent / (d.name + ".state.tmp")  # 放集群目录外，避免临时文件混进 manifest
        last: Exception | None = None
        # 杀软/索引可把文件锁住数秒：3 次约 0.6s 不够（2026-12-27 J43 生成三件套仍偶发 404）。
        # 先 10 次原子替换，仍失败再退化为直接写 state.json。
        for attempt in range(10):
            try:
                tmp.write_text(data, encoding="utf-8", newline="\n")
                os.replace(tmp, d / "state.json")
                return
            except PermissionError as exc:
                last = exc
                time.sleep(0.2 + 0.1 * attempt)
        for attempt in range(6):
            try:
                (d / "state.json").write_text(data, encoding="utf-8", newline="\n")
                return
            except PermissionError as exc:
                last = exc
                time.sleep(0.3 + 0.2 * attempt)
        raise ClusterError(f"state.json 写入失败（已重试 16 次，可能被另一个 KV Navigator 进程占用）：{last}")

    def _load_plan(self, cid: str) -> Dict[str, Any]:
        pj = self._dir(cid) / "01_plan" / "plan.json"
        if not pj.is_file():
            raise ClusterError("集群还没有方案，请先填写信息并生成方案")
        try:
            return json.loads(pj.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ClusterError(f"plan.json 损坏: {exc}") from exc

    # ------------------------------------------------------------------ 查询
    def _brief(self, st: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": st["id"], "name": st.get("name") or st["id"],
            "state": st.get("state") or "S0",
            "state_label": STATE_LABELS.get(st.get("state") or "S0", st.get("state")),
            "created": st.get("created"), "updated": st.get("updated"),
            "archived": bool(st.get("archived")),
            "has_plan": (self.root / st["id"] / "01_plan" / "plan.json").is_file(),
            "workdir": str(self.root / st["id"]),
            "steps": {k: (st.get("steps", {}).get(k) or {}).get("status", "—") for k in STEP_ORDER},
        }

    def list(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self.lock:
            for d in self.root.iterdir():
                if not d.is_dir() or not (d / "state.json").is_file():
                    continue
                try:
                    out.append(self._brief(self._read(d.name)))
                except ClusterError:
                    continue
        out.sort(key=lambda x: (x["archived"], x["updated"] or ""), reverse=False)
        actives = [x for x in out if not x["archived"]]
        archived = [x for x in out if x["archived"]]
        actives.sort(key=lambda x: x["updated"] or "", reverse=True)
        archived.sort(key=lambda x: x["updated"] or "", reverse=True)
        return actives + archived

    def get(self, cid: str) -> Dict[str, Any]:
        with self.lock:
            st = self._read(cid)
            d = self._dir(cid)
            det = self._brief(st)
            det["inputs"] = st.get("inputs")
            det["workdir"] = str(d)
            det["has_plan"] = (d / "01_plan" / "plan.json").is_file()
            det["summary"] = None
            if det["has_plan"]:
                try:
                    from .. import contract
                    det["summary"] = contract.plan_summary(self._load_plan(cid))
                except Exception:  # noqa: BLE001 - 摘要失败不阻塞详情
                    det["summary"] = None
            steps: Dict[str, Any] = {}
            for key, sub in STEP_DIRS.items():
                arts = [f"{sub}/{p.relative_to(d / sub).as_posix()}"
                        for p in sorted((d / sub).rglob("*")) if p.is_file()]
                rec = dict(st.get("steps", {}).get(key) or {})
                rec["dir"] = sub
                rec["label"] = STEP_LABELS[key]
                rec["artifacts"] = arts
                steps[key] = rec
            det["steps"] = steps
            return det

    # ------------------------------------------------------------------ 生命周期
    def find_active_by_name(self, name: Any) -> Optional[Dict[str, Any]]:
        """按名字找活跃（未归档）集群；新建重名时前端用它提示复用。"""
        key = str(name or "").strip()
        if not key:
            return None
        with self.lock:
            for d in self.root.iterdir():
                if not d.is_dir() or not (d / "state.json").is_file():
                    continue
                try:
                    st = self._read(d.name)
                except ClusterError:
                    continue
                if not st.get("archived") and str(st.get("name") or "").strip() == key:
                    return self._brief(st)
        return None

    def create(self, name: Any = None) -> Dict[str, Any]:
        with self.lock:
            cid = _new_id()
            d = self._dir(cid, must_exist=False)
            d.mkdir(parents=True, exist_ok=False)
            for sub in STEP_DIRS.values():
                (d / sub).mkdir()
            nm = _safe_name(name)
            if not str(name or "").strip():
                # 空名：默认名带序号且不与现有活跃集群重名——
                # 修「多次单击新建得到一堆同名集群」（旧逻辑空名生成 kv-navigator-分钟级时间戳，一分钟内点击全部同名）
                actives = {c["name"] for c in self.list() if not c.get("archived")}
                nm = "默认集群"
                i = 2
                while nm in actives:
                    nm = f"默认集群{i}"
                    i += 1
            self._write(cid, _blank_state(nm))
            return self.get(cid)

    def archive(self, cid: str) -> Dict[str, Any]:
        with self.lock:
            st = self._read(cid)
            st["archived"] = True
            st["state"] = "S7"
            self._write(cid, st)
            return self.get(cid)

    # ------------------------------------------------------------------ 步骤产出
    def save_inputs(self, cid: str, inputs: Dict[str, Any]) -> None:
        """S0 → S1：用户表单输入落盘（不降级已推进的状态）。"""
        with self.lock:
            st = self._read(cid)
            if st.get("archived"):
                raise ClusterError("集群已归档，不能修改")
            st["inputs"] = inputs
            if st.get("state") == "S0":
                st["state"] = "S1"
            self._write(cid, st)

    def save_plan(self, cid: str, plan: Dict[str, Any]) -> None:
        """S1 → S2：方案落盘；方案变化后，下游三步的旧产出一并作废清空。"""
        with self.lock:
            st = self._read(cid)
            if st.get("archived"):
                raise ClusterError("集群已归档，不能修改")
            d = self._dir(cid)
            import shutil
            from .. import planner
            (d / "01_plan" / "plan.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8", newline="\n")
            (d / "01_plan" / "plan.yaml").write_text(
                planner.plan_to_yaml(plan), encoding="utf-8", newline="\n")
            status, note = _gate_status(plan)
            st["steps"]["plan"] = {"status": status, "note": note, "updated": _now()}
            # 方案已变：02/03/04 的旧产出不再可信
            for key in ("envcheck", "deploy", "acceptance"):
                sub = d / STEP_DIRS[key]
                if sub.exists():
                    shutil.rmtree(sub)
                sub.mkdir()
                st["steps"][key] = {"status": "—", "note": "方案已更新，待重新生成", "updated": _now()}
            st["state"] = "S2"
            self._write(cid, st)

    def render_bundle(self, cid: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """S2 → S5：真实渲染三件套到 02/03/04 子目录 + 根 manifest + 静态门禁。

        返回 (集群详情, 静态门禁报告)。
        """
        with self.lock:
            import shutil
            import tempfile
            st = self._read(cid)
            if st.get("archived"):
                raise ClusterError("集群已归档，不能生成三件套")
            d = self._dir(cid)
            plan = self._load_plan(cid)

            from ..render.deploy import render_deploy_bundle
            from ..environment_check.spec import EnvCheckSpec
            from ..environment_check.render import render_envcheck_bundle
            from ..acceptance.render import render_accept_bundle
            from ..cli import _accept_ctx

            tmpbase = self.home / ".tmp"
            tmpbase.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix="kv_navigator_cluster_", dir=str(tmpbase)))
            try:
                render_envcheck_bundle(EnvCheckSpec.from_plan(plan), tmp)
                render_deploy_bundle(plan, tmp)
                render_accept_bundle(_accept_ctx(plan), tmp)
                for key in ("envcheck", "deploy", "acceptance"):
                    target = d / STEP_DIRS[key]
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.move(str(tmp / _RENDER_DIR_OF[key]), str(target))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

            # 静态门禁跑整个工作目录：manifest 必须列出全部文件（含自身）
            self._write(cid, st)  # 先落一版 state，保证被 manifest 覆盖
            rels = sorted(
                p.relative_to(d).as_posix() for p in d.rglob("*")
                if p.is_file() and p.relative_to(d).as_posix() != "manifest.json")
            manifest = {
                "cluster": cid, "name": st.get("name"),
                "generated_at": _now(), "files": rels + ["manifest.json"],
                "gates": plan.get("gates", []),
                "steps": {k: STEP_DIRS[k] for k in STEP_ORDER},
            }
            (d / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8", newline="\n")

            from .. import kernel
            # 把渲染时的方案对象传给审计（D17）：render_deploy_bundle 渲染时会把注入池连接器后的
            # 启动命令写回 plan（I-019），R22 用它逐项核对；不传时核对环节按目录布局另找 plan.json，
            # 集群工作目录路径下找错版本（01_plan 的方案还没套上池连接器）会把实例全部拦下。
            # 用 audit_bundle 而不是只跑 static_gate：script/pool/startup 审计也要进 UI 门禁。
            report = kernel.audit_bundle(d, plan)
            fails = report.get("failures") or []
            gates = plan.get("gates", [])
            for key in ("envcheck", "deploy", "acceptance"):
                sub = STEP_DIRS[key]
                sf = [f for f in fails if f"{sub}/" in f]
                if sf:
                    status, note = "BLOCK", f"{len(sf)} 项静态检查失败"
                elif key == "acceptance" and any(
                        g.get("id") == "BENCH-HOST" and g.get("level") == "RISK" for g in gates):
                    status, note = "WARN", "未填压测机 IP，压测回退 P0 节点"
                else:
                    status, note = "PASS", ""
                st["steps"][key] = {"status": status, "note": note, "updated": _now()}
            sem = report.get("semantic") or {}
            if not sem.get("ok", True):
                st["steps"]["deploy"] = {"status": "BLOCK",
                                         "note": f"脚本生成后的语义核对有 {sum(1 for x in (sem.get('items') or {}).values() if not x.get('ok', True))} 项拦截级问题",
                                         "updated": _now()}
            st["static_gate_ok"] = bool(report.get("ok"))
            st["static_gate_failures"] = list(report.get("failures") or [])[:100]
            st["state"] = "S5"
            self._write(cid, st)
            return self.get(cid), report

    # ------------------------------------------------------------------ 读取产出
    def load_plan(self, cid: str) -> Dict[str, Any]:
        with self.lock:
            return self._load_plan(cid)

    def plan_yaml(self, cid: str) -> str:
        with self.lock:
            from .. import planner
            return planner.plan_to_yaml(self._load_plan(cid))

    def read_file(self, cid: str, rel: str) -> str:
        with self.lock:
            d = self._dir(cid).resolve()
            p = (d / str(rel or "")).resolve()
            if p != d and d not in p.parents:
                raise ClusterError(f"非法路径: {rel!r}")
            if not p.is_file():
                raise ClusterError(f"文件不存在: {rel}")
            if p.stat().st_size > (2 << 20):
                raise ClusterError("文件过大（>2MB），请在工作目录里直接查看")
            return p.read_text(encoding="utf-8", errors="replace")

    def zip_bytes(self, cid: str) -> Tuple[bytes, str]:
        """交付：把集群工作目录（三件套 + 方案 + manifest）打成 zip；下载即 S6。"""
        with self.lock:
            d = self._dir(cid)
            st = self._read(cid)
            if not any((d / "03_deploy").rglob("*")):
                raise ClusterError("三件套尚未生成，请先生成")
            if st.get("static_gate_ok") is False:
                # 仍允许下载（现场需要拿到脚本排查），但把拦截项写进包内 BLOCKERS.md
                fails = st.get("static_gate_failures") or []
                lines = ["# 生成物存在拦截级问题（BLOCK）", "",
                         "本包不能直接上机。先按下面清单修改方案/生成器，重生成后再部署。", ""]
                lines += ["- %s" % str(f) for f in fails] or ["- （未记录具体项，请回看生成时的门禁输出）"]
                (d / "BLOCKERS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            else:
                (d / "BLOCKERS.md").unlink(missing_ok=True)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.name != "state.json":
                        zf.write(p, p.relative_to(d).as_posix())
            if st.get("state") == "S5":
                st["state"] = "S6"
                self._write(cid, st)
            return buf.getvalue(), f"{cid}_bundle.zip"
