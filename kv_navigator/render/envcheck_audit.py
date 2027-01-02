# -*- coding: utf-8 -*-
"""环境检查包的生成后审计（R-E01–R-E06）。

只读：检查 `01_envcheck` 的语法、manifest 与 plan 的一致性、README 目录名。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


def _finding(rule: str, level: str, msg: str, file: str = "") -> Dict[str, str]:
    d = {"rule": rule, "level": level, "msg": msg}
    if file:
        d["file"] = file
    return d


def _bash_n(directory: Path) -> List[Dict[str, str]]:
    from .static_gate import _find_bash
    bash = _find_bash() or "bash"
    out = []
    for p in sorted(directory.glob("*.sh")):
        proc = subprocess.run([bash, "-n", p.name], cwd=str(directory),
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            out.append(_finding("R-E01", "BLOCK", "bash -n 失败：%s" % (proc.stderr or "").strip()[:200], p.name))
    return out


def audit(bundle_dir: str | Path, plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    root = Path(bundle_dir)
    env = root / "01_envcheck"
    findings: List[Dict[str, str]] = []
    if not env.is_dir():
        return {"ok": False, "findings": [_finding("R-E00", "BLOCK", "缺少 01_envcheck 目录")]}

    findings += _bash_n(env)

    manifest: Dict[str, Any] = {}
    mf = env / "envcheck_manifest.json"
    if mf.is_file():
        try:
            manifest = json.loads(mf.read_text(encoding="utf-8"))
        except ValueError as exc:
            findings.append(_finding("R-E02", "BLOCK", "envcheck_manifest.json 不是合法 JSON：%s" % exc))
    else:
        findings.append(_finding("R-E02", "BLOCK", "缺少 envcheck_manifest.json"))

    if plan and manifest:
        plat = plan.get("platform") or {}
        kb = plan.get("kv_backend") or {}
        hosts = [str(h) for h in (plat.get("hosts") or [])]
        nodes = [str(n) for n in (manifest.get("nodes") or [])]
        if len(nodes) != int(plat.get("nodes") or len(hosts)):
            findings.append(_finding("R-E03", "BLOCK",
                                     "manifest 节点数 %d ≠ plan %s" % (len(nodes), plat.get("nodes"))))
        if str(manifest.get("hardware") or "").upper() != str(plat.get("server_type") or "").upper():
            findings.append(_finding("R-E03", "BLOCK",
                                     "manifest hardware=%r ≠ plan %r" % (manifest.get("hardware"), plat.get("server_type"))))
        if str(manifest.get("backend") or "").lower() != str(kb.get("type") or "").lower():
            findings.append(_finding("R-E03", "BLOCK",
                                     "manifest backend=%r ≠ plan %r" % (manifest.get("backend"), kb.get("type"))))
        want_image = str((plan.get("model") or {}).get("inference_image") or "")
        if want_image and str(manifest.get("image") or "") != want_image:
            findings.append(_finding("R-E03", "BLOCK",
                                     "manifest image=%r ≠ plan %r" % (manifest.get("image"), want_image)))
        plan_ports = set(int(p) for p in ((plan.get("envcheck") or {}).get("ports") or []))
        man_ports = set(int(p) for p in (manifest.get("ports") or []))
        if plan_ports and man_ports != plan_ports:
            findings.append(_finding("R-E04", "BLOCK",
                                     "manifest ports 与 plan 不一致：缺 %s，多 %s"
                                     % (sorted(plan_ports - man_ports), sorted(man_ports - plan_ports))))

    readme = env / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8", errors="replace")
        for wrong in ("02_envcheck", "03_deploy", "04_acceptance"):
            if wrong in text:
                findings.append(_finding("R-E05", "BLOCK",
                                         "README 目录名写错：出现 %s（实际是 01_envcheck/02_deploy/03_acceptance）" % wrong,
                                         "README.md"))
    else:
        findings.append(_finding("R-E05", "RISK", "缺少 README.md", "README.md"))

    return {"ok": not any(f["level"] == "BLOCK" for f in findings),
            "findings": findings, "manifest": manifest}
