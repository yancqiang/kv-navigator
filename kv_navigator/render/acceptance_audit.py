# -*- coding: utf-8 -*-
"""验收包的生成后审计（R-A01–R-A09）。

只读：检查 `03_acceptance` 的语法、expect.json 与 plan 的一致性、压测入口
（PD 必须走 router）、judge 内核同源。
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

GIB = 1 << 30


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
            out.append(_finding("R-A01", "BLOCK", "bash -n 失败：%s" % (proc.stderr or "").strip()[:200], p.name))
    return out


def _literal_ip(line: str) -> str:
    ips = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", line or "")
    return ips[-1] if ips else ""


def _literal_port(line: str) -> int:
    nums = re.findall(r"\b(\d{2,5})\b", line or "")
    return int(nums[-1]) if nums else 0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ports_of(inst: Dict[str, Any]) -> List[int]:
    """实例实际暴露的 HTTP 端口（多端口模式按 dp_local 展开）。"""
    port = int(inst.get("port") or 0)
    if not port:
        return []
    argv = inst.get("argv") or []
    n = 1
    api = 1
    if "--api-server-count" in argv:
        try:
            api = int(argv[argv.index("--api-server-count") + 1])
        except (IndexError, ValueError):
            api = 1
    if "--data-parallel-multi-port-external-lb" in argv or api > 1:
        if "--data-parallel-size-local" in argv:
            try:
                n = max(1, int(argv[argv.index("--data-parallel-size-local") + 1]))
            except (IndexError, ValueError):
                n = 1
    return [port + k for k in range(n)]


def audit(bundle_dir: str | Path, plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    root = Path(bundle_dir)
    acc = root / "03_acceptance"
    findings: List[Dict[str, str]] = []
    if not acc.is_dir():
        return {"ok": False, "findings": [_finding("R-A00", "BLOCK", "缺少 03_acceptance 目录")]}

    findings += _bash_n(acc)

    expect: Dict[str, Any] = {}
    ef = acc / "expect.json"
    if ef.is_file():
        try:
            expect = json.loads(ef.read_text(encoding="utf-8"))
        except ValueError as exc:
            findings.append(_finding("R-A02", "BLOCK", "expect.json 不是合法 JSON：%s" % exc))
    else:
        findings.append(_finding("R-A02", "BLOCK", "缺少 expect.json"))

    env_text = ""
    env = acc / "00_accept_env.sh"
    if env.is_file():
        env_text = env.read_text(encoding="utf-8", errors="replace")
    else:
        findings.append(_finding("R-A02", "BLOCK", "缺少 00_accept_env.sh"))

    if plan and expect:
        kb = plan.get("kv_backend") or {}
        total_gib = float(kb.get("total_dram_gib") or 0)
        want_bytes = int(round(total_gib * GIB))
        if want_bytes and int(expect.get("pool_total_bytes") or 0) != want_bytes:
            findings.append(_finding("R-A03", "BLOCK",
                                     "expect.pool_total_bytes=%s ≠ plan %s"
                                     % (expect.get("pool_total_bytes"), want_bytes)))
        insts = [i for i in (plan.get("instances") or []) if i.get("port")]
        # expect.json 的 p/d_instances 按“对外端点”计（多端口 DP 一个进程有多个端口）
        # 合并部署没有 prefill 角色，验收把 single 当作 P 侧（engines_p = p_nodes or single）
        p_cnt = sum(len(_ports_of(i)) for i in insts if i.get("role") in ("prefill", "single"))
        d_cnt = sum(len(_ports_of(i)) for i in insts if i.get("role") == "decode")
        if "p_instances" in expect and int(expect["p_instances"]) != p_cnt:
            findings.append(_finding("R-A04", "BLOCK", "expect.p_instances=%s ≠ plan %d" % (expect.get("p_instances"), p_cnt)))
        if "d_instances" in expect and int(expect["d_instances"]) != d_cnt:
            findings.append(_finding("R-A04", "BLOCK", "expect.d_instances=%s ≠ plan %d" % (expect.get("d_instances"), d_cnt)))
        active = sum(int(i.get("npus") or 0) for i in insts)
        # mooncake 的 master_active_clients 只统计挂了 segment 的 holder（每台 1 个）；
        # memcache 的 Provider 与 vLLM 客户端口径未统一，按 P/D 卡 + 每台 Provider 计。
        nodes = int((plan.get("platform") or {}).get("nodes") or 0)
        if str(kb.get("mode") or "") == "standalone":
            active = nodes if str(kb.get("type") or "") == "mooncake" else active + nodes
        if expect.get("expected_active_clients") is not None and int(expect["expected_active_clients"]) != active:
            findings.append(_finding("R-A05", "BLOCK",
                                     "expect.expected_active_clients=%s ≠ 后端口径的 client 数=%d"
                                     % (expect.get("expected_active_clients"), active)))

        p_host = str((plan.get("platform") or {}).get("hosts", [""])[0])
        router_port = 8000
        for holder in (plan.get("router"), (kb.get("router") or {})):
            if isinstance(holder, dict) and holder.get("argv") and "--port" in holder["argv"]:
                try:
                    router_port = int(holder["argv"][holder["argv"].index("--port") + 1])
                except (IndexError, ValueError):
                    pass
        if env_text:
            bench_line = next((l for l in env_text.splitlines() if l.startswith("export BENCH_HOST=")), "")
            port_line = next((l for l in env_text.splitlines() if l.startswith("export BENCH_PORT=")), "")
            meta_line = next((l for l in env_text.splitlines() if l.startswith("export META_HOST=")), "")
            bench_host = _literal_ip(bench_line)
            bench_port = _literal_port(port_line)
            meta_host = _literal_ip(meta_line)
            if p_cnt and d_cnt:
                # PD：压测入口必须是 router（P0 + router 端口），不能直连 D
                if bench_host and bench_host != p_host:
                    findings.append(_finding("R-A06", "BLOCK",
                                             "PD 压测入口 host=%s ≠ router 所在 P0=%s" % (bench_host, p_host)))
                if bench_port and bench_port != router_port:
                    findings.append(_finding("R-A06", "BLOCK",
                                             "PD 压测入口 port=%s ≠ router 端口=%s" % (bench_port, router_port)))
            if str(kb.get("type")) == "memcache" and meta_host and meta_host != p_host:
                findings.append(_finding("R-A07", "BLOCK",
                                         "META_HOST=%s ≠ P0=%s" % (meta_host, p_host)))

    kernel_dir = acc / "_acceptance_kernel"
    here = Path(__file__).resolve().parents[1] / "acceptance"
    for name in ("judge.py", "parsers.py", "sanity.py"):
        src = here / name
        dst = kernel_dir / name
        if not dst.is_file():
            findings.append(_finding("R-A08", "BLOCK", "缺少验收内核拷贝：%s" % name))
        elif src.is_file() and _sha(src) != _sha(dst):
            findings.append(_finding("R-A08", "BLOCK", "验收内核与产品不同源：%s" % name))

    return {"ok": not any(f["level"] == "BLOCK" for f in findings),
            "findings": findings, "expect": expect}
