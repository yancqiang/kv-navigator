# -*- coding: utf-8 -*-
"""命令行入口：kv_navigator plan | gen | selftest | serve。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from . import __version__, contract, kernel, planner


def _read_input(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def cmd_plan(args: argparse.Namespace) -> int:
    raw = _read_input(Path(args.input))
    if getattr(args, "tier", None):
        raw["capability_tier"] = args.tier
    plan, errors = kernel.generate(raw)
    if errors or not plan:
        print("PLAN_INVALID")
        for e in errors or ["plan 为空"]:
            print("  -", e)
        return 2
    out = Path(args.out)
    if args.json:
        _write(out, contract.dump_json(plan) + "\n")
    else:
        _write(out, planner.plan_to_yaml(plan))
    print("PLAN_OK", contract.plan_summary(plan))
    blockers = [g for g in plan["gates"] if g["level"] == "BLOCK"]
    for g in plan["gates"]:
        if g["level"] in ("BLOCK", "RISK"):
            print(f"  [{g['level']}] {g['id']}: {g['msg']}")
    # 规则内核审计（只报告，不改 plan；等全量 recipe 验证后再提升为拦截）
    audit = kernel.audit_plan(plan)
    for f in audit.get("plan_findings") or []:
        print(f"  [AUDIT:{f['rule']}] {f['msg']}")
    existing = {g.get("id") for g in plan["gates"]}
    for g in audit.get("fresh") or []:
        if g.get("level") == "BLOCK" and g.get("id") not in existing:
            print(f"  [AUDIT:{g.get('id')}] {g.get('msg')}")
    print(f"  plan: {out}")
    return 20 if blockers else 0


def cmd_gen(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan)
    text = plan_path.read_text(encoding="utf-8")
    if plan_path.suffix.lower() == ".json":
        plan = json.loads(text)
    else:
        import yaml
        plan = yaml.safe_load(text)
    blockers = [g for g in plan.get("gates", []) if g.get("level") == "BLOCK"]
    if blockers and not args.force:
        print("GEN_BLOCKED")
        for g in blockers:
            print(f"  [BLOCK] {g['id']}: {g['msg']}")
        return 20
    out = Path(args.out)
    files: List[str] = []
    from .render.deploy import render_deploy_bundle
    no_ts = bool(getattr(args, "no_timestamp", False))
    files += render_deploy_bundle(plan, out, no_timestamp=no_ts)
    from .environment_check.spec import EnvCheckSpec
    from .environment_check.render import render_envcheck_bundle
    files += render_envcheck_bundle(EnvCheckSpec.from_plan(plan), out)
    from .acceptance.render import render_accept_bundle
    files += render_accept_bundle(_accept_ctx(plan), out)
    # 审计的是 02_deploy（static_gate 的 _deploy_root 在根 manifest 不存在时才选它）；
    # 重跑同一目录时先移除旧根 manifest，避免把上一次的清单当成待审计对象。
    (out / "manifest.json").unlink(missing_ok=True)
    report = kernel.audit_bundle(out, plan)
    root = out.resolve()
    norm = []
    for f in files:
        try:
            norm.append(Path(f).resolve().relative_to(root).as_posix())
        except ValueError:
            norm.append(str(f))
    # 不写绝对路径：同一 plan 在不同目录生成时 manifest 必须逐字节一致（CI 快照对拍）
    import hashlib
    manifest = {"plan": plan_path.name,
                "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                "tool_version": __version__, "files": sorted(set(norm)),
                "static_gate": report}
    if not no_ts:
        manifest["generated_at"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    _write(out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("GEN_OK" if report["ok"] else "GEN_STATIC_FAIL", f"files={len(files)}", f"out={out}")
    for f in report.get("failures", [])[:20]:
        print("  -", f)
    return 0 if report["ok"] else 10


def _inst_ports(inst: Dict[str, Any]) -> List[int]:
    """一个实例实际暴露的 HTTP 端口：多端口模式按 dp_local 展开。"""
    argv = inst.get("argv") or []
    port = int(inst.get("port") or 8000)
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
                n = int(argv[argv.index("--data-parallel-size-local") + 1])
            except (IndexError, ValueError):
                n = 1
    return [port + k for k in range(max(1, n))]


def _accept_ctx(plan: Dict[str, Any]) -> Dict[str, Any]:
    """把 plan 转成验收模块的 ctx（kv_navigator.acceptance.render.normalise_ctx 的输入契约）。

    nodes[] 只列跑 vLLM 的节点（role=P/D/single，必须有 port）；只贡献容量的节点不在此列，
    但其容量已计入 pool.total_gib。多端口实例的 ports[] 展开到全部监听端口。
    """
    kv = plan["kv_backend"]
    pol = __import__("kv_navigator.knowledge_base", fromlist=["load_policy"]).load_policy()["backends"][kv["type"]]
    hosts = plan["platform"]["hosts"]
    role_map = {"prefill": "P", "decode": "D", "single": "single"}
    by_host: Dict[str, Dict[str, Any]] = {}
    pre_hosts: List[str] = []
    for inst in plan["instances"]:
        if inst.get("role") == "capacity-only" or not inst.get("port"):
            continue
        if inst.get("role") == "prefill" and inst["host"] not in pre_hosts:
            pre_hosts.append(inst["host"])
        h = by_host.setdefault(inst["host"], {"role": role_map[inst["role"]], "port": inst["port"],
                                              "ports": [], "npus": 0})
        h["ports"] = sorted(set(h["ports"]) | set(_inst_ports(inst)))
        h["npus"] += int(inst.get("npus") or 0)
    nodes = []
    for i, host in enumerate(hosts):
        if host in by_host:
            nodes.append({"name": f"N{i}", "host": host, **by_host[host]})
    p0 = hosts[0]
    router = None
    if plan["platform"].get("shape") == "pd":
        rport = 8000
        for holder in (plan.get("router"), (plan.get("kv_backend") or {}).get("router")):
            if isinstance(holder, dict) and holder.get("argv"):
                argv = holder["argv"]
                if "--port" in argv:
                    try:
                        rport = int(argv[argv.index("--port") + 1])
                    except (IndexError, ValueError):
                        pass
        router = {"host": p0, "port": rport}
    # 主备需要 2 台 Prefill；只有 1 台时渲染器退化为单 master，验收也只能采这一台
    master_hosts = pre_hosts[:2] if (kv.get("master_ha") and len(pre_hosts) >= 2) else (pre_hosts[:1] or hosts[:1])
    master = ({"hosts": master_hosts, "rpc_port": pol["ports"].get("master_rpc", 50099),
               "metrics_port": pol["ports"].get("master_metrics", 9003)} if kv["type"] == "mooncake" else None)
    meta = ({"host": p0, "port": pol["ports"]["meta"], "metrics_port": pol["ports"]["metrics"]}
            if kv["type"] == "memcache" else None)
    # 压测容器默认用 P0 的部署容器：验收脚本在容器内跑 vllm bench（宿主机通常没装 vllm）
    import re as _re
    cluster = str(plan["cluster"]["name"])
    san = _re.sub(r"[^0-9a-zA-Z]+", "_", cluster).strip("_").lower()[:40] or "kv_navigator"
    container = ""
    for i, node in enumerate(kv.get("nodes") or []):
        if str(node.get("host") or "") == p0:
            container = "kv_navigator_%s_%s" % (san, node.get("name") or ("N%d" % i))
            break
    if not container:
        container = "kv_navigator_%s_N0" % san
    return {
        "cluster": plan["cluster"]["name"], "backend": kv["type"], "mode": kv["mode"], "level": kv["level"],
        "nodes": nodes, "router": router, "container": container,
        "instances": [{k: inst[k] for k in ("name", "role", "host", "port")} for inst in plan["instances"] if inst.get("port")],
        "pool": {"per_node_dram_gib": kv["per_node_dram_gib"], "total_gib": kv["total_dram_gib"],
                 "per_node_ssd_gib": kv.get("per_node_ssd_gib", 0), "master": master, "meta": meta,
                 "master_ha": kv.get("master_ha", False)},
        "expected_segments": plan["platform"]["nodes"],
        "workload": _accept_workload(plan), "sla": plan["acceptance"]["sla"],
        "tier": plan["acceptance"].get("tier", "standard"), "model": plan["model"]["name"],
    }


def _accept_workload(plan: Dict[str, Any]) -> Dict[str, Any]:
    """场景画像 → 验收压测参数（kv_navigator.acceptance.render 的 workload 契约）。"""
    w = plan.get("workload") or {}
    p90 = int(w.get("input_len_p90") or 4096)
    mx = int(w.get("input_len_max") or p90)
    served = ""
    tokenizer = str((plan.get("model") or {}).get("weight_path") or "").strip()
    for inst in plan.get("instances", []):
        argv = inst.get("argv") or []
        if not tokenizer and len(argv) >= 3 and argv[:2] == ["vllm", "serve"]:
            # 权重目录是 serve 的第一个位置参数；vllm bench 的空 --tokenizer 会按模型名去
            # HuggingFace 解析并报 "Repo id ... ''"；已在真机复现。
            tokenizer = str(argv[2]).strip()
        if "--served-model-name" in argv:
            i = argv.index("--served-model-name")
            if i + 1 < len(argv):
                served = argv[i + 1]
                break
    prefix_len, suffix_len = p90, max(0, mx - p90)
    output_len = int(w.get("output_len_p90") or 512)
    # Q4-07：压测请求长度不得超出 --max-model-len（超了会被引擎拒绝）→ 按上限截断
    mml = int(w.get("max_model_len") or 0)
    if mml:
        output_len = min(output_len, max(1, mml // 2))
        budget = mml - output_len
        if prefix_len + suffix_len > budget:
            suffix_len = max(0, budget - prefix_len)
        if prefix_len > budget:
            prefix_len, suffix_len = budget, 0
    return {
        "prefix_len": prefix_len,
        "suffix_len": suffix_len,
        "output_len": output_len,
        "max_concurrency": int(w.get("concurrency_peak") or 8),
        "num_prompts": 500,
        "num_prefixes": 100,
        "model": served or plan["model"]["name"],
        "served_model_name": served or plan["model"]["name"],
        # vllm bench 的 tokenizer：空值会按模型名解析并失败；优先用权重目录
        "tokenizer": tokenizer,
        "scene": w.get("scene"),
        # 压测机 IP（D-06 特定条件下必填）：生成验收脚本时必填；缺值时 accept 侧回退 P0
        "host": str((plan.get("acceptance") or {}).get("bench_host") or ""),
    }


def _role(plan: Dict[str, Any], host: str) -> str:
    roles = {i["role"] for i in plan["instances"] if i["host"] == host}
    for r in ("prefill", "decode", "single"):
        if r in roles:
            return r
    return "capacity-only"


def cmd_selftest(args: argparse.Namespace) -> int:
    ok = True
    total = 0
    root = Path(__file__).resolve().parents[1]
    import unittest
    for pkg in ("contract", "planner", "render", "envcheck", "accept", "tests"):
        d = root / "kv_navigator" / pkg
        if not d.is_dir():
            continue
        # 测试在 <pkg>/tests/ 下（或直接在 <pkg>/ 下）；两个位置都没有就跳过该包
        if not (any((d / "tests").glob("test_*.py")) if (d / "tests").is_dir() else False) \
                and not any(d.glob("test_*.py")):
            continue
        suite = unittest.defaultTestLoader.discover(str(d), pattern="test_*.py", top_level_dir=str(root))
        res = unittest.TextTestRunner(verbosity=1).run(suite)
        total += res.testsRun
        ok = ok and res.wasSuccessful()
    print(f"SELFTEST_{'OK' if ok else 'FAIL'} tests={total}")
    return 0 if ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    from .ui.server import serve
    serve(port=args.port, open_browser=not args.no_open)
    return 0


def main(argv=None) -> int:
    os.environ.setdefault("PYTHONUTF8", "1")
    ap = argparse.ArgumentParser(prog="kv-navigator", description=f"KV Navigator {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="输入 → plan.yaml")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="plan.yaml")
    p.add_argument("--json", action="store_true")
    p.add_argument("--tier", choices=["high", "standard", "low"],
                   help="能力档：standard 保持模板原值；high/low 应用偏好规则")
    p.set_defaults(fn=cmd_plan)
    g = sub.add_parser("gen", help="plan → 三件套")
    g.add_argument("--plan", required=True)
    g.add_argument("--out", default="bundle")
    g.add_argument("--force", action="store_true", help="有 BLOCK 门禁也生成（仅供排查）")
    g.add_argument("--no-timestamp", action="store_true", help="manifest 不写生成时间（CI 逐字节对拍用）")
    g.set_defaults(fn=cmd_gen)
    s = sub.add_parser("selftest", help="内置自检")
    s.set_defaults(fn=cmd_selftest)
    v = sub.add_parser("serve", help="本地界面（127.0.0.1）")
    v.add_argument("--port", type=int, default=18765)
    v.add_argument("--no-open", action="store_true")
    v.set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
