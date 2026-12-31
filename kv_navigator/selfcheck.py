# -*- coding: utf-8 -*-
"""内核全量自检：对知识库全部 recipe 生成 plan 并断言（确定性，无 AI）。

用法：python -m kv_navigator.selfcheck [--out runs/kv_navigator-build-20261224/selfcheck.json]
退出码：0 全过 / 1 有失败。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from . import contract, knowledge_base as kb, planner


def _fake_hosts(n: int) -> List[Dict[str, Any]]:
    return [{"host": f"10.0.{i // 250}.{i % 250 + 1}"} for i in range(n)]


def _raw_for_recipe(r: Any, backend: str) -> Dict[str, Any]:
    """按新输入契约构造 recipe 对应用户输入（weight_path/deploy_mode/pd_nodes 必填，D-06/D-07/D-09 条件必填）。"""
    hosts = [h["host"] for h in _fake_hosts(max(1, len(r.instances)))]
    p_hosts, d_hosts = [], []
    if r.deploy == "pd":
        for inst in r.instances:
            (p_hosts if inst.role == "prefill" else d_hosts).append(hosts[inst.node % len(hosts)])
        p_hosts = list(dict.fromkeys(p_hosts))
        d_hosts = list(dict.fromkeys(d_hosts))
        hosts = p_hosts + d_hosts
    raw: Dict[str, Any] = {
        "server_type": r.series if r.series in contract.HARDWARE else "A3",
        "nodes": [{"host": h} for h in hosts],
        "model": r.model or r.recipe_id.split("/")[-1],
        "weight_path": f"/weights/{r.model or 'model'}",
        "deploy_mode": "pd" if r.deploy == "pd" else "colocated",
        "scene": "coding",
        "backend": backend,
        "bench_host": "192.0.2.30",
    }
    if r.deploy == "pd":
        raw["pd_nodes"] = {"p": p_hosts, "d": d_hosts}
    if r.series in ("A2", "A5"):
        raw["image"] = r.image or "quay.io/ascend/vllm-ascend:v0.34.0rc1"
    if r.series == "A2":
        raw["nic"] = "eth0"
    return raw


def _equivalent(selected: str, r: Any, recipes: List[Any]) -> bool:
    """选中同模型、同系列、同部署形态、同节点数的 recipe 即视为等价。

    节点数（去重后）而不是实例数：脚本型 recipe 按进程展开后一节点多个实例；
    用户加池时同后端的已池化孪生 recipe 优先（P2 匹配策略），视为等价选择。
    """
    if selected == r.recipe_id:
        return True
    for x in recipes:
        if x.recipe_id == selected:
            # 同模型（忽略机构前缀与量化后缀）、同系列、同部署形态、同节点数即等价
            return (kb.norm_model_core(x.model) == kb.norm_model_core(r.model) and x.series == r.series
                    and x.deploy == r.deploy
                    and len({i.node for i in x.instances}) == len({i.node for i in r.instances}))
    return False


def run(out: Path) -> int:
    t0 = time.time()
    recipes = kb.load_recipes()
    rows: List[Dict[str, Any]] = []
    failures = 0
    for r in recipes:
        n = max(1, len(r.instances))
        for backend in ("memcache", "mooncake"):
            raw = _raw_for_recipe(r, backend)
            try:
                plan, errors = planner.build_plan(raw)
            except Exception as exc:  # noqa: BLE001 - 单条异常记录后继续
                rows.append({"recipe": r.recipe_id, "backend": backend, "status": "EXC", "error": f"{type(exc).__name__}: {exc}"})
                failures += 1
                continue
            row: Dict[str, Any] = {"recipe": r.recipe_id, "backend": backend, "nodes": len(raw["nodes"]),
                                   "series": r.series, "errors": errors}
            if errors or not plan:
                row["status"] = "INVALID"
                failures += 1
            else:
                per_node = plan["kv_backend"]["per_node_dram_gib"]
                checks = {
                    "total_ok": plan["kv_backend"]["total_dram_gib"] == per_node * len(raw["nodes"]),
                    "recipe_ok": _equivalent(plan["metadata"]["recipe"]["selected"], r, recipes),
                    "sources_ok": all(v.get("source") in contract.SOURCES
                                      for k, v in plan["metadata"]["resolved"].items() if not k.startswith("_")),
                    "liveness_ok": plan["param_liveness"]["counts"].get("absent", 0) == 0,
                }
                row["checks"] = checks
                row["status"] = "PASS" if all(checks.values()) else "FAIL"
                row["gates"] = {g["level"]: [x["id"] for x in plan["gates"] if x["level"] == g["level"]]
                                for g in plan["gates"]}
                row["gates"] = {lv: sorted({i for i in v}) for lv, v in row["gates"].items()}
                row["selected"] = plan["metadata"]["recipe"]["selected"]
                row["liveness"] = plan["param_liveness"]["counts"]
                if row["status"] == "FAIL":
                    failures += 1
            rows.append(row)
    summary = {
        "recipes": len(recipes), "plans": len(rows), "failures": failures,
        "pass": sum(1 for x in rows if x.get("status") == "PASS"),
        "elapsed_s": round(time.time() - t0, 2),
        "gate_counts": {},
    }
    for x in rows:
        for lv, ids in (x.get("gates") or {}).items():
            for i in ids:
                summary["gate_counts"][f"{lv}:{i}"] = summary["gate_counts"].get(f"{lv}:{i}", 0) + 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    for x in rows:
        if x.get("status") != "PASS":
            print(" ", x.get("status"), x.get("recipe"), x.get("backend"), x.get("errors") or x.get("error") or x.get("checks"))
    print("SELFCHECK_OK" if failures == 0 else "SELFCHECK_FAIL")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kv_navigator.selfcheck")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runs/kv_navigator-build-20261224/selfcheck.json"))
    a = ap.parse_args(argv)
    return run(Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
