# -*- coding: utf-8 -*-
"""标签 harness（30 轮计划 R3）：405 候选 → 参数向量 → plan → 语义对拍。

口径：
- 输入只来自标签向量（等价于"用户按 recipes 填了参数"），默认不传 recipe_id，
  走自由参数/模板选型路径；`--with-recipe-id` 走"点选官方配置"路径。
- 判定三态：
  - `exact`：形态/台数/P-D 拓扑/后端/层级/镜像 与标签向量全等（L2 语义一致）；
  - `near` ：形态/台数/拓扑/后端一致，仅镜像 tag 或层级等允许差异不同（L1/L2 允许集）；
  - `fail` ：拓扑/形态/台数/后端不一致。
- 输出 `runs/labels_<ts>/{report.json,report.md}`；退出码 0 表示 fail=0。

用法：
    python tools/label_harness.py --labels-only
    python tools/label_harness.py --limit 20 --jobs 4
    python tools/label_harness.py --jobs 6 --with-recipe-id
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.labels import contract as C  # noqa: E402

STATUSES = ("exact", "near", "fail", "error")


# ---------------------------------------------------------------------------
# 向量 → 输入
# ---------------------------------------------------------------------------
def _hosts(n: int, start: int) -> List[str]:
    return ["192.0.2.%d" % (start + i) for i in range(max(0, n))]


def input_of(vector: Dict[str, Any], with_recipe_id: bool = False) -> Dict[str, Any]:
    gen = vector.get("generation") or "A3"
    deploy = vector.get("deploy") or "colocated"
    np_ = int(vector.get("nodes_p") or 0)
    nd = int(vector.get("nodes_d") or 0)
    total = int(vector.get("nodes") or 0) or (np_ + nd)
    if deploy == "pd" and np_ and nd:
        hosts = _hosts(np_, 10) + _hosts(nd, 10 + np_)
        pd_nodes = {"p": _hosts(np_, 10), "d": _hosts(nd, 10 + np_)}
    else:
        hosts = _hosts(max(1, total), 10)
        pd_nodes = None
    image = str(vector.get("image") or "")
    raw: Dict[str, Any] = {
        "server_type": gen,
        "nodes": hosts,
        "model": vector.get("model") or "",
        "weight_path": str(vector.get("model_path") or ("/models/%s" % (vector.get("model") or "model"))),
        "deploy_mode": deploy,
        "scene": "coding",
        "backend": vector.get("pool") or "memcache",
        "level": int(vector.get("level") or 2),
        "nic": vector.get("iface") or ("eth1" if gen == "A2" else "enp162s0f0"),
        "image": image or "quay.io/ascend/vllm-ascend:v0.34.0rc1",
        "bench_host": hosts[0] if hosts else "192.0.2.10",
        "cards_per_node": 8,
    }
    if pd_nodes:
        raw["pd_nodes"] = pd_nodes
    if int(vector.get("level") or 2) == 3:
        raw["ssd"] = {"disks_per_server": 2, "capacity_tb_each": 3.84,
                      "path_p": "/data3/kvpool_p", "path_d": "/data3/kvpool_d"}
    if with_recipe_id:
        # 候选是"基线 recipe × 池后端"的变体，名字带 _memcache/_mooncake 后缀，
        # 不在知识库里；精确模式要点选的是派生来源 base recipe（_delta.derived_from）
        base = vector.get("base_recipe")
        if base:
            raw["recipe_id"] = base
    return raw


# ---------------------------------------------------------------------------
# plan → 可比较向量
# ---------------------------------------------------------------------------
def plan_view(plan: Dict[str, Any]) -> Dict[str, Any]:
    roles: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for inst in plan.get("instances") or []:
        roles[str(inst.get("role"))].append(inst)

    def topo(*names: str):
        """每侧**每台**拓扑：tp/pp/pcp 取实例值；dp 按"总 dp ÷ 本侧台数"折算。

        标签侧（preset）的 dp 是每节点份数；planner 在外部 LB 下会按 rank 展开成多个
        进程（每个 dp=1），直接逐实例比会把 16 份误判成 1 份。
        """
        insts = [i for n in names for i in roles.get(n, [])]
        if not insts:
            return None
        tps = {int((i.get("topology") or {}).get("tp") or 1) for i in insts}
        pps = {int((i.get("topology") or {}).get("pp") or 1) for i in insts}
        pcps = {int((i.get("topology") or {}).get("pcp") or 1) for i in insts}
        if len(tps) > 1 or len(pps) > 1 or len(pcps) > 1:
            return "MIXED"
        nodes = len({i.get("node") for i in insts}) or 1
        if any(i.get("dp_mode") == "external_lb" for i in insts):
            # 外部 LB：一个进程就是一个 dp rank，每台份数 = 进程数 ÷ 台数
            dp_per_node = max(1, len(insts) // nodes)
        else:
            dp_total = sum(int((i.get("topology") or {}).get("dp") or 1) for i in insts)
            dp_per_node = max(1, dp_total // nodes)
        return (tps.pop(), dp_per_node, pps.pop(), pcps.pop())

    kv = plan.get("kv_backend") or {}
    shape = (plan.get("platform") or {}).get("shape")
    return {
        "deploy": "pd" if shape == "pd" else "colocated",
        "nodes": int((plan.get("platform") or {}).get("nodes") or 0),
        "p": topo("prefill", "single"),
        "d": topo("decode"),
        "backend": kv.get("type"),
        "level": int(kv.get("level") or 0),
        "total_dram": int(kv.get("total_dram_gib") or 0),
        "image": (plan.get("model") or {}).get("inference_image") or "",
        "recipe": ((plan.get("metadata") or {}).get("recipe") or {}).get("selected"),
    }


def label_view(vector: Dict[str, Any]) -> Dict[str, Any]:
    def tup(side: str):
        d = vector.get(side) or {}
        vals = tuple(int(d.get(k) or 0) for k in ("tp", "dp", "pp", "pcp"))
        return vals if any(vals) else None

    return {
        "deploy": vector.get("deploy"),
        "nodes": int(vector.get("nodes") or 0),
        "p": tup("p"),
        "d": tup("d"),
        "backend": vector.get("pool"),
        "level": int(vector.get("level") or 0),
        "image": str(vector.get("image") or ""),
    }


def _topo_match(plan_t, label_t) -> bool:
    """标签侧 None / 0 表示"preset/脚本未给出"，按未知处理（通配）。

    - 标签未知（None 或全 0）：不判失败，但也不冒充"已验证"（报告里单列 unknown）；
    - 标签有值：逐位比较，0 位视为未知。
    """
    if label_t is None or not any(label_t):
        return True
    if plan_t is None or plan_t == "MIXED":
        return False
    return all((not lv) or pv == lv for pv, lv in zip(plan_t, label_t))


def classify_result(plan_v: Dict[str, Any], label_v: Dict[str, Any]) -> Tuple[str, List[str]]:
    diffs: List[str] = []
    if plan_v["deploy"] != label_v["deploy"]:
        diffs.append("deploy")
    if label_v["nodes"] and plan_v["nodes"] != label_v["nodes"]:
        diffs.append("nodes")
    if plan_v["backend"] != label_v["backend"]:
        diffs.append("backend")
    if not _topo_match(plan_v["p"], label_v["p"]):
        diffs.append("p_topo")
    if not _topo_match(plan_v["d"], label_v["d"]):
        diffs.append("d_topo")
    if diffs:
        return "fail", diffs
    soft: List[str] = []
    if label_v["image"] and plan_v["image"] != label_v["image"]:
        soft.append("image")
    if label_v["level"] and plan_v["level"] != label_v["level"]:
        soft.append("level")
    if soft:
        return "near", soft
    return "exact", []


# ---------------------------------------------------------------------------
# 单例执行（可并行）
# ---------------------------------------------------------------------------
_INDEX = None
_RECIPE_MODEL: Dict[str, str] = {}


def _recipe_model(recipe_id: str) -> str:
    """recipe 的 canonical model（目录名常是别名，直接当输入会被硬校验拒绝）。"""
    if not _RECIPE_MODEL:
        try:
            from kv_navigator import knowledge_base as kb
            _RECIPE_MODEL.update({r.recipe_id: r.model for r in kb.load_recipes()})
        except Exception:  # noqa: BLE001
            pass
    return _RECIPE_MODEL.get(recipe_id, "")


def _index():
    """进程内缓存标签索引（最近标签检索用）。"""
    global _INDEX
    if _INDEX is None:
        from kv_navigator.labels import match as M
        _INDEX = M.LabelIndex()
    return _INDEX


def run_one(task: Dict[str, Any]) -> Dict[str, Any]:
    rel = task["rel"]
    out: Dict[str, Any] = {"rel": rel, "generation": task["generation"], "status": "error", "diffs": []}
    try:
        from kv_navigator import kernel
        case = C.read_case(Path(task["case_dir"]), Path(rel))
        vector = C.extract_vector(case)
        vector["base_recipe"] = C.base_recipe_of(Path(task["case_dir"]))
        if task.get("model"):
            # 点选官方配置时，模型以 recipe 的 canonical model 为准（目录名是别名）
            vector["model"] = task["model"]
        use_recipe = task["with_recipe_id"]
        if task.get("auto_nearest"):
            # 留一法：排除自身标签，按距离找最近标签，够近才借用它的基线 recipe
            from kv_navigator.labels import match as M
            idx = _index()
            probe = dict(vector)
            probe.pop("base_recipe", None)
            nearest = [x for x in idx.nearest(probe, top_k=3)
                       if x["label_id"].split(":", 1)[-1] != rel]
            best = nearest[0] if nearest else None
            out["nearest"] = {"label_id": best["label_id"], "distance": best["distance"]} if best else None
            if best and best["distance"] <= M.NEAR_THRESHOLD:
                base = C.base_recipe_of(C.candidate_root() / best["label_id"].split(":", 1)[-1])
                if base:
                    vector["base_recipe"] = base
                    vector["model"] = _recipe_model(base) or best["vector"].get("model") or vector["model"]
                    use_recipe = True
                    out["borrowed_from"] = best["label_id"]
        raw = input_of(vector, with_recipe_id=use_recipe)
        plan, errors = kernel.generate(raw)
        if not plan:
            out["status"] = "error"
            out["diffs"] = ["plan:" + "; ".join(errors[:2])]
            return out
        pv = plan_view(plan)
        lv = label_view(vector)
        status, diffs = classify_result(pv, lv)
        unknown = [s for s in ("p", "d") if lv.get(s) is None or not any(lv.get(s) or ())]
        out.update({"status": status, "diffs": diffs, "vector_hash": C.vector_hash(vector),
                    "unknown": unknown,
                    "plan": pv, "label": lv,
                    "gates": {lvl: sum(1 for g in plan.get("gates", []) if g.get("level") == lvl)
                              for lvl in ("BLOCK", "RISK")}})
    except Exception as exc:  # noqa: BLE001 - 单例失败不拖垮全量
        out["status"] = "error"
        out["diffs"] = [repr(exc)]
        out["trace"] = traceback.format_exc(limit=3)
    return out


def _worker(task: Dict[str, Any]) -> Dict[str, Any]:
    return run_one(task)


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_status = collections.Counter(r["status"] for r in rows)
    by_gen: Dict[str, Dict[str, int]] = {}
    for r in rows:
        g = by_gen.setdefault(r["generation"] or "?", {s: 0 for s in STATUSES})
        g[r["status"]] = g.get(r["status"], 0) + 1
    reasons = collections.Counter()
    for r in rows:
        for d in r.get("diffs") or []:
            reasons[d.split(":")[0]] += 1
    total = len(rows) or 1
    unknown = sum(1 for r in rows if r.get("unknown"))
    verified = sum(1 for r in rows if r["status"] == "exact" and not r.get("unknown"))
    return {
        "total": len(rows),
        "unknown_topology": unknown,
        "verified_exact": verified,
        "verified_exact_rate": round(verified / total, 4),
        "by_status": {s: by_status.get(s, 0) for s in STATUSES},
        "exact_rate": round(by_status.get("exact", 0) / total, 4),
        "exact_near_rate": round((by_status.get("exact", 0) + by_status.get("near", 0)) / total, 4),
        "by_generation": by_gen,
        "top_reasons": reasons.most_common(15),
    }


def write_report(out_dir: Path, rows: List[Dict[str, Any]], summary: Dict[str, Any], meta: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    lines = ["# 标签 harness 报告", "",
             "- 用例数：%d" % summary["total"],
             "- exact：%d（%.1f%%）｜ near：%d ｜ fail：%d ｜ error：%d" % (
                 summary["by_status"]["exact"], summary["exact_rate"] * 100,
                 summary["by_status"]["near"], summary["by_status"]["fail"], summary["by_status"]["error"]),
             "- exact+near：%.1f%%" % (summary["exact_near_rate"] * 100),
             "- 模式：%s" % meta.get("mode"), "",
             "## 分代次", "", "| 代次 | exact | near | fail | error |", "|---|---|---|---|---|"]
    for g in sorted(summary["by_generation"]):
        v = summary["by_generation"][g]
        lines.append("| %s | %d | %d | %d | %d |" % (g, v.get("exact", 0), v.get("near", 0),
                                                     v.get("fail", 0), v.get("error", 0)))
    lines += ["", "## 主要差异", "", "| 差异 | 次数 |", "|---|---|"]
    lines += ["| %s | %d |" % (k, n) for k, n in summary["top_reasons"]]
    fails = [r for r in rows if r["status"] in ("fail", "error")][:40]
    if fails:
        lines += ["", "## 失败样例（前 40）", "", "| 用例 | 状态 | 差异 |", "|---|---|---|"]
        for r in fails:
            lines.append("| %s | %s | %s |" % (r["rel"], r["status"], ", ".join(r.get("diffs") or [])[:160]))
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="标签 harness：405 候选 → 向量 → plan → 对拍")
    ap.add_argument("--labels-only", action="store_true", help="只统计标签（不跑 plan）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--with-recipe-id", action="store_true")
    ap.add_argument("--auto-nearest", action="store_true",
                    help="自由参数模式 + 留一最近标签：够近就借用其基线 recipe（R17）")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    t0 = time.time()
    dirs = C.iter_candidate_dirs()
    if a.limit:
        dirs = dirs[: a.limit]
    base = C.candidate_root()
    recipe_model: Dict[str, str] = {}
    if a.with_recipe_id:
        try:
            from kv_navigator import knowledge_base as kb
            recipe_model = {r.recipe_id: r.model for r in kb.load_recipes()}
        except Exception:  # noqa: BLE001 - 缺知识库时退化为目录名
            recipe_model = {}
    tasks = []
    for d in dirs:
        rel = d.relative_to(base)
        ident = C.classify(rel)
        task = {"case_dir": str(d), "rel": rel.as_posix(),
                "generation": ident["generation"], "with_recipe_id": a.with_recipe_id,
                "auto_nearest": a.auto_nearest}
        if a.with_recipe_id:
            task["model"] = recipe_model.get(C.base_recipe_of(d), "")
        tasks.append(task)
    print("labels:", len(tasks))

    if a.labels_only:
        vecs = collections.Counter()
        empty = collections.Counter()
        for t in tasks:
            case = C.read_case(Path(t["case_dir"]), Path(t["rel"]))
            v = C.extract_vector(case)
            vecs[C.vector_hash(v)] += 1
            for f in ("generation", "model", "recipe", "pool", "nodes", "image"):
                if not v.get(f):
                    empty[f] += 1
        print(json.dumps({"total": len(tasks), "unique_vectors": len(vecs),
                          "dup_vectors": sum(1 for n in vecs.values() if n > 1),
                          "empty_fields": dict(empty)}, ensure_ascii=False))
        print("LABELS_OK")
        return 0

    out_dir = Path(a.out) if a.out else REPO_ROOT / "runs" / ("labels_" + time.strftime("%Y%m%d_%H%M%S"))
    rows: List[Dict[str, Any]] = []
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = {ex.submit(_worker, t): t for t in tasks}
            done = 0
            for fut in as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 25 == 0:
                    print("  progress %d/%d  %.0fs" % (done, len(tasks), time.time() - t0), flush=True)
    else:
        for i, t in enumerate(tasks):
            rows.append(run_one(t))
            if (i + 1) % 25 == 0:
                print("  progress %d/%d  %.0fs" % (i + 1, len(tasks), time.time() - t0), flush=True)

    rows.sort(key=lambda r: r["rel"])
    summary = summarize(rows)
    meta = {"mode": "guided(recipe_id)" if a.with_recipe_id else "free(params)",
            "limit": a.limit, "jobs": a.jobs, "elapsed_s": round(time.time() - t0, 1)}
    write_report(out_dir, rows, summary, meta)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("out:", out_dir)
    print("HARNESS_OK" if summary["by_status"]["fail"] == 0 and summary["by_status"]["error"] == 0 else "HARNESS_FAIL")
    return 0 if summary["by_status"]["fail"] == 0 and summary["by_status"]["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
