# -*- coding: utf-8 -*-
"""ML 规则 v1（30 轮计划 R19）：从 405 标签离线学"每侧拓扑"，留一评测。

做法（刻意保持简单、可解释、可人工审核）：

1. 特征：`generation × deploy × nodes × pool`（全部来自标签向量，离线可算）；
2. 标签：每侧 `(tp, dp_local, pp, pcp)`；
3. 规则：对每个特征组合取**多数拓扑**，支持度 ≥ `--min-support` 才输出；
4. 评测：留一法（预测某条时，把它从该组合的计数里扣掉），报告每侧准确率与整例准确率；
5. 产物：`kv_navigator/rules/ml/topology_v1.yaml`（`reviewed: false`，运行时默认不启用）。

用法：
    python tools/ml_rules.py                 # 学习 + LOO + 写 YAML
    python tools/ml_rules.py --no-write      # 只评测
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.labels import contract as C  # noqa: E402

OUT_YAML = REPO_ROOT / "kv_navigator" / "rules" / "ml" / "topology_v1.yaml"
SIDES = ("p", "d")


def topo_of(vector: Dict[str, Any], side: str) -> Tuple[int, int, int, int]:
    d = vector.get(side) or {}
    return tuple(int(d.get(k) or 0) for k in ("tp", "dp", "pp", "pcp"))


WITH_MODEL = False


def features(vector: Dict[str, Any]) -> Tuple[Any, ...]:
    base = (vector.get("generation"), vector.get("deploy"),
            int(vector.get("nodes") or 0), vector.get("pool"))
    return base + ((vector.get("model"),) if WITH_MODEL else ())


def load_rows() -> List[Dict[str, Any]]:
    root = C.candidate_root()
    rows = []
    for case_dir in C.iter_candidate_dirs():
        rel = case_dir.relative_to(root)
        vector = C.extract_vector(C.read_case(case_dir, rel))
        rows.append({"rel": rel.as_posix(), "vector": vector,
                     "p": topo_of(vector, "p"), "d": topo_of(vector, "d")})
    return rows


def learn(rows: List[Dict[str, Any]], min_support: int) -> Dict[str, Any]:
    """按特征组合统计多数拓扑（只用已知拓扑，0 视为未知不计入投票）。"""
    counts: Dict[Tuple[Any, ...], Dict[str, collections.Counter]] = {}
    for r in rows:
        key = features(r["vector"])
        bucket = counts.setdefault(key, {s: collections.Counter() for s in SIDES})
        for side in SIDES:
            topo = r[side]
            if any(topo):
                bucket[side][topo] += 1
    rules: List[Dict[str, Any]] = []
    for key, bucket in counts.items():
        gen, deploy, nodes, pool = key[:4]
        model = key[4] if len(key) > 4 else None
        for side in SIDES:
            counter = bucket[side]
            if not counter:
                continue
            total = sum(counter.values())
            topo, n = counter.most_common(1)[0]
            if n < min_support:
                continue
            when = {"generation": gen, "deploy": deploy, "nodes": nodes, "pool": pool}
            if model is not None:
                when["model"] = model
            rules.append({
                "id": "ML-TOPO-%03d" % (len(rules) + 1),
                "when": when,
                "side": side,
                "then": {"tp": topo[0], "dp_local": topo[1], "pp": topo[2], "pcp": topo[3]},
                "support": round(total / max(1, len(rows)), 4),
                "confidence": round(n / total, 4),
                "evidence_n": total,
                "reviewed": False,
            })
    return {"rules": rules, "groups": len(counts)}


def loo(rows: List[Dict[str, Any]], min_support: int) -> Dict[str, Any]:
    """留一评测：预测每条时把自己从计数里扣掉。"""
    counts: Dict[Tuple[Any, ...], Dict[str, collections.Counter]] = {}
    for r in rows:
        key = features(r["vector"])
        bucket = counts.setdefault(key, {s: collections.Counter() for s in SIDES})
        for side in SIDES:
            if any(r[side]):
                bucket[side][r[side]] += 1
    hit = {"p": 0, "d": 0}
    total = {"p": 0, "d": 0}
    both = 0
    both_total = 0
    misses: List[Dict[str, Any]] = []
    for r in rows:
        key = features(r["vector"])
        bucket = counts.get(key, {s: collections.Counter() for s in SIDES})
        ok = {}
        for side in SIDES:
            truth = r[side]
            if not any(truth):
                ok[side] = None
                continue
            total[side] += 1
            counter = bucket[side].copy()
            counter[truth] -= 1
            if counter[truth] <= 0:
                del counter[truth]
            if not counter:
                ok[side] = False
                continue
            topo, n = counter.most_common(1)[0]
            if n < min_support:
                ok[side] = False
                continue
            ok[side] = topo == truth
            if ok[side]:
                hit[side] += 1
            elif len(misses) < 12:
                misses.append({"rel": r["rel"], "side": side, "truth": truth, "pred": topo})
        if ok.get("p") is not None and ok.get("d") is not None:
            both_total += 1
            if ok["p"] and ok["d"]:
                both += 1
    return {
        "side_accuracy": {s: (round(hit[s] / total[s], 4) if total[s] else None) for s in SIDES},
        "side_samples": total,
        "both_sides_accuracy": round(both / both_total, 4) if both_total else None,
        "both_sides_samples": both_total,
        "misses": misses,
    }


def write_yaml(payload: Dict[str, Any]) -> None:
    try:
        import yaml
    except ImportError:  # pragma: no cover
        OUT_YAML.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8", newline="\n")
        return
    OUT_YAML.parent.mkdir(parents=True, exist_ok=True)
    OUT_YAML.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
                        encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ML 规则 v1：学习每侧拓扑 + 留一评测")
    ap.add_argument("--min-support", type=int, default=3)
    ap.add_argument("--with-model", action="store_true", help="特征里加入模型（更具体，组更小）")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "ml_rules"))
    a = ap.parse_args(argv)
    global WITH_MODEL
    WITH_MODEL = bool(a.with_model)
    t0 = time.time()
    rows = load_rows()
    learned = learn(rows, a.min_support)
    ev = loo(rows, a.min_support)
    payload = {
        "schema": "kv_ml_rules/v1",
        "version": "topology_v1",
        "reviewed": False,
        "features": ["generation", "deploy", "nodes", "pool"] + (["model"] if WITH_MODEL else []),
        "target": "per-side topology (tp, dp_local, pp, pcp)",
        "min_support": a.min_support,
        "labels": len(rows),
        "groups": learned["groups"],
        "rules": learned["rules"],
    }
    summary = {"labels": len(rows), "groups": learned["groups"], "rules": len(learned["rules"]),
               "loo": ev, "elapsed_s": round(time.time() - t0, 1), "reviewed": False}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"summary": summary}, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    if not a.no_write:
        write_yaml(payload)
    print(json.dumps({"rules": summary["rules"], "groups": summary["groups"],
                      "side_accuracy": ev["side_accuracy"],
                      "both_sides_accuracy": ev["both_sides_accuracy"]}, ensure_ascii=False, indent=1))
    print("out:", out)
    print("ML_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
