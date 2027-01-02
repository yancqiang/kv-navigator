# -*- coding: utf-8 -*-
"""构建标签索引（30 轮计划 R8）：gold / silver / stale + 新鲜度。

产物：`ci/07_标签/label_index.json`（只读标签的派生物，不改 03/04）。

口径：
- `gold`  = `ci/04_验收/A3_recipes_accept` 的 18 个用例（含 `_verified/verified.json`）；
- `silver`= `ci/03_候选` 的 405 个用例；
- `stale` = silver 里"候选 preset 的上游 revision ≠ 当前基线 recipe revision"的用例；
- 新鲜度另记生成器 vintage 标记（TODO 兜底块 / router source 注入），用于识别语料版本混杂。

用法：
    python tools/build_label_index.py            # 写 ci/07_标签/label_index.json
    python tools/build_label_index.py --check     # 只校验索引与磁盘是否一致
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.labels import contract as C  # noqa: E402

SCHEMA = "kv_label_index/v1"
OUT = REPO_ROOT / "ci" / "07_标签" / "label_index.json"


def _compact(vector: Dict[str, Any]) -> Dict[str, Any]:
    return {k: vector.get(k) for k in
            ("generation", "model", "recipe", "pool", "deploy", "level", "nodes",
             "nodes_p", "nodes_d", "image", "connector", "p", "d")}


def build() -> Dict[str, Any]:
    root = C.candidate_root()
    labels: List[Dict[str, Any]] = []
    for case_dir in C.iter_candidate_dirs():
        rel = case_dir.relative_to(root)
        case = C.read_case(case_dir, rel)
        vector = C.extract_vector(case)
        fresh = C.freshness(case_dir)
        grade = "stale" if fresh["state"] == "stale" else "silver"
        labels.append({
            "label_id": f"{grade}:{rel.as_posix()}",
            "grade": grade,
            "path": rel.as_posix(),
            "identity": case["identity"],
            "vector_hash": C.vector_hash(vector),
            "vector": _compact(vector),
            "tree_sha256": C.tree_digest(case_dir),
            "freshness": fresh,
        })
    gold: List[Dict[str, Any]] = []
    acc_root = C.acceptance_root()
    for case_dir in C.iter_acceptance_dirs():
        rel = case_dir.relative_to(acc_root)
        verified = C.load_verified(acc_root / "_verified" / rel)
        case = C.read_case(case_dir, rel)
        vector = C.extract_vector(case)
        gold.append({
            "label_id": f"gold:{rel.as_posix()}",
            "grade": "gold",
            "path": rel.as_posix(),
            "vector_hash": C.vector_hash(vector),
            "tree_sha256": C.tree_digest(case_dir),
            "verified": {k: verified.get(k) for k in ("status", "content_hash", "stale")},
        })
    by_hash = collections.Counter(x["vector_hash"] for x in labels)
    conflicts = [h for h, n in by_hash.items() if n > 1]
    fresh_states = collections.Counter(x["freshness"]["state"] for x in labels)
    markers = collections.Counter()
    for x in labels:
        for k, v in x["freshness"]["markers"].items():
            if v:
                markers[k] += 1
    index = {
        "schema": SCHEMA,
        "baseline_id": "baseline-20270103",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "counts": {
            "silver": sum(1 for x in labels if x["grade"] == "silver"),
            "stale": sum(1 for x in labels if x["grade"] == "stale"),
            "gold": len(gold),
            "total": len(labels),
        },
        "freshness": dict(fresh_states),
        "vintage_markers": dict(markers),
        "vector_conflicts": conflicts,
        "by_generation": dict(collections.Counter(x["identity"]["generation"] for x in labels)),
        "by_pool": dict(collections.Counter(x["identity"]["pool"] for x in labels)),
        "by_deploy": dict(collections.Counter(x["identity"]["deploy"] for x in labels)),
        "labels": sorted(labels, key=lambda x: x["path"]),
        "gold": sorted(gold, key=lambda x: x["path"]),
    }
    index["digest"] = hashlib.sha256(
        json.dumps({k: index[k] for k in ("counts", "freshness", "vintage_markers", "by_generation",
                                          "by_pool", "by_deploy", "vector_conflicts")},
                   ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建标签索引 gold/silver/stale")
    ap.add_argument("--check", action="store_true", help="只校验索引与磁盘是否一致")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    index = build()
    if a.check:
        if not out.is_file():
            print("INDEX_MISSING", out)
            return 2
        old = json.loads(out.read_text(encoding="utf-8"))
        diffs = [k for k in ("counts", "freshness", "vintage_markers", "by_generation",
                             "by_pool", "by_deploy", "vector_conflicts", "digest")
                 if old.get(k) != index.get(k)]
        if diffs:
            print("INDEX_STALE", ",".join(diffs))
            for k in diffs:
                print("  -", k, "old=", json.dumps(old.get(k), ensure_ascii=False)[:120],
                      "new=", json.dumps(index.get(k), ensure_ascii=False)[:120])
            return 1
        print("INDEX_OK", json.dumps(index["counts"], ensure_ascii=False))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("INDEX_BUILT", json.dumps(index["counts"], ensure_ascii=False),
          "freshness=", json.dumps(index["freshness"], ensure_ascii=False),
          "vintage=", json.dumps(index["vintage_markers"], ensure_ascii=False),
          "conflicts=", len(index["vector_conflicts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
