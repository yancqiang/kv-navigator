# -*- coding: utf-8 -*-
"""参数向量 → 标签：精确命中、最近标签、冲突裁决。

口径（R6/R16）：

- **精确**：`vector_hash` 相等（身份 + 台数 + P/D 拓扑 + 池 + 层级 + 镜像 + connector）；
- **最近**：同代次优先，按加权距离排序；距离分档给出"缺口"（gap），供 UI 显示"差在哪"；
- **冲突**：同一向量键对应多条标签（理论上不应出现，出现即阻断，不静默取第一条）。

距离权重（可调、写在 `DISTANCE_WEIGHTS`）：

| 字段 | 权重 | 说明 |
|---|---|---|
| generation | 100 | 代次不同 = 不可用（硬） |
| model | 50 | 模型族/型号不同 |
| deploy | 40 | PD / 合并部署不同 |
| backend | 20 | memcache / mooncake 不同 |
| level | 10 | DRAM / +SSD 不同 |
| nodes | 8 / 台 | 台数差 |
| p/d 拓扑 | 5 / 位差 | tp/dp/pp/pcp 逐位差 |
| image | 3 | 镜像 tag 不同 |
| connector | 2 | P/D 连接器不同 |
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import contract as C

DISTANCE_WEIGHTS = {
    "generation": 100.0,
    "model": 50.0,
    "deploy": 40.0,
    "backend": 20.0,
    "level": 10.0,
    "nodes": 8.0,
    "topology": 5.0,
    "image": 3.0,
    "connector": 2.0,
}

# 距离分档：<=NEAR 视为"接近标签"，>FAR 视为"没有参考价值"
NEAR_THRESHOLD = 25.0
FAR_THRESHOLD = 120.0

TOPO_FIELDS = ("tp", "dp", "pp", "pcp")


def _side_gap(a: Dict[str, Any], b: Dict[str, Any], side: str) -> List[str]:
    out: List[str] = []
    for field in TOPO_FIELDS:
        av = int((a.get(side) or {}).get(field) or 0)
        bv = int((b.get(side) or {}).get(field) or 0)
        # 0 = 未知，按通配处理，不制造假差异
        if av and bv and av != bv:
            out.append(f"{side}.{field}:{av}->{bv}")
    return out


def distance(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[float, List[str]]:
    """加权距离 + 缺口清单。0 表示完全一致。"""
    gaps: List[str] = []
    score = 0.0
    if (a.get("generation") or "") != (b.get("generation") or ""):
        score += DISTANCE_WEIGHTS["generation"]
        gaps.append("generation")
    if (a.get("model") or "") != (b.get("model") or ""):
        score += DISTANCE_WEIGHTS["model"]
        gaps.append("model")
    if (a.get("deploy") or "") != (b.get("deploy") or ""):
        score += DISTANCE_WEIGHTS["deploy"]
        gaps.append("deploy")
    if (a.get("pool") or "") != (b.get("pool") or ""):
        score += DISTANCE_WEIGHTS["backend"]
        gaps.append("backend")
    if int(a.get("level") or 0) != int(b.get("level") or 0):
        score += DISTANCE_WEIGHTS["level"]
        gaps.append("level")
    nodes_a, nodes_b = int(a.get("nodes") or 0), int(b.get("nodes") or 0)
    if nodes_a and nodes_b and nodes_a != nodes_b:
        score += DISTANCE_WEIGHTS["nodes"] * abs(nodes_a - nodes_b)
        gaps.append("nodes:%d->%d" % (nodes_a, nodes_b))
    for side in ("p", "d"):
        side_gaps = _side_gap(a, b, side)
        if side_gaps:
            score += DISTANCE_WEIGHTS["topology"] * len(side_gaps)
            gaps.extend(side_gaps)
    ia, ib = str(a.get("image") or ""), str(b.get("image") or "")
    if ia and ib and ia != ib:
        score += DISTANCE_WEIGHTS["image"]
        gaps.append("image")
    ca, cb = str(a.get("connector") or ""), str(b.get("connector") or "")
    if ca and cb and ca != cb:
        score += DISTANCE_WEIGHTS["connector"]
        gaps.append("connector")
    return round(score, 3), gaps


class LabelIndex:
    """405 标签的内存索引（只读）。"""

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else C.candidate_root()
        self._labels: Optional[List[Dict[str, Any]]] = None
        self._by_hash: Dict[str, List[Dict[str, Any]]] = {}

    @property
    def labels(self) -> List[Dict[str, Any]]:
        if self._labels is None:
            self._labels = []
            for case_dir in C.iter_candidate_dirs(self.root):
                rel = case_dir.relative_to(self.root)
                label = C.label_of(case_dir, grade="silver", rel=rel)
                self._labels.append(label)
            self._by_hash = {}
            for label in self._labels:
                self._by_hash.setdefault(label["vector_hash"], []).append(label)
        return self._labels

    def exact(self, vector: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(self._by_hash.get(C.vector_hash(vector), []))

    def nearest(self, vector: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
        scored = []
        for label in self.labels:
            score, gaps = distance(vector, label["vector"])
            scored.append({"label_id": label["label_id"], "distance": score, "gaps": gaps,
                           "vector": label["vector"], "source": label["source"],
                           "grade": label["grade"]})
        scored.sort(key=lambda r: (r["distance"], r["label_id"]))
        return scored[: max(1, int(top_k))]

    def match(self, vector: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        """完整匹配结果：精确命中 / 最近标签 / 冲突 / 结论。"""
        exact = self.exact(vector)
        conflicts: List[Dict[str, Any]] = []
        if len(exact) > 1:
            conflicts = [{"reason": "同一参数向量命中多条标签", "label_ids": [x["label_id"] for x in exact]}]
        nearest = self.nearest(vector, top_k)
        best = nearest[0] if nearest else None
        if exact:
            verdict = "exact"
        elif best and best["distance"] <= NEAR_THRESHOLD:
            verdict = "near"
        elif best and best["distance"] <= FAR_THRESHOLD:
            verdict = "far"
        else:
            verdict = "none"
        return {
            "verdict": verdict,
            "exact": [{"label_id": x["label_id"], "grade": x["grade"]} for x in exact],
            "nearest": nearest,
            "conflicts": conflicts,
            "thresholds": {"near": NEAR_THRESHOLD, "far": FAR_THRESHOLD},
        }


@lru_cache(maxsize=1)
def default_index() -> LabelIndex:
    return LabelIndex()


def reload_index() -> LabelIndex:
    default_index.cache_clear()
    return default_index()
