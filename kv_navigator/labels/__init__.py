# -*- coding: utf-8 -*-
"""标签契约与标签驱动检索（kv_label/v1）。

- `contract`：schema、参数向量、L0–L3、允许差异集、用例比较；
- `match`：参数向量 → 标签（精确/最近），冲突裁决；
- `index`：标签索引（gold/silver/stale）与新鲜度。
"""
from __future__ import annotations

from .contract import (  # noqa: F401
    ALLOWED_DIFFS,
    GRADES,
    KV_LABEL_SCHEMA,
    LEVELS,
    compare_cases,
    compare_dirs,
    extract_vector,
    iter_acceptance_dirs,
    iter_candidate_dirs,
    label_of,
    read_case,
    tree_digest,
    vector_hash,
    vector_key,
)
