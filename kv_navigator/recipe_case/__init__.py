# -*- coding: utf-8 -*-
"""Recipe 用例 IR 与发射器（共享渲染器）。

- `emit`：`(代次, 基线 recipe, 池)` → 与 `ci/03_候选` 同构的用例树；
- 渲染逻辑复用 `ci/02_工具/gen_a3_recipes.py`（同一份渲染器，避免两套模板手工对齐）；
- 只写目标目录，永不改 `ci/03_候选` / `ci/04_验收`。
"""
from __future__ import annotations

from .emit import (  # noqa: F401
    CASE_SCHEMA,
    case_ir,
    emit_case,
    list_base_recipes,
    recipe_module,
)
