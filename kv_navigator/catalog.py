# -*- coding: utf-8 -*-
"""三级 recipe catalog（只读）：family → model → quant(base)。

catalog 只做**显示/过滤映射**，不造第二套 id：
- recipe_id 继续等于路径 ID（`recipeio.load_recipe` 的 `parent/name`）；
- 物理目录可以保持现状；catalog 缺省时所有调用方回退现有 `load_recipes()` 行为。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import knowledge_base as kb

SCHEMA = "kv_navigator-recipe-catalog/1"


def catalog_path() -> Path:
    return Path(kb.RECIPES_ROOT) / "catalog.yaml"


@lru_cache(maxsize=1)
def load() -> Optional[Dict[str, Any]]:
    p = catalog_path()
    if not p.is_file():
        return None
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 坏 catalog 不拖垮工具，回退旧行为
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return None
    return doc


def reload() -> Optional[Dict[str, Any]]:
    load.cache_clear()
    return load()


def _entries(doc: Dict[str, Any]):
    for fam in doc.get("families") or []:
        for model in fam.get("models") or []:
            for quant in model.get("quants") or []:
                for rec in quant.get("recipes") or []:
                    yield fam, model, quant, rec


def recipe_index(doc: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    doc = doc or load()
    if not doc:
        return {}
    out = {}
    for fam, model, quant, rec in _entries(doc):
        row = dict(rec)
        row.update({"family": fam.get("key"), "family_label": fam.get("label"),
                    "model_key": model.get("key"), "model_label": model.get("label"),
                    "quant_key": quant.get("key"), "quant_base": quant.get("base"),
                    "quant_label": quant.get("label")})
        out[row["recipe_id"]] = row
    return out


def tree(doc: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """UI 三级树：family → model → quant(base)，精确 checkpoint 留在 recipe 条目。"""
    doc = doc or load()
    if not doc:
        return []
    out = []
    for fam in doc.get("families") or []:
        models = []
        for model in fam.get("models") or []:
            quants = []
            for quant in model.get("quants") or []:
                quants.append({"key": quant.get("key"), "base": quant.get("base"),
                               "label": quant.get("label"),
                               "recipes": quant.get("recipes") or []})
            bases = []
            for q in quants:
                if q["base"] not in bases:
                    bases.append(q["base"])
            models.append({"key": model.get("key"), "label": model.get("label"),
                           "canonical_model_string": model.get("canonical_model_string"),
                           "model_strings": model.get("model_strings") or [],
                           "bases": bases, "quants": quants})
        out.append({"key": fam.get("key"), "label": fam.get("label"), "models": models})
    return out


def base_of(recipe_id: str, doc: Optional[Dict[str, Any]] = None) -> Optional[str]:
    row = recipe_index(doc).get(str(recipe_id))
    return (row or {}).get("quant_base")


def quant_key_of(recipe_id: str, doc: Optional[Dict[str, Any]] = None) -> Optional[str]:
    row = recipe_index(doc).get(str(recipe_id))
    return (row or {}).get("quant_key")


def detail(recipe_id: str) -> Dict[str, Any]:
    """recipe 详情：从现有 preset 读取 argv/env/拓扑/来源；recipe_id 只做字典检索，不拼路径。"""
    rid = str(recipe_id or "")
    row = recipe_index().get(rid)
    if not row:
        return {"ok": False, "error": "recipe_id 不在 catalog 中"}
    recipe = next((r for r in kb.load_recipes() if r.recipe_id == rid), None)
    if recipe is None:
        return {"ok": False, "error": "recipe 不在知识库中"}
    sp = Path(recipe.source_path)
    preset_path = sp if sp.is_file() else sp / "preset.json"
    preset = {}
    try:
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        preset = {}
    return {"ok": True, "recipe_id": rid, "catalog": row,
            "model": recipe.model, "image": recipe.image, "hardware": recipe.hardware,
            "series": recipe.series, "deploy": recipe.deploy,
            "source": preset.get("source"),
            "instances": [{"name": i.name, "role": i.role, "node": i.node,
                           "argv": list(i.argv), "env": dict(i.env),
                           "topology": dict(i.topology)} for i in recipe.instances],
            "router": ({"argv": list(recipe.router.argv), "env": dict(recipe.router.env)}
                       if recipe.router else None)}
