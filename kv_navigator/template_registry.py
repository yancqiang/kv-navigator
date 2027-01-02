# -*- coding: utf-8 -*-
"""四层模板注册表（只读）。

- serve：指针型（source_recipe + side），argv/env 回 recipes 取原文，避免复制漂移；
- pool / router / env：值型，由 pool_policy.json + 语料生成，可独立 CI；
- 缺失 serve 形态由 `borrows` 记录借用来源，拓扑重算在生成期由规则完成。

注册表由 `tools/build_template_registry.py` 生成；本模块不做任何推导。
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from . import knowledge_base as kb

SCHEMA = "kv-template-registry/1"
LAYERS = ("serve", "pool", "router", "env")
SIDE_ROLE = {"P": "prefill", "D": "decode", "S": "single"}


def _templates_dir() -> Optional[Path]:
    """仓库根 templates/ 优先；便携包用包内 _data/templates。"""
    for cand in (Path(kb.REPO_ROOT) / "templates",
                 Path(__file__).with_name("_data") / "templates"):
        if (cand / "registry.yaml").is_file():
            return cand
    return None


def templates_dir() -> Optional[Path]:
    return _templates_dir()


@lru_cache(maxsize=8)
def load(layer: str) -> Optional[Dict[str, Any]]:
    d = _templates_dir()
    if d is None or layer not in LAYERS:
        return None
    p = d / ("%s.yaml" % layer)
    if not p.is_file():
        return None
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 坏注册表不拖垮工具
        return None
    return doc if isinstance(doc, dict) else None


def reload() -> None:
    load.cache_clear()
    _side_cache.cache_clear()


def registry() -> Optional[Dict[str, Any]]:
    d = _templates_dir()
    if d is None:
        return None
    p = d / "registry.yaml"
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == SCHEMA else None


# ------------------------------------------------------------------ serve
def _key_tuple(key: Dict[str, Any], fields: Iterable[str]) -> Tuple[Any, ...]:
    return tuple(key.get(f) for f in fields)


@lru_cache(maxsize=1)
def _serve_index() -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    doc = load("serve") or {}
    return {_key_tuple(t.get("key") or {}, ("gen", "model", "shape", "side")): t
            for t in doc.get("templates") or []}


@lru_cache(maxsize=1)
def _borrow_index() -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    doc = load("serve") or {}
    return {_key_tuple(t.get("key") or {}, ("gen", "model", "shape", "side")): t
            for t in doc.get("borrows") or []}


def serve_template(gen: str, model: str, shape: str, side: str) -> Optional[Dict[str, Any]]:
    return _serve_index().get((gen, model, shape, side))


def borrow_template(gen: str, model: str, shape: str, side: str) -> Optional[Dict[str, Any]]:
    return _borrow_index().get((gen, model, shape, side))


def serve_keys() -> List[Tuple[str, str, str, str]]:
    return sorted(_serve_index())


@lru_cache(maxsize=1)
def _recipes_by_id() -> Dict[str, Any]:
    return {r.recipe_id: r for r in kb.load_recipes()}


def resolve_side(template: Dict[str, Any]) -> Tuple[Any, List[Any]]:
    """模板 → (Recipe, 该侧实例列表)；模板只是指针，原文始终来自 recipes。"""
    rid = str(template.get("source_recipe") or "")
    recipe = _recipes_by_id().get(rid)
    if recipe is None:
        return None, []
    side = str((template.get("key") or {}).get("side") or "")
    role = SIDE_ROLE.get(side)
    if role is None:
        return recipe, []
    return recipe, [i for i in recipe.instances if i.role == role]


# ------------------------------------------------------------------ pool / router / env
def _index(layer: str, fields: Tuple[str, ...]) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    doc = load(layer) or {}
    return {_key_tuple(t.get("key") or {}, fields): t for t in doc.get("templates") or []}


@lru_cache(maxsize=1)
def _pool_index() -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    return _index("pool", ("backend", "gen", "nodes", "level"))


@lru_cache(maxsize=1)
def _router_index() -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    return _index("router", ("backend", "p", "d", "transport"))


@lru_cache(maxsize=1)
def _env_index() -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    return _index("env", ("gen", "nodes"))


def pool_template(backend: str, gen: str, nodes: int, level: int) -> Optional[Dict[str, Any]]:
    return _pool_index().get((backend, gen, int(nodes), int(level)))


def router_template(backend: str, p: int, d: int, transport: str) -> Optional[Dict[str, Any]]:
    return _router_index().get((backend, int(p), int(d), transport))


def env_template(gen: str, nodes: int) -> Optional[Dict[str, Any]]:
    return _env_index().get((gen, int(nodes)))


def nearest_env(gen: str, nodes: int) -> Optional[Dict[str, Any]]:
    """同代次最近台数的 env 模板（模板缺失时）。"""
    cands = [(abs(k[1] - int(nodes)), k) for k in _env_index() if k[0] == gen]
    return _env_index()[min(cands)[1]] if cands else None


def copy_of(template: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return copy.deepcopy(template) if template else None
