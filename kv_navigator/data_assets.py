# -*- coding: utf-8 -*-
"""数据底座：连接器注册表、版本禁用键（只读，确定性）。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

DATA = Path(__file__).with_name("data")


def _load(name: str) -> Dict[str, Any]:
    p = DATA / name
    if not p.is_file():
        return {}
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return doc if isinstance(doc, dict) else {}


@lru_cache(maxsize=1)
def connector_registry() -> Dict[str, List[str]]:
    return dict(_load("connector_registry.yaml").get("versions") or {})


@lru_cache(maxsize=1)
def forbidden_keys() -> Dict[str, List[str]]:
    return dict(_load("forbidden_keys.yaml").get("versions") or {})


@lru_cache(maxsize=1)
def key_replacements() -> Dict[str, str]:
    return dict(_load("forbidden_keys.yaml").get("replace") or {})


@lru_cache(maxsize=1)
def pool_config_schema() -> Dict[str, Any]:
    return _load("pool_config_schema.yaml")


def connectors_of(version: str) -> Optional[List[str]]:
    return connector_registry().get(version)


def forbidden_of(version: str) -> List[str]:
    return list(forbidden_keys().get(version) or [])


def reload() -> None:
    connector_registry.cache_clear()
    forbidden_keys.cache_clear()
    key_replacements.cache_clear()
