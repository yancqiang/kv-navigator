# -*- coding: utf-8 -*-
"""参数规则包：加载与结构校验（规则是数据，引擎是通用求值器）。

规则三层：
- invariant：必须成立，冲突即 BLOCK；
- policy：上下文默认值，可被用户覆盖；
- preference：性能选择，分 high / standard / low 三档。

九类（执行顺序固定）：version → generation → model → network → linkage → quant → pool → workload → resource。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

RULE_SCHEMA = "kv-param-rules/1"
LAYERS = ("invariant", "policy", "preference")
CATEGORIES = ("version", "generation", "model", "network", "linkage", "quant",
              "pool", "workload", "resource", "preference")
ACTIONS = ("check", "set", "drop", "replace", "recompute", "json_set", "scale")
CATEGORY_ORDER = {c: i for i, c in enumerate(CATEGORIES)}


def data_dir() -> Path:
    return Path(__file__).with_name("data")


def validate_rule(rule: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if not isinstance(rule, dict):
        return ["规则必须是对象"]
    for key in ("id", "category", "layer", "action", "gate"):
        if key not in rule:
            errs.append("缺少字段 %s" % key)
    if rule.get("category") not in CATEGORIES:
        errs.append("未知 category: %r" % (rule.get("category"),))
    if rule.get("layer") not in LAYERS:
        errs.append("未知 layer: %r" % (rule.get("layer"),))
    act = rule.get("action")
    if isinstance(act, dict) and act.get("type") not in ACTIONS:
        errs.append("未知 action.type: %r" % (act.get("type"),))
    gate = rule.get("gate")
    if isinstance(gate, dict) and gate.get("level") not in ("PASS", "RISK", "BLOCK"):
        errs.append("未知 gate.level: %r" % (gate.get("level"),))
    if rule.get("layer") == "invariant" and isinstance(gate, dict) and gate.get("level") != "BLOCK":
        errs.append("invariant 规则的 gate.level 必须是 BLOCK")
    return errs


@lru_cache(maxsize=1)
def load_packs(directory: Optional[str] = None) -> List[Dict[str, Any]]:
    root = Path(directory) if directory else data_dir()
    rules: List[Dict[str, Any]] = []
    if not root.is_dir():
        return rules
    for p in sorted(root.glob("*.yaml")):
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001 - 坏规则包不拖垮工具
            raise ValueError("规则包解析失败 %s: %s" % (p.name, exc)) from exc
        if doc.get("schema") != RULE_SCHEMA:
            raise ValueError("规则包 schema 不匹配 %s: %r" % (p.name, doc.get("schema")))
        for r in doc.get("rules") or []:
            r = dict(r)
            r["_pack"] = p.name
            errs = validate_rule(r)
            if errs:
                raise ValueError("规则 %s 不合法: %s" % (r.get("id"), "；".join(errs)))
            rules.append(r)
    ids = [r["id"] for r in rules]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("规则 id 重复: %s" % ", ".join(dup))
    return rules


def iter_rules(directory: Optional[str] = None) -> List[Dict[str, Any]]:
    """固定执行顺序：category → priority 降序 → id。"""
    rules = load_packs(directory)
    return sorted(rules, key=lambda r: (CATEGORY_ORDER.get(r["category"], 99),
                                        -int(r.get("priority") or 0), r["id"]))


def rule_by_id(rule_id: str, directory: Optional[str] = None) -> Optional[Dict[str, Any]]:
    return next((r for r in load_packs(directory) if r["id"] == rule_id), None)


def reload() -> None:
    load_packs.cache_clear()
