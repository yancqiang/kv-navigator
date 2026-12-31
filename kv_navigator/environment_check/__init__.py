# -*- coding: utf-8 -*-
"""KV Navigator 1.0 环境检查模块（envcheck）。

- spec      plan 字典 → EnvCheckSpec
- render    EnvCheckSpec → 01_envcheck/ 脚本包
- gate_map  各节点 result.json + 预检日志 → PASS / RISK / BLOCK
"""

from .gate_map import BLOCK, PASS, RISK, load_results_dir, map_results, parse_precheck_log  # noqa: F401
from .render import render_envcheck_bundle  # noqa: F401
from .spec import (  # noqa: F401
    DEFAULT_PORTS,
    HEAVY_RULES,
    EnvCheckSpec,
    ExpectedParam,
    NodeSpec,
    SpecError,
    SsdSpec,
    from_plan,
    heavy_rules_for,
    managed_memory_mb_for,
)

__all__ = [
    "BLOCK",
    "DEFAULT_PORTS",
    "HEAVY_RULES",
    "PASS",
    "RISK",
    "EnvCheckSpec",
    "ExpectedParam",
    "NodeSpec",
    "SpecError",
    "SsdSpec",
    "from_plan",
    "heavy_rules_for",
    "load_results_dir",
    "managed_memory_mb_for",
    "map_results",
    "parse_precheck_log",
    "render_envcheck_bundle",
]
