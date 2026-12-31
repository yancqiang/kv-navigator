# -*- coding: utf-8 -*-
"""recipe 结构模型（源自 01_知识库补齐 原型，已验证 88/88 preset 可读）。

只做数据结构与硬件代次判定，不含业务规则。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional

TRANSFORM_VERSION = "kvpool-augment/1.0"

_POOL_NAME = re.compile(r"(?:^|_)(pool|memcache|mooncake)(?:_|$)", re.I)

_SERIES_RULES = (
    ("910b", "A2"),
    ("910c", "A3"),
    ("950", "A5"),
    ("310p", "310P"),
    ("a2", "A2"),
    ("a3", "A3"),
    ("a5", "A5"),
)


def series_of(hardware: str) -> str:
    """硬件目录名 → 系列。910B=A2, 910C=A3, 950=A5, 310P=310P。"""
    hw = (hardware or "").lower()
    for key, series in _SERIES_RULES:
        if key in hw:
            return series
    return "UNKNOWN"


@dataclass
class Instance:
    """一个容器实例（一个节点上的一段 vllm 进程）。"""

    name: str                      # P0 / P1 / D0 / node0 / router
    role: str                      # prefill | decode | single | router
    node: int
    argv: List[str] = field(default_factory=list)
    docker_argv: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    topology: Dict[str, int] = field(default_factory=dict)

    @property
    def ranks(self) -> int:
        """本节点 NPU worker 数。

        优先用 instance_topology.devicesPerNodeUsed（PD 跨节点最可靠）；
        否则 tp×dpLocal×pp×pcp（dp 用本节点本地 DP，避免多机重复计数）。
        多机单引擎（--nnodes>1）时每进程只承担 product/nnodes 个 worker（S3-09/S3-12）。
        """
        t = self.topology or {}
        per_node = int(t.get("per_node") or 0)
        if per_node > 0:
            return per_node
        product = (
            int(t.get("tp", 1) or 1)
            * int(t.get("dp", 1) or 1)
            * int(t.get("pp", 1) or 1)
            * int(t.get("pcp", 1) or 1)
        )
        nnodes = int(t.get("nnodes") or 1)
        if nnodes > 1 and product % nnodes == 0:
            return product // nnodes
        return product


@dataclass
class Recipe:
    recipe_id: str
    source_path: str
    model: str
    image: str
    hardware: str
    series: str
    deploy: str                    # pd | single | multi_node
    instances: List[Instance]
    router: Optional[Instance] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def by_role(self, role: str) -> List[Instance]:
        return [i for i in self.instances if i.role == role]

    @property
    def has_pool(self) -> bool:
        """原 recipe 是否已含池。

        1) 目录名含 pool/memcache/mooncake（知识库 17 条池化 recipe 的命名约定）；
        2) argv 的 kv-transfer-config 已含 AscendStoreConnector/AscendMemConnector。
        """
        name = self.recipe_id.split("/")[-1]
        if _POOL_NAME.search(name):
            return True
        for inst in self.instances:
            cfg = kv_transfer_of(inst.argv)
            if cfg and _contains_store(cfg):
                return True
        return False

    @property
    def pool_backend(self) -> Optional[str]:
        """已池化 recipe 的池后端：连接器 extra_config.backend 优先，目录名兜底。

        供匹配打分用（用户加池时优先匹配同后端的已池化 recipe，D-14）。
        """
        for inst in self.instances:
            cfg = kv_transfer_of(inst.argv)
            if not cfg:
                continue
            subs = [cfg] + [c for c in (cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
                           if isinstance(c, dict)]
            for c in subs:
                if c.get("kv_connector") in ("AscendStoreConnector", "AscendMemConnector"):
                    b = (c.get("kv_connector_extra_config") or {}).get("backend")
                    if b:
                        return str(b)
        name = self.recipe_id.split("/")[-1].lower()
        if "mooncake" in name:
            return "mooncake"
        if "memcache" in name:
            return "memcache"
        return None


def kv_transfer_of(argv: List[str]) -> Optional[Dict[str, Any]]:
    """取 --kv-transfer-config 的 JSON；没有/解析失败返回 None。"""
    import json

    for idx, arg in enumerate(argv or []):
        if arg == "--kv-transfer-config" and idx + 1 < len(argv):
            try:
                return json.loads(argv[idx + 1])
            except (ValueError, TypeError):
                return None
        if isinstance(arg, str) and arg.startswith("--kv-transfer-config="):
            try:
                return json.loads(arg.split("=", 1)[1])
            except (ValueError, TypeError):
                return None
    return None


def _contains_store(cfg: Dict[str, Any]) -> bool:
    if cfg.get("kv_connector") in ("AscendStoreConnector", "AscendMemConnector"):
        return True
    conns = ((cfg.get("kv_connector_extra_config") or {}).get("connectors") or [])
    return any(c.get("kv_connector") in ("AscendStoreConnector", "AscendMemConnector")
               for c in conns if isinstance(c, dict))
