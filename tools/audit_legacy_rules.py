# -*- coding: utf-8 -*-
"""逐条审计旧规则资产：140 条互斥/依赖 + 118 条启动规则 + 350 个输入参数 + 16 个 open issue。

输出（可复跑）：
    audit/legacy_rule_audit.csv      逐条：来源/编号/名称/等级/归属/层/类/优先级/当前可追溯性/理由
    audit/legacy_rule_summary.json   汇总：按来源/归属/层/优先级/可追溯性计数

归属（target）：
    G = 生成配置（可用来算/设/删参数）
    A = 审计脚本（生成后静态检查）
    I = 输入/表单（处置、可见性、默认值，不是规则）
    P = 待决策（口径未定，先不编码）
    N = 不适用/已挂起（如 TurboQuant、C08 按 D5/22 号裁决不执行）

用法：
    python tools/audit_legacy_rules.py
    python tools/audit_legacy_rules.py --legacy "D:/.../KV_NAVIGATOR V5.0/00_设计/参数分析"
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEGACY = REPO_ROOT.parent / "KV_NAVIGATOR V5.0" / "00_设计" / "参数分析"
OUT_DIR = REPO_ROOT / "audit"

# 已裁决挂起/不执行（22 号 §1.2 D5；C08 按“另 2”不执行）
SUPERSEDED = {"MX11", "MX21", "MX22", "MX23", "MX24", "MX25", "MX26", "S2-12", "C08"}

# 关键词 → 层
LAYER_RULES = (
    ("router", re.compile(r"router|prefiller|路由|端口|port", re.I)),
    ("pool", re.compile(r"池|pool|capacity|master|holder|etcd|ssd|lease|lookup|store|mooncake|memcache|memfabric", re.I)),
    ("env", re.compile(r"env|ifname|网卡|HCCL|GLOO|TP_SOCKET|NCCL|VLLM_HOST_IP|环境变量|大页|hugepage", re.I)),
    ("serve", re.compile(r"TP|DP|PP|PCP|DCP|拓扑|并行|EP\b|专家|层|KV ?头|模型|MoE|MLA|SSM|多模态|量化|图|投机|prefix|chunk|batch|seq|max-model|block|attention|kernel|eplb", re.I)),
)


def _layer(text: str) -> str:
    for name, rx in LAYER_RULES:
        if rx.search(text or ""):
            return name
    return "serve"


def _category(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ("版本", "version", "不存在", "替换", "废弃", "deprecated")):
        return "version"
    if any(k in t for k in ("代次", "A2", "A3", "A5", "硬件", "fabric", "roce", "urma", "hbm")):
        return "generation"
    if any(k in t for k in ("模型", "moe", "mla", "ssm", "多模态", "专家", "量化", "parser", "投机")):
        return "model"
    if any(k in t for k in ("网卡", "端口", "ip", "hccl", "gloo", "router", "路由", "连接", "地址")):
        return "network"
    if any(k in t for k in ("池", "pool", "master", "holder", "etcd", "ssd", "lease", "lookup", "store")):
        return "pool"
    if any(k in t for k in ("拓扑", "tp", "dp", "pp", "pcp", "dcp", "并行", "乘积", "卡数")):
        return "linkage"
    if any(k in t for k in ("量化", "精度", "dtype", "fp8", "int8", "w8a8", "w4a8", "mxfp")):
        return "quant"
    if any(k in t for k in ("并发", "长度", "seq", "batch", "负载", "场景")):
        return "workload"
    return "resource"


def _priority(level: str) -> str:
    s = str(level or "").lower()
    if "block" in s or "起不来" in s or "崩溃" in s:
        return "P0"
    if "risk" in s or "行为" in s or "错误" in s:
        return "P1"
    return "P2"


def _code_blob() -> str:
    parts = []
    for p in glob.glob(str(REPO_ROOT / "kv_navigator" / "**" / "*.py"), recursive=True):
        try:
            parts.append(Path(p).read_text(encoding="utf-8"))
        except OSError:
            pass
    for p in glob.glob(str(REPO_ROOT / "tools" / "*.py")):
        try:
            parts.append(Path(p).read_text(encoding="utf-8"))
        except OSError:
            pass
    return "\n".join(parts)


def _mutex_rows(doc: Dict[str, Any], blob: str) -> List[Dict[str, Any]]:
    out = []
    for r in doc.get("rules") or []:
        text = " ".join(str(r.get(k) or "") for k in ("name", "param_a", "param_b", "relation", "condition"))
        rid = str(r.get("id") or "")
        kind = str(r.get("kind") or "")
        level = str(r.get("level") or "")
        target = "N" if rid in SUPERSEDED else "A"
        # 互斥/依赖规则默认是审计；能自动补齐/删一侧的，标 repair=G
        repair = "G" if target == "A" and kind in ("mutual_exclusion", "requires") else ""
        out.append({
            "source": "mutex", "id": rid, "name": r.get("name") or "",
            "kind": kind, "level": level, "target": target, "repair": repair,
            "layer": _layer(text), "category": _category(text), "priority": _priority(level),
            "current": "mapped" if rid and rid in blob else "unmapped",
            "reason": (r.get("relation") or "")[:220],
            "proposed": ("%s:%s" % (target, rid)) if target != "N" else "N:挂起",
        })
    return out


def _startup_rows(rules: List[Dict[str, Any]], blob: str) -> List[Dict[str, Any]]:
    out = []
    for r in rules:
        text = " ".join(str(r.get(k) or "") for k in ("rule", "check_expr", "category", "condition"))
        rid = str(r.get("id") or "")
        level = str(r.get("level") or "")
        target = "N" if rid in SUPERSEDED else "A"
        out.append({
            "source": "startup", "id": rid, "name": (r.get("rule") or "")[:120],
            "kind": r.get("category") or "", "level": level, "target": target, "repair": "",
            "layer": _layer(text), "category": _category(text), "priority": _priority(level),
            "current": "mapped" if rid and rid in blob else "unmapped",
            "reason": (r.get("check_expr") or "")[:220],
            "proposed": ("%s:%s" % (target, rid)) if target != "N" else "N:挂起",
        })
    return out


def _param_rows(params: List[Dict[str, Any]], blob: str) -> List[Dict[str, Any]]:
    out = []
    for p in params:
        rid = str(p.get("id") or "")
        disp = str(p.get("disposition") or "")
        rule = str(p.get("value_rule") or "")
        target = "G"
        if "未知" in rule or "待" in disp or p.get("pending_decision"):
            target = "P"
        elif any(k in disp for k in ("不展示", "必填", "高级")) and not any(k in rule for k in ("公式", "查表", "常量")):
            target = "I"
        out.append({
            "source": "param", "id": rid, "name": p.get("name") or "",
            "kind": disp, "level": "", "target": target, "repair": "",
            "layer": _layer(str(p.get("layer") or "") + " " + str(p.get("controls") or "")),
            "category": _category(str(p.get("layer") or "") + " " + str(p.get("controls") or "")),
            "priority": "P0" if "必填" in disp else ("P1" if "高级" in disp else "P2"),
            "current": "mapped" if rid and rid in blob else "unmapped",
            "reason": (rule or disp)[:220],
            "proposed": ("%s:%s" % (target, rid)),
        })
    return out


def _open_rows(issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{
        "source": "open_issue", "id": str(x.get("id") or ""), "name": str(x.get("issue") or "")[:120],
        "kind": "open_issue", "level": "待决", "target": "P", "repair": "",
        "layer": _layer(str(x.get("issue") or "")), "category": _category(str(x.get("issue") or "")),
        "priority": "P0", "current": "unmapped", "reason": str(x.get("issue") or "")[:220],
        "proposed": "P:" + str(x.get("id") or ""),
    } for x in issues]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="逐条审计旧规则资产")
    ap.add_argument("--legacy", default=str(DEFAULT_LEGACY))
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    legacy = Path(a.legacy)
    if not legacy.is_dir():
        print("LEGACY_DIR_NOT_FOUND", legacy)
        return 2

    blob = _code_blob()
    mutex = yaml.safe_load((legacy / "互斥与依赖规则.yaml").read_text(encoding="utf-8"))
    startup = yaml.safe_load((legacy / "启动关键规则.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((legacy / "13_输入参数总表_v2.yaml").read_text(encoding="utf-8"))
    adv = yaml.safe_load((legacy / "12_对抗_第7-10轮.yaml").read_text(encoding="utf-8"))

    rows = _mutex_rows(mutex, blob) + _startup_rows(startup, blob) + _param_rows(params, blob) + _open_rows(adv.get("open_issues") or [])
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "legacy_rule_audit.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def count(key: str) -> Dict[str, int]:
        return dict(Counter(str(r.get(key) or "") for r in rows).most_common())

    summary = {
        "total": len(rows),
        "by_source": count("source"), "by_target": count("target"),
        "by_repair": count("repair"),
        "by_layer": count("layer"), "by_priority": count("priority"),
        "by_current": count("current"),
        "by_source_target": {
            s: dict(Counter(r["target"] for r in rows if r["source"] == s))
            for s in ("mutex", "startup", "param", "open_issue")
        },
        "unmapped_p0": [r["id"] for r in rows if r["current"] == "unmapped" and r["priority"] == "P0"][:80],
    }
    (out_dir / "legacy_rule_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("AUDIT_OK", "rows=%d" % len(rows), "out=%s" % out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
