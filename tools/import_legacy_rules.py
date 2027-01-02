# -*- coding: utf-8 -*-
"""把 624 条旧规则资产导入内核注册表（rules/legacy/*.yaml），逐条带 owner/status。

- 不改旧文档；只生成内核可读的注册表；
- owner 为空/不存在时，`tools/check_rule_coverage.py` 会 FAIL；
- 迁移时把 owner 从 pending:* 改成 rule:<id> / gate:<id>，并写对应规则。

用法：
    python tools/import_legacy_rules.py
    python tools/import_legacy_rules.py --check   # 只校验是否与旧资产一致
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_legacy_rules import SUPERSEDED, _category, _layer, _priority  # noqa: E402

DEFAULT_LEGACY = REPO_ROOT.parent / "KV_NAVIGATOR V5.0" / "00_设计" / "参数分析"
OUT_DIR = REPO_ROOT / "kv_navigator" / "rules" / "legacy"

# 已知归属：能认领到现有规则/门禁的先认领，其余 pending（迁移时逐条替换）
OWNER_MAP = {
    "C01": "rule:I-TOPO-01",
    "C08": "rule:I-TOPO-02",
    "C04": "gate:HW-DTYPE",
    "C06": "gate:LINK-DECL",
    "C09": "rule:A-C09",
    "C16": "test:script_audit:R36",
    "S3-05": "gate:PORT-DUP",
    "S3-13": "gate:ROUTER-PORTS",
    "S3-14": "gate:ROUTER-PORTS",
    "S3-04": "gate:DP-RANK",
    "PD04": "gate:ROUTER-PORTS",
    "C27": "test:script_audit:R37",
    "C12": "test:script_audit:R38",
    "C13": "pending:data",
    "C33": "test:script_audit:R41",
    "C34": "test:script_audit:R42",
    "C02": "rule:A-C02",
    "C10": "test:script_audit:R45",
    "RQ21": "test:script_audit:R46",
    "MX01": "test:script_audit:R47",
    "MX02": "test:script_audit:R48",
    "C30": "test:script_audit:R43",
    "C32": "test:script_audit:R44",
    "C05": "pending:model-facts",
    "S2-10": "test:plan_audit:R40",
    "C19": "rule:A-C19",
    "C23": "rule:A-C23",
    "C29": "rule:A-C29",
    "MX05": "rule:A-MX05",
    "MX06": "rule:A-MX06",
    "S1-01": "gate:PARAM-ABSENT",
    "S2-03": "rule:A-S2-03",
    "S2-04": "rule:A-S2-04",
    "S2-07": "rule:A-S2-07",
    "S2-09": "gate:HW-DTYPE",
    "S1-02": "test:script_audit:R33",
    "MX09": "test:script_audit:R34",
    "MX10": "test:script_audit:R34",
    "MX35": "test:script_audit:R33",
    "MX36": "test:script_audit:R33",
    "MX37": "test:script_audit:R34",
    "MX38": "test:script_audit:R34",
    "MX39": "test:script_audit:R34",
    "S2-09": "test:plan_audit:R35",
}


def _status(owner: str, target: str) -> str:
    if target == "N" or owner == "superseded":
        return "superseded"
    if owner.startswith("skip:"):
        return "skipped"
    if owner.startswith(("rule:", "gate:", "test:", "input:", "param_meta:",
                         "template:", "policy:", "planner:", "decided:")):
        return "active"
    return "pending_review"


def _agent_owners() -> Dict[str, str]:
    """读三个迁移 agent 的 mapping：implemented -> test:<module>:<id>；skip -> skip:<reason>。"""
    owners: Dict[str, str] = {}
    p = REPO_ROOT / "audit" / "agent_pool_mapping.yaml"
    if p.is_file():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for e in d.get("entries") or []:
            lid = e.get("id") or e.get("legacy_id")
            if not lid:
                continue
            if e.get("status") == "implemented" and e.get("rule"):
                owners[lid] = "test:pool_audit:%s" % e["rule"]
            else:
                owners[lid] = "skip:%s" % (e.get("reason") or "pool-skip")
    p = REPO_ROOT / "audit" / "agent_startup_mapping.yaml"
    if p.is_file():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for r in d.get("rules") or []:
            lid = r.get("legacy_id")
            if not lid:
                continue
            if r.get("s_rule"):
                owners[lid] = "test:startup_audit:%s" % r["s_rule"]
            else:
                owners[lid] = "skip:%s" % (r.get("reason") or r.get("note") or "startup-skip")
    p = REPO_ROOT / "audit" / "agent_topo_mapping.yaml"
    if p.is_file():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for lid, v in (d.get("mapping") or {}).items():
            if isinstance(v, dict) and v.get("rule"):
                owners[lid] = "test:topo_audit:%s" % v["rule"]
            else:
                owners[lid] = "skip:%s" % ((v or {}).get("reason") if isinstance(v, dict) else "topo-skip")
    return owners


AGENT_OWNERS = _agent_owners()

SKIP_MAP = {
    "MX28": "skip:unverified",
    "MX41": "skip:version-unknown",
    "MX43": "skip:version-unknown",
    "RQ12": "skip:needs-measurement",
    "RQ18": "skip:semantic",
    "RQ34": "skip:semantic",
    "RQ36": "skip:semantic",
    "PD07": "skip:sample-specific",
    "PD12": "skip:capacity-model",
}


def _mutex(legacy: Path) -> List[Dict[str, Any]]:
    doc = yaml.safe_load((legacy / "互斥与依赖规则.yaml").read_text(encoding="utf-8"))
    out = []
    for r in doc.get("rules") or []:
        rid = str(r.get("id") or "")
        text = " ".join(str(r.get(k) or "") for k in ("name", "param_a", "param_b", "relation", "condition"))
        target = "N" if rid in SUPERSEDED else "A"
        owner = "superseded" if target == "N" else (
            AGENT_OWNERS.get(rid) or OWNER_MAP.get(rid) or SKIP_MAP.get(rid) or "pending:review")
        out.append({
            "id": rid, "source": "mutex", "name": r.get("name") or "",
            "kind": r.get("kind") or "", "level": r.get("level") or "",
            "target": target, "layer": _layer(text), "category": _category(text),
            "priority": _priority(r.get("level")), "status": _status(owner, target),
            "owner": owner, "repair": "G" if target == "A" and r.get("kind") in ("mutual_exclusion", "requires") else "",
            "relation": r.get("relation") or "", "evidence": r.get("condition") or "",
        })
    return out


def _startup(legacy: Path) -> List[Dict[str, Any]]:
    rules = yaml.safe_load((legacy / "启动关键规则.yaml").read_text(encoding="utf-8"))
    out = []
    for r in rules or []:
        rid = str(r.get("id") or "")
        text = " ".join(str(r.get(k) or "") for k in ("rule", "check_expr", "category", "condition"))
        target = "N" if rid in SUPERSEDED else "A"
        owner = "superseded" if target == "N" else (
            AGENT_OWNERS.get(rid) or OWNER_MAP.get(rid) or SKIP_MAP.get(rid) or "pending:review")
        out.append({
            "id": rid, "source": "startup", "name": (r.get("rule") or "")[:160],
            "kind": r.get("category") or "", "level": r.get("level") or "",
            "target": target, "layer": _layer(text), "category": _category(text),
            "priority": _priority(r.get("level")), "status": _status(owner, target),
            "owner": owner, "repair": "",
            "relation": r.get("check_expr") or "", "evidence": r.get("condition") or "",
        })
    return out


DOCKER_FLAGS = {
    "--shm-size", "--ipc", "--net", "--network", "--privileged", "--rm", "--entrypoint",
    "-v", "--device", "--env", "--name", "--ulimit", "-it", "-d",
}
HOST_DERIVED = {
    "--data-parallel-address", "--master-addr", "--data-parallel-rpc-port",
    "--node-rank", "--nnodes", "--port", "--host", "--served-model-name",
}
INPUT_FIELDS = {
    "server_type", "nodes", "model", "scene", "weight_path", "deploy_mode", "nic", "image",
    "pd_nodes", "bench_host", "backend", "mode", "level", "per_npu_dram_gb", "master_ha",
    "tier", "kv_lease_ttl", "concurrency", "capability_tier", "ssd", "sla", "tuning",
    "raw_args", "recipe_id", "quant_tag", "machine_model", "cards_per_node",
}
POOL_PREFIX = ("MC_", "MOONCAKE_", "MMC_", "MEMFABRIC_", "MEMCACHE_")
FLAG_RX = re.compile(r"(?<![\w-])--[a-z0-9][a-z0-9-]+")
ENV_RX = re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b")


DECISION_MAP = {
    "INP-001": "input:nic", "INP-015": "input:pd_nodes", "INP-016": "input:memory_per_server_gb",
    "INP-017": "input:pd_nodes", "INP-042": "policy:fabric_a5_hold",
    "INP-113": "param_meta:engine.dp", "INP-114": "param_meta:engine.dp_local",
    "INP-140": "input:engine", "INP-141": "input:image", "INP-233": "input:backend",
    "INP-238": "policy:connector_extra", "INP-239": "policy:connector_extra",
    "INP-244": "policy:master_ha", "INP-245": "policy:pool_mode",
    "INP-247": "policy:pool_capacity", "INP-249": "policy:router_workers",
    "INP-257": "policy:kv_lease_ttl", "INP-267": "policy:connector_extra",
    "INP-288": "policy:connector_extra", "INP-295": "planner:pool_endpoint",
    "INP-313": "policy:pool_workers", "INP-318": "input:bench_host",
    "INP-319": "input:concurrency", "INP-321": "input:concurrency",
    "INP-331": "input:bench_output_len", "INP-336": "input:bench_prefix_len",
    "INP-345": "input:bench_suffix_len",
}


def _param_decision(p: Dict[str, Any]) -> str:
    rid = str(p.get("id") or "")
    name = str(p.get("name") or "")
    if rid in DECISION_MAP:
        return DECISION_MAP[rid]
    if "SGLang" in name:
        return "decided:out_of_scope"          # V5 只做 vLLM
    if name.startswith("-"):
        return "decided:not_written"           # 语料无样本，不猜
    if str((p.get("value_rule") or {}).get("kind") or "") == "未知":
        return "decided:not_written"
    return "pending:decision"


def _param_owner(p: Dict[str, Any], flag_to_key: Dict[str, str], env_to_key: Dict[str, str]) -> str:
    vr = p.get("value_rule") or {}
    text = " ".join([str(p.get("name") or "")] + [str(x) for x in (p.get("aliases") or [])]
                    + [str(vr.get("expr") or ""), str(p.get("controls") or "")])
    for flag in FLAG_RX.findall(text):
        if flag in flag_to_key:
            return "param_meta:%s" % flag_to_key[flag]
    for env in ENV_RX.findall(text):
        if env in env_to_key:
            return "param_meta:%s" % env_to_key[env]
    for f in sorted(INPUT_FIELDS):
        if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(f), text):
            return "input:%s" % f
    for flag in FLAG_RX.findall(text):
        if flag in DOCKER_FLAGS:
            return "template:docker"
        if flag in HOST_DERIVED:
            return "planner:hosts"
        return "template:serve"
    for env in ENV_RX.findall(text):
        if env.startswith(POOL_PREFIX):
            return "policy:pool_policy"
        return "template:env"
    # 兜底：按取值规则的类型归到实现层（具体函数后续细化）
    kind = str(vr.get("kind") or "")
    if kind == "常量":
        return "template:constant"
    if kind == "公式":
        return "planner:formula"
    if kind == "查表":
        return "template:serve"
    return "pending:generate"


def _params(legacy: Path) -> List[Dict[str, Any]]:
    params = yaml.safe_load((legacy / "13_输入参数总表_v2.yaml").read_text(encoding="utf-8"))
    meta = json.loads((REPO_ROOT / "kv_navigator" / "data" / "param_meta.json").read_text(encoding="utf-8"))
    flag_to_key, env_to_key = {}, {}
    for rec in meta.get("records") or []:
        for t in rec.get("target") or []:
            if t.get("kind") == "flag" and t.get("flag"):
                flag_to_key[t["flag"]] = rec["key"]
            if t.get("kind") == "env" and t.get("env"):
                env_to_key[t["env"]] = rec["key"]
    out = []
    for p in params or []:
        rid = str(p.get("id") or "")
        vr = p.get("value_rule") or {}
        kind = str(vr.get("kind") or "")
        disp = str(p.get("disposition") or "")
        if kind == "未知" or p.get("pending_decision"):
            target, owner = "P", _param_decision(p)
        elif kind in ("公式", "查表", "常量"):
            target, owner = "G", _param_owner(p, flag_to_key, env_to_key)
        else:
            target, owner = "I", "input:%s" % (p.get("name") or rid)
        text = " ".join(str(p.get(k) or "") for k in ("layer", "controls", "name"))
        out.append({
            "id": rid, "source": "param", "name": p.get("name") or "",
            "kind": disp, "level": "", "target": target,
            "layer": _layer(text), "category": _category(text),
            "priority": "P0" if "必填" in disp else ("P1" if "高级" in disp else "P2"),
            "status": _status(owner, target), "owner": owner, "repair": "",
            "relation": vr.get("expr") or "", "evidence": p.get("condition") or "",
        })
    return out


def _open_issues(legacy: Path) -> List[Dict[str, Any]]:
    doc = yaml.safe_load((legacy / "12_对抗_第7-10轮.yaml").read_text(encoding="utf-8"))
    out = []
    for x in doc.get("open_issues") or []:
        rid = str(x.get("id") or "")
        out.append({
            "id": rid, "source": "open_issue", "name": str(x.get("issue") or "")[:160],
            "kind": "open_issue", "level": "待决", "target": "P",
            "layer": _layer(str(x.get("issue") or "")), "category": _category(str(x.get("issue") or "")),
            "priority": "P0", "status": "active", "owner": "decided:%s" % rid, "repair": "",
            "relation": str(x.get("issue") or ""), "evidence": "",
        })
    return out


def _dump(path: Path, source: str, entries: List[Dict[str, Any]]) -> str:
    text = yaml.safe_dump({"schema": "kv-legacy-rules/1", "source": source, "entries": entries},
                          allow_unicode=True, sort_keys=False, default_flow_style=False)
    path.write_text(text, encoding="utf-8", newline="\n")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导入旧规则资产到内核注册表")
    ap.add_argument("--legacy", default=str(DEFAULT_LEGACY))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    legacy = Path(a.legacy)
    if not legacy.is_dir():
        print("LEGACY_DIR_NOT_FOUND", legacy)
        return 2
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {
        "mutex.yaml": ("互斥与依赖规则.yaml", _mutex(legacy)),
        "startup.yaml": ("启动关键规则.yaml", _startup(legacy)),
        "params.yaml": ("13_输入参数总表_v2.yaml", _params(legacy)),
        "open_issues.yaml": ("12_对抗_第7-10轮.yaml", _open_issues(legacy)),
    }
    total = 0
    for name, (source, entries) in groups.items():
        # 固定按 id 排序：源文件里的 dict/set 顺序不稳定，会让 --check 随机报 STALE
        entries = sorted(entries, key=lambda e: str(e.get("id") or ""))
        total += len(entries)
        if a.check:
            cur = (out_dir / name).read_text(encoding="utf-8") if (out_dir / name).is_file() else ""
            expect = yaml.safe_dump({"schema": "kv-legacy-rules/1", "source": source, "entries": entries},
                                    allow_unicode=True, sort_keys=False, default_flow_style=False)
            if cur != expect:
                print("LEGACY_REGISTRY_STALE", name)
                return 1
        else:
            _dump(out_dir / name, source, entries)
    print("LEGACY_REGISTRY_OK" if a.check else "LEGACY_REGISTRY_IMPORTED", "entries=%d" % total, "out=%s" % out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
