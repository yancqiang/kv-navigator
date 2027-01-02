# -*- coding: utf-8 -*-
"""合成模板 CI：静态门禁 + 形态类（不占卡）。

口径与 ci/01_方法/05_变更影响面与分层验收.md 一致：
- serve 模板：指针必须可追源、侧实例非空；
- pool 模板：连接器角色/端口/启动顺序/env/容量归属必须完整（与模型无关，按 (池类型,代次,台数) 验一次）；
- router 模板：精确模板 argv 非空；合成模板必须有 p2p 连接器；
- env 模板：不能有未知占位符。

用法：
    python tools/template_ci.py            # 生成报告到 runs/template_ci_<时间戳>/
    python tools/template_ci.py --check    # 只返回退出码（CI）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator import knowledge_base as kb  # noqa: E402
from kv_navigator import template_registry as reg  # noqa: E402

ALLOWED_PLACEHOLDERS = {"${IFACE_NAME}", "${NODE_IP}", "${VISIBLE_DEVICES}"}
CAPACITY_OWNERS = {"provider", "holder", "worker", "master"}


def _check_serve(recipes: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    doc = reg.load("serve") or {}
    for t in doc.get("templates") or []:
        key = t.get("key") or {}
        rid = str(t.get("source_recipe") or "")
        if rid not in recipes:
            out.append({"class": t.get("verify_class"), "id": rid, "msg": "source_recipe 不在知识库"})
            continue
        _, insts = reg.resolve_side(t)
        if not insts:
            out.append({"class": t.get("verify_class"), "id": rid,
                        "msg": "%s 侧实例为空" % key.get("side")})
        if int((t.get("completeness") or {}).get("score") or 0) <= 0:
            out.append({"class": t.get("verify_class"), "id": rid, "msg": "完整度为 0"})
    for b in doc.get("borrows") or []:
        k = b.get("borrow_from") or {}
        if reg.serve_template(k.get("gen"), k.get("model"), k.get("shape"), k.get("side")) is None:
            out.append({"class": "serve:borrow", "id": str(b.get("key")),
                        "msg": "borrow_from 指向不存在的模板"})
    return out


def _check_pool() -> List[Dict[str, str]]:
    out = []
    for t in (reg.load("pool") or {}).get("templates") or []:
        cls = t.get("verify_class")
        conn = t.get("connector") or {}
        for side, want in (("p", "kv_producer"), ("d", "kv_consumer")):
            c = conn.get(side) or {}
            if not c.get("kv_connector"):
                out.append({"class": cls, "id": str(t.get("key")), "msg": "%s 侧连接器缺失" % side})
            elif c.get("kv_role") != want:
                out.append({"class": cls, "id": str(t.get("key")),
                            "msg": "%s 侧 kv_role=%s，应为 %s" % (side, c.get("kv_role"), want)})
        ports = t.get("ports") or {}
        if not ports:
            out.append({"class": cls, "id": str(t.get("key")), "msg": "ports 为空"})
        elif len(set(ports.values())) != len(ports):
            out.append({"class": cls, "id": str(t.get("key")), "msg": "ports 有重复值"})
        if not t.get("startup"):
            out.append({"class": cls, "id": str(t.get("key")), "msg": "startup 为空"})
        if not t.get("env"):
            out.append({"class": cls, "id": str(t.get("key")), "msg": "env 为空"})
        if t.get("capacity_owner") not in CAPACITY_OWNERS:
            out.append({"class": cls, "id": str(t.get("key")),
                        "msg": "capacity_owner=%r 非法" % t.get("capacity_owner")})
    return out


def _check_router() -> List[Dict[str, str]]:
    out = []
    for t in (reg.load("router") or {}).get("templates") or []:
        cls = t.get("verify_class")
        if t.get("synthesized"):
            if not ((t.get("p2p") or {}).get("kv_connector")):
                out.append({"class": cls, "id": str(t.get("key")), "msg": "合成 router 缺 p2p.kv_connector"})
        elif not t.get("argv"):
            out.append({"class": cls, "id": str(t.get("key")), "msg": "精确 router 的 argv 为空"})
    return out


def _check_env() -> List[Dict[str, str]]:
    out = []
    for t in (reg.load("env") or {}).get("templates") or []:
        cls = t.get("verify_class")
        env = t.get("env") or {}
        if not env:
            out.append({"class": cls, "id": str(t.get("key")), "msg": "env 为空"})
            continue
        for k, v in env.items():
            s = str(v)
            if s.startswith("${") and s not in ALLOWED_PLACEHOLDERS:
                out.append({"class": cls, "id": str(t.get("key")), "msg": "未知占位符 %s=%s" % (k, s)})
    return out


def run(check_only: bool = False) -> int:
    recipes = {r.recipe_id: r for r in kb.load_recipes()}
    failures = _check_serve(recipes) + _check_pool() + _check_router() + _check_env()
    by_class: Dict[str, Dict[str, int]] = defaultdict(lambda: {"checked": 0, "failed": 0})
    for layer, n in (("serve", len((reg.load("serve") or {}).get("templates") or [])),
                     ("pool", len((reg.load("pool") or {}).get("templates") or [])),
                     ("router", len((reg.load("router") or {}).get("templates") or [])),
                     ("env", len((reg.load("env") or {}).get("templates") or []))):
        by_class["layer:%s" % layer]["checked"] = n
    for f in failures:
        cls = f.get("class") or "unknown"
        by_class[cls]["checked"] += 1
        by_class[cls]["failed"] += 1

    report = {"ok": not failures, "checked": sum(v["checked"] for v in by_class.values()),
              "failures": failures, "classes": dict(sorted(by_class.items()))}
    if check_only:
        print("TEMPLATE_CI_OK" if report["ok"] else "TEMPLATE_CI_FAIL")
        for f in failures[:20]:
            print("  -", f)
        return 0 if report["ok"] else 1

    run_dir = REPO_ROOT / "runs" / ("template_ci_%s" % time.strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    lines = ["# 合成模板 CI 报告", "", "- 结论：%s" % ("PASS" if report["ok"] else "FAIL"),
             "- 检查项：%d" % report["checked"], ""]
    if failures:
        lines += ["| 形态类 | 模板 | 问题 |", "|---|---|---|"]
        lines += ["| %s | %s | %s |" % (f.get("class"), f.get("id"), f.get("msg")) for f in failures]
    else:
        lines.append("全部通过。")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("TEMPLATE_CI_%s" % ("OK" if report["ok"] else "FAIL"), "checked=%d" % report["checked"],
          "failures=%d" % len(failures), "out=%s" % run_dir)
    return 0 if report["ok"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="合成模板 CI（静态 + 形态类）")
    ap.add_argument("--check", action="store_true", help="只返回退出码")
    return run(ap.parse_args(argv).check)


if __name__ == "__main__":
    sys.exit(main())
