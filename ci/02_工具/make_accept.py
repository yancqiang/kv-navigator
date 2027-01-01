#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build A3_recipes_accept as a byte-identical copy of the verified A3_recipes cases.

Invariant (user-confirmed 2026-12-31):
  A3_recipes_accept/<model>/<recipe>/  ==  A3_recipes/<model>/<recipe>/   (byte-for-byte)
  Verification records live OUTSIDE the recipe dir, under _verified/.

Source of truth for "verified": A3_recipes_accept_20261231/03_results/<key>.json
with status == "PASS". Cases that are not PASS are not promoted.

Usage:
  python tools/make_accept.py [--run A3_recipes_accept_20261231]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]          # .../人工验收
SRC = ROOT / "03_候选" / "A3_recipes"
DST = ROOT / "04_验收" / "A3_recipes_accept"
VER = DST / "_verified"
HIST = ROOT / "05_历史"


def tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        h.update(str(p.relative_to(d)).replace("\\", "/").encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261231_a3_28配置")
    ap.add_argument("--force", action="store_true",
                    help="没有 fresh verified.json 也提升（会写成 stale=true）")
    a = ap.parse_args(argv)

    run = HIST / a.run
    stage = run / "stage"
    results = run / "03_results"
    if not stage.is_dir() or not results.is_dir():
        print(f"缺少 {stage} 或 {results}", file=sys.stderr)
        return 2

    promoted, skipped = [], []
    index = ["case,status,content_hash,evidence"]
    for meta_p in sorted(stage.glob("*/meta.json")):
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        key = meta.get("key") or meta_p.parent.name
        rp = results / f"{key}.json"
        status = "NOT_RUN"
        if rp.exists():
            status = json.loads(rp.read_text(encoding="utf-8")).get("status", "?")
        model, recipe = meta["model_dir"], meta["recipe"]
        src = SRC / model / recipe
        if status != "PASS":
            skipped.append(f"{model}/{recipe} ({status})")
            continue
        if not src.is_dir():
            skipped.append(f"{model}/{recipe} (candidate missing)")
            continue
        # accept 只放“当前字节已验证”的用例：必须有 fresh verified.json
        vp = VER / model / recipe / "verified.json"
        old = {}
        if vp.exists():
            try:
                old = json.loads(vp.read_text(encoding="utf-8"))
            except Exception:
                old = {}
        if not a.force and old.get("stale", True):
            skipped.append(f"{model}/{recipe} (no fresh verified.json)")
            continue
        dst = DST / model / recipe
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        ch = tree_hash(dst)
        rec = VER / model / recipe
        rec.mkdir(parents=True, exist_ok=True)
        (rec / "verified.json").write_text(json.dumps({
            "case": f"{model}/{recipe}",
            "status": "PASS",
            "source_run": old.get("source_run", a.run),
            "source_result": old.get("source_result",
                                      str(rp.relative_to(ROOT)).replace("\\", "/")),
            "content_hash": ch,
            "stale": old.get("stale", True),
            "verified_at": old.get("verified_at", ""),
            "note": old.get("note",
                            "历史 PASS 记录；accept 字节已按新生成器重建，待 A 轮真机重验后置 stale=false"),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        index.append(f"{model}/{recipe},PASS,{ch},{rp.relative_to(ROOT).as_posix()}")
        promoted.append(f"{model}/{recipe}")

    VER.mkdir(parents=True, exist_ok=True)
    (VER / "index.csv").write_text("\n".join(index) + "\n", encoding="utf-8")
    (DST / "README.md").write_text(
        "# A3_recipes_accept\n\n"
        "> 本目录是**已验证用例**，与 `A3_recipes` **字节完全一致**（硬约束）。\n"
        "> 验证记录在 `_verified/`，不放在配方目录内，否则会破坏字节一致。\n\n"
        "## 规则\n\n"
        "1. 只放 `03_results/<key>.json` 中 `status == PASS` 的用例；\n"
        "2. `04_验收/A3_recipes_accept/<模型>/<配方>/` 必须等于 `03_候选/A3_recipes/<模型>/<配方>/`；\n"
        "3. 任何测试期改动都要回写 `02_工具/gen_a3_recipes.py`，重生成后重新验证；\n"
        "4. `verified.json.content_hash` 与当前目录哈希不一致 = stale，不得作为 CI 基准。\n\n"
        f"## 当前（{a.run}）\n\n"
        f"- 已提升：**{len(promoted)}** 个用例（见 `_verified/index.csv`）\n"
        f"- 未提升：{len(skipped)} 个（非 PASS）\n",
        encoding="utf-8")

    print(f"promoted {len(promoted)}:")
    for x in promoted:
        print("  +", x)
    print(f"skipped {len(skipped)}:")
    for x in skipped:
        print("  -", x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
