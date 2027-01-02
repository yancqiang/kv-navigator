#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 06_验证 里 PASS 的用例提升到 04_验收（候选的字节拷贝）。

唯一真相源：`06_验证/<run_id>/<模型>/<配方>/result.json` 的 `verdict`。
  * `verdict == PASS` 才提升；BLOCKED / FAILED / SKIP 一律不进验收；
  * 已有 `verified.json` 的 `content_hash` 与当前候选不一致 = 候选在验证后变过，
    本次 PASS 不能证明当前字节，不提升（需重跑）；
  * accept 必须与候选**字节 0 差异**；验证记录放 `_verified/`（配方目录外）。

用法：
  python 02_工具/make_accept.py [--run 20270101_a3_new_cases] [--dry-run] [--prune]

  --run     不填则取 06_验证 下最新的 run 目录
  --dry-run 只打印判定，不动盘
  --prune   把「本次非 PASS 但已在 accept」的用例从 accept/_verified 删除
            （默认只打印 REMOVE? 清单，不删）
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]          # .../ci
SRC = ROOT / "03_候选" / "A3_recipes"
DST = ROOT / "04_验收" / "A3_recipes_accept"
VER = DST / "_verified"
RUNS = ROOT / "06_验证"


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


def read_json(p: Path, default=None):
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def pick_run(name: str | None) -> Path | None:
    if name:
        d = RUNS / name
        return d if d.is_dir() else None
    if not RUNS.is_dir():
        return None
    runs = [d for d in sorted(RUNS.iterdir())
            if d.is_dir() and any(d.glob("*/*/result.json"))]
    return runs[-1] if runs else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="06_验证 下的 run 目录名；默认取最新")
    ap.add_argument("--dry-run", action="store_true", help="只打印判定，不动盘")
    ap.add_argument("--prune", action="store_true",
                    help="把本次非 PASS 但已在 accept 的用例删掉（默认只提示）")
    a = ap.parse_args(argv)

    run_dir = pick_run(a.run)
    if run_dir is None:
        print(f"找不到 run 目录（{RUNS}）", file=sys.stderr)
        return 2
    run_id = run_dir.name
    results = sorted(run_dir.glob("*/*/result.json"))
    if not results:
        print(f"{run_dir} 下没有 <模型>/<配方>/result.json", file=sys.stderr)
        return 2
    if not SRC.is_dir():
        print(f"找不到候选目录 {SRC}", file=sys.stderr)
        return 2

    today = datetime.date.today().isoformat()
    promoted, skipped, remove = [], [], []
    for rp in results:
        data = read_json(rp, {}) or {}
        case = data.get("case") or f"{rp.parent.parent.name}/{rp.parent.name}"
        status = str(data.get("verdict") or data.get("status") or "?")
        cand, acc = SRC / case, DST / case
        vp = VER / case / "verified.json"

        if status != "PASS":
            skipped.append(f"{case} ({status})")
            if acc.is_dir():
                remove.append(f"{case} ({status})")
            continue
        if not cand.is_dir():
            skipped.append(f"{case} (candidate missing)")
            continue

        ch = tree_hash(cand)
        old = read_json(vp, {}) or {}
        if old.get("content_hash") and old["content_hash"] != ch:
            # 候选在验证之后变过：本次 PASS 证明的不是当前字节
            skipped.append(f"{case} (候选已变更，hash 漂移，需重跑)")
            continue

        if a.dry_run:
            promoted.append(f"{case} (dry-run)")
            continue

        if acc.exists():
            shutil.rmtree(acc)
        shutil.copytree(cand, acc)
        vp.parent.mkdir(parents=True, exist_ok=True)
        detail = data.get("stage") or "pool %s / warmup %s / 1+1 %s" % (
            (data.get("pool") or {}).get("status", "?"),
            (data.get("warmup") or {}).get("status", "?"),
            (data.get("one_plus_one") or {}).get("status", "?"))
        note = old.get("note") or f"{run_id} 真机 PASS：{detail}"
        # 分层指纹 + 运行时覆盖：以后 impact.py 靠它们判断"改一行到底要不要重验"
        rec = {
            "case": case,
            "status": "PASS",
            "source_run": run_id,
            "source_result": rp.relative_to(ROOT).as_posix(),
            "content_hash": tree_hash(acc),
            "stale": False,
            "verified_at": str(data.get("updated_at") or today)[:10],
            "note": note,
        }
        sys.path.insert(0, str(HERE))
        try:
            from impact import group_hashes
            rec["aspects"] = group_hashes(acc)
        except Exception:
            pass
        # 版本锁：验收绑定「生成器版本 + 基线版本 + 门禁版本」，版本不符时该 PASS 不再可信
        try:
            rec["generator_commit"] = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True,
                text=True, encoding="utf-8", errors="replace").stdout.strip() or None
        except OSError:
            rec["generator_commit"] = None
        try:
            sys.path.insert(0, str(ROOT.parent))
            from kv_navigator import __version__ as kvn_version
            rec["tool_version"] = kvn_version
        except Exception:
            rec["tool_version"] = None
        rec["gate_version"] = "static_gate+script_audit+pool_audit+startup_audit+envcheck+acceptance"
        rec["assets_hash"] = data.get("assets_hash") or None
        # 验收时显式覆盖过的变量：以后这些变量的默认值怎么改都不影响本用例。
        # 即使没有覆盖也写空 dict，impact.py 的 no-op 规则才可用。
        rec["runtime_env"] = data.get("runtime_env") or {}
        vp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
        promoted.append(case)

    if a.prune and not a.dry_run:
        for item in remove:
            case = item.split(" (")[0]
            for d in (DST / case, VER / case):
                if d.exists():
                    shutil.rmtree(d)

    # index.csv 从 _verified 全量重建（不丢其它 run 的用例）
    rows = ["case,status,content_hash,evidence"]
    for vp in sorted(VER.glob("*/*/verified.json")):
        v = read_json(vp, {}) or {}
        case = f"{vp.parent.parent.name}/{vp.parent.name}"
        rows.append(f"{case},{v.get('status', '?')},{v.get('content_hash', '')},"
                    f"{v.get('source_run', '')}")
    if not a.dry_run:
        VER.mkdir(parents=True, exist_ok=True)
        with open(VER / "index.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(rows) + "\n")
        with open(DST / "README.md", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                "# A3_recipes_accept\n\n"
                "> 本目录是**已验证用例**，与 `A3_recipes` **字节完全一致**（硬约束）。\n"
                "> 验证记录在 `_verified/`，不放在配方目录内，否则会破坏字节一致。\n\n"
                "## 规则\n\n"
                "1. 只放 `06_验证/<run>/<模型>/<配方>/result.json` 中 `verdict == PASS` 的用例；\n"
                "2. `04_验收/A3_recipes_accept/<模型>/<配方>/` 必须等于 `03_候选/A3_recipes/<模型>/<配方>/`；\n"
                "3. 任何测试期改动都要回写 `02_工具/gen_a3_recipes.py`，重生成后重新验证；\n"
                "4. `verified.json.content_hash` 与当前目录哈希不一致 = stale，不得作为 CI 基准。\n\n"
                f"## 当前（{run_id}）\n\n"
                f"- 已提升：**{len(promoted)}** 个用例（见 `_verified/index.csv`，共 "
                f"{len(rows) - 1} 条记录）\n"
                f"- 未提升：{len(skipped)} 个（非 PASS / 候选缺失 / hash 漂移）\n")

    tag = "（dry-run，未动盘）" if a.dry_run else ""
    print(f"run={run_id}{tag}")
    print(f"promoted {len(promoted)}:")
    for x in promoted:
        print("  +", x)
    print(f"skipped {len(skipped)}:")
    for x in skipped:
        print("  -", x)
    if remove:
        verb = "removed" if (a.prune and not a.dry_run) else "REMOVE?"
        print(f"{verb} {len(remove)}:（非 PASS 但已在 accept）")
        for x in remove:
            print("  !", x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
