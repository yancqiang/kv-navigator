#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三件套快照对拍：同一组输入每次生成，逐文件哈希与基线比较。

用途：kv_navigator 迭代后，确认生成物只变了该变的；CI 用它拦住"生成器漂移"。
  python ci/02_工具/bundle_snapshot.py            # 与 ci/08_快照/snapshot.json 比较
  python ci/02_工具/bundle_snapshot.py --update   # 重新记录基线（人工确认后）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CI = HERE.parent
ROOT = CI.parent
INPUTS = CI / "08_快照" / "inputs"
SNAPSHOT = CI / "08_快照" / "snapshot.json"


def tree_hash(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode not in (0, 10):
        raise SystemExit("命令失败 rc=%d：%s\n%s\n%s" % (proc.returncode, " ".join(cmd),
                                                        (proc.stdout or "")[-800:], (proc.stderr or "")[-800:]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="重新记录快照基线")
    a = ap.parse_args(argv)
    cases = sorted(INPUTS.glob("*.json"))
    if not cases:
        print("SNAPSHOT_NO_INPUTS", INPUTS)
        return 2
    result = {}
    tmp = Path(tempfile.mkdtemp(prefix="kvn_snapshot_"))
    try:
        for case in cases:
            plan = tmp / (case.stem + ".plan.yaml")
            out = tmp / case.stem
            run([sys.executable, "-m", "kv_navigator", "plan", "--input", str(case), "--out", str(plan)])
            run([sys.executable, "-m", "kv_navigator", "gen", "--plan", str(plan), "--out", str(out), "--no-timestamp"])
            result[case.stem] = tree_hash(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if a.update or not SNAPSHOT.is_file():
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8", newline="\n")
        print("SNAPSHOT_UPDATED cases=%d out=%s" % (len(result), SNAPSHOT))
        return 0

    base = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    bad = []
    for name in sorted(set(base) | set(result)):
        if name not in base:
            bad.append("%s：新增用例（基线没有）" % name)
            continue
        if name not in result:
            bad.append("%s：用例消失" % name)
            continue
        a, b = base[name], result[name]
        for rel in sorted(set(a) | set(b)):
            if rel not in a:
                bad.append("%s：新增文件 %s" % (name, rel))
            elif rel not in b:
                bad.append("%s：删除文件 %s" % (name, rel))
            elif a[rel] != b[rel]:
                bad.append("%s：内容变化 %s" % (name, rel))
    if bad:
        print("SNAPSHOT_DIFF %d" % len(bad))
        for line in bad[:60]:
            print("  -", line)
        return 1
    print("SNAPSHOT_OK cases=%d files=%d" % (len(result), sum(len(v) for v in result.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
