# -*- coding: utf-8 -*-
"""标签链 CI 门禁（30 轮计划 R29）：一条命令跑完标签相关门禁。

门禁项（可用 --only 选择）：

| 项 | 命令 | 通过判据 |
|---|---|---|
| baseline | `tools/freeze_baseline.py --check` | `BASELINE_OK` |
| index | `tools/build_label_index.py --check` | `INDEX_OK` |
| static | `tools/static_r0.py` | `R0_OK`（无 ERROR） |
| harness | `tools/label_harness.py` | fail=0 且 error=0（默认只跑 guided 全量；--quick 抽样） |
| diff | `tools/label_diff.py --all` | 仅报告（L0/L2/FAIL 计数，不作硬门禁） |

用法：
    python tools/label_ci.py --quick
    python tools/label_ci.py --only baseline,index,static
    python tools/label_ci.py            # 全量（较慢，几分钟）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

GATES = {
    "baseline": ([PY, "tools/freeze_baseline.py", "--check"], "BASELINE_OK"),
    "index": ([PY, "tools/build_label_index.py", "--check"], "INDEX_OK"),
    "static": ([PY, "tools/static_r0.py"], "R0_OK"),
    "harness": ([PY, "tools/label_harness.py", "--jobs", "4", "--with-recipe-id"], "HARNESS_OK"),
    "diff": ([PY, "tools/label_diff.py", "--all", "--jobs", "4"], "DIFF_OK"),
}


def run(name: str, args: List[str], expect: str, timeout: int = 3600) -> Dict[str, object]:
    t0 = time.time()
    try:
        p = subprocess.run(args, cwd=str(REPO_ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        ok = expect in out and p.returncode == 0
        tail = [line for line in out.strip().splitlines() if line.strip()][-6:]
        return {"gate": name, "ok": ok, "rc": p.returncode, "expect": expect,
                "elapsed_s": round(time.time() - t0, 1), "tail": tail}
    except subprocess.TimeoutExpired:
        return {"gate": name, "ok": False, "rc": -1, "expect": expect,
                "elapsed_s": round(time.time() - t0, 1), "tail": ["TIMEOUT"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="标签链 CI 门禁")
    ap.add_argument("--only", default="", help="逗号分隔：baseline,index,static,harness,diff")
    ap.add_argument("--quick", action="store_true", help="harness 抽样 40 例")
    ap.add_argument("--out", default="runs/label_ci")
    a = ap.parse_args(argv)
    names = [x.strip() for x in a.only.split(",") if x.strip()] or list(GATES)
    results = []
    for name in names:
        if name not in GATES:
            print("未知门禁:", name)
            return 2
        args, expect = list(GATES[name])
        if name == "harness" and a.quick:
            args = [PY, "tools/label_harness.py", "--jobs", "4", "--with-recipe-id",
                    "--limit", "40", "--out", "runs/label_ci/harness"]
        if name == "diff" and a.quick:
            args = [PY, "tools/label_diff.py", "--limit", "40", "--jobs", "4",
                    "--out", "runs/label_ci/diff"]
        print("== %s: %s" % (name, " ".join(args[1:])), flush=True)
        r = run(name, args, expect)
        print("   %s  %ss  %s" % ("PASS" if r["ok"] else "FAIL", r["elapsed_s"], " | ".join(r["tail"][-2:])),
              flush=True)
        results.append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"ok": all(r["ok"] for r in results if r["gate"] != "diff"),
               "gates": results, "quick": a.quick}
    (out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    print(json.dumps({"ok": summary["ok"],
                      "gates": {r["gate"]: r["ok"] for r in results}}, ensure_ascii=False))
    print("CI_OK" if summary["ok"] else "CI_FAIL")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
