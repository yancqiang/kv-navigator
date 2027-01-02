# -*- coding: utf-8 -*-
"""规则覆盖门禁：624 条旧资产是否都有归属（rule/gate/test/input/pending/superseded）。

CI 用法：
    python tools/check_rule_coverage.py            # 有 broken 即 FAIL
    python tools/check_rule_coverage.py --json     # 给流水线消费
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.rules import coverage  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="规则覆盖门禁")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    c = coverage.check()
    if a.json:
        print(json.dumps(c, ensure_ascii=False, indent=2))
    else:
        print("total=%d active=%d pending=%d superseded=%d broken=%d rules=%d gates=%d"
              % (c["total"], c["active"], c["pending"], c["superseded"], len(c["broken"]),
                 c["rules"], c["gates"]))
        for b in c["broken"][:40]:
            print("  -", b)
    if c["broken"]:
        print("RULE_COVERAGE_FAIL")
        return 1
    print("RULE_COVERAGE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
