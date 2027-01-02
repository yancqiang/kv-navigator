# -*- coding: utf-8 -*-
"""分侧 leave-one-out：隐藏每条 recipe，用剩余语料重建，再与官方逐参数比对。

用法（仓库根目录）：
    python tools/leave_one_out.py                 # 全量 202 条
    python tools/leave_one_out.py --limit 20      # 抽样
    python tools/leave_one_out.py --backend mooncake

输出：runs/loo_<时间戳>/{report.json, report.md}
退出码：0 全部成功生成 / 1 有失败用例。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator import loo  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="分侧 leave-one-out 自恢复")
    ap.add_argument("--backend", default="memcache", choices=["memcache", "mooncake"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out_dir = Path(a.out) if a.out else REPO_ROOT / "runs" / ("loo_%s" % time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    result = loo.run_all(backend=a.backend, limit=a.limit)
    (out_dir / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    s = result["summary"]
    lines = ["# Leave-one-out 自恢复报告", "",
             "- 用例：%d（成功 %d / 失败 %d），侧数 %d" % (s["cases"], s["ok"], s["failed"], s["sides"]),
             "- flag F1：%.3f" % s["avg_flag_f1"],
             "- env F1：%.3f" % s["avg_env_f1"],
             "- A 类（内核参数）F1：%.3f" % s["avg_a_class_f1"],
             "- F1≥0.8 的比例：%.1f%%" % (100 * s["pass_rate_f1_80"]), ""]
    if "avg_flag_recall" in s:
        lines.insert(4, "- flag recall：%.3f；env recall：%.3f；A 类 recall：%.3f"
                     % (s["avg_flag_recall"], s.get("avg_env_recall", 0.0), s.get("avg_a_class_recall", 0.0)))
    if "avg_minimal_flag_recall" in s:
        lines.insert(5, "- 最小可跑 flag recall：%.3f；模板 lift：%+.3f"
                     % (s["avg_minimal_flag_recall"], s.get("lift_flag_recall", 0.0)))
    lines += ["", "| 代次 | 平均 flag F1 |", "|---|---|"]
    lines += ["| %s | %.3f |" % (k, v) for k, v in s["by_gen"].items()]
    fails = [x for x in result["results"] if not x.get("ok")]
    if fails:
        lines += ["", "## 失败用例", "", "| recipe | 错误 |", "|---|---|"]
        lines += ["| %s | %s |" % (x["recipe"], "；".join(x.get("errors") or [])[:160]) for x in fails]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(s, ensure_ascii=False))
    print("LOO_OK" if s["failed"] == 0 else "LOO_FAIL", "out=%s" % out_dir)
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
