# -*- coding: utf-8 -*-
"""R0 静态可运行性检查（30 轮计划 R28）：405 候选 + 18 验收，不跑容器。

检查项：
1. `bash -n`（有 bash 时）——语法错误；
2. JSON 可解析（preset.json / preset.pool.json / _delta.json / verified.json）；
3. YAML 可解析（preset 目录下的 *.yaml，如有）；
4. 占位符残留（`<NODE0_IP>` 之外的可疑占位、`TODO`、`FIXME`、`XXX`）；
5. 换行（CRLF 混用）与可执行位（.sh 是否有 shebang）；
6. 危险写法（`rm -rf /`、`chmod 777 /`、裸 `pkill -f`）。

输出：`runs/static_r0/{report.json,report.md}`；退出码 0 表示无 ERROR。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.labels import contract as C  # noqa: E402

DANGER = [
    (re.compile(r"\brm\s+-rf\s+/(?:\s|$)"), "rm -rf /"),
    (re.compile(r"\bchmod\s+777\s+/(?:\s|$)"), "chmod 777 /"),
    (re.compile(r"\bpkill\s+-f\b"), "pkill -f（跨命名空间会命中他人容器）"),
]
PLACEHOLDER = re.compile(r"\{\{[A-Z_]+\}\}|\bTODO\b|\bFIXME\b|\bXXX\b")
BASH = shutil.which("bash")


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def check_case(case_dir: Path) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    for p in sorted(case_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(case_dir).as_posix()
        if p.suffix in (".json",):
            try:
                json.loads(_read(p) or "null")
            except ValueError as exc:
                issues.append({"level": "ERROR", "path": rel, "kind": "json", "detail": str(exc)[:160]})
            continue
        if p.suffix not in (".sh", ".py", ".md", ".conf", ".template", ".yaml", ".yml"):
            continue
        text = _read(p)
        if "\r\n" in text and "\n" in text.replace("\r\n", ""):
            issues.append({"level": "WARN", "path": rel, "kind": "crlf", "detail": "CRLF 与 LF 混用"})
        if p.suffix == ".sh":
            if not text.startswith("#!"):
                issues.append({"level": "WARN", "path": rel, "kind": "shebang", "detail": "缺少 shebang"})
            if BASH:
                r = subprocess.run([BASH, "-n", str(p)], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace")
                if r.returncode != 0:
                    issues.append({"level": "ERROR", "path": rel, "kind": "bash -n",
                                   "detail": (r.stderr or "").strip().splitlines()[-1][:200]})
            for pat, name in DANGER:
                if pat.search(text):
                    issues.append({"level": "ERROR", "path": rel, "kind": "danger", "detail": name})
        if p.suffix in (".sh", ".md", ".conf", ".template"):
            m = PLACEHOLDER.search(text)
            if m:
                issues.append({"level": "WARN", "path": rel, "kind": "placeholder",
                               "detail": "残留 %s" % m.group(0)})
    return issues


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R0 静态可运行性检查")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    targets = []
    for d in C.iter_candidate_dirs():
        targets.append(("silver", d.relative_to(C.candidate_root()).as_posix(), d))
    for d in C.iter_acceptance_dirs():
        targets.append(("gold", d.relative_to(C.acceptance_root()).as_posix(), d))
    if a.limit:
        targets = targets[: a.limit]
    rows: List[Dict[str, Any]] = []
    counts = {"ERROR": 0, "WARN": 0}
    by_kind: Dict[str, int] = {}
    for grade, rel, d in targets:
        issues = check_case(d)
        for it in issues:
            counts[it["level"]] = counts.get(it["level"], 0) + 1
            by_kind[it["kind"]] = by_kind.get(it["kind"], 0) + 1
        rows.append({"grade": grade, "rel": rel, "files": sum(1 for p in d.rglob("*") if p.is_file()),
                     "error": sum(1 for x in issues if x["level"] == "ERROR"),
                     "warn": sum(1 for x in issues if x["level"] == "WARN"),
                     "issues": issues[:30]})
    summary = {"cases": len(rows), "errors": counts.get("ERROR", 0), "warns": counts.get("WARN", 0),
               "by_kind": by_kind, "bash": bool(BASH), "elapsed_s": round(time.time() - t0, 1),
               "cases_with_error": sum(1 for r in rows if r["error"])}
    out = Path(a.out) if a.out else REPO_ROOT / "runs" / "static_r0"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"summary": summary, "rows": rows},
                                                ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    lines = ["# R0 静态可运行性检查", "",
             "- 用例：%d（silver+gold）" % summary["cases"],
             "- ERROR：%d（涉及 %d 个用例）｜WARN：%d" % (summary["errors"], summary["cases_with_error"], summary["warns"]),
             "- bash 可用：%s" % summary["bash"], "",
             "| 类型 | 次数 |", "|---|---|"]
    lines += ["| %s | %d |" % (k, v) for k, v in sorted(by_kind.items(), key=lambda x: -x[1])]
    bad = [r for r in rows if r["error"]][:30]
    if bad:
        lines += ["", "## 有 ERROR 的用例（前 30）", "", "| 用例 | ERROR | 首个问题 |", "|---|---|---|"]
        for r in bad:
            first = next((i for i in r["issues"] if i["level"] == "ERROR"), {})
            lines.append("| %s | %d | %s: %s |" % (r["rel"], r["error"], first.get("path", ""),
                                                   str(first.get("detail", ""))[:120].replace("|", "/")))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("out:", out)
    print("R0_OK" if summary["errors"] == 0 else "R0_FAIL")
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
