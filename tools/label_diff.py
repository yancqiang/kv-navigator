# -*- coding: utf-8 -*-
"""标签对拍（30 轮计划 R7/R18）：把"生成器/发射器输出"与 `ci/03_候选` 逐文件对比并归因。

归因口径（可复核、不靠猜）：

| 归因 | 判据 |
|---|---|
| `upstream` | 该文件在基线 recipe 目录里也存在（原样拷贝：P*/D*/single_node/preset.json/recipe.md/README.md/points/） |
| `generator` | 基线 recipe 里没有该文件（生成器新增：00_env.sh/README.pool.md/pool/steps/preset.pool.json/_delta.json） |
| `missing-left` / `missing-right` | 只在一侧存在 |

用法：
    python tools/label_diff.py --case A3_recipes/GLM5.3/ascend_a3_w8a8c8_memcache_dram__ci_memcache
    python tools/label_diff.py --all --out runs/label_diff_r7
    python tools/label_diff.py --all --compat label-20270103
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.labels import contract as C  # noqa: E402
from kv_navigator.recipe_case import case_ir, emit_case, recipe_module  # noqa: E402

ATTRIBUTIONS = ("upstream", "generator", "missing-left", "missing-right")


def base_recipe_dir(generation: str, base_recipe: str) -> Path:
    """基线 recipe 目录（recipes/<gen>/<model>/<recipe>）。"""
    return REPO_ROOT / "recipes" / generation / Path(base_recipe)


def attribute(diff_path: str, generation: str, base_recipe: str) -> str:
    if diff_path.startswith("missing-left:"):
        return "missing-left"
    if diff_path.startswith("missing-right:"):
        return "missing-right"
    if diff_path.startswith("semantic:"):
        return "semantic"
    return "upstream" if (base_recipe_dir(generation, base_recipe) / diff_path).is_file() else "generator"


def diff_case(rel: str, *, compat: Tuple[str, ...] = (), keep_temp: bool = False) -> Dict[str, Any]:
    """对拍一个候选：IR 发射到临时目录，与 03_候选 的同一用例比较。"""
    gen = rel.split("/", 1)[0].replace("_recipes", "")
    case_name = Path(rel).name
    model = Path(rel).parts[1]
    label_dir = C.candidate_root() / rel
    delta = C.read_delta(label_dir)
    base = str(delta.get("derived_from") or "")
    pool = str(delta.get("pool") or "")
    out: Dict[str, Any] = {"rel": rel, "generation": gen, "model": model,
                           "case_name": case_name, "base_recipe": base, "pool": pool}
    if not base or not pool:
        out.update({"level": "SKIP", "reason": "缺 _delta.derived_from/pool"})
        return out
    model_part, _, recipe_part = base.partition("/")
    ir = case_ir(gen, base, pool)
    tmp = Path(tempfile.mkdtemp(prefix="kvn_diff_"))
    try:
        res = emit_case(ir, tmp, compat=compat)
        got = Path(res["case_dir"])
        cmp = C.compare_cases(got, label_dir)
        files: List[Dict[str, str]] = []
        for d in cmp["diffs"]:
            code = d["code"]
            path = d["path"]
            files.append({"code": code, "path": path,
                          "attribution": attribute(path, gen, base),
                          "detail": d.get("detail", "")})
        out.update({
            "level": cmp["level"],
            "files_left": cmp["files_left"],
            "files_right": cmp["files_right"],
            "diffs": files,
            "by_attribution": dict(collections.Counter(f["attribution"] for f in files)),
            "case_dir": str(got) if keep_temp else "",
        })
    except Exception as exc:  # noqa: BLE001 - 单例失败不拖垮批量
        out.update({"level": "ERROR", "reason": repr(exc)})
    finally:
        if not keep_temp:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def all_candidates() -> List[str]:
    base = C.candidate_root()
    return [d.relative_to(base).as_posix() for d in C.iter_candidate_dirs()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="标签对拍与差异归因")
    ap.add_argument("--case", default="", help="单个候选相对路径，如 A3_recipes/<model>/<case>")
    ap.add_argument("--all", action="store_true", help="全部 405 候选")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compat", default="", help="兼容标签版本，如 label-20270103")
    ap.add_argument("--out", default="")
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数（--all 时）")
    a = ap.parse_args(argv)
    compat = tuple(x.strip() for x in a.compat.split(",") if x.strip())
    rels = [a.case] if a.case else all_candidates()
    if a.limit:
        rels = rels[: a.limit]
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = [ex.submit(diff_case, r, compat=compat) for r in rels]
            for f in as_completed(futs):
                rows.append(f.result())
    else:
        for i, r in enumerate(rels):
            rows.append(diff_case(r, compat=compat))
            if (i + 1) % 25 == 0:
                print("  progress %d/%d  %.0fs" % (i + 1, len(rels), time.time() - t0), flush=True)
    rows.sort(key=lambda r: r["rel"])
    by_level = collections.Counter(r.get("level") for r in rows)
    by_attr = collections.Counter()
    file_hot = collections.Counter()
    for r in rows:
        for f in r.get("diffs") or []:
            by_attr[f["attribution"]] += 1
            file_hot[f["path"].split(":")[-1]] += 1
    summary = {"total": len(rows), "by_level": dict(by_level), "by_attribution": dict(by_attr),
               "top_files": file_hot.most_common(15), "compat": list(compat),
               "elapsed_s": round(time.time() - t0, 1)}
    out_dir = Path(a.out) if a.out else REPO_ROOT / "runs" / ("label_diff_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    lines = ["# 标签对拍与归因", "", "- 用例：%d" % summary["total"],
             "- 级别：%s" % json.dumps(summary["by_level"], ensure_ascii=False),
             "- 差异归因：%s" % json.dumps(summary["by_attribution"], ensure_ascii=False),
             "- 兼容开关：%s" % (",".join(compat) or "无"), "",
             "## 差异最多的文件", "", "| 文件 | 次数 |", "|---|---|"]
    lines += ["| %s | %d |" % (k, v) for k, v in summary["top_files"]]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("out:", out_dir)
    print("DIFF_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
