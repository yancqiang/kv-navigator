# -*- coding: utf-8 -*-
"""冻结 03_候选 / 04_验收 基线，生成可复核的 manifest。

设计原则：
- 03_候选、04_验收 是只读标签基线；本工具只读，不改任何文件。
- manifest 记录每个候选/验收用例的树哈希、分类、工具哈希和已知检查结果。
- 同一份基线重复运行必须得到同一份 manifest（除 created_at 外）。
- `--check` 用当前磁盘重算并与 manifest 对比，供 CI/迭代前确认基线未漂移。

用法：
    python tools/freeze_baseline.py                 # 生成 ci/07_标签/manifest.json
    python tools/freeze_baseline.py --check         # 只校验当前磁盘与 manifest 是否一致
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "ci" / "07_标签"
MANIFEST = OUT_DIR / "manifest.json"
CHECKS = OUT_DIR / "baseline_checks.json"

SKIP_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_SUFFIX = {".pyc", ".pyo"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        if p.suffix in SKIP_SUFFIX or p.name == ".DS_Store":
            continue
        yield p


def tree_hash(root: Path) -> Dict[str, str]:
    return {p.relative_to(root).as_posix(): _sha256(p) for p in _files(root)}


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for rel, sha in tree_hash(root).items():
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _preset_meta(preset: Path) -> Dict[str, Any]:
    try:
        data = json.loads(preset.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    points = data.get("points") or {}
    default = data.get("default_point") or ""
    point = points.get(default) if isinstance(points, dict) else {}
    return {
        "preset": data.get("preset"),
        "label": data.get("label"),
        "default_point": default,
        "hardware": data.get("hardware") or (point or {}).get("hardware"),
        "strategy": data.get("strategy") or (point or {}).get("strategy"),
        "image": ((point or {}).get("docker_image") or (data.get("image") or {}).get("vllm")),
    }


def _classify(rel: Path) -> Dict[str, Any]:
    parts = rel.parts
    generation = parts[0].replace("_recipes", "") if parts else ""
    model = parts[1] if len(parts) > 1 else ""
    recipe = parts[2] if len(parts) > 2 else ""
    pool = ""
    for token in ("memcache", "mooncake"):
        if token in recipe.lower() or token in rel.as_posix().lower():
            pool = token
            break
    return {"generation": generation, "model": model, "recipe": recipe, "pool": pool}


def _candidates() -> List[Dict[str, Any]]:
    root = REPO_ROOT / "ci" / "03_候选"
    out: List[Dict[str, Any]] = []
    for preset in sorted(root.rglob("preset.json")):
        case = preset.parent
        rel = case.relative_to(root)
        meta = _preset_meta(preset)
        item = {
            "path": rel.as_posix(),
            "preset_sha256": _sha256(preset),
            "tree_sha256": tree_digest(case),
            "files": len(list(_files(case))),
            **_classify(rel),
            **meta,
        }
        out.append(item)
    return out


def _acceptance(candidates: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    root = REPO_ROOT / "ci" / "04_验收" / "A3_recipes_accept"
    out: List[Dict[str, Any]] = []
    if not root.is_dir():
        return out
    for case in sorted(root.glob("*/*")):
        if not case.is_dir() or case.parent.name == "_verified":
            continue
        rel = case.relative_to(root)
        digest = tree_digest(case)
        # 03 根下多一层 A3_recipes；04 的路径从模型开始
        cand = candidates.get("A3_recipes/" + rel.as_posix())
        verified = root / "_verified" / rel / "verified.json"
        v: Dict[str, Any] = {}
        if verified.is_file():
            try:
                v = json.loads(verified.read_text(encoding="utf-8"))
            except ValueError:
                v = {"status": "INVALID_JSON"}
        out.append({
            "path": rel.as_posix(),
            "tree_sha256": digest,
            "files": len(list(_files(case))),
            "candidate_tree_sha256": (cand or {}).get("tree_sha256"),
            "identical_to_candidate": bool(cand and cand.get("tree_sha256") == digest),
            "verified_status": v.get("status"),
            "verified_content_hash": v.get("content_hash"),
            "verified_stale": v.get("stale"),
        })
    return out


def _tool_hashes() -> Dict[str, str]:
    rels = [
        "ci/02_工具/gen_a3_recipes.py",
        "ci/02_工具/make_accept.py",
        "ci/02_工具/diff_chain.py",
        "ci/02_工具/check_deployable.py",
        "ci/02_工具/impact.py",
        "ci/02_工具/bundle_snapshot.py",
        "tools/freeze_baseline.py",
    ]
    out: Dict[str, str] = {}
    for rel in rels:
        p = REPO_ROOT / rel
        if p.is_file():
            out[rel] = _sha256(p)
    return out


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def build() -> Dict[str, Any]:
    candidates = _candidates()
    by_path = {c["path"]: c for c in candidates}
    acceptance = _acceptance(by_path)
    checks: Dict[str, Any] = {}
    if CHECKS.is_file():
        try:
            checks = json.loads(CHECKS.read_text(encoding="utf-8"))
        except ValueError:
            checks = {"error": "baseline_checks.json 不是合法 JSON"}
    trees = {}
    for rel in ("ci/03_候选", "ci/04_验收", "ci/08_快照", "01_知识库补齐",
                "templates", "audit", "recipes"):
        p = REPO_ROOT / rel
        if p.is_dir():
            trees[rel] = {"digest": tree_digest(p), "files": len(list(_files(p)))}
    return {
        "schema": "kv-baseline/1",
        "baseline_id": "baseline-20270103",
        "parent_commit": _git_head(),
        "policy": {
            "read_only": ["ci/03_候选", "ci/04_验收"],
            "rule": "不改 03_候选/04_验收；差异只改 kv_navigator/生成器；变更必须重建并更新 manifest",
        },
        "counts": {
            "candidates": len(candidates),
            "acceptance_cases": len(acceptance),
            "verified_cases": sum(1 for a in acceptance if a.get("verified_status")),
            "accept_identical_to_candidate": sum(1 for a in acceptance if a.get("identical_to_candidate")),
        },
        "trees": trees,
        "candidates": candidates,
        "acceptance": acceptance,
        "tools": _tool_hashes(),
        "known_checks": checks,
    }


def check(manifest: Dict[str, Any]) -> int:
    current = build()
    bad: List[str] = []
    for key in ("counts", "trees", "tools"):
        if current.get(key) != manifest.get(key):
            bad.append(key)
    cur_c = {c["path"]: c for c in current["candidates"]}
    old_c = {c["path"]: c for c in manifest.get("candidates") or []}
    if set(cur_c) != set(old_c):
        bad.append("candidate_paths")
    else:
        for path, old in old_c.items():
            if cur_c[path].get("tree_sha256") != old.get("tree_sha256"):
                bad.append("candidate:" + path)
                if len(bad) > 20:
                    break
    cur_a = {a["path"]: a for a in current["acceptance"]}
    old_a = {a["path"]: a for a in manifest.get("acceptance") or []}
    if set(cur_a) != set(old_a):
        bad.append("acceptance_paths")
    else:
        for path, old in old_a.items():
            if cur_a[path].get("tree_sha256") != old.get("tree_sha256"):
                bad.append("acceptance:" + path)
                if len(bad) > 40:
                    break
    if bad:
        print("BASELINE_STALE")
        for x in bad[:40]:
            print("  -", x)
        return 1
    print("BASELINE_OK candidates=%d acceptance=%d verified=%d" % (
        current["counts"]["candidates"], current["counts"]["acceptance_cases"],
        current["counts"]["verified_cases"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="冻结/校验 03_候选 + 04_验收 基线")
    ap.add_argument("--check", action="store_true", help="只校验当前磁盘与 manifest")
    ap.add_argument("--out", default=str(MANIFEST))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.check:
        if not out.is_file():
            print("BASELINE_MISSING", out)
            return 2
        return check(json.loads(out.read_text(encoding="utf-8")))
    manifest = build()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    print("BASELINE_FROZEN candidates=%d acceptance=%d verified=%d identical=%d out=%s" % (
        manifest["counts"]["candidates"], manifest["counts"]["acceptance_cases"],
        manifest["counts"]["verified_cases"], manifest["counts"]["accept_identical_to_candidate"], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
