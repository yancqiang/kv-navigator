# -*- coding: utf-8 -*-
"""recipes.vllm.ai → `recipes/<代次>/<模型>/<recipe>/preset.json` 的抓取、校验与迁移。

代次口径（唯一）：910B=A2、910C=A3、950DT/950PR=A5；FP8/MXFP8/MXFP4/HiF8 只有 A5 支持。
把 A5 的低精度 recipe 放进 A2/A3 目录，上机会直接报「不支持 FP8」——本工具的
`GEN-DIR-MISMATCH` / `PRECISION-A5-ONLY` 就是拦这一类。

用法（在仓库根运行）：

    python tools/recipes_sync.py check                          # 校验本地 recipes
    python tools/recipes_sync.py check --verbose                # 连 INFO 一起看
    python tools/recipes_sync.py check --root recipes           # 指定其它 recipes 根

    python tools/recipes_sync.py fetch --url "<recipes.vllm.ai 链接>"
    python tools/recipes_sync.py fetch --model deepseek-ai/DeepSeek-V4.1-Flash --dry-run
    python tools/recipes_sync.py fetch --model deepseek-ai/DeepSeek-V4.1-Flash --preset ascend_a3_memcache_pool

    python tools/recipes_sync.py migrate --dry-run              # 扁平布局 → 代次分层

退出码：0 通过；1 有 E 级问题（或 fetch/migrate 有跳过项）。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kv_navigator.generation import (  # noqa: E402
    GEN_DIRS, Finding, audit, classify, iter_presets, load_preset)

BASE = "https://recipes.vllm.ai"
_ASCEND_PREFIX = "ascend_"
_CATALOG_RE = re.compile(r"^\s*- `([a-z0-9_]+)` — (.+?) \(([^)]*)\): `([^`]+)`")


# ------------------------------------------------------------------ 本地校验
def _catalog_ids(root: Path) -> Optional[set]:
    """catalog.yaml 里的 recipe_id 集合；没有 catalog 返回 None。"""
    path = root / "catalog.yaml"
    if not path.is_file():
        return None
    import yaml

    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    ids = set()
    for fam in doc.get("families") or []:
        for model in fam.get("models") or []:
            for quant in model.get("quants") or []:
                for rec in quant.get("recipes") or []:
                    if rec.get("recipe_id"):
                        ids.add(str(rec["recipe_id"]))
    return ids


def check(root: Path, verbose: bool = False) -> int:
    findings: List[Tuple[str, Finding]] = []
    ids = set()
    counts = {g: 0 for g in GEN_DIRS}
    flat: List[str] = []
    seen: Dict[str, List[str]] = {}

    for preset, gen in iter_presets(root):
        rel = preset.relative_to(root).as_posix()
        name = preset.parent.name
        model = preset.parent.parent.name
        rid = "%s/%s" % (model, name)
        ids.add(rid)
        seen.setdefault(rid, []).append(gen or "扁平")
        if len(seen[rid]) == 2:
            findings.append((rel, Finding("E", "DUPLICATE-RECIPE",
                                          "%s 出现在多个代次目录（%s）；同一 recipe 只能有一份"
                                          % (rid, "、".join(seen[rid])))))
        if gen is None:
            flat.append(rel)
            findings.append((rel, Finding("E", "LAYOUT-FLAT",
                                          "未按代次分层，应为 recipes/<A2|A3|A5>/%s/%s/preset.json"
                                          % (model, name))))
        else:
            counts[gen] += 1
        try:
            data = load_preset(preset)
        except Exception as exc:  # noqa: BLE001 - 坏 preset 只报一条
            findings.append((rel, Finding("E", "PRESET-BROKEN", "preset.json 读不了：%s: %s"
                                          % (type(exc).__name__, exc))))
            continue
        for f in audit(data, name, gen):
            findings.append((rel, f))

    cat = _catalog_ids(root)
    if cat is None:
        findings.append(("catalog.yaml", Finding("W", "CATALOG-MISSING", "缺 catalog.yaml，界面三级目录会回退")))
    elif cat != ids:
        missing = sorted(ids - cat)
        extra = sorted(cat - ids)
        findings.append(("catalog.yaml", Finding(
            "E", "CATALOG-STALE",
            "catalog 与磁盘不一致（缺 %d 条、多 %d 条）；跑 python tools/build_recipe_catalog.py"
            % (len(missing), len(extra)) + (
                "；缺：" + "、".join(missing[:5]) if missing else "")
            + ("；多：" + "、".join(extra[:5]) if extra else ""))))

    errors = [x for x in findings if x[1].error]
    warns = [x for x in findings if x[1].level == "W"]
    infos = [x for x in findings if x[1].level == "I"]

    print("recipes 根：%s" % root)
    print("recipe 数：%d（A2 %d / A3 %d / A5 %d）" % (len(ids), counts["A2"], counts["A3"], counts["A5"]))
    for rel, f in errors + warns + (infos if verbose else []):
        print("  %-58s %s" % (rel, f))
    if flat:
        print("  提示：先跑 python tools/recipes_sync.py migrate 把扁平布局归位")
    print("结论：%s（E %d / W %d / I %d）" % ("FAIL" if errors else "PASS", len(errors), len(warns), len(infos)))
    return 1 if errors else 0


# ------------------------------------------------------------------ 抓取
def _get(url: str, tries: int = 3) -> str:
    import requests
    import urllib3

    urllib3.disable_warnings()
    last: Optional[Exception] = None
    for _ in range(tries):
        try:
            # recipes.vllm.ai 在办公网走代理证书，必须关校验（与其它抓取工具同口径）
            r = requests.get(url, timeout=60, verify=False)
            r.raise_for_status()
            return r.text
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2)
    raise RuntimeError("GET 失败 %s: %s" % (url, last))


def _parse_model(arg: str) -> Tuple[str, Optional[str]]:
    """`--model` 或 `--url` → (org/repo, 只看某个 preset 或 None)。"""
    if "://" in arg:
        u = urllib.parse.urlparse(arg)
        model = u.path.strip("/")
        preset = (urllib.parse.parse_qs(u.query).get("preset") or [None])[0]
        return model, preset
    return arg.strip().strip("/"), None


def catalog_of(model: str) -> List[Dict[str, str]]:
    md = _get("%s/%s.md" % (BASE, model))
    out = []
    for line in md.splitlines():
        m = _CATALOG_RE.match(line)
        if m and m.group(1).startswith(_ASCEND_PREFIX):
            out.append({"id": m.group(1), "label": m.group(2).strip(),
                        "meta": m.group(3).strip(), "query": m.group(4).strip()})
    return out


def _write_preset(path: Path, data: Dict[str, Any], dry_run: bool) -> bool:
    payload = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == payload:
        return False
    if dry_run:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8", newline="\n")
    return True


def fetch(args: argparse.Namespace) -> int:
    root: Path = args.root
    targets = args.url or args.model or []
    if not targets:
        print("需要 --model <org>/<repo> 或 --url <recipes.vllm.ai 链接>")
        return 2

    problems = 0
    created = 0
    for arg in targets:
        model, only = _parse_model(arg)
        if args.preset:
            only = args.preset
        entries = catalog_of(model)
        if only:
            entries = [e for e in entries if e["id"] == only]
        if not entries:
            print("!! %s 没有可抓的 ascend preset（%s）" % (model, only or "全部"))
            problems += 1
            continue
        print("\n== %s：%d 个 ascend preset%s" % (model, len(entries), "（仅 %s）" % only if only else ""))
        model_dir = model.split("/")[-1]
        for e in entries:
            pid = e["id"]
            try:
                data = json.loads(_get("%s/%s/presets/%s.json" % (BASE, model, pid)))
            except Exception as exc:  # noqa: BLE001
                print("  %-42s FETCH-FAIL %s" % (pid, exc))
                problems += 1
                continue
            gen, findings = classify(data, pid)
            findings = findings + audit(data, pid, gen)
            errs = [f for f in findings if f.error]
            if not gen or (errs and not args.force):
                print("  %-42s SKIP  %s" % (pid, "; ".join(str(f) for f in errs) or "代次无法判定"))
                problems += 1
                continue
            dst = root / gen / model_dir / pid / "preset.json"
            if not dst.exists():
                created += 1
            changed = _write_preset(dst, data, args.dry_run)
            stale = [g for g in GEN_DIRS
                     if g != gen and (root / g / model_dir / pid / "preset.json").is_file()]
            note = "更新" if changed else "无变化"
            if args.dry_run:
                note = "将写入" if changed else "无变化"
            print("  %-42s %-2s %s %s%s" % (pid, gen, note, dst.relative_to(root).as_posix(),
                                             "  ⚠ 另有同名副本在 %s" % ",".join(stale) if stale else ""))
            for f in findings:
                if f.level != "I":
                    print("      %s" % f)

    print("\n抓取结束：%s（新增 %d 条）" % ("有问题" if problems else "全部落盘", created))
    if not args.dry_run and not problems:
        print("下一步：python tools/build_recipe_catalog.py && python tools/recipes_sync.py check")
    if created:
        print("新增 recipe 会改变 88 这个基线数字，同步以下位置后再跑测试：")
        print("  01_知识库补齐/三库一表/kb/recipe_var_map.yaml  source.preset_count")
        print("  01_知识库补齐/三库一表/validate.py              preset_count 断言")
        print("  kv_navigator/tests/test_recipe_picker.py        recipe_count / len(ids) 断言")
        print("  kv_navigator/tests/test_recipe_generation.py    len(presets) 断言")
        print("  tools/build_recipe_catalog.py                   recipe_count == 88")
        print("  README.md / docs/04 / recipes/README.md         条数说明")
    return 1 if problems else 0


# ------------------------------------------------------------------ 迁移
def migrate(root: Path, dry_run: bool = False) -> int:
    moved = skipped = 0
    for preset, gen in iter_presets(root):
        if gen:
            continue
        recipe_dir = preset.parent
        model_dir = recipe_dir.parent
        try:
            data = load_preset(preset)
        except Exception as exc:  # noqa: BLE001
            print("  SKIP %-52s preset 读不了：%s" % (preset.relative_to(root).as_posix(), exc))
            skipped += 1
            continue
        new_gen, findings = classify(data, recipe_dir.name)
        if not new_gen:
            print("  SKIP %-52s 代次无法判定" % preset.relative_to(root).as_posix())
            skipped += 1
            continue
        target = root / new_gen / model_dir.name / recipe_dir.name
        if target.exists():
            print("  SKIP %-52s 目标已存在 %s" % (preset.relative_to(root).as_posix(),
                                                target.relative_to(root).as_posix()))
            skipped += 1
            continue
        print("  %s %-52s → %s" % ("MOVE" if not dry_run else "DRY ", preset.relative_to(root).as_posix(),
                                   target.relative_to(root).as_posix()))
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(recipe_dir), str(target))
            if model_dir.is_dir() and not any(model_dir.iterdir()):
                model_dir.rmdir()
        moved += 1
    print("迁移结束：%d 条%s，跳过 %d 条" % (moved, "（dry-run）" if dry_run else "", skipped))
    return 1 if skipped else 0


# ------------------------------------------------------------------ CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="recipes 代次分层：抓取 / 校验 / 迁移")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="校验本地 recipes 的代次归属与低精度能力")
    p_check.add_argument("--root", type=Path, default=REPO_ROOT / "recipes")
    p_check.add_argument("--verbose", action="store_true", help="连 INFO 一起打印")

    p_fetch = sub.add_parser("fetch", help="从 recipes.vllm.ai 抓 ascend preset")
    p_fetch.add_argument("--model", action="append", help="org/repo，可重复")
    p_fetch.add_argument("--url", action="append", help="recipes.vllm.ai 的配方页链接，可重复")
    p_fetch.add_argument("--preset", help="只抓这个 preset id")
    p_fetch.add_argument("--root", type=Path, default=REPO_ROOT / "recipes")
    p_fetch.add_argument("--dry-run", action="store_true")
    p_fetch.add_argument("--force", action="store_true", help="校验有 E 级问题时仍然落盘")

    p_mv = sub.add_parser("migrate", help="把扁平布局迁到 recipes/<代次>/<模型>/<recipe>/")
    p_mv.add_argument("--root", type=Path, default=REPO_ROOT / "recipes")
    p_mv.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "check":
        return check(args.root, args.verbose)
    if args.cmd == "fetch":
        return fetch(args)
    return migrate(args.root, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
