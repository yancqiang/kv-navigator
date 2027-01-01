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
from kv_navigator.recipe_points import (  # noqa: E402
    POINT_SEP, pin_point, point_of_dir, points_of, resolve_default, split_preset)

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
    point_map: Dict[str, List[str]] = {}
    models_by_norm: Dict[str, set] = {}

    items = list(iter_presets(root))
    siblings: Dict[Path, set] = {}
    for preset, _gen in items:
        siblings.setdefault(preset.parent.parent, set()).add(preset.parent.name)

    for preset, gen in items:
        rel = preset.relative_to(root).as_posix()
        name = preset.parent.name
        model = preset.parent.parent.name
        rid = "%s/%s" % (model, name)
        ids.add(rid)
        models_by_norm.setdefault(_norm_name(model), set()).add(model)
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
        point_map[rid] = points_of(data)
        for f in audit(data, name, gen):
            findings.append((rel, f))

        # 一个 point = 一份 recipe：`<preset>__<point>` 目录必须钉住该 point，且裸 preset 必须在
        sib = siblings.get(preset.parent.parent, set())
        point = point_of_dir(name)
        base = name.rsplit(POINT_SEP, 1)[0] if point else name
        if point:
            if base not in sib:
                findings.append((rel, Finding(
                    "E", "POINT-ORPHAN", "%s 是 %s 的 point 副本，但缺裸 preset 目录 %s" % (name, base, base))))
            if str(data.get("default_point") or "") != point:
                findings.append((rel, Finding(
                    "E", "POINT-MISMATCH",
                    "%s 的 default_point=%s，与目录名要求的 %s 不一致"
                    % (name, data.get("default_point"), point))))
        else:
            default = resolve_default(data)
            for p in points_of(data):
                if p == default:
                    continue
                want = "%s%s%s" % (name, POINT_SEP, p)
                if want not in sib:
                    findings.append((rel, Finding(
                        "E", "MISSING-POINT",
                        "%s 的 point=%s 是独立 recipe，应存在 %s/preset.json" % (name, p, want))))

    for key, names in sorted(models_by_norm.items()):
        if len(names) > 1:
            findings.append(("recipes/", Finding(
                "W", "MODEL-DIR-ALIAS",
                "同一模型有多个目录（%s），fetch 会归到其中一个，容易产生重复 recipe"
                % "、".join(sorted(names)))))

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

    multi = {k: v for k, v in point_map.items() if len(v) > 1}
    print("recipes 根：%s" % root)
    print("recipe 数：%d（A2 %d / A3 %d / A5 %d）；含多负载点（point）%d 条"
          % (len(ids), counts["A2"], counts["A3"], counts["A5"], len(multi)))
    for rel, f in errors + warns + (infos if verbose else []):
        print("  %-58s %s" % (rel, f))
    if verbose:
        print("负载点（point）覆盖：")
        for rid in sorted(point_map):
            print("  %-58s %s" % (rid, ",".join(point_map[rid]) or "-"))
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


def _parse_model(arg: str) -> Tuple[str, Optional[str], Optional[str]]:
    """`--model` 或 `--url` → (org/repo, preset 或 None, point 或 None)。

    页面上的两类按钮：
    - 第一排 = preset（`presets/<id>.json`，每个都要单独抓）；
    - 第二排 = point（同一个 preset.json 里的 `points`，不用单独抓）。
    `preset=baseline` 是页面伪选项（没有对应 json），按"全部"处理。
    """
    if "://" in arg:
        u = urllib.parse.urlparse(arg)
        q = urllib.parse.parse_qs(u.query)
        return u.path.strip("/"), (q.get("preset") or [None])[0], (q.get("point") or [None])[0]
    return arg.strip().strip("/"), None, None


_RSC_SEG = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)</script>', re.S)


def _payload_presets(html: str) -> List[str]:
    """页面 RSC payload 里的 preset 清单（比 .md 目录更贴近界面按钮）。"""
    segs = _RSC_SEG.findall(html)
    if not segs:
        return []
    raw = "".join(segs)
    try:
        text = json.loads('"' + raw + '"')
    except Exception:  # noqa: BLE001 - 非严格 JS 字符串转义
        text = raw.encode("utf-8", "ignore").decode("unicode_escape", "ignore")
    dec = json.JSONDecoder()
    best, best_len, pos, n = None, 0, text.find('{"'), 0
    while pos != -1 and n < 8000:
        n += 1
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict) and isinstance(obj.get("presets"), dict) and len(obj["presets"]) > 3:
                if end - pos > best_len:
                    best, best_len = obj, end - pos
                pos = text.find('{"', end)
                continue
        except Exception:  # noqa: BLE001
            pass
        pos = text.find('{"', pos + 1)
    return sorted(k for k in ((best or {}).get("presets") or {}) if k.startswith(_ASCEND_PREFIX))


def catalog_of(model: str) -> List[Dict[str, str]]:
    """ascend preset 清单：.md 目录（含 label/meta）+ 页面 payload（防目录漏项）取并集。"""
    md = _get("%s/%s.md" % (BASE, model))
    out: Dict[str, Dict[str, str]] = {}
    for line in md.splitlines():
        m = _CATALOG_RE.match(line)
        if m and m.group(1).startswith(_ASCEND_PREFIX):
            out[m.group(1)] = {"id": m.group(1), "label": m.group(2).strip(),
                               "meta": m.group(3).strip(), "query": m.group(4).strip()}
    try:
        payload = _payload_presets(_get("%s/%s" % (BASE, model)))
    except Exception:  # noqa: BLE001 - payload 拿不到就以 .md 为准
        payload = []
    for pid in payload:
        out.setdefault(pid, {"id": pid, "label": "", "meta": "", "query": ""})
    return list(out.values())


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _resolve_model_dir(root: Path, model: str) -> str:
    """上游模型名 → 本地已存在的模型目录名。

    上游 `zai-org/GLM-5.3` 与本地 `GLM5.3` 是同一模型；不归一化会多出一个模型目录，
    产生一套"看着不同、其实重复"的 recipe。
    """
    want = model.split("/")[-1]
    hits = set()
    for gen in GEN_DIRS:
        base = root / gen
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if p.is_dir() and _norm_name(p.name) == _norm_name(want):
                hits.add(p.name)
    if len(hits) == 1:
        return hits.pop()
    if len(hits) > 1:
        raise SystemExit("模型目录有歧义：%s 同时匹配 %s，请先合并" % (model, "、".join(sorted(hits))))
    return want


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
        model, only, point = _parse_model(arg)
        if args.preset:
            only = args.preset
        if point:
            print("提示：point=%s 是 preset 内的负载点，已包含在同一个 preset.json 里，无需单独抓" % point)
        entries = catalog_of(model)
        if only and only == "baseline":
            print("提示：preset=baseline 是页面伪选项（没有 presets/baseline.json），按全部抓")
            only = None
        if only:
            entries = [e for e in entries if e["id"] == only]
        if not entries:
            print("!! %s 没有可抓的 ascend preset（%s）" % (model, only or "全部"))
            problems += 1
            continue
        model_dir = _resolve_model_dir(root, model)
        print("\n== %s：%d 个 ascend preset%s → 模型目录 %s"
              % (model, len(entries), "（仅 %s）" % only if only else "", model_dir))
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
            default = resolve_default(data)
            points = points_of(data)
            for dir_name, payload in split_preset(data, pid):
                dst = root / gen / model_dir / dir_name / "preset.json"
                if not dst.exists():
                    created += 1
                old_points: List[str] = []
                if dst.is_file():
                    try:
                        old_points = points_of(load_preset(dst))
                    except Exception:  # noqa: BLE001
                        old_points = []
                changed = _write_preset(dst, payload, args.dry_run)
                stale = [g for g in GEN_DIRS
                         if g != gen and (root / g / model_dir / dir_name / "preset.json").is_file()]
                note = "更新" if changed else "无变化"
                if args.dry_run:
                    note = "将写入" if changed else "无变化"
                point_note = ""
                if old_points and set(old_points) != set(points):
                    point_note = "  ⚠ 负载点变化：%s → %s" % (",".join(old_points), ",".join(points))
                pin = payload.get("default_point")
                print("  %-46s %-2s %s points=%s(default=%s) %s%s%s" % (
                    dir_name, gen, note, ",".join(points) or "-", pin or "-",
                    dst.relative_to(root).as_posix(),
                    "  ⚠ 另有同名副本在 %s" % ",".join(stale) if stale else "", point_note))
            for f in findings:
                if f.level != "I":
                    print("      %s" % f)

    print("\n抓取结束：%s（新增 %d 条）" % ("有问题" if problems else "全部落盘", created))
    if not args.dry_run and not problems:
        print("下一步：python tools/build_recipe_catalog.py && python tools/recipes_sync.py check")
    if created:
        print("新增 recipe 会改变基线条数，同步以下位置后再跑测试：")
        print("  01_知识库补齐/三库一表/kb/recipe_var_map.yaml  source.preset_count")
        print("  01_知识库补齐/三库一表/validate.py              preset_count 断言")
        print("  kv_navigator/tests/test_recipe_picker.py        recipe_count / len(ids) 断言")
        print("  kv_navigator/tests/test_recipe_generation.py    len(presets) 断言")
        print("  tools/build_recipe_catalog.py                   recipe_count == 88")
        print("  README.md / docs/04 / recipes/README.md         条数说明")
    return 1 if problems else 0


# ------------------------------------------------------------------ point 拆分
def split_points(root: Path, dry_run: bool = False) -> int:
    """把已有 preset 的多 point 拆成独立 recipe 目录（离线，幂等）。"""
    created = 0
    for preset, gen in iter_presets(root):
        if gen is None:
            continue
        name = preset.parent.name
        if point_of_dir(name):
            continue
        try:
            data = load_preset(preset)
        except Exception as exc:  # noqa: BLE001
            print("  SKIP %-52s preset 读不了：%s" % (preset.relative_to(root).as_posix(), exc))
            continue
        default = resolve_default(data)
        for point in points_of(data):
            if point == default:
                continue
            target = preset.parent.parent / ("%s%s%s" % (name, POINT_SEP, point)) / "preset.json"
            if target.is_file():
                continue
            print("  %s %s" % ("DRY " if dry_run else "NEW ", target.relative_to(root).as_posix()))
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(pin_point(data, point), ensure_ascii=False, indent=1) + "\n",
                                  encoding="utf-8", newline="\n")
            created += 1
    print("拆分结束：%d 个 point 副本%s" % (created, "（dry-run）" if dry_run else ""))
    return 0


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
    ap = argparse.ArgumentParser(description="recipes 代次分层：抓取 / 校验 / point 拆分 / 迁移")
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

    p_split = sub.add_parser("split", help="把多 point 的 preset 拆成每个 point 一份 recipe（离线）")
    p_split.add_argument("--root", type=Path, default=REPO_ROOT / "recipes")
    p_split.add_argument("--dry-run", action="store_true")

    p_mv = sub.add_parser("migrate", help="把扁平布局迁到 recipes/<代次>/<模型>/<recipe>/")
    p_mv.add_argument("--root", type=Path, default=REPO_ROOT / "recipes")
    p_mv.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "check":
        return check(args.root, args.verbose)
    if args.cmd == "fetch":
        return fetch(args)
    if args.cmd == "split":
        return split_points(args.root, args.dry_run)
    return migrate(args.root, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
