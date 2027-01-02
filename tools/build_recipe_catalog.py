# -*- coding: utf-8 -*-
"""把 recipes 收进工具并生成三级 catalog（kv_navigator-recipe-catalog/1）。

三级只约束界面：family → model → quant(base)。精确 checkpoint 留在 recipe 条目上。
recipe_id 继续等于现有路径 ID（`<模型目录>/<变体目录>`），catalog 不做第二套 id。

用法（在 仓库根目录）：
    python tools/build_recipe_catalog.py            # 复制 + 生成
    python tools/build_recipe_catalog.py --check    # 只校验现有 catalog
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DELIVERY = REPO_ROOT.parent
SRC = DELIVERY / "知识库" / "recipes"
DST = REPO_ROOT / "recipes"

# 顶层噪声目录：不进入 catalog，也不随包
_NOISE_TOP = ("官方recipes", "基于官方recipes_加KVpool", "_tools", "_sources")

_BASE_ORDER = ("w8a8c8", "w4a8c8", "w8a8", "w4a8", "w4a16", "w8a16",
               "bf16", "fp8", "mxfp8", "mxfp4", "mxfp", "int8", "int4")
_SUFFIXES = ("mxfp8", "mxfp", "mtp", "quarot")
_DATE_RE = re.compile(r"(?<!\d)(0731|0813|1017|1214)(?!\d)")


def _tok_re(tok: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(tok), re.I)


_TOKENS = {t: _tok_re(t) for t in _BASE_ORDER + _SUFFIXES}


def family_model(recipe_id: str) -> tuple[str, str]:
    model_dir = str(recipe_id).split("/")[0]
    low = model_dir.lower()
    if low.startswith("glm"):
        fam = "GLM"
    elif low.startswith("deepseek"):
        fam = "DeepSeek"
    elif low.startswith("qwen"):
        fam = "Qwen"
    elif low.startswith("kimi"):
        fam = "Kimi"
    elif low.startswith("minimax"):
        fam = "MiniMax"
    else:
        fam = model_dir.split("-")[0].split("_")[0] or "其他"
    key = model_dir
    if fam == "GLM":
        key = re.sub(r"^GLM-", "GLM", model_dir)
    return fam, key


def _point(preset: dict) -> dict:
    pts = preset.get("points") or {}
    key = preset.get("default_point")
    if key and key in pts:
        return pts[key] or {}
    for k in ("default", "standard"):
        if k in pts:
            return pts[k] or {}
    return (pts[next(iter(pts))] or {}) if pts else {}


def _source_text(src: Any) -> Optional[str]:
    if isinstance(src, dict):
        return str(src.get("href") or src.get("url") or src.get("label") or "") or None
    if isinstance(src, str):
        return src or None
    return None


def quant_of(recipe_id: str, model: str, variant: str, checkpoint_url: str) -> tuple[str, str]:
    """返回 (base, checkpoint)。base=未标注 表示没有证据，不猜 bf16。"""
    text = " ".join(str(x or "") for x in (model, variant, recipe_id, checkpoint_url)).lower()
    base = next((t for t in _BASE_ORDER if _TOKENS[t].search(text)), "")
    # 目录名兜底：ascend_950pr_fp8 这类只在目录里
    if not base:
        base = next((t for t in _BASE_ORDER if _TOKENS[t].search(recipe_id.lower())), "未标注")
    suffixes: List[str] = []
    for s in _SUFFIXES:
        if s == base:
            continue
        if _TOKENS[s].search(text):
            suffixes.append(s)
    dates = sorted(set(_DATE_RE.findall(text)))
    ck = "-".join(suffixes + dates) or "default"
    return base, ck


def _tags(recipe_id: str, variant: str, base: str, ck: str) -> List[str]:
    out: List[str] = []
    low = (recipe_id + " " + variant).lower()
    for t in ("mtp", "quarot", "mxfp8", "mxfp", "core_python", "1m", "measured",
              "pcp8", "wide_ep", "dp16", "ep64", "4p1d", "8x", "short"):
        if t in low and t not in out:
            out.append(t)
    if ck != "default" and ck not in out:
        out.append(ck)
    return out


def _copytree() -> int:
    """复制 preset 到 `recipes/<代次>/<模型>/<recipe>/`；源是扁平布局时按代次归位，多 point 拆开。"""
    from kv_navigator.generation import GEN_DIRS, classify, load_preset  # 延迟导入
    from kv_navigator.recipe_points import split_preset

    DST.mkdir(parents=True, exist_ok=True)
    n = 0
    presets = sorted(SRC.glob("*/*/preset.json")) + sorted(SRC.glob("*/*/*/preset.json"))
    for preset in presets:
        rel = preset.relative_to(SRC)
        if rel.parts[0] in _NOISE_TOP or rel.parts[0].startswith("_") or "points" in rel.parts:
            continue
        data = load_preset(preset)
        if rel.parts[0] in GEN_DIRS:                     # 源已按代次分层
            gen, base = rel.parts[0], DST / rel.parent
        else:
            gen, findings = classify(data, rel.parts[1])
            if not gen:
                raise SystemExit("无法判定代次：%s（%s）" % (preset, "; ".join(map(str, findings))))
            base = DST / gen / rel.parent
        base_name = base.name
        pooled = any((pt.get("pd_launch") or {}).get("backend")
                     for pt in (data.get("points") or {}).values())
        if pooled and not base_name.endswith(("_dram", "_ssd")):
            base_name += "_dram"
        for dir_name, payload in split_preset(data, base_name):
            dst = base.parent / dir_name / "preset.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
            n += 1
    return n


def build_catalog() -> dict:
    from kv_navigator import knowledge_base as kb  # 延迟导入：复制后 RECIPES_ROOT 会指向 REPO_ROOT/recipes

    recipes = kb.load_recipes(DST)
    families: Dict[str, Dict[str, Any]] = {}
    for r in recipes:
        rid = r.recipe_id
        fam, model_key = family_model(rid)
        sp = Path(r.source_path)
        preset_path = sp if sp.is_file() else sp / "preset.json"
        try:
            preset = json.loads(preset_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            preset = {}
        pt = _point(preset)
        variant = str(preset.get("variant") or pt.get("variant") or "")
        ck_url = str(pt.get("checkpoint_url") or "")
        base, ck = quant_of(rid, r.model, variant, ck_url)
        quant_key = base if ck == "default" else "%s-%s" % (base, ck)
        hw = (r.hardware or "").lower()
        machine = "950DT" if "950dt" in hw else ("950PR" if "950pr" in hw else None)
        nodes = len({i.node for i in r.instances})
        need_npus = max((i.ranks for i in r.instances), default=0)
        entry = {
            "recipe_id": rid,
            "model_string": r.model,
            "series": r.series,
            "hardware": r.hardware,
            "machine_model": machine,
            "nodes": nodes,
            "need_npus": need_npus,
            "deploy": r.deploy,
            "backend": r.pool_backend,
            "pooled": bool(r.has_pool),
            "image": r.image,
            "checkpoint": ck,
            "tags": _tags(rid, variant, base, ck),
            "source": _source_text((preset.get("source") or {}) if isinstance(preset, dict) else {}),
        }
        fam_obj = families.setdefault(fam, {"key": fam, "label": fam, "models": {}})
        model_obj = fam_obj["models"].setdefault(
            model_key, {"key": model_key, "label": model_key, "model_strings": set(), "quants": {}})
        model_obj["model_strings"].add(r.model)
        q_obj = model_obj["quants"].setdefault(
            quant_key, {"key": quant_key, "base": base, "label": quant_key, "recipes": []})
        q_obj["recipes"].append(entry)

    out_fams = []
    for fam_key in sorted(families, key=lambda x: x.lower()):
        fam = families[fam_key]
        models = []
        for mkey in sorted(fam["models"], key=lambda x: x.lower()):
            m = fam["models"][mkey]
            strings = sorted(x for x in m["model_strings"] if x)
            quants = []
            for qkey in sorted(m["quants"], key=lambda x: (x != "w8a8c8", x.lower())):
                q = m["quants"][qkey]
                q["recipes"].sort(key=lambda e: (e["recipe_id"]))
                quants.append(q)
            models.append({"key": mkey, "label": mkey, "model_strings": strings,
                           "canonical_model_string": strings[0] if strings else mkey,
                           "quants": quants})
        out_fams.append({"key": fam_key, "label": fam["label"], "models": models})
    return {"schema": "kv_navigator-recipe-catalog/1",
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "recipe_count": sum(len(q["recipes"]) for f in out_fams for m in f["models"] for q in m["quants"]),
            "families": out_fams}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-copy", action="store_true",
                    help="只重建 catalog，不从知识库覆盖 preset（保留 fetch 下来的上游内容）")
    args = ap.parse_args(argv)
    if not args.check and not args.no_copy:
        n = _copytree()
        print("copied presets:", n)
    doc = build_catalog()
    out = DST / "catalog.yaml"
    if args.check:
        if not out.is_file():
            print("MISSING", out)
            return 2
        old = yaml.safe_load(out.read_text(encoding="utf-8")) or {}
        old_n = int(old.get("recipe_count") or 0)
        print("catalog recipes:", old_n, "now:", doc["recipe_count"])
        return 0 if old_n == doc["recipe_count"] == 202 else 1
    out.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
    print("catalog:", out, "recipes:", doc["recipe_count"],
          "families:", len(doc["families"]))
    return 0 if doc["recipe_count"] == 202 else 1


if __name__ == "__main__":
    sys.exit(main())
