# -*- coding: utf-8 -*-
"""共享 Recipe IR：把"基线 recipe + 池后端"发射成与 03_候选 同构的用例树。

设计（30 轮计划 R4/R5）：

- **IR** = `{generation, model, base_recipe, pool}`；它唯一决定一棵用例树
  （`ci/03_候选` 的 405 个用例全部由 `_delta.json.derived_from + pool` 唯一标识）。
- **渲染器只有一份**：`ci/02_工具/gen_a3_recipes.py`。kv_navigator 通过导入调用它，
  不重写第二套模板；这样"输出 = 03_候选"是构造性成立的，而不是靠人工对齐。
- 生成器模块级全局（SRC_A3/DST/DRAM_*/CURRENT_GEN）由本模块按代次注入；
  point 副本（只有 preset.json 的 recipe）先渲染脚本再走同一套加池流程。
- 只写 `out_dir`；调用方负责选择临时目录，禁止指向 `ci/03_候选`。
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

CASE_SCHEMA = "kv_recipe_case/v1"

GENERATIONS = ("A2", "A3", "A5")
POOLS = ("memcache", "mooncake")

_MOD: Any = None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def generator_path() -> Path:
    return repo_root() / "ci" / "02_工具" / "gen_a3_recipes.py"


def recipe_module():
    """按路径导入生成器（模块级全局由 `_configure` 注入）。"""
    global _MOD
    if _MOD is not None:
        return _MOD
    path = generator_path()
    if not path.is_file():
        raise FileNotFoundError(f"找不到生成器: {path}")
    spec = importlib.util.spec_from_file_location("kvn_gen_a3_recipes", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法导入生成器: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MOD = mod
    return mod


def _configure(mod: Any, generation: str, out_dir: Path) -> None:
    """按代次注入生成器的全局参数（与 `main()` 的口径一致）。"""
    if generation not in GENERATIONS:
        raise ValueError(f"未知代次: {generation!r}")
    cfg = mod.GEN_CFG[generation]
    gen_dir = os.path.join(mod.SRC, generation)
    mod.CURRENT_GEN = generation
    mod.SRC_A3 = gen_dir if os.path.isdir(gen_dir) else mod.SRC
    mod.DRAM_PER_SERVER = cfg["dram_gib"] * mod.GIB
    mod.SSD_PER_SERVER = cfg["ssd_gib"] * mod.GIB
    mod.DRAM_PER_DIE_GB = cfg["die_gb"]
    mod.DIES_PER_SERVER = cfg["dies"]
    mod.DST = os.path.join(str(out_dir), f"{generation}_recipes")


def list_base_recipes(generation: str = "A3") -> List[str]:
    """基线 recipe 列表（`<model>/<recipe>`），与 knowledge_base 的 recipe_id 同构。"""
    mod = recipe_module()
    _configure(mod, generation, Path(os.environ.get("TMP", "/tmp")))
    base = mod.SRC_A3
    out: List[str] = []
    if not os.path.isdir(base):
        return out
    for model in sorted(os.listdir(base)):
        md = os.path.join(base, model)
        if not os.path.isdir(md):
            continue
        for recipe in sorted(os.listdir(md)):
            if os.path.isdir(os.path.join(md, recipe)):
                out.append(f"{model}/{recipe}")
    return out


def case_ir(generation: str, base_recipe: str, pool: str) -> Dict[str, Any]:
    """构造用例 IR：身份 + 池 + 派生名（与生成器 `cand_name` 同口径）。"""
    if pool not in POOLS:
        raise ValueError(f"未知池后端: {pool!r}（期望 {POOLS}）")
    model, _, recipe = str(base_recipe).partition("/")
    if not model or not recipe:
        raise ValueError(f"base_recipe 需形如 <model>/<recipe>：{base_recipe!r}")
    mod = recipe_module()
    return {
        "schema": CASE_SCHEMA,
        "generation": generation,
        "model": model,
        "base_recipe": recipe,
        "pool": pool,
        "case_name": mod.cand_name(recipe, pool),
    }


def emit_case(ir: Dict[str, Any], out_dir: Path, *, verify: bool = False,
              compat: tuple = ()) -> Dict[str, Any]:
    """把 IR 发射成用例树；返回输出路径、文件清单与（可选）生成器自检结果。

    compat：兼容标签版本（如 `("label-20270103",)`），关掉标签之后新增的生成器改进，
    用于逐字节复现历史标签。
    """
    generation = str(ir.get("generation") or "A3")
    model = str(ir.get("model") or "")
    recipe = str(ir.get("base_recipe") or "")
    pool = str(ir.get("pool") or "")
    if not model or not recipe or pool not in POOLS:
        raise ValueError(f"IR 不完整: {ir!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod = recipe_module()
    _configure(mod, generation, out_dir)
    mod.COMPAT = set(compat or ())

    src = os.path.join(mod.SRC_A3, model, recipe)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"基线 recipe 不存在: {src}")
    # point 副本（只有 preset.json）：先渲染引擎脚本
    mod.SRC_POINT.clear()
    if not any(f.endswith(".sh") and mod.ENGINE_RE.match(f) for f in os.listdir(src)):
        tmp = mod.render_point_scripts(model, recipe)
        if tmp:
            mod.SRC_POINT[(model, recipe)] = tmp

    res = mod.generate(model, recipe, pool)
    if not res:
        raise RuntimeError(f"生成器未产出用例: {model}/{recipe} pool={pool}")

    case_dir = Path(mod.DST) / model / mod.cand_name(recipe, pool)
    files = sorted(p.relative_to(case_dir).as_posix() for p in case_dir.rglob("*") if p.is_file())
    out = {
        "schema": CASE_SCHEMA,
        "ir": ir,
        "case_dir": str(case_dir),
        "files": files,
        "file_count": len(files),
        "compat": sorted(mod.COMPAT),
        "ctx": {k: res["ctx"].get(k) for k in ("src_rel", "new_rel", "n_hosts", "pool", "image")},
    }
    if verify:
        out["verify"] = bool(mod.verify(res))
    return out


def emit_to_temp(ir: Dict[str, Any], *, verify: bool = False) -> Dict[str, Any]:
    """发射到临时目录（调用方负责清理），用于对拍。"""
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="kvn_case_"))
    res = emit_case(ir, tmp, verify=verify)
    res["temp_root"] = str(tmp)
    return res
