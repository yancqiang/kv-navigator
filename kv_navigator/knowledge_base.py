# -*- coding: utf-8 -*-
"""三库一表 + 参数×版本矩阵 加载（只读）。"""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import contract
from .generation import GEN_DIRS
from .recipe_io import Recipe, load_recipe

def _data_home() -> Path:
    """数据根：环境变量 KV_NAVIGATOR_HOME > 包内 _data（便携包）> 开发布局（仓库根目录）。
    I-001：KV_NAVIGATOR_HOME 只在其下（或其 _data）确实有知识库（recipes/pool_policy）时生效，
    否则空目录会让 88 条 recipe 全部消失（表单下拉空、方案生成失败）——回退到含数据的根。"""
    env = os.environ.get("KV_NAVIGATOR_HOME")

    def _has_kb(root: Path) -> bool:
        return (root / "pool_policy.json").is_file() or (root / "recipes").is_dir() \
            or (root / "_data" / "pool_policy.json").is_file() or (root / "_data" / "recipes").is_dir()

    if env:
        p = Path(env)
        for cand in (p, p / "_data"):
            if cand.is_dir() and _has_kb(p):
                return cand
    packed = Path(__file__).with_name("_data")
    if (packed / "pool_policy.json").is_file():
        return packed
    return Path(__file__).resolve().parents[1]


REPO_ROOT = _data_home()                                   # 仓库根目录或包内 _data
DELIVERY_ROOT = REPO_ROOT.parent                           # 工作区
RECIPES_ROOT = REPO_ROOT / "recipes" if (REPO_ROOT / "recipes").is_dir() else DELIVERY_ROOT / "知识库" / "recipes"
DOCS_ROOT = REPO_ROOT / "docs" if (REPO_ROOT / "docs").is_dir() else DELIVERY_ROOT / "知识库" / "github官方"
DATA_DIR = REPO_ROOT / "01_知识库补齐" / "三库一表" if (REPO_ROOT / "01_知识库补齐").is_dir() else REPO_ROOT / "rules"
MATRIX_DIR = REPO_ROOT / "01_知识库补齐" / "版本矩阵" if (REPO_ROOT / "01_知识库补齐").is_dir() else REPO_ROOT / "version_matrix"
def _policy_path() -> Path:
    """池化策略：模块旁（开发布局）或数据根下（便携包，PyInstaller 不打包非代码文件）。"""
    p = Path(__file__).with_name("data") / "pool_policy.json"
    return p if p.is_file() else REPO_ROOT / "pool_policy.json"


POLICY_PATH = _policy_path()

FAMILY_ALIAS = {
    "deepseek": "deepseek", "glm": "glm", "qwen": "qwen", "kimi": "kimi",
    "minimax": "minimax", "llama": "llama", "gemma": "gemma", "gpt": "gpt-oss",
}

_MATRIX: Dict[str, Any] = {}
_POLICY: Optional[Dict[str, Any]] = None


def family_of(model: str) -> Optional[str]:
    low = (model or "").lower()
    for key, fam in FAMILY_ALIAS.items():
        if key in low:
            return fam
    return None


def norm_model(model: str) -> str:
    s = (model or "").lower().split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "", s)


_QUANT_TOKENS = re.compile(r"(w8a8c8|w8a8|w4a8|w4a16|w8a16|mxfp8|mxfp4|fp8|bf16|int8|int4|c8|tq4|0731|1017|1310|0728|rc\d*)")


def norm_model_core(model: str) -> str:
    """去掉量化/版本后缀后的模型核心名：Eco-Tech/GLM-5.3-w8a8c8 与 GLM-5.3 视为同一模型。"""
    s = norm_model(model)
    s = _QUANT_TOKENS.sub("", s)
    return re.sub(r"\d{6,}", "", s)


def iter_recipe_dirs(root: Path = RECIPES_ROOT):
    """recipes 根下的 recipe 目录。

    代次分层是交付口径：`recipes/<A2|A3|A5>/<模型>/<recipe>/preset.json`；
    兼容旧的扁平布局 `recipes/<模型>/<recipe>/preset.json`（未迁移的副本）。
    recipe_id 始终是 `<模型>/<recipe>`，不含代次层。
    产出顺序与布局无关（按 模型、recipe 排序），代次分层不改变既有加载顺序。
    """
    if not root.is_dir():
        return
    found: List[Path] = []
    for model_dir in (p for p in root.iterdir() if p.is_dir()):
        if model_dir.name in GEN_DIRS:
            for gen_model_dir in (p for p in model_dir.iterdir() if p.is_dir()):
                if gen_model_dir.name.startswith(("官方", "基于", "_")):
                    continue
                found += [d for d in gen_model_dir.iterdir() if (d / "preset.json").is_file()]
            continue
        if model_dir.name.startswith(("官方", "基于", "_")):
            continue
        found += [d for d in model_dir.iterdir() if (d / "preset.json").is_file()]
    for recipe_dir in sorted(found, key=lambda p: (p.parent.name, p.name)):
        yield recipe_dir


_RECIPES: Dict[str, List[Recipe]] = {}


def load_recipes(root: Path = RECIPES_ROOT) -> List[Recipe]:
    key = str(root)
    if key in _RECIPES:
        return _RECIPES[key]
    out: List[Recipe] = []
    for d in iter_recipe_dirs(root):
        try:
            out.append(load_recipe(d))
        except Exception as exc:  # noqa: BLE001 - 单条坏 preset 不拖垮全库
            out.append(Recipe(recipe_id=f"{d.parent.name}/{d.name}", source_path=str(d),
                              model="", image="", hardware=d.name, series="UNKNOWN",
                              deploy="single", instances=[], raw={"error": str(exc)}))
    _RECIPES[key] = out
    return out


def load_policy(path: Path = POLICY_PATH) -> Dict[str, Any]:
    global _POLICY
    if _POLICY is None:
        _POLICY = json.loads(Path(path).read_text(encoding="utf-8"))
    return _POLICY


def pool_connector(policy: Dict[str, Any], backend: str, series: str, side: str) -> Dict[str, Any]:
    """返回指定后端的池连接器：基础 connector + connector_by_series[series] 覆盖。

    A2 的 MemCache 池按官方 A2 recipe / R5 口径单独覆盖（use_layerwise=false 等），
    其余平台沿用 policy 基础值。未知平台/无覆盖时返回基础 connector。
    """
    bpol = policy["backends"][backend]
    base = copy.deepcopy((bpol.get("connector") or {}).get(side) or {})
    override = (((bpol.get("connector_by_series") or {}).get(series) or {}).get(side) or {})
    if not override:
        return base
    for key, value in override.items():
        if key == "kv_connector_extra_config":
            extra = dict(base.get("kv_connector_extra_config") or {})
            for k, v in (value or {}).items():
                if v is None:
                    extra.pop(k, None)
                else:
                    extra[k] = v
            base["kv_connector_extra_config"] = extra
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_matrix(name: str = "vllm_ascend_params") -> Dict[str, Any]:
    if name not in _MATRIX:
        p = MATRIX_DIR / f"{name}.yaml"
        _MATRIX[name] = yaml.safe_load(p.read_text(encoding="utf-8")) if p.is_file() else None
    return _MATRIX[name]


def matrix_lookup(name: str, param: str, kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
    m = load_matrix(name if name in ("vllm_ascend_params",) else name)
    if not m:
        return None
    for p in m.get("params", []):
        if p.get("name") == param and (kind is None or p.get("kind") == kind):
            return p
    return None


def load_scenes() -> Dict[str, Dict[str, Any]]:
    """场景表：文件版（data-prep 产出）优先，缺失/空值回退内置画像（V4.0 scenes.json）。"""
    out = copy.deepcopy(contract.SCENES)
    p = DATA_DIR / "kb" / "scenes.yaml"
    if not p.is_file():
        return out
    try:
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        scenes = d.get("scenes") or d
        for key, prof in (scenes.items() if isinstance(scenes, dict) else []):
            if not isinstance(prof, dict) or key not in out:
                continue
            for k2, v2 in prof.items():
                if v2 in (None, ""):
                    continue          # 文件里的空值不覆盖内置默认
                out[key][k2] = v2
    except Exception:  # noqa: BLE001 - 回退内置
        pass
    return out


def load_rules(name: str) -> Optional[Any]:
    p = DATA_DIR / "rules" / f"{name}.yaml"
    if not p.is_file():
        return None
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def data_versions() -> Dict[str, Any]:
    """三库一表各文件的版本/条数，写进 plan.refs。"""
    refs: Dict[str, Any] = {"scenes": "builtin" if not (DATA_DIR / "kb/scenes.yaml").is_file() else "kb/scenes.yaml"}
    for f in sorted(MATRIX_DIR.glob("*_params.yaml")):
        try:
            n = len((yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("params", []))
        except Exception:  # noqa: BLE001
            n = -1
        refs[f.stem] = n
    rules = DATA_DIR / "rules"
    refs["rules_files"] = sorted(p.name for p in rules.glob("*.yaml")) if rules.is_dir() else []
    return refs


def docs_with_commands() -> List[str]:
    out = []
    if DOCS_ROOT.is_dir():
        for p in sorted(DOCS_ROOT.glob("*.md")):
            try:
                t = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "vllm serve" in t or "docker run" in t:
                out.append(p.name)
    return out
