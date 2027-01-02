# -*- coding: utf-8 -*-
"""recipes 代次归属（A2/A3/A5）与一致性校验（只读、确定性）。

两条口径（唯一来源）：

- 代次：910B=A2、910C=A3、950DT/950PR=A5，与 `recipe_schema.series_of` 同一张表。
- 低精度：FP8 / MXFP8 / MXFP4 / HiF8 只有 A5 的 Cube 支持，A2/A3 的 dtype 矩阵里没有 FP8 计算。

把 A5 的低精度 recipe 放进 A2/A3 目录，上机会直接报「不支持 FP8」——本模块的
`PRECISION-A5-ONLY` 就是拦这一类；`GEN-DIR-MISMATCH` 拦「代次放错目录」。

注意 `--kv-cache-dtype fp8` 不在此列：官方 A2/A3 recipe 自己也带这个参数（KV cache 存 fp8），
只作 INFO 记录；A2/A3 上真正跑不了的是 MXFP8/MXFP4 的 KV cache 与 FP8/MXFP 的权重。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .recipe_schema import series_of

GEN_DIRS = ("A2", "A3", "A5")

# 目录名/镜像 tag 里的代次记号：a2/a3/a5 作为独立词，或 910b/910c/950
_GEN_TOKEN = re.compile(r"(?<![a-z0-9])(a2|a3|a5)(?![a-z0-9])", re.I)
_HW_TOKEN = ((re.compile(r"910b", re.I), "A2"),
             (re.compile(r"910c", re.I), "A3"),
             (re.compile(r"950", re.I), "A5"))

# 只有 A5 才有的低精度：权重/量化口径
_A5_ONLY_WEIGHT = re.compile(r"mxfp8|mxfp4|mxfp|hif8|hif4|fp8", re.I)
# 只有 A5 才有的低精度：KV cache 口径
_A5_ONLY_KV = re.compile(r"mxfp8|mxfp4|mxfp", re.I)
_KV_FP8 = re.compile(r"fp8", re.I)

_QUANT_FLAG = re.compile(r"--quantization[= ]+['\"]?([A-Za-z0-9_]+)")
_KV_DTYPE_FLAG = re.compile(r"--kv-cache-dtype[= ]+['\"]?([A-Za-z0-9_]+)")

# 不是 recipe 的顶层噪声目录（与 build_recipe_catalog 一致）
_NOISE_TOP = ("官方recipes", "基于官方recipes_加KVpool", "_tools", "_sources")


@dataclass(frozen=True)
class Finding:
    """一条校验结论。level: E=必须修、W=需人工确认、I=仅记录。"""

    level: str
    code: str
    message: str

    def __str__(self) -> str:
        return "[%s] %s: %s" % (self.level, self.code, self.message)

    @property
    def error(self) -> bool:
        return self.level == "E"


# ------------------------------------------------------------------ 基础解析
def gens_of_text(text: str) -> List[str]:
    """一段文本（目录名/镜像 tag）里出现的全部代次记号。"""
    out = {m.group(1).upper() for m in _GEN_TOKEN.finditer(text or "")}
    for rx, gen in _HW_TOKEN:
        if rx.search(text or ""):
            out.add(gen)
    return sorted(out)


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def _blob(preset: Dict[str, Any]) -> str:
    """preset 里所有字符串拼成一行，供 flag 扫描（换行/续行折成空格）。"""
    text = "\n".join(_strings(preset))
    text = text.replace("\\\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", text)


def points_of(preset: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    pts = preset.get("points") or {}
    if not isinstance(pts, dict):
        return []
    return [(str(k), v) for k, v in pts.items() if isinstance(v, dict)]


def _image_text(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        for key in ("vllm", "docker_image", "image", "tag"):
            v = value.get(key)
            if isinstance(v, str) and v:
                return v
    return None


def _hardware_signals(preset: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """[(kind, where, gen)]：顶层 hardware 与每个 point 的 hardware。"""
    out: List[Tuple[str, str, str]] = []
    hw = preset.get("hardware")
    if isinstance(hw, str) and hw.strip():
        gen = series_of(hw)
        if gen in GEN_DIRS:
            out.append(("hardware", "hardware", gen))
    for key, pt in points_of(preset):
        hw = pt.get("hardware")
        if isinstance(hw, str) and hw.strip():
            gen = series_of(hw)
            if gen in GEN_DIRS:
                out.append(("hardware", "points.%s.hardware" % key, gen))
    return out


def _image_signals(preset: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    text = _image_text(preset.get("image"))
    for gen in gens_of_text(text or ""):
        out.append(("image", "image", gen))
    for key, pt in points_of(preset):
        text = _image_text(pt.get("docker_image"))
        for gen in gens_of_text(text or ""):
            out.append(("image", "points.%s.docker_image" % key, gen))
    return out


def _precision_signals(preset: Dict[str, Any], name: str) -> List[Tuple[str, str]]:
    """[(where, token)]：要求 A5 低精度（FP8/MXFP/HiF）的证据，不含 KV cache dtype。"""
    texts: List[Tuple[str, Any]] = [("name", name), ("variant", preset.get("variant"))]
    for key, pt in points_of(preset):
        texts.append(("points.%s.variant" % key, pt.get("variant")))
        texts.append(("points.%s.checkpoint_url" % key, pt.get("checkpoint_url")))
        texts.append(("points.%s.hf_id" % key, pt.get("hf_id")))
    out: List[Tuple[str, str]] = []
    for where, value in texts:
        if not isinstance(value, str):
            continue
        for m in _A5_ONLY_WEIGHT.finditer(value):
            out.append((where, m.group(0).lower()))
    for m in _QUANT_FLAG.finditer(_blob(preset)):
        if _A5_ONLY_WEIGHT.search(m.group(1)):
            out.append(("argv --quantization", m.group(1).lower()))
    seen, uniq = set(), []
    for item in out:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def _kv_dtype_values(preset: Dict[str, Any]) -> List[str]:
    return sorted({m.group(1).lower() for m in _KV_DTYPE_FLAG.finditer(_blob(preset))})


# ------------------------------------------------------------------ 归类与校验
def classify(preset: Dict[str, Any], name: str = "") -> Tuple[Optional[str], List[Finding]]:
    """按 hardware / 镜像 tag / 目录名 三个强信号定代次；信号冲突时按 hardware > 镜像 > 名字 取。

    返回 (gen, findings)；gen 为 None 表示无任何代次信号。
    """
    findings: List[Finding] = []
    signals = _hardware_signals(preset) + _image_signals(preset)
    signals += [("name", "name", gen) for gen in gens_of_text(name)]
    gens = sorted({g for _, _, g in signals})
    if not gens:
        return None, [Finding("W", "GEN-UNKNOWN", "hardware/镜像/目录名都没有代次信号，无法判定 A2/A3/A5")]
    if len(gens) == 1:
        return gens[0], findings
    order = {"hardware": 0, "image": 1, "name": 2}
    signals.sort(key=lambda x: order.get(x[0], 3))
    gen = signals[0][2]
    detail = "、".join("%s(%s)=%s" % (where, kind, g) for kind, where, g in signals)
    findings.append(Finding("E", "GEN-CONFLICT",
                            "代次信号互相矛盾：%s；按 hardware > 镜像 > 目录名 取 %s" % (detail, gen)))
    return gen, findings


def audit(preset: Dict[str, Any], name: str = "", expected_gen: Optional[str] = None) -> List[Finding]:
    """完整校验：代次归属 + 目录一致性 + 低精度代次能力。expected_gen 为所在代次目录。"""
    gen, findings = classify(preset, name)
    findings = list(findings)

    if expected_gen and gen and gen != expected_gen:
        findings.append(Finding(
            "E", "GEN-DIR-MISMATCH",
            "%s 放在 %s 目录，但按 hardware/镜像/目录名应属 %s" % (name, expected_gen, gen)))

    effective = expected_gen or gen
    if effective in ("A2", "A3"):
        prec = _precision_signals(preset, name)
        if prec:
            detail = "、".join("%s=%s" % (w, t) for w, t in prec)
            findings.append(Finding(
                "E", "PRECISION-A5-ONLY",
                "%s 是 %s，但 recipe 要求 FP8/MXFP 低精度（%s）；A2/A3 的 dtype 矩阵没有 FP8，只有 A5 支持"
                % (name, effective, detail)))
        kv = [v for v in _kv_dtype_values(preset) if _A5_ONLY_KV.search(v)]
        if kv:
            findings.append(Finding(
                "E", "PRECISION-A5-ONLY",
                "%s 是 %s，但 --kv-cache-dtype=%s 只有 A5 支持" % (name, effective, ",".join(kv))))
        kv8 = [v for v in _kv_dtype_values(preset) if _KV_FP8.search(v) and v not in kv]
        if kv8:
            findings.append(Finding(
                "I", "KV-FP8-DTYPE",
                "%s 是 %s，带 --kv-cache-dtype=%s（官方 A2/A3 recipe 也这么配，仅记录）"
                % (name, effective, ",".join(kv8))))

    hw = preset.get("hardware")
    if not (isinstance(hw, str) and hw.strip()):
        findings.append(Finding("W", "NO-HARDWARE", "%s 的 preset 没有 hardware 字段，代次只能靠镜像/目录名推断" % name))

    declared = preset.get("preset")
    # point 副本目录是 `<preset>__<point>` 或 `<preset>_dram/_ssd`，自报的仍是裸 preset 名
    base_name = name.split("__", 1)[0] if name else name
    for suffix in ("_dram", "_ssd"):
        if base_name.endswith(suffix):
            base_name = base_name[: -len(suffix)]
            break
    if isinstance(declared, str) and declared and base_name and declared != base_name:
        findings.append(Finding("W", "PRESET-NAME-MISMATCH",
                                "preset 自报 %s，目录/文件名是 %s" % (declared, name)))
    return findings


def load_preset(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_presets(root: Path) -> List[Tuple[Path, Optional[str]]]:
    """遍历 root 下所有 preset.json，返回 [(preset 路径, 代次目录或 None)]，跳过噪声目录。"""
    root = Path(root)
    out: List[Tuple[Path, Optional[str]]] = []
    if not root.is_dir():
        return out
    for top in sorted(p for p in root.iterdir() if p.is_dir()):
        if top.name in GEN_DIRS:                       # recipes/<GEN>/<Model>/<variant>
            for model_dir in sorted(p for p in top.iterdir() if p.is_dir()):
                for recipe_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
                    preset = recipe_dir / "preset.json"
                    if preset.is_file():
                        out.append((preset, top.name))
            continue
        if top.name.startswith(_NOISE_TOP) or top.name.startswith("_"):
            continue
        for recipe_dir in sorted(p for p in top.iterdir() if p.is_dir()):   # 旧扁平布局
            preset = recipe_dir / "preset.json"
            if preset.is_file():
                out.append((preset, None))
    return out
