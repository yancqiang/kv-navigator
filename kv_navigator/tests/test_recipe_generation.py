# -*- coding: utf-8 -*-
"""recipes 代次分层与低精度能力的回归。

守住两类事故：
- 代次放错目录（把 A5 的 recipe 放进 A3）→ GEN-DIR-MISMATCH；
- A2/A3 出现 FP8/MXFP 低精度 → PRECISION-A5-ONLY（上机报「不支持 FP8」）。
"""
from __future__ import annotations

import unittest
from pathlib import Path

from kv_navigator import generation, knowledge_base as kb


def _a5_fp8_preset() -> Path:
    """仓库里第一条带 FP8/MXFP 证据的 A5 preset。"""
    root = Path(kb.RECIPES_ROOT)
    for preset, gen in generation.iter_presets(root):
        if gen != "A5":
            continue
        if generation._precision_signals(generation.load_preset(preset), preset.parent.name):
            return preset
    raise AssertionError("没有找到带 FP8/MXFP 证据的 A5 preset")


class LayoutTest(unittest.TestCase):
    def test_every_preset_lives_under_generation_dir(self):
        root = Path(kb.RECIPES_ROOT)
        presets = generation.iter_presets(root)
        self.assertEqual(len(presets), 105)
        for preset, gen in presets:
            self.assertIn(gen, generation.GEN_DIRS,
                          "%s 不在 A2/A3/A5 代次目录下" % preset.relative_to(root))

    def test_recipe_id_has_no_generation_layer(self):
        for r in kb.load_recipes():
            self.assertEqual(r.recipe_id.count("/"), 1, r.recipe_id)
            self.assertNotIn(r.recipe_id.split("/")[0], generation.GEN_DIRS, r.recipe_id)

    def test_every_preset_matches_its_generation_dir(self):
        root = Path(kb.RECIPES_ROOT)
        for preset, gen in generation.iter_presets(root):
            data = generation.load_preset(preset)
            errors = [f for f in generation.audit(data, preset.parent.name, gen) if f.error]
            self.assertEqual(errors, [], "%s: %s" % (preset.relative_to(root), errors))


class ClassifyTest(unittest.TestCase):
    def test_hardware_wins_and_conflict_is_error(self):
        preset = {"hardware": "ascend_910c", "preset": "x",
                  "image": {"vllm": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a5"},
                  "points": {"default": {"hardware": "ascend_910c",
                                         "docker_image": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a5"}}}
        gen, findings = generation.classify(preset, "ascend_a3_x")
        self.assertEqual(gen, "A3")
        self.assertIn("GEN-CONFLICT", {f.code for f in findings})

    def test_unknown_when_no_signal(self):
        gen, findings = generation.classify({"points": {"default": {}}}, "pd_measured")
        self.assertIsNone(gen)
        self.assertIn("GEN-UNKNOWN", {f.code for f in findings})

    def test_hardware_mapping(self):
        for hw, want in (("ascend_910b", "A2"), ("ascend_910c", "A3"),
                         ("ascend_950dt", "A5"), ("ascend_950pr_8x", "A5")):
            gen, _ = generation.classify({"hardware": hw}, "")
            self.assertEqual(gen, want, hw)


class PrecisionTest(unittest.TestCase):
    def test_a5_fp8_recipe_in_a3_dir_is_rejected(self):
        preset = _a5_fp8_preset()
        data = generation.load_preset(preset)
        codes = {f.code for f in generation.audit(data, preset.parent.name, "A3") if f.error}
        self.assertIn("GEN-DIR-MISMATCH", codes)
        self.assertIn("PRECISION-A5-ONLY", codes)

    def test_kv_cache_fp8_on_a2_a3_is_not_an_error(self):
        # 官方 A2/A3 recipe 自己也带 --kv-cache-dtype fp8；只能 INFO，不能拦。
        hit = None
        for preset, gen in generation.iter_presets(Path(kb.RECIPES_ROOT)):
            if gen not in ("A2", "A3"):
                continue
            data = generation.load_preset(preset)
            if any(f.code == "KV-FP8-DTYPE" for f in generation.audit(data, preset.parent.name, gen)):
                hit = (preset, data, gen)
                break
        self.assertIsNotNone(hit, "仓库里应存在带 --kv-cache-dtype fp8 的 A2/A3 recipe")
        preset, data, gen = hit
        errors = [f for f in generation.audit(data, preset.parent.name, gen) if f.error]
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
