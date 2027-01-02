# -*- coding: utf-8 -*-
"""分侧模板选型、P/D 兼容、合并与 origin 标注的回归。"""
from __future__ import annotations

import unittest

from kv_navigator import contract, origins, planner
from kv_navigator import template as tpl
from kv_navigator import template_registry as reg


def _plan(shape="pd", nodes=2, p=None, d=None, gen="A3"):
    return {
        "platform": {"server_type": gen, "shape": shape, "nodes": nodes,
                     "pd_nodes": {"p": p or ["10.0.0.%d" % i for i in range(1, (nodes // 2) + 1)],
                                  "d": d or ["10.0.0.%d" % i for i in range((nodes // 2) + 1, nodes + 1)]},
                     "cards_per_node": 8},
        "model": {"name": "GLM-5.4", "family": "glm"},
        "kv_backend": {"type": "memcache", "level": 2},
        "instances": [], "metadata": {},
    }


class ShapeTest(unittest.TestCase):
    def test_shape_key(self):
        self.assertEqual(tpl.shape_key(_plan("pd", 4)), "2P2D")
        self.assertEqual(tpl.shape_key(_plan("colocated", 1)), "COLOC-1N")
        self.assertEqual(tpl.shape_key(_plan("colocated", 4)), "COLOC-4N")


class SelectTest(unittest.TestCase):
    def test_exact_and_borrow(self):
        sels = tpl.select_all(_plan("pd", 4), "GLM-5.4")
        self.assertIn("P", sels)
        self.assertIn("D", sels)
        self.assertEqual(sels["P"].template["key"]["shape"], "2P2D")
        self.assertEqual(sels["P"].confidence, "exact")

    def test_missing_shape_borrows_same_model(self):
        sels = tpl.select_all(_plan("pd", 6), "GLM-5.4")
        self.assertIn("P", sels)
        self.assertIn(sels["P"].confidence, ("borrow", "family", "exact"))
        self.assertEqual(sels["P"].template["key"]["model"], "GLM-5.4")

    def test_unknown_model_has_no_selection(self):
        self.assertEqual(tpl.select_all(_plan("colocated", 1), "No-Such-Model"), {})

    def test_quant_mismatch_increases_distance(self):
        a = tpl.select(_plan("pd", 4), "GLM-5.4", "P")
        b = tpl.select(_plan("pd", 4), "GLM-5.4", "P", quant_tag="w4a8")
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertGreaterEqual(b.distance, a.distance)


class CompatTest(unittest.TestCase):
    def _sel(self, model, side="P", gen="A3"):
        t = {"key": {"gen": gen, "model": model, "shape": "2P2D", "side": side},
             "source_recipe": "%s/x" % model, "engine_version": "v0.34.0rc1",
             "verified": True, "quant_base": "w8a8", "completeness": {"score": 10}}
        return tpl.Selection(side=side, template=t, confidence="exact", distance=0.0,
                             shape="2P2D", alternatives=[])

    def test_same_family_is_ok(self):
        issues = tpl.compatible({"P": self._sel("GLM-5.4", "P"), "D": self._sel("GLM-5", "D")})
        self.assertFalse([i for i in issues if i["level"] == "BLOCK"])

    def test_cross_family_is_block(self):
        issues = tpl.compatible({"P": self._sel("GLM-5.4", "P"), "D": self._sel("Qwen3.8-27B", "D")})
        self.assertTrue([i for i in issues if i["level"] == "BLOCK"])

    def test_version_mismatch_is_risk(self):
        a = self._sel("GLM-5.4", "P")
        b = self._sel("GLM-5", "D")
        b.template["engine_version"] = "v0.32.0rc1"
        issues = tpl.compatible({"P": a, "D": b})
        self.assertTrue([i for i in issues if i["level"] == "RISK" and "版本" in i["msg"]])


class CombineTest(unittest.TestCase):
    def test_primary_recipe_combines_sides(self):
        sels = tpl.select_all(_plan("pd", 4), "GLM-5.4")
        recipe = tpl.primary_recipe(sels)
        self.assertIsNotNone(recipe)
        self.assertTrue(any(i.role == "prefill" for i in recipe.instances))
        self.assertTrue(any(i.role == "decode" for i in recipe.instances))

    def test_single_side_uses_single_recipe(self):
        sels = tpl.select_all(_plan("colocated", 1), "GLM-5.4")
        self.assertIn("S", sels)
        recipe = tpl.primary_recipe(sels)
        self.assertIsNotNone(recipe)


class AnnotateTest(unittest.TestCase):
    def test_annotate_and_origins(self):
        plan = _plan("pd", 4)
        sels = tpl.select_all(plan, "GLM-5.4")
        recipe = tpl.primary_recipe(sels)
        planner._instances_from_recipe(plan, recipe, ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"])
        tpl.annotate(plan, sels)
        tpl.apply_origins(plan, sels)
        self.assertEqual(plan["metadata"]["template"]["mode"], "per-side")
        self.assertTrue(plan["metadata"]["origins"])
        self.assertTrue(all(str(v).startswith("template:") for v in plan["metadata"]["origins"].values()))
        self.assertEqual(origins.check_origins(plan), [])


class BuildPlanIntegrationTest(unittest.TestCase):
    def test_near_miss_model_uses_template_not_minimal(self):
        raw = {"server_type": "A3", "nodes": ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"],
               "model": "GLM-5.4", "weight_path": "/models/GLM-5.4", "deploy_mode": "colocated",
               "scene": "coding", "backend": "memcache", "nic": "eth0",
               "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1"}
        plan, errs = planner.build_plan(raw)
        self.assertEqual(errs, [])
        meta = plan.get("metadata") or {}
        self.assertIsNotNone(meta.get("template"), "应走模板路径")
        self.assertTrue(meta.get("origins"))
        self.assertFalse(any(g["id"] == "NO-RECIPE" for g in plan["gates"]),
                         "走模板时不应再报最小可跑 NO-RECIPE")


if __name__ == "__main__":
    unittest.main()
