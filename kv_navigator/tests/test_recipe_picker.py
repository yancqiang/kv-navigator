# -*- coding: utf-8 -*-
"""三级 catalog / 候选接口 / pin 门禁的回归。"""
from __future__ import annotations

import unittest

from kv_navigator import catalog, knowledge_base as kb, match, param_meta, planner
from kv_navigator.tests import _perf_support as s
from kv_navigator.ui import server


class CatalogTest(unittest.TestCase):
    def test_catalog_covers_all_recipes_and_ids_are_path_ids(self):
        doc = catalog.load()
        self.assertIsNotNone(doc, "recipes/catalog.yaml 缺失")
        self.assertEqual(doc.get("recipe_count"), 202)
        ids = {r.recipe_id for r in kb.load_recipes()}
        self.assertEqual(set(catalog.recipe_index(doc)), ids, "catalog 与知识库 recipe_id 不一致")
        self.assertEqual(len(ids), 202)

    def test_w8a8_and_w8a8c8_are_never_merged(self):
        doc = catalog.load()
        idx = catalog.recipe_index(doc)
        for rid, row in idx.items():
            base, key = row.get("quant_base"), row.get("quant_key") or ""
            if base == "w8a8":
                self.assertFalse(key.startswith("w8a8c8"), rid)
            if base == "w8a8c8":
                self.assertTrue(key.startswith("w8a8c8"), rid)
            if base == "w4a8":
                self.assertFalse(key.startswith("w4a8c8"), rid)
        self.assertIn("w8a8", {r.get("quant_base") for r in idx.values()})
        self.assertIn("w8a8c8", {r.get("quant_base") for r in idx.values()})

    def test_tree_is_three_levels_and_has_metadata(self):
        tree = catalog.tree()
        self.assertTrue(tree)
        for fam in tree:
            self.assertTrue(fam["models"])
            for m in fam["models"]:
                self.assertTrue(m["bases"])
                self.assertTrue(m["quants"])
                for q in m["quants"]:
                    for r in q["recipes"]:
                        self.assertTrue(r["recipe_id"])
                        self.assertTrue(r["series"])
                        self.assertIn("nodes", r)
                        self.assertIn("deploy", r)

    def test_detail_reads_preset(self):
        d = catalog.detail(s.QWEN_A2)
        self.assertTrue(d.get("ok"), d)
        self.assertTrue(d.get("instances"))
        self.assertEqual(d.get("recipe_id"), s.QWEN_A2)


class MatchTest(unittest.TestCase):
    def test_candidates_shape_and_reasons(self):
        doc = catalog.load()
        out = match.evaluate(doc, family="GLM", model="GLM5.3", base="w8a8c8",
                             series="A2", nodes=1)
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(out["counts"]["total"], 1)
        self.assertGreaterEqual(out["counts"]["eligible"], 1)
        self.assertEqual(out["counts"]["direct"], 0)       # A2 GLM5.3 没有 1 台配方
        self.assertTrue(any(x["reasons"] for x in out["candidates"]))

    def test_backend_is_not_a_hard_filter(self):
        doc = catalog.load()
        out = match.evaluate(doc, family="GLM", model="GLM5.3", base="w8a8c8",
                             series="A2", backend="mooncake")
        ids = {x["recipe_id"] for x in out["candidates"]}
        self.assertIn("GLM5.3/ascend_a2_w8a8c8_memcache_dram", ids)

    def test_direct_usable_only_when_nodes_and_deploy_match(self):
        doc = catalog.load()
        out = match.evaluate(doc, family="Qwen", model="Qwen3.8-27B", base="w8a8",
                             series="A2", nodes=1)
        direct = [x for x in out["candidates"] if x["direct_usable"]]
        self.assertTrue(direct)
        for x in direct:
            self.assertEqual(x["nodes"], 1)


class ServerCandidateTest(unittest.TestCase):
    def test_candidates_endpoint_query(self):
        out = server._recipe_candidates({"family": ["GLM"], "model": ["GLM5.3"],
                                         "base": ["w8a8c8"], "series": ["A2"],
                                         "nodes": ["1"]})
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(out["counts"]["total"], 1)
        self.assertEqual(out["counts"]["direct"], 0)

    def test_import_restores_recipe_id(self):
        prof = {"schema": server._PROFILE_SCHEMA,
                "param_meta_version": param_meta.load_meta().get("param_meta_version"),
                "context": {}, "recipe_id": s.QWEN_A2, "tuning": {}, "raw_args": []}
        got = server._tuning_import({"profile": prof, "input": s.raw_for(s.QWEN_A2)})
        self.assertTrue(got["ok"], got)
        self.assertEqual(got["input"].get("recipe_id"), s.QWEN_A2)

    def test_import_drops_incompatible_recipe_id(self):
        prof = {"schema": server._PROFILE_SCHEMA,
                "param_meta_version": param_meta.load_meta().get("param_meta_version"),
                "context": {}, "recipe_id": s.GLM_A3, "tuning": {}, "raw_args": []}
        got = server._tuning_import({"profile": prof, "input": s.raw_for(s.QWEN_A2)})
        self.assertTrue(got["ok"], got)
        self.assertNotEqual(got["input"].get("recipe_id"), s.GLM_A3)
        self.assertTrue(any("不符" in w for w in got["warnings"]), got["warnings"])


class PinGateTest(unittest.TestCase):
    def test_pin_rejects_other_model(self):
        raw = s.raw_for(s.QWEN_A2)
        raw["recipe_id"] = s.GLM_A3
        plan, errs = planner.build_plan(raw)
        self.assertFalse(plan)
        self.assertTrue(any("模型" in e or "不符" in e for e in errs), errs)

    def test_pin_accepts_same_model_and_quant(self):
        raw = s.raw_for(s.QWEN_A2)
        raw["recipe_id"] = s.QWEN_A2
        raw["quant_tag"] = "w8a8"
        plan, errs = planner.build_plan(raw)
        self.assertEqual(errs, [])
        self.assertEqual((plan or {}).get("metadata", {}).get("recipe", {}).get("selected"), s.QWEN_A2)

    def test_pin_rejects_quant_mismatch(self):
        raw = s.raw_for(s.QWEN_A2)
        raw["recipe_id"] = s.QWEN_A2
        raw["quant_tag"] = "w8a8c8"
        plan, errs = planner.build_plan(raw)
        self.assertFalse(plan)
        self.assertTrue(any("量化档" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
