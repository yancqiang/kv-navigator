# -*- coding: utf-8 -*-
"""Leave-one-out 指标与模板/计划解释接口的回归。"""
from __future__ import annotations

import unittest

from kv_navigator import knowledge_base as kb, loo
from kv_navigator.ui import server


class MetricTest(unittest.TestCase):
    def test_flag_map_excludes_volatile_and_sorts_json(self):
        argv = ["--port", "8000", "--host", "0.0.0.0", "--model", "/w",
                "--compilation-config", '{"b":2,"a":1}', "--tensor-parallel-size", "8"]
        m = loo.flag_map(argv)
        self.assertNotIn("--port", m)
        self.assertNotIn("--host", m)
        self.assertNotIn("--model", m)
        self.assertEqual(m["--compilation-config"], '{"a": 1, "b": 2}')
        self.assertEqual(m["--tensor-parallel-size"], "8")

    def test_env_map_excludes_node_specific(self):
        m = loo.env_map({"HCCL_IF_IP": "10.0.0.1", "HCCL_BUFFSIZE": "1024"})
        self.assertNotIn("HCCL_IF_IP", m)
        self.assertEqual(m["HCCL_BUFFSIZE"], "1024")

    def test_compare_maps(self):
        p, r, f = loo.compare_maps({"a": "1", "b": "2"}, {"a": "1", "c": "3"})
        self.assertEqual(p, 0.5)
        self.assertEqual(r, 0.5)
        self.assertEqual(f, 0.5)
        self.assertEqual(loo.compare_maps({}, {}), (1.0, 1.0, 1.0))

    def test_compare_plan_sides(self):
        recipes = {r.recipe_id: r for r in kb.load_recipes()}
        r = next(x for x in recipes.values() if any(i.role == "single" for i in x.instances))
        plan = {"instances": [{"role": "single", "argv": list(r.instances[0].argv),
                               "env": dict(r.instances[0].env)}]}
        m = loo.compare_plan(r, plan)
        self.assertIn("S", m)
        self.assertEqual(m["S"]["flag_f1"], 1.0)


class LooCaseTest(unittest.TestCase):
    def test_one_case_runs(self):
        r = kb.load_recipes()[0]
        out = loo.run_case(r)
        self.assertTrue(out["ok"], out.get("errors"))
        self.assertTrue(out["metrics"])
        for side in out["metrics"]:
            self.assertIn("flag_f1", out["metrics"][side])
            self.assertIn("env_f1", out["metrics"][side])


class ExplainApiTest(unittest.TestCase):
    def test_template_summary(self):
        out = server._template_summary()
        self.assertTrue(out["ok"], out)
        self.assertEqual(set(out["counts"]), {"serve", "borrows", "pool", "router", "env"})

    def test_template_serve(self):
        out = server._template_serve({"gen": ["A3"], "model": ["GLM-5.4"],
                                      "shape": ["2P2D"], "side": ["P"]})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["template"]["key"]["shape"], "2P2D")

    def test_plan_explain(self):
        plan = {"metadata": {"template": {"mode": "per-side"},
                             "origins": {"a": "template:x", "b": "rule:y", "c": "user"},
                             "repair_log": [{"id": "TOPO-PRODUCT"}]},
                "gates": [{"id": "X", "level": "RISK", "msg": "m"}]}
        out = server._plan_explain(plan)
        self.assertEqual(out["origins"]["total"], 3)
        self.assertEqual(out["origins"]["by_prefix"]["template"], 1)
        self.assertEqual(out["repair_log"][0]["id"], "TOPO-PRODUCT")
        self.assertEqual(out["gates"][0]["id"], "X")


if __name__ == "__main__":
    unittest.main()
