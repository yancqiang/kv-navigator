# -*- coding: utf-8 -*-
"""plan 级审计（R23/R25/R27/R28）回归。"""
from __future__ import annotations

import unittest

from kv_navigator import knowledge_base as kb
from kv_navigator.rules import plan_audit


def _plan(**over):
    plan = {
        "platform": {"server_type": "A3", "shape": "pd", "nodes": 2,
                     "pd_nodes": {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}},
        "model": {"name": "GLM-5.3"},
        "kv_backend": {"type": "memcache", "level": 2},
        "instances": [], "gates": [],
        "metadata": {"origins": {}, "resolved": {}, "decisions": []},
        "diff": {"user": []},
    }
    plan.update(over)
    return plan


class PlanAuditTest(unittest.TestCase):
    def test_r23_same_value_tuning(self):
        plan = _plan(diff={"user": [{"key": "engine.tp", "from": 8, "to": 8, "instance": "p0"}]})
        out = plan_audit.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("R23", 0), 1)

    def test_r27_d_side_product_excludes_dcp(self):
        plan = _plan(instances=[{
            "name": "d0", "role": "decode", "host": "10.0.0.2", "npus": 64,
            "topology": {"tp": 8, "dp": 1, "pp": 1, "dcp": 8},
            "argv": ["--decode-context-parallel-size", "8"],
            "env": {},
        }])
        out = plan_audit.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("R27", 0), 1)

    def test_r27_clean_d_side(self):
        plan = _plan(instances=[{
            "name": "d0", "role": "decode", "host": "10.0.0.2", "npus": 8,
            "topology": {"tp": 8, "dp": 1, "pp": 1, "dcp": 8},
            "argv": ["--decode-context-parallel-size", "8"],
            "env": {},
        }])
        out = plan_audit.audit(plan)
        self.assertNotIn("R27", out["by_rule"])

    def test_r25_official_env_overridden_by_policy(self):
        recipe = next((r for r in kb.load_recipes()
                       if any(i.role == "single" and i.env for i in r.instances)), None)
        if recipe is None:
            self.skipTest("语料里没有带 env 的 single recipe")
        inst = next(i for i in recipe.instances if i.role == "single" and i.env)
        key, value = next(iter(inst.env.items()))
        plan = _plan(instances=[{
            "name": "n0", "role": "single", "host": "10.0.0.1", "npus": 8,
            "recipe_id": recipe.recipe_id, "template": {"source_recipe": recipe.recipe_id},
            "topology": {"tp": 8, "dp": 1, "pp": 1}, "argv": [], "env": {key: "changed"},
        }])
        plan["metadata"]["origins"] = {"instances.0.env:%s" % key: "policy:test"}
        out = plan_audit.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("R25", 0), 1)

    def test_r40_hierarchy_conflicts_fused_mc2(self):
        plan = _plan(instances=[{
            "name": "p0", "role": "prefill", "host": "10.0.0.1", "npus": 8,
            "topology": {"tp": 8, "dp": 1, "pp": 1},
            "argv": ["--additional-config",
                     '{"mc2_comm_alg":"hierarchy","enable_fused_mc2":3}'],
            "env": {},
        }])
        out = plan_audit.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("R40", 0), 1)

    def test_r35_mxfp8_requires_a5(self):
        plan = _plan(instances=[{
            "name": "p0", "role": "prefill", "host": "10.0.0.1", "npus": 8,
            "topology": {"tp": 8, "dp": 1, "pp": 1},
            "argv": ["--additional-config", '{"quantized_all_reduce_config":{"quant_dtype":"mxfp8"}}'],
            "env": {},
        }])
        out = plan_audit.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("R35", 0), 1)

    def test_r35_a5_tp8_clean(self):
        plan = _plan(
            platform={"server_type": "A5", "shape": "pd", "nodes": 2,
                      "pd_nodes": {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}},
            instances=[{
                "name": "p0", "role": "prefill", "host": "10.0.0.1", "npus": 8,
                "topology": {"tp": 8, "dp": 1, "pp": 1},
                "argv": ["--additional-config", '{"quantized_all_reduce_config":{"quant_dtype":"mxfp8"}}'],
                "env": {},
            }])
        out = plan_audit.audit(plan)
        self.assertNotIn("R35", out["by_rule"])


if __name__ == "__main__":
    unittest.main()
