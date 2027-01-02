# -*- coding: utf-8 -*-
"""内核入口（generate / audit_plan / audit_bundle / explain / rules_inventory）回归。"""
from __future__ import annotations

import tempfile
import unittest

from kv_navigator import kernel

RAW = {
    "server_type": "A3", "nodes": [{"host": "10.0.0.1"}],
    "model": "Qwen3.8-27B", "weight_path": "/models/Qwen3.8-27B",
    "deploy_mode": "colocated", "scene": "chat", "backend": "memcache",
    "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1",
}


class KernelTest(unittest.TestCase):
    def test_generate_returns_plan(self):
        plan, errs = kernel.generate(dict(RAW))
        self.assertEqual(errs, [])
        self.assertEqual(plan["metadata"]["capability_tier"], "standard")
        self.assertTrue(plan["instances"])

    def test_audit_plan_is_read_only(self):
        plan, _ = kernel.generate(dict(RAW))
        before = len(plan["gates"])
        out = kernel.audit_plan(plan)
        self.assertIn("ok", out)
        self.assertIn("fresh", out)
        self.assertIn("existing", out)
        self.assertEqual(len(plan["gates"]), before, "audit_plan 不能改原 plan 的 gates")

    def test_explain_has_template_and_origins(self):
        plan, _ = kernel.generate(dict(RAW))
        e = kernel.explain(plan)
        self.assertIn("template", e)
        self.assertIn("origins", e)
        self.assertIn("repair_log", e)

    def test_inventory_tracks_full_legacy_corpus(self):
        inv = kernel.rules_inventory()
        self.assertGreaterEqual(inv["active"]["total"], 34)
        self.assertEqual(inv["legacy"]["total"], 624)
        self.assertEqual(inv["coverage"]["broken"], [])

    def test_pool_config_schema_asset(self):
        from kv_navigator import data_assets
        s = data_assets.pool_config_schema()
        self.assertIn("memcache", s)
        self.assertIn("mooncake", s)
        self.assertTrue(s["memcache"]["constraints"])
        self.assertTrue(s["mooncake"]["constraints"])

    def test_audit_bundle_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = kernel.audit_bundle(tmp)
            self.assertIn("ok", out)


if __name__ == "__main__":
    unittest.main()
