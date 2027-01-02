# -*- coding: utf-8 -*-
"""偏好规则与高中低三档的回归。"""
from __future__ import annotations

import json
import unittest

from kv_navigator import contract, planner
from kv_navigator.rules import engine, schema


def _plan(tier="high"):
    argv = [
        "--tensor-parallel-size", "8", "--port", "8000",
        "--compilation-config", json.dumps({"cudagraph_mode": "PIECEWISE", "other": 1}),
        "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3}),
        "--max-num-seqs", "8", "--max-num-batched-tokens", "16384",
        "--kv-cache-dtype", "fp8", "--block-size", "64",
        "--enable-expert-parallel", "--enable-prefix-caching",
        "--enable-chunked-prefill", "--async-scheduling", "--enable-eplb",
        "--additional-config", json.dumps({"enable_cpu_binding": True, "keep": 1}),
    ]
    return {
        "platform": {"server_type": "A3", "shape": "pd", "nodes": 2,
                     "pd_nodes": {"p": ["10.0.0.1"], "d": ["10.0.0.2"]},
                     "hosts": ["10.0.0.1", "10.0.0.2"], "cards_per_node": 8},
        "model": {"name": "GLM-5.3", "family": "glm"},
        "kv_backend": {"type": "memcache", "level": 2, "per_node_dram_gib": 640, "total_dram_gib": 1280},
        "infra": {"ssd": {"disks_per_server": 0}, "nic": {"name": "eth0"}},
        "instances": [{"name": "P0", "role": "prefill", "node": 0, "host": "10.0.0.1",
                       "port": 8000, "engine_id": "0", "npus": 8,
                       "topology": {"tp": 8, "dp": 1, "pp": 1, "pcp": 1, "nnodes": 1},
                       "argv": list(argv), "env": {}, "kv_before": None}],
        "workload": {"scene": "chat"}, "acceptance": {"tier": "standard"},
        "gates": [], "metadata": {"resolved": {}, "decisions": [], "origins": {},
                                  "capability_tier": tier},
    }


def _flag(inst, name):
    argv = inst["argv"]
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "<on>"
    return None


class PreferencePackTest(unittest.TestCase):
    def test_pack_has_twelve_plus_rules(self):
        ids = [r["id"] for r in schema.load_packs() if r["layer"] == "preference"]
        self.assertGreaterEqual(len(ids), 12)
        self.assertEqual(len(ids), len(set(ids)))

    def test_standard_skips_preferences(self):
        plan = _plan("standard")
        engine.run(plan)
        inst = plan["instances"][0]
        # 策略规则可以补缺失（如 max-model-len），但偏好控制的参数必须保持模板原值
        self.assertEqual(_flag(inst, "--max-num-batched-tokens"), "16384")
        self.assertEqual(_flag(inst, "--max-num-seqs"), "8")
        self.assertEqual(_flag(inst, "--block-size"), "64")
        self.assertEqual(json.loads(_flag(inst, "--compilation-config"))["cudagraph_mode"], "PIECEWISE")
        self.assertEqual(json.loads(_flag(inst, "--speculative-config"))["num_speculative_tokens"], 3)
        self.assertEqual(_flag(inst, "--enable-expert-parallel"), "<on>")

    def test_high_applies_aggressive_values(self):
        plan = _plan("high")
        engine.run(plan)
        inst = plan["instances"][0]
        self.assertEqual(_flag(inst, "--max-num-batched-tokens"), "32768")
        self.assertEqual(_flag(inst, "--max-num-seqs"), "16")
        self.assertEqual(_flag(inst, "--block-size"), "128")
        graph = json.loads(_flag(inst, "--compilation-config"))
        self.assertEqual(graph["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertEqual(graph["other"], 1, "json_set 不能丢其它键")
        spec = json.loads(_flag(inst, "--speculative-config"))
        self.assertEqual(spec["num_speculative_tokens"], 5)
        add = json.loads(_flag(inst, "--additional-config"))
        self.assertTrue(add["enable_cpu_binding"])
        self.assertEqual(add["keep"], 1)

    def test_low_applies_conservative_values(self):
        plan = _plan("low")
        engine.run(plan)
        inst = plan["instances"][0]
        self.assertEqual(_flag(inst, "--max-num-batched-tokens"), "8192")
        self.assertEqual(_flag(inst, "--max-num-seqs"), "4")
        self.assertEqual(_flag(inst, "--block-size"), "16")
        self.assertEqual(_flag(inst, "--kv-cache-dtype"), "bf16")
        self.assertIsNone(_flag(inst, "--enable-expert-parallel"))
        self.assertIsNone(_flag(inst, "--async-scheduling"))
        self.assertIsNone(_flag(inst, "--enable-eplb"))
        self.assertIsNone(_flag(inst, "--enable-prefix-caching"))
        self.assertEqual(_flag(inst, "--no-enable-prefix-caching"), "<on>")
        spec = json.loads(_flag(inst, "--speculative-config"))
        self.assertEqual(spec["num_speculative_tokens"], 1)


class TierValidationTest(unittest.TestCase):
    def test_invalid_tier_rejected(self):
        raw = {"server_type": "A3", "nodes": [{"host": "10.0.0.1"}], "model": "Qwen3.8-27B",
               "weight_path": "/w", "deploy_mode": "colocated", "scene": "chat",
               "backend": "memcache", "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1",
               "capability_tier": "ultra"}
        _, errs = planner.build_plan(raw)
        self.assertTrue(any("capability_tier" in e for e in errs), errs)

    def test_tier_recorded_in_plan(self):
        raw = {"server_type": "A3", "nodes": [{"host": "10.0.0.1"}], "model": "Qwen3.8-27B",
               "weight_path": "/w", "deploy_mode": "colocated", "scene": "chat",
               "backend": "memcache", "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1",
               "capability_tier": "low"}
        plan, errs = planner.build_plan(raw)
        self.assertEqual(errs, [])
        self.assertEqual(plan["metadata"]["capability_tier"], "low")
        self.assertEqual(plan["acceptance"]["tier"], "standard")


if __name__ == "__main__":
    unittest.main()
