# -*- coding: utf-8 -*-
"""规则引擎与 origin 追踪的回归。"""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from kv_navigator import contract, origins, planner
from kv_navigator.rules import engine, schema


def _inst(name, role, host, port=8000, eid="0", npus=8, tp=8, pp=1, pcp=1, extra=None):
    argv = ["--tensor-parallel-size", str(tp), "--port", str(port)]
    if pp > 1:
        argv += ["--pipeline-parallel-size", str(pp)]
    if pcp > 1:
        argv += ["--prefill-context-parallel-size", str(pcp)]
    argv += list(extra or [])
    return {"name": name, "role": role, "node": 0, "host": host, "port": port,
            "engine_id": eid, "npus": npus,
            "topology": {"tp": tp, "dp": 1, "pp": pp, "pcp": pcp, "nnodes": 1},
            "argv": argv, "env": {}, "kv_before": None}


def _plan(**over):
    plan = {
        "schema": {"version": "1.0"}, "tool_version": "1.0.0", "cluster": {"name": "t"}, "refs": {},
        "platform": {"server_type": "A3", "physical_cards_per_node": 8, "logical_npus_per_node": 16,
                     "nodes": 2, "shape": "pd", "pd_nodes": {"p": ["10.0.0.1"], "d": ["10.0.0.2"]},
                     "cards_per_node": 8, "machine_model": None},
        "model": {"name": "GLM-5.3", "family": "glm", "inference_engine": "vLLM",
                  "weight_path": "/w", "inference_image": "img", "quantization": None},
        "kv_backend": {"type": "memcache", "mode": "standalone", "level": 2,
                       "per_npu_dram_gb": 40, "per_node_dram_gib": 640, "total_dram_gib": 1280,
                       "master_ha": False, "kv_lease_ttl": 60000},
        "infra": {"memory": {}, "ssd": {"disks_per_server": 0}, "nic": {"name": "eth0"}},
        "instances": [_inst("P0", "prefill", "10.0.0.1", eid="0"),
                      _inst("D0", "decode", "10.0.0.2", eid="1")],
        "workload": {"scene": "coding"}, "acceptance": {"tier": "standard"},
        "gates": [], "metadata": {"resolved": {}, "decisions": [], "recipe": {}, "origins": {}},
    }
    plan.update(over)
    return plan


def _ids(plan, level="BLOCK"):
    return [g["id"] for g in plan["gates"] if g["level"] == level]


class SchemaTest(unittest.TestCase):
    def test_packs_load_and_unique(self):
        rules = schema.load_packs()
        self.assertGreaterEqual(len(rules), 15)
        ids = [r["id"] for r in rules]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(r["_pack"].endswith(".yaml") for r in rules))

    def test_execution_order_is_category_then_priority(self):
        rules = schema.iter_rules()
        cats = [schema.CATEGORY_ORDER[r["category"]] for r in rules]
        self.assertEqual(cats, sorted(cats))


class MatcherTest(unittest.TestCase):
    def test_simple_and_list_and_bool(self):
        ctx = {"gen": "A3", "backend": "mooncake", "is_moe": True, "nodes": 4}
        self.assertTrue(engine.matches({"gen": ["A2", "A3"]}, ctx, _plan()))
        self.assertTrue(engine.matches({"backend": "mooncake", "is_moe": True}, ctx, _plan()))
        self.assertFalse(engine.matches({"is_moe": False}, ctx, _plan()))
        self.assertTrue(engine.matches({"nodes_gte": 2}, ctx, _plan()))

    def test_has_flag_and_any(self):
        plan = _plan()
        self.assertTrue(engine.matches({"has_flag": ["--tensor-parallel-size"]}, {}, plan))
        self.assertFalse(engine.matches({"has_flag": ["--no-such-flag"]}, {}, plan))
        self.assertTrue(engine.matches({"any": [{"gen": "A2"}, {"gen": "A3"}]}, {"gen": "A3"}, plan))


class CheckTest(unittest.TestCase):
    def test_clean_plan_has_no_blocks(self):
        plan = _plan()
        engine.run(plan)
        self.assertEqual(_ids(plan), [], [(g["id"], g["msg"]) for g in plan["gates"]])

    def test_topology_product(self):
        plan = _plan()
        plan["instances"][0]["topology"]["tp"] = 4   # 4 != npus 8
        engine.run(plan)
        self.assertIn("I-TOPO-01", _ids(plan))

    def test_pp_pcp_exclusive(self):
        plan = _plan()
        plan["instances"][0] = _inst("P0", "prefill", "10.0.0.1", pp=2, pcp=2)
        engine.run(plan)
        self.assertIn("I-TOPO-02", _ids(plan))

    def test_hosts_disjoint(self):
        plan = _plan()
        plan["instances"][1]["host"] = "10.0.0.1"
        engine.run(plan)
        self.assertIn("I-HOST-01", _ids(plan))

    def test_ports_unique(self):
        plan = _plan()
        plan["instances"][1]["host"] = "10.0.0.1"
        plan["instances"][1]["port"] = 8000
        engine.run(plan)
        self.assertIn("I-PORT-01", _ids(plan))

    def test_pool_capacity(self):
        plan = _plan()
        plan["kv_backend"]["total_dram_gib"] = 999
        engine.run(plan)
        self.assertIn("I-POOL-01", _ids(plan))

    def test_level3_requires_ssd(self):
        plan = _plan()
        plan["kv_backend"]["level"] = 3
        engine.run(plan)
        self.assertIn("I-POOL-02", _ids(plan))

    def test_memcache_engine_id(self):
        plan = _plan()
        plan["instances"][1]["engine_id"] = "0"   # D 应为 1
        engine.run(plan)
        self.assertIn("I-ENGINE-01", _ids(plan))

    def test_kv_role(self):
        plan = _plan()
        plan["instances"][0]["kv_before"] = {"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer"}
        engine.run(plan)
        self.assertIn("I-KV-01", _ids(plan))

    def test_a2_nic_required(self):
        plan = _plan()
        plan["platform"]["server_type"] = "A2"
        plan["infra"]["nic"]["name"] = ""
        engine.run(plan)
        self.assertIn("I-NET-01", _ids(plan))

    def test_a5_machine_model_required(self):
        plan = _plan()
        plan["platform"]["server_type"] = "A5"
        engine.run(plan)
        self.assertIn("I-GEN-01", _ids(plan))


class ActionTest(unittest.TestCase):
    def test_dense_drops_expert_parallel(self):
        plan = _plan()
        plan["model"]["name"] = "Qwen3.8-27B"
        plan["model"]["family"] = "qwen"
        for inst in plan["instances"]:
            inst["argv"].append("--enable-expert-parallel")
        engine.run(plan)
        for inst in plan["instances"]:
            self.assertNotIn("--enable-expert-parallel", inst["argv"])

    def test_drop_bare_flag_keeps_next_flag(self):
        """裸开关后面跟的是另一个 flag，不能把下一个 flag 误删（只留值）。"""
        plan = _plan()
        plan["model"]["name"] = "Qwen3.8-27B"
        plan["model"]["family"] = "qwen"
        inst = plan["instances"][0]
        inst["argv"] = ["--enable-expert-parallel", "--data-parallel-size", "8", "--port", "8000"]
        engine.run(plan)
        self.assertNotIn("--enable-expert-parallel", inst["argv"])
        self.assertIn("--data-parallel-size", inst["argv"])
        self.assertIn("8", inst["argv"])

    def test_non_ssm_drops_replayssm(self):
        plan = _plan()
        for inst in plan["instances"]:
            inst["argv"].append("--use-replayssm")
        engine.run(plan)
        for inst in plan["instances"]:
            self.assertNotIn("--use-replayssm", inst["argv"])

    def test_a3_fabric_env_only_if_missing(self):
        plan = _plan()
        engine.run(plan)
        self.assertEqual(plan["instances"][0]["env"].get("ASCEND_ENABLE_USE_FABRIC_MEM"), "1")
        self.assertEqual(origins.get_origin(plan, "instances.0.env:ASCEND_ENABLE_USE_FABRIC_MEM"),
                         "rule:P-GEN-01")

    def test_a3_fabric_env_does_not_overwrite(self):
        plan = _plan()
        for inst in plan["instances"]:
            inst["env"]["ASCEND_ENABLE_USE_FABRIC_MEM"] = "0"
        engine.run(plan)
        self.assertEqual(plan["instances"][0]["env"]["ASCEND_ENABLE_USE_FABRIC_MEM"], "0")

    def test_conflict_is_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.yaml"
            p.write_text(yaml.safe_dump({
                "schema": "kv-param-rules/1",
                "rules": [
                    {"id": "X-01", "category": "generation", "layer": "policy", "priority": 1,
                     "when": {"gen": "A3"}, "action": {"type": "set", "target": {"role": "all"},
                                                      "param": {"kind": "env", "name": "K", "value": "1"}},
                     "gate": {"level": "RISK", "msg": "x"}},
                    {"id": "X-02", "category": "generation", "layer": "policy", "priority": 2,
                     "when": {"gen": "A3"}, "action": {"type": "set", "target": {"role": "all"},
                                                      "param": {"kind": "env", "name": "K", "value": "2"}},
                     "gate": {"level": "RISK", "msg": "x"}},
                ]}, allow_unicode=True), encoding="utf-8")
            plan = _plan()
            schema.reload()
            engine.run(plan, packs=tmp)
            self.assertIn("RULE-CONFLICT", _ids(plan))
            schema.reload()


class PolicyTest(unittest.TestCase):
    def test_non_ssm_drops_mamba_dtype(self):
        plan = _plan()
        for inst in plan["instances"]:
            inst["argv"] += ["--mamba-ssm-cache-dtype", "bf16"]
        engine.run(plan)
        for inst in plan["instances"]:
            self.assertNotIn("--mamba-ssm-cache-dtype", inst["argv"])

    def test_non_multimodal_drops_mm_limit(self):
        plan = _plan()
        for inst in plan["instances"]:
            inst["argv"] += ["--limit-mm-per-prompt", '{"image":1}']
        engine.run(plan)
        for inst in plan["instances"]:
            self.assertNotIn("--limit-mm-per-prompt", inst["argv"])

    def test_a2_intra_roce_env(self):
        plan = _plan()
        plan["platform"]["server_type"] = "A2"
        engine.run(plan)
        self.assertEqual(plan["instances"][0]["env"].get("HCCL_INTRA_ROCE_ENABLE"), "1")

    def test_a5_fabric_env(self):
        plan = _plan()
        plan["platform"]["server_type"] = "A5"
        plan["platform"]["machine_model"] = "950DT"
        engine.run(plan)
        self.assertEqual(plan["instances"][0]["env"].get("ASCEND_ENABLE_USE_FABRIC_MEM"), "1")

    def test_env_skeleton_fills_missing_only(self):
        plan = _plan()
        plan["instances"][0]["env"]["HCCL_BUFFSIZE"] = "2048"
        engine.run(plan)
        self.assertEqual(plan["instances"][0]["env"]["HCCL_BUFFSIZE"], "2048")
        self.assertIn("PYTORCH_NPU_ALLOC_CONF", plan["instances"][0]["env"])

    def test_ifname_and_node_ip(self):
        plan = _plan()
        plan["infra"]["nic"]["name"] = "eth9"
        engine.run(plan)
        env = plan["instances"][0]["env"]
        self.assertEqual(env.get("HCCL_SOCKET_IFNAME"), "eth9")
        self.assertEqual(env.get("VLLM_HOST_IP"), "10.0.0.1")
        self.assertEqual(env.get("HCCL_IF_IP"), "10.0.0.1")

    def test_family_parsers_fill_missing(self):
        plan = _plan()
        plan["model"]["name"] = "GLM-5.3"
        plan["model"]["family"] = "glm"
        for inst in plan["instances"]:
            inst["argv"] = [a for a in inst["argv"] if a not in
                            ("--reasoning-parser", "--tool-call-parser",
                             "--enable-auto-tool-choice", "--seed")]
        engine.run(plan)
        argv = plan["instances"][0]["argv"]
        self.assertIn("--reasoning-parser", argv)
        self.assertIn("glm47", argv)
        self.assertIn("--enable-auto-tool-choice", argv)
        self.assertIn("--seed", argv)

    def test_scene_lengths_fill_missing(self):
        plan = _plan()
        for inst in plan["instances"]:
            inst["argv"] = [a for a in inst["argv"] if a not in ("--max-model-len", "--max-num-seqs")]
        engine.run(plan)
        argv = plan["instances"][0]["argv"]
        self.assertIn("--max-model-len", argv)
        self.assertIn("--max-num-seqs", argv)


class LegacyP0AuditTest(unittest.TestCase):
    def test_c09_compilation_eager(self):
        plan = _plan()
        inst = plan["instances"][0]
        inst["argv"] += ["--compilation-config", '{"cudagraph_mode":"PIECEWISE"}', "--enforce-eager"]
        engine.run(plan)
        self.assertIn("A-C09", _ids(plan))

    def test_mx06_a2_fabric(self):
        plan = _plan()
        plan["platform"]["server_type"] = "A2"
        plan["infra"]["nic"]["name"] = "eth0"
        for inst in plan["instances"]:
            inst["env"]["ASCEND_ENABLE_USE_FABRIC_MEM"] = "1"
        engine.run(plan)
        self.assertIn("A-MX06", _ids(plan))

    def test_s2_03_external_lb_requires_moe(self):
        plan = _plan()
        plan["model"]["name"] = "Qwen3.8-27B"
        plan["model"]["family"] = "qwen"
        plan["instances"][0]["argv"] += ["--data-parallel-rank", "0"]
        engine.run(plan)
        self.assertIn("A-S2-03", _ids(plan))

    def test_s2_04_external_lb_requires_dp_gt_1(self):
        plan = _plan()
        plan["instances"][0]["argv"].append("--data-parallel-external-lb")
        engine.run(plan)
        self.assertIn("A-S2-04", _ids(plan))

    def test_s2_07_pd_tp_divisible(self):
        plan = _plan()
        plan["model"]["name"] = "Qwen3.8-27B"
        plan["model"]["family"] = "qwen"
        plan["instances"][0] = _inst("P0", "prefill", "10.0.0.1", tp=4)
        plan["instances"][1] = _inst("D0", "decode", "10.0.0.2", tp=8, eid="1")
        plan["metadata"]["topology_modified"] = ["p"]   # 只在用户改过拓扑时才判
        engine.run(plan)
        self.assertIn("A-S2-07", _ids(plan))

    def test_c02_kv_heads_tp(self):
        plan = _plan()
        plan["instances"][0] = _inst("P0", "prefill", "10.0.0.1", tp=3, npus=3)
        with patch.object(engine, "_facts_of", return_value={"num_kv_heads": 8, "is_mla": False}):
            engine.run(plan)
        self.assertIn("A-C02", _ids(plan))

    def test_c23_tp_within_cards(self):
        plan = _plan()
        plan["instances"][0] = _inst("P0", "prefill", "10.0.0.1", tp=32, npus=16)
        engine.run(plan)
        self.assertIn("A-C23", _ids(plan))

    def test_c19_short_ctx_no_pcp(self):
        plan = _plan()
        inst = plan["instances"][0]
        inst["argv"] += ["--max-model-len", "8192", "--prefill-context-parallel-size", "2"]
        inst["topology"]["pcp"] = 2
        engine.run(plan)
        self.assertIn("A-C19", _ids(plan))

    def test_c29_no_rdma_on_ascend(self):
        plan = _plan()
        plan["instances"][0]["env"]["ASCEND_GLOBAL_RESOURCE_CONFIG"] = '{"protocol":"rdma"}'
        engine.run(plan)
        self.assertIn("A-C29", _ids(plan))

    def test_mx05_hugepage_no_hccs(self):
        plan = _plan()
        env = plan["instances"][0]["env"]
        env["MC_STORE_USE_HUGEPAGE"] = "1"
        env["ASCEND_GLOBAL_RESOURCE_CONFIG"] = '{"protocol_desc":["hccs:device"]}'
        engine.run(plan)
        self.assertIn("A-MX05", _ids(plan))


class RuleCoverageTest(unittest.TestCase):
    """每条规则至少有一个测试路径（新增规则必须在这里登记）。"""

    COVERED = {
        "I-TOPO-01", "I-TOPO-02", "I-HOST-01", "I-PORT-01", "I-POOL-01", "I-POOL-02",
        "I-ENGINE-01", "I-KV-01", "I-NET-01", "I-GEN-01",
        "P-MODEL-01", "P-MODEL-02", "P-MODEL-03", "P-MODEL-04",
        "P-GEN-01", "P-GEN-02", "P-GEN-03",
        "P-ENV-01", "P-NET-01", "P-NET-02", "P-WORKLOAD-01", "P-MODEL-PARSER",
        "F-GRAPH-01", "F-SPEC-01", "F-EP-01", "F-CHUNK-01", "F-PREFIX-01", "F-PREFIX-02",
        "F-BATCH-01", "F-SEQS-01", "F-KVDTYPE-01", "F-BLOCK-01", "F-EPLB-01",
        "F-ATTN-01", "F-ASYNC-01",
        "A-C09", "A-MX06", "A-S2-03", "A-S2-04", "A-S2-07",
        "A-C23", "A-C19", "A-C29", "A-MX05", "A-C02",
    }

    def test_all_rules_covered(self):
        ids = {r["id"] for r in schema.load_packs()}
        self.assertEqual(ids - self.COVERED, set(), "新增规则未登记测试")


class OriginsTest(unittest.TestCase):
    def test_param_keys_cover_flag_env_and_json(self):
        plan = _plan()
        plan["instances"][0]["argv"] += ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}']
        keys = origins.param_keys(plan)
        self.assertIn("instances.0.argv:--tensor-parallel-size", keys)
        self.assertIn("instances.0.argv:--speculative-config", keys)
        self.assertIn("instances.0.json:--speculative-config:method", keys)
        self.assertIn("instances.0.json:--speculative-config:num_speculative_tokens", keys)

    def test_check_origins_reports_missing(self):
        plan = _plan()
        plan["metadata"]["origins"] = {}
        bad = origins.check_origins(plan)
        self.assertTrue(bad)
        self.assertTrue(any("--tensor-parallel-size" in k for k in bad))

    def test_legacy_plan_without_origins_is_clean(self):
        plan = _plan()
        plan["metadata"].pop("origins")
        self.assertEqual(origins.check_origins(plan), [])

    def test_validate_plan_reports_origin_gap(self):
        raw = {"server_type": "A3", "nodes": [{"host": "10.0.0.1"}], "model": "Qwen3.8-27B",
               "weight_path": "/w", "deploy_mode": "colocated", "scene": "chat",
               "backend": "memcache", "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1"}
        plan, errs = planner.build_plan(raw)
        self.assertEqual(errs, [])
        plan["metadata"]["origins"] = {}
        errs = contract.validate_plan(plan)
        self.assertTrue(any("origin" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
