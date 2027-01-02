# -*- coding: utf-8 -*-
"""拓扑/模型/量化类旧审计规则（T01..T19）回归。"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import yaml

from kv_navigator import knowledge_base as kb, planner, selfcheck
from kv_navigator.rules import legacy, topo_audit

REPO_ROOT = Path(__file__).resolve().parents[2]
MAPPING = REPO_ROOT / "audit" / "agent_topo_mapping.yaml"


def _plan(instances, *, shape="pd", nodes=2, model="DeepSeek-V4.1-Flash-1017",
          version="v0.34.0rc1", master="etcd://@P0_IP@:2379", connector=None,
          topology_modified=None, diff=None):
    return {
        "platform": {"server_type": "A3", "shape": shape, "nodes": nodes,
                     "pd_nodes": {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}},
        "model": {"name": model, "engine_version": version},
        "kv_backend": {"type": "mooncake", "master_addr": master, "connector": connector or {}},
        "instances": instances,
        "metadata": {"topology_modified": topology_modified or []},
        "diff": {"user": diff or []},
    }


def _inst(name, role, *, tp=1, dp=1, pp=1, pcp=1, dcp=1, argv=None, host="10.0.0.1"):
    return {"name": name, "role": role, "host": host, "npus": tp * dp * pp,
            "topology": {"tp": tp, "dp": dp, "pp": pp, "pcp": pcp, "dcp": dcp},
            "argv": list(argv or []), "env": {}}


def _kv_argv(conn, role, *, extra=None, subs=None, engine_id=None):
    obj = {"kv_connector": conn, "kv_role": role}
    if engine_id is not None:
        obj["engine_id"] = engine_id
    if subs is not None:
        obj["kv_connector_extra_config"] = {"connectors": subs}
    elif extra is not None:
        obj["kv_connector_extra_config"] = extra
    return ["--kv-transfer-config", json.dumps(obj)]


def _mooncake_decl(prefill, decode):
    return {"prefill": prefill, "decode": decode}


def _has(out, rule, level=None):
    return any(f["rule"] == rule and (level is None or f["level"] == level) for f in out["findings"])


def _skipped(out, rule):
    return any(s["rule"] == rule for s in out["skipped"])


class TopoAuditTest(unittest.TestCase):
    # ---------------------------------------------------------------- T01
    def test_t01_decl_mismatch_blocks(self):
        p = _inst("p0", "prefill", argv=_kv_argv(
            "MooncakeConnectorV2", "kv_producer",
            extra=_mooncake_decl({"dp_size": 1, "tp_size": 1}, {"dp_size": 2, "tp_size": 1})))
        d = _inst("d0", "decode", host="10.0.0.2", argv=_kv_argv(
            "MooncakeConnectorV2", "kv_consumer",
            extra=_mooncake_decl({"dp_size": 1, "tp_size": 2}, {"dp_size": 2, "tp_size": 1})))
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertTrue(_has(out, "T01", "BLOCK"))
        self.assertFalse(out["ok"])

    def test_t01_no_declaration_skips(self):
        p = _inst("p0", "prefill", argv=_kv_argv(
            "MooncakeConnectorV2", "kv_producer", extra={"use_layerwise": True}))
        d = _inst("d0", "decode", host="10.0.0.2", argv=_kv_argv(
            "MooncakeConnectorV2", "kv_consumer", extra={"use_layerwise": True}))
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertFalse(_has(out, "T01"))
        self.assertTrue(_skipped(out, "T01"))

    def test_official_as_is_downgrades_block_to_risk(self):
        p = _inst("p0", "prefill", argv=_kv_argv(
            "MooncakeConnectorV2", "kv_producer",
            extra=_mooncake_decl({"dp_size": 1}, {"dp_size": 1})))
        d = _inst("d0", "decode", host="10.0.0.2", argv=_kv_argv(
            "MooncakeConnectorV2", "kv_consumer",
            extra=_mooncake_decl({"dp_size": 2}, {"dp_size": 1})))
        out = topo_audit.audit(_plan([p, d]))  # 官方原样：无 topology_modified / diff
        self.assertTrue(_has(out, "T01", "RISK"))
        self.assertFalse(_has(out, "T01", "BLOCK"))
        self.assertTrue(out["ok"])

    # ---------------------------------------------------------------- T02
    def test_t02_block_size_mismatch_blocks(self):
        p = _inst("p0", "prefill", argv=["--block-size", "128"])
        d = _inst("d0", "decode", host="10.0.0.2", argv=["--block-size", "256"])
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertTrue(_has(out, "T02", "BLOCK"))

    def test_t02_same_block_size_clean(self):
        p = _inst("p0", "prefill", argv=["--block-size", "128"])
        d = _inst("d0", "decode", host="10.0.0.2", argv=["--block-size", "128"])
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertFalse(_has(out, "T02"))

    def test_t02_interleave_may_differ_between_sides(self):
        # 官方 Kimi-K3.1-Pro A5：P 交错粒度 128、D 512，是每侧自己的布局，不算不一致
        p = _inst("p0", "prefill", argv=["--block-size", "128", "--cp-kv-cache-interleave-size", "128"])
        d = _inst("d0", "decode", host="10.0.0.2",
                  argv=["--block-size", "128", "--cp-kv-cache-interleave-size", "512"])
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertFalse(_has(out, "T02"))

    # ---------------------------------------------------------------- T03
    def test_t03_layerwise_pcp_and_dcp(self):
        inst = _inst("n0", "single", pcp=4, dcp=2, argv=_kv_argv(
            "MultiConnector", "kv_producer",
            subs=[{"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
                   "kv_connector_extra_config": {"use_layerwise": True}}]))
        out = topo_audit.audit(_plan([inst], shape="colocated", nodes=1, topology_modified=["p"]))
        self.assertTrue(_has(out, "T03", "BLOCK"))

    # ---------------------------------------------------------------- T04
    def test_t04_hisparse_rejects_dcp(self):
        inst = _inst("d0", "decode", dcp=2, argv=_kv_argv(
            "MultiConnector", "kv_consumer",
            subs=[{"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer"},
                  {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"}]))
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T04", "BLOCK"))

    # ---------------------------------------------------------------- T05
    def test_t05_layerwise_dcp_prefix_unit(self):
        inst = _inst("d0", "decode", dcp=2, argv=_kv_argv(
            "MultiConnector", "kv_consumer",
            subs=[{"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer",
                   "kv_connector_extra_config": {"use_layerwise": True}}])
            + ["--additional-config", json.dumps({"prefix_match_unit": 128})])
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T05", "BLOCK"))

    # ---------------------------------------------------------------- T06
    def test_t06_partition_does_not_cover_layers(self):
        inst = _inst("p0", "prefill", pp=2, argv=_kv_argv(
            "MooncakeConnectorV2", "kv_producer",
            extra=_mooncake_decl({"pp_layer_partition": "20,19"}, {})))
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T06", "BLOCK"))  # DeepSeek-V4.1 40 层，20+19=39

    def test_t06_partition_ok(self):
        inst = _inst("p0", "prefill", pp=2, argv=_kv_argv(
            "MooncakeConnectorV2", "kv_producer",
            extra=_mooncake_decl({"pp_layer_partition": "20,20"}, {})))
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertFalse(_has(out, "T06"))

    # ---------------------------------------------------------------- T07
    def test_t07_put_step_lt_dcp(self):
        inst = _inst("d0", "decode", tp=1, dcp=2)
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T07", "BLOCK"))  # MLA：put_step=tp=1 < dcp=2

    # ---------------------------------------------------------------- T08
    def test_t08_experts_not_divisible_by_ep(self):
        inst = _inst("p0", "prefill", tp=5, argv=["--enable-expert-parallel"])
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T08", "BLOCK"))  # 384 % 5 != 0

    # ---------------------------------------------------------------- T09
    def test_t09_dtype_tier_mismatch(self):
        inst = _inst("p0", "prefill", argv=[
            "--kv-cache-dtype", "int8",
            "--attention_config.indexer_kv_dtype", "fp8"])
        out = topo_audit.audit(_plan([inst]))
        self.assertTrue(_has(out, "T09", "RISK"))

    def test_t09_auto_dtype_skips(self):
        inst = _inst("p0", "prefill", argv=[
            "--kv-cache-dtype", "auto",
            "--attention_config.indexer_kv_dtype", "int8"])
        out = topo_audit.audit(_plan([inst]))
        self.assertFalse(_has(out, "T09"))
        self.assertTrue(_skipped(out, "T09"))

    # ---------------------------------------------------------------- T10
    def test_t10_replayssm_without_spec(self):
        inst = _inst("p0", "prefill", argv=["--use-replayssm"])
        out = topo_audit.audit(_plan([inst]))
        self.assertTrue(_has(out, "T10", "RISK"))

    # ---------------------------------------------------------------- T11
    def test_t11_interleave_not_aligned(self):
        inst = _inst("p0", "prefill", argv=[
            "--block-size", "128", "--cp-kv-cache-interleave-size", "100"])
        out = topo_audit.audit(_plan([inst]))
        self.assertTrue(_has(out, "T11", "RISK"))

    def test_t11_interleave_aligned(self):
        inst = _inst("p0", "prefill", argv=[
            "--block-size", "128", "--cp-kv-cache-interleave-size", "256"])
        out = topo_audit.audit(_plan([inst]))
        self.assertFalse(_has(out, "T11"))

    # ---------------------------------------------------------------- T12
    def test_t12_save_decode_with_layerwise(self):
        inst = _inst("d0", "decode", argv=_kv_argv(
            "MultiConnector", "kv_consumer",
            subs=[{"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer",
                   "kv_connector_extra_config": {"save_decode_cache": True, "use_layerwise": True}}]))
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T12", "BLOCK"))

    # ---------------------------------------------------------------- T13
    def test_t13_unregistered_connector_on_version(self):
        inst = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_producer"))
        out = topo_audit.audit(_plan([inst], version="v0.23.0", topology_modified=["p"]))
        self.assertTrue(_has(out, "T13", "BLOCK"))  # v0.23.0 未注册 MooncakeConnectorV2

    def test_t13_registered_connector_clean(self):
        inst = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_producer"))
        out = topo_audit.audit(_plan([inst], version="v0.34.0rc1", topology_modified=["p"]))
        self.assertFalse(_has(out, "T13"))

    # ---------------------------------------------------------------- T14 / T15
    def test_t14_invalid_kv_role(self):
        inst = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_master"))
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T14", "RISK"))

    def test_t15_p_side_consumer(self):
        inst = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_consumer"))
        out = topo_audit.audit(_plan([inst], topology_modified=["p"]))
        self.assertTrue(_has(out, "T15", "RISK"))

    # ---------------------------------------------------------------- T16
    def test_t16_same_engine_id_p_and_d(self):
        p = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_producer", engine_id="0"))
        d = _inst("d0", "decode", host="10.0.0.2",
                  argv=_kv_argv("MooncakeConnectorV2", "kv_consumer", engine_id="0"))
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertTrue(_has(out, "T16", "BLOCK"))

    def test_t16_distinct_engine_id_clean(self):
        p = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_producer", engine_id="0"))
        d = _inst("d0", "decode", host="10.0.0.2",
                  argv=_kv_argv("MooncakeConnectorV2", "kv_consumer", engine_id="1"))
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertFalse(_has(out, "T16"))

    def test_t16_separate_engines_may_have_distinct_ids(self):
        # GLM-5.4 950DT：p0/p1 是两个独立 P 引擎（engine_group 0/1），engine_id 不同是正常的
        p0 = _inst("p0", "prefill", argv=_kv_argv("MooncakeConnectorV2", "kv_producer", engine_id="p0"))
        p0["engine_group"] = 0
        p1 = _inst("p1", "prefill", host="10.0.0.3",
                   argv=_kv_argv("MooncakeConnectorV2", "kv_producer", engine_id="p1"))
        p1["engine_group"] = 1
        out = topo_audit.audit(_plan([p0, p1], topology_modified=["p"]))
        self.assertFalse(_has(out, "T16"))

    # ---------------------------------------------------------------- T17
    def test_t17_forbidden_key(self):
        inst = _inst("p0", "prefill", argv=["--additional-config", json.dumps({"promotion_on_hit": True})])
        out = topo_audit.audit(_plan([inst]))
        self.assertTrue(_has(out, "T17", "RISK"))

    # ---------------------------------------------------------------- T18
    def test_t18_loopback_master_cross_node(self):
        inst = _inst("p0", "prefill")
        out = topo_audit.audit(_plan([inst], master="http://127.0.0.1:7000", topology_modified=["p"]))
        self.assertTrue(_has(out, "T18", "BLOCK"))

    def test_t18_loopback_master_single_node_clean(self):
        inst = _inst("n0", "single")
        out = topo_audit.audit(_plan([inst], shape="colocated", nodes=1,
                                     master="http://127.0.0.1:7000"))
        self.assertFalse(_has(out, "T18"))

    # ---------------------------------------------------------------- T19
    def test_t19_hisparse_push_tp_mismatch(self):
        p = _inst("p0", "prefill", tp=4, argv=_kv_argv(
            "MultiConnector", "kv_producer",
            subs=[{"kv_connector": "HiSparseConnector", "kv_role": "kv_producer"},
                  {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
                   "kv_connector_extra_config": {"use_layerwise": True}}]))
        d = _inst("d0", "decode", host="10.0.0.2", tp=8,
                  argv=_kv_argv("MooncakeConnectorV2", "kv_consumer"))
        out = topo_audit.audit(_plan([p, d], topology_modified=["p"]))
        self.assertTrue(_has(out, "T19", "BLOCK"))

    # ---------------------------------------------------------------- skipped
    def test_unknown_model_facts_are_skipped(self):
        inst = _inst("n0", "single")
        out = topo_audit.audit(_plan([inst], shape="colocated", nodes=1, model="Qwen3.6-27B"))
        for rule in ("T06", "T07", "T08"):
            self.assertTrue(_skipped(out, rule), rule)
        self.assertEqual(out["findings"], [])

    # ---------------------------------------------------------------- 真实 plan
    def test_real_recipes_have_no_block(self):
        wanted = {
            "DeepSeek-V4.1-Flash/ascend_950dt_deepinfer",
            "GLM5.3/ascend_a2_w8a8c8_memcache_dram",
            "Kimi-K3.1-Pro/ascend_a3_w4a8_8p8d__basic",
        }
        recipes = [r for r in kb.load_recipes() if r.recipe_id in wanted]
        self.assertEqual(len(recipes), len(wanted))
        for r in recipes:
            for backend in ("mooncake", "memcache"):
                plan, errors = planner.build_plan(selfcheck._raw_for_recipe(r, backend))
                self.assertFalse(errors, (r.recipe_id, errors))
                out = topo_audit.audit(plan)
                blocks = [f for f in out["findings"] if f["level"] == "BLOCK"]
                self.assertEqual(blocks, [], (r.recipe_id, backend, blocks))
                self.assertTrue(out["ok"])

    # ---------------------------------------------------------------- 映射一致性
    def test_mapping_matches_module(self):
        doc = yaml.safe_load(MAPPING.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "kv-topo-audit-mapping/1")
        mapping = doc["mapping"]
        rules = doc["rules"]
        self.assertEqual(doc["implemented"], len(topo_audit.LEGACY_TO_RULE))
        self.assertEqual(doc["skipped"], sum(1 for v in mapping.values() if v.get("skip")))
        self.assertEqual(doc["candidates"], len(mapping))
        # 模块里每条实现都要在 mapping 和 rules 里出现，且编号一致
        for legacy_id, rule_id in topo_audit.LEGACY_TO_RULE.items():
            self.assertEqual(mapping[legacy_id], {"rule": rule_id})
            self.assertIn(legacy_id, rules[rule_id]["legacy"])
            self.assertEqual(rules[rule_id]["level"], topo_audit.RULE_LEVEL[rule_id])
            self.assertEqual(rules[rule_id]["title"], topo_audit.RULE_TITLE[rule_id])
        # 候选集合必须全覆盖：mapping = rules 里 legacy 的并集 ∪ skip 条目
        # （导入后 legacy 状态已变为 active/skipped，不再用 pending_review 反推）
        implemented_legacy = {lid for r in rules.values() for lid in r["legacy"]}
        skipped_legacy = {lid for lid, v in mapping.items() if v.get("skip")}
        self.assertEqual(set(mapping), implemented_legacy | skipped_legacy)
        self.assertEqual(len(mapping), doc["candidates"])
        for entry in mapping.values():
            self.assertTrue("rule" in entry or entry.get("skip") is True)


if __name__ == "__main__":
    unittest.main()
