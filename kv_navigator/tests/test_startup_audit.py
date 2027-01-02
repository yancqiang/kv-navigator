# -*- coding: utf-8 -*-
"""启动/版本/环境类审计（S01–S44）回归。

覆盖两类：
1. 现有生成物（runs/bundle_pd、runs/bundle_pd_mooncake）不得误报 BLOCK；
2. 合成 plan 上每条检查按预期命中 BLOCK/RISK/skip；
3. audit/agent_startup_mapping.yaml 覆盖全部 pending_review 旧条目且 S 编号存在。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from kv_navigator.rules import startup_audit as sa

REPO = Path(__file__).resolve().parents[2]
BUNDLES = ("bundle_pd", "bundle_pd_mooncake")


# ------------------------------------------------------------------ builders
def _inst(name="p0", role="prefill", host="10.0.0.1", port=8000, argv=None,
          env=None, kv=None, topo=None, engine_group=0, engine_id="0", dp_mode=None):
    inst = {
        "name": name, "role": role, "host": host, "port": port,
        "engine_id": engine_id, "engine_group": engine_group, "npus": 8,
        "topology": topo or {"tp": 1, "dp": 1, "pp": 1, "pcp": 1, "nnodes": 1},
        "argv": argv or [], "env": env or {}, "kv_before": kv,
    }
    if dp_mode:
        inst["dp_mode"] = dp_mode
    return inst


def _plan(instances, model=None, platform=None, kv_backend=None, router=None):
    return {
        "model": model or {"name": "GLM-5.3", "engine_version": "v0.34.0rc1",
                           "inference_image": "quay.io/ascend/vllm-ascend:v0.34.0rc1"},
        "platform": platform or {"server_type": "A3"},
        "kv_backend": kv_backend or {"type": "memcache"},
        "instances": instances,
        "router": router or {},
    }


def _multiconn(role="kv_producer", subs=None):
    return {"kv_connector": "MultiConnector", "kv_role": role,
            "kv_connector_extra_config": {"connectors": subs or []}}


class ExistingBundleTest(unittest.TestCase):
    """验收：现有生成物不得出现 BLOCK（RISK/skip 允许）。"""

    def _check(self, name):
        plan_path = REPO / "runs" / name / "02_deploy" / "plan.json"
        if not plan_path.is_file():
            self.skipTest("缺少生成物 %s" % plan_path)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        out = sa.audit(plan, bundle_dir=str(REPO / "runs" / name))
        blocks = [f for f in out["findings"] if f["level"] == "BLOCK"]
        self.assertEqual(blocks, [], "现有生成物出现 BLOCK：%s" % blocks)
        self.assertTrue(out["ok"])
        self.assertIn("findings", out)
        self.assertIn("by_rule", out)
        self.assertIn("skipped", out)
        return out

    def test_bundle_pd_no_block(self):
        out = self._check("bundle_pd")
        # 仅 S38（transfer timeout）降级为 RISK
        self.assertIn("S38", out["by_rule"])

    def test_bundle_pd_mooncake_no_block(self):
        out = self._check("bundle_pd_mooncake")
        self.assertIn("S38", out["by_rule"])


class CheckFiringTest(unittest.TestCase):
    def test_s01_connector_not_registered(self):
        plan = _plan([_inst(kv={"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer"})],
                     model={"name": "GLM-5.3", "engine_version": "v0.23.0",
                            "inference_image": "x:v0.23.0"})
        out = sa.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("S01", 0), 1)

    def test_s01_unknown_version_skips(self):
        plan = _plan([_inst(kv={"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer"})],
                     model={"name": "GLM-5.3", "engine_version": "v9.9.9",
                            "inference_image": "x:v9.9.9"})
        out = sa.audit(plan)
        self.assertNotIn("S01", out["by_rule"])
        self.assertIn("S01", [s["rule"] for s in out["skipped"]])

    def test_s02_flag_absent_in_version(self):
        # --kv-cache-dtype 在版本矩阵里存在，构造一个矩阵判定 absent 的 flag 不易，
        # 这里只验证矩阵口径：未知版本 skip。
        plan = _plan([_inst(argv=["--kv-cache-dtype", "int8"])],
                     model={"name": "GLM-5.3", "engine_version": "v9.9.9", "inference_image": "x"})
        out = sa.audit(plan)
        self.assertIn("S02", [s["rule"] for s in out["skipped"]])

    def test_s03_dp_lb_modes_conflict(self):
        plan = _plan([_inst(argv=["--data-parallel-external-lb", "--data-parallel-hybrid-lb"])])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S03", 0), 1)

    def test_s07_dp_rank_out_of_range(self):
        plan = _plan([_inst(argv=["--data-parallel-size", "16", "--data-parallel-rank", "16"])])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S07", 0), 1)

    def test_s09_nnodes_world_not_divisible(self):
        plan = _plan([_inst(argv=["--nnodes", "3", "--tensor-parallel-size", "2"])])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S09", 0), 1)

    def test_s22_external_lb_rank_gap(self):
        d0 = _inst(name="d0", role="decode", engine_group=1, engine_id="1",
                   argv=["--data-parallel-size", "4", "--data-parallel-rank", "0"],
                   kv={"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer", "engine_id": "1"})
        d1 = _inst(name="d1", role="decode", engine_group=1, engine_id="1",
                   argv=["--data-parallel-size", "4", "--data-parallel-rank", "1"],
                   kv={"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer", "engine_id": "1"})
        self.assertGreaterEqual(sa.audit(_plan([d0, d1]))["by_rule"].get("S22", 0), 1)

    def test_s23_engine_id_cross_group(self):
        p = _inst(name="p0", role="prefill", engine_group=0, engine_id="0",
                  kv={"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "engine_id": "0"})
        d = _inst(name="d0", role="decode", engine_group=1, engine_id="1",
                  kv={"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "0"})
        self.assertGreaterEqual(sa.audit(_plan([p, d]))["by_rule"].get("S23", 0), 1)

    def test_s28_visible_devices_count(self):
        plan = _plan([_inst(env={"ASCEND_RT_VISIBLE_DEVICES": "0,1,2"},
                            topo={"tp": 2, "dp": 1, "pp": 1, "pcp": 1, "nnodes": 1})])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S28", 0), 1)

    def test_s32_connector_without_role(self):
        plan = _plan([_inst(kv={"kv_connector": "MooncakeConnectorV2"})])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S32", 0), 1)

    def test_s33_bad_kv_role(self):
        plan = _plan([_inst(kv={"kv_connector": "MooncakeConnectorV2", "kv_role": "producer"})])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S33", 0), 1)

    def test_s35_ascendstore_backend_missing(self):
        plan = _plan([_inst(kv=_multiconn(subs=[{"kv_connector": "AscendStoreConnector",
                                                 "kv_role": "kv_producer"}])),
                      ], kv_backend={"type": "memcache"})
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S35", 0), 1)

    def test_s37_visible_devices_range(self):
        plan = _plan([_inst(env={"ASCEND_RT_VISIBLE_DEVICES": "0-7"})])
        self.assertGreaterEqual(sa.audit(plan)["by_rule"].get("S37", 0), 1)

    def test_s38_transfer_timeout_is_risk(self):
        plan = _plan([_inst(env={"ASCEND_TRANSFER_TIMEOUT": "600"})])
        out = sa.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("S38", 0), 1)
        self.assertTrue(out["ok"], "S38 是 RISK，不应判失败")
        self.assertTrue(all(f["level"] == "RISK" for f in out["findings"] if f["rule"] == "S38"))

    def test_s30_router_layerwise_mismatch(self):
        kv = _multiconn(subs=[{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer",
                               "kv_connector_extra_config": {"use_layerwise": True}}])
        plan = _plan([_inst(role="prefill", kv=kv)],
                     router={"argv": ["python", "load_balance_proxy_server_example.py"]})
        out = sa.audit(plan)
        self.assertGreaterEqual(out["by_rule"].get("S30", 0), 1)
        self.assertTrue(all(f["level"] == "RISK" for f in out["findings"] if f["rule"] == "S30"))

    def test_s39_mooncake_missing_config_with_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            deploy = Path(tmp) / "02_deploy"
            deploy.mkdir(parents=True)
            (deploy / "02_p0.sh").write_text("#!/bin/bash\nexec vllm serve /m\n", encoding="utf-8")
            plan = _plan([_inst(name="p0", env={})], kv_backend={"type": "mooncake"})
            out = sa.audit(plan, bundle_dir=tmp)
            self.assertGreaterEqual(out["by_rule"].get("S39", 0), 1)

    def test_s39_mooncake_config_from_bundle_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            deploy = Path(tmp) / "02_deploy"
            deploy.mkdir(parents=True)
            (deploy / "02_p0.sh").write_text(
                "#!/bin/bash\nexport MOONCAKE_CONFIG_PATH=\"$POOL_DIR/configs/c.json\"\n"
                "exec vllm serve /m\n", encoding="utf-8")
            plan = _plan([_inst(name="p0", env={})], kv_backend={"type": "mooncake"})
            out = sa.audit(plan, bundle_dir=tmp)
            self.assertNotIn("S39", out["by_rule"])

    def test_s40_memcache_missing_config_with_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            deploy = Path(tmp) / "02_deploy"
            deploy.mkdir(parents=True)
            (deploy / "02_p0.sh").write_text("#!/bin/bash\nexec vllm serve /m\n", encoding="utf-8")
            plan = _plan([_inst(name="p0", env={})], kv_backend={"type": "memcache"})
            out = sa.audit(plan, bundle_dir=tmp)
            self.assertGreaterEqual(out["by_rule"].get("S40", 0), 1)

    def test_s44_cluster_id_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            deploy = Path(tmp) / "02_deploy"
            deploy.mkdir(parents=True)
            (deploy / "00_vars.sh").write_text(
                'export CLUSTER_ID="pool_a"\nexport OTHER="pool_b"\n', encoding="utf-8")
            (deploy / "02_p0.sh").write_text(
                "#!/bin/bash\nexport MC_STORE_CLUSTER_ID=\"$CLUSTER_ID\"\n", encoding="utf-8")
            (deploy / "01_master.sh").write_text(
                "#!/bin/bash\nmooncake_master --cluster_id=\"$OTHER\"\n", encoding="utf-8")
            plan = _plan([_inst(name="p0", env={})], kv_backend={"type": "mooncake"})
            out = sa.audit(plan, bundle_dir=tmp)
            self.assertGreaterEqual(out["by_rule"].get("S44", 0), 1)


class MappingCoverageTest(unittest.TestCase):
    def test_every_pending_legacy_is_mapped(self):
        mapping = yaml.safe_load((REPO / "audit" / "agent_startup_mapping.yaml")
                                 .read_text(encoding="utf-8"))
        rows = mapping["rules"]
        ids = [r["legacy_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)), "mapping 有重复 legacy_id")
        # 导入后这些规则已变为 active/skipped；mapping 记录的是迁移前的候选集
        self.assertEqual(mapping["counts"]["pending_review"], len(ids))

        for r in rows:
            if r.get("s_rule"):
                self.assertIn(r["s_rule"], sa.RULE_IDS, "%s 指向不存在的 S 规则" % r["legacy_id"])
            else:
                self.assertTrue(r.get("skip"), "%s 既没有 s_rule 也不是 skip" % r["legacy_id"])
                self.assertTrue(r.get("reason"), "%s 的 skip 缺少 reason" % r["legacy_id"])

    def test_counts_consistent(self):
        mapping = yaml.safe_load((REPO / "audit" / "agent_startup_mapping.yaml")
                                 .read_text(encoding="utf-8"))
        rows = mapping["rules"]
        mapped = sum(1 for r in rows if r.get("s_rule"))
        skipped = sum(1 for r in rows if r.get("skip"))
        self.assertEqual(mapped + skipped, len(rows))
        self.assertEqual(mapping["counts"]["mapped"], mapped)
        self.assertEqual(mapping["counts"]["skipped"], skipped)


if __name__ == "__main__":
    unittest.main()
