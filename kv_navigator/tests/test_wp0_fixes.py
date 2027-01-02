# -*- coding: utf-8 -*-
"""1.0.1 WP0 回归：生成物正确性修复（S01–S13/S15、N05、E01）。

只断言本次修复的“可观察产物”，不改旧断言；覆盖：
- Provider init_bm / hcom_url / 库路径选择 / A2 env+挂载 / 容器标签安全
- A2 连接器覆盖（use_layerwise=false、lookup_rpc_port）/ 客户端 SSD offload=false
- plan master_ha 跟随 policy / 每节点 npus 不再被重复除
- 02_envcheck 顶层 README
"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from kv_navigator import knowledge_base as kb, planner
from kv_navigator.environment_check.render import render_envcheck_bundle
from kv_navigator.environment_check.spec import EnvCheckSpec
from kv_navigator.render import deploy

RAW_A2 = {
    "server_type": "A2",
    "nodes": ["11.11.11.10", "11.11.11.11", "11.11.11.12", "11.11.11.13"],
    "model": "zai-org/GLM-5.3",
    "weight_path": "/models/GLM-5.3",
    "deploy_mode": "colocated",
    "scene": "coding",
    "backend": "memcache",
    "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a3",
    "nic": "enp162s0f0",
}


class TestWP0Policy(unittest.TestCase):
    def test_provider_contributes_capacity(self):
        provider = next(v for k, v in kb.load_policy()["backends"]["memcache"]["files"].items()
                        if k.endswith(".py"))
        self.assertIn("store.init(device_id=0, init_bm=True)", provider)

    def test_hcom_url_in_both_local_configs(self):
        files = kb.load_policy()["backends"]["memcache"]["files"]
        for name in ("configs/mmc-local.conf", "configs/mmc-standalone.conf"):
            self.assertIn("ock.mmc.local_service.hcom_url = tcp://@NODE_IP@:7000", files[name])

    def test_a2_connector_override_and_ssd_client_offload(self):
        pol = kb.load_policy()
        p = kb.pool_connector(pol, "memcache", "A2", "p")["kv_connector_extra_config"]
        self.assertIs(p["use_layerwise"], False)
        self.assertEqual(p["lookup_rpc_port"], "0")
        d = kb.pool_connector(pol, "memcache", "A2", "d")["kv_connector_extra_config"]
        self.assertIs(d["enable_lookup"], False)
        client = pol["backends"]["mooncake"]["files"]["configs/mooncake_client.json"]
        self.assertIn('"enable_ssd_offload": false', client)

    def test_a2_env_and_mounts_declared(self):
        pol = kb.load_policy()
        env = pol["backends"]["memcache"]["env_by_series"]["A2"]
        self.assertEqual(env["HCCL_INTRA_ROCE_ENABLE"], "1")
        self.assertEqual(env["ACL_OP_INIT_MODE"], "1")
        mounts = pol["docker_mounts_by_series"]["A2"]
        self.assertIn("/etc/hccn.conf:/etc/hccn.conf:ro", mounts)


class TestWP0Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, errs = planner.build_plan(dict(RAW_A2))
        assert not errs, errs
        cls.tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_wp0_")
        cls.out = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _bundle(self):
        deploy.render_deploy_bundle(self.plan, self.out)
        return self.out / "02_deploy"

    def test_plan_ha_and_npus(self):
        self.assertIs(bool(self.plan["kv_backend"]["master_ha"]), False,
                      "MemCache 单实例（真主备需 etcd HA ConfigStore + META_POD_NAME，未验证前不开）：plan.master_ha 必须跟随 policy")
        for inst in self.plan["instances"]:
            if inst.get("role") != "capacity-only":
                self.assertEqual(int(inst["npus"]), 8, inst["name"])

    def test_generated_scripts_and_configs(self):
        root = self._bundle()
        vars_sh = (root / "00_vars.sh").read_text(encoding="utf-8")
        self.assertIn("KV_NAVIGATOR_PY", vars_sh)
        self.assertIn("kv_lib_dir()", vars_sh)
        self.assertIn('export PROTOCOL="device_rdma"', vars_sh)
        self.assertIn('export META_HA="false"', vars_sh)

        prepare = (root / "00_prepare.sh").read_text(encoding="utf-8")
        self.assertIn("s|@NODE_IP@|", prepare)
        self.assertIn("${PER_NODE_DRAM_GB:-}", prepare)
        self.assertNotIn("s|@PER_NODE_DRAM_GB@|320|", prepare)

        local = (root / "configs/mmc-local.conf").read_text(encoding="utf-8")
        self.assertIn("hcom_url = tcp://@NODE_IP@:7000", local)

        provider = (root / "01_provider.sh").read_text(encoding="utf-8")
        self.assertIn('exec "$KV_NAVIGATOR_PY" -u "$POOL_DIR/provider/memcache-standalone.py"', provider)
        provider_py = (root / "provider/memcache-standalone.py").read_text(encoding="utf-8")
        self.assertIn("init_bm=True", provider_py)

        container = (root / "00_container_N0.sh").read_text(encoding="utf-8")
        self.assertIn("--label kv_navigator.cluster=", container)
        self.assertIn("docker ps -a --format", container)
        self.assertIn("/etc/hccn.conf:/etc/hccn.conf:ro", container)

        serve = next(root.glob("02_*.sh"))
        text = serve.read_text(encoding="utf-8")
        self.assertIn("HCCL_INTRA_ROCE_ENABLE=1", text)
        self.assertIn("ACL_OP_INIT_MODE=1", text)
        cfg = re.search(r"--kv-transfer-config '(\{.*\})'", text, re.S)
        self.assertIsNotNone(cfg)
        obj = json.loads(cfg.group(1))
        store = next(c for c in obj["kv_connector_extra_config"]["connectors"]
                     if c["kv_connector"] == "AscendStoreConnector")
        extra = store["kv_connector_extra_config"]
        self.assertIs(extra["use_layerwise"], False)
        self.assertEqual(extra["lookup_rpc_port"], "0")

    def test_envcheck_readme_generated(self):
        spec = EnvCheckSpec.from_plan(self.plan)
        render_envcheck_bundle(spec, self.out)
        readme = self.out / "01_envcheck" / "README.md"
        self.assertTrue(readme.is_file())
        text = readme.read_text(encoding="utf-8")
        self.assertIn("## 用法", text)
        self.assertIn("gate_map.py", text)


RAW_A3_PD_1P1D = {
    "server_type": "A3",
    "nodes": ["192.0.2.20", "192.0.2.21"],
    "model": "DeepSeek-V4.1-Flash",
    "weight_path": "/models/DeepSeek-V4.1-Flash-1017-w4a8",
    "deploy_mode": "pd",
    "pd_nodes": {"p": ["192.0.2.20"], "d": ["192.0.2.21"]},
    "scene": "chat",
    "backend": "mooncake",
    "level": 2,
    "per_npu_dram_gb": 40,
    "nic": "eth0",
    "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a3",
}


class TestMooncakeSinglePrefillDegrade(unittest.TestCase):
    """1P1D 只有 1 台 Prefill：主备必须退化为单 master，地址与启动步骤同步。"""

    @classmethod
    def setUpClass(cls):
        cls.plan, errs = planner.build_plan(dict(RAW_A3_PD_1P1D))
        assert not errs, errs
        cls.tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_1p1d_")
        cls.out = Path(cls.tmp.name)
        deploy.render_deploy_bundle(cls.plan, cls.out)
        cls.deploy = cls.out / "02_deploy"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_master_addr_is_single_not_etcd(self):
        vars_sh = (self.deploy / "00_vars.sh").read_text(encoding="utf-8")
        self.assertIn('export MASTER_ADDR="$P0_IP:50099"', vars_sh)
        self.assertNotIn("etcd://", vars_sh)

    def test_no_etcd_script_or_steps(self):
        self.assertFalse((self.deploy / "01_etcd.sh").exists())
        self.assertTrue((self.deploy / "01_master.sh").exists())
        run_all = (self.deploy / "run_all.sh").read_text(encoding="utf-8")
        self.assertNotIn("etcd", run_all)
        run_node0 = (self.deploy / "run_node0.sh").read_text(encoding="utf-8")
        self.assertNotIn("do_etcd", run_node0)

    def test_holder_uses_single_master_address(self):
        holder = (self.deploy / "01_holder.sh").read_text(encoding="utf-8")
        self.assertIn('--master_server_address="$MASTER_ADDR"', holder)
        prepare = (self.deploy / "00_prepare.sh").read_text(encoding="utf-8")
        self.assertIn("s|@MASTER_ADDR@|", prepare)

    def test_node_ip_passed_into_container(self):
        run_node0 = (self.deploy / "run_node0.sh").read_text(encoding="utf-8")
        self.assertIn('-e NODE_IP="$NODE_IP"', run_node0)

    def test_multiport_health_waits_all_ports(self):
        run_node0 = (self.deploy / "run_node0.sh").read_text(encoding="utf-8")
        self.assertIn(":7115/health", run_node0)
        proxy = (self.deploy / "05_start_proxy.sh").read_text(encoding="utf-8")
        self.assertIn(":7115/health", proxy)

    def test_envcheck_npus_is_logical(self):
        spec = EnvCheckSpec.from_plan(self.plan)
        self.assertEqual([n.npus for n in spec.nodes], [16, 16])

    def test_acceptance_expands_multiport_and_single_master(self):
        from kv_navigator import cli
        from kv_navigator.acceptance import render as acc_render
        ctx = cli._accept_ctx(self.plan)
        self.assertEqual([len(n["ports"]) for n in ctx["nodes"]], [16, 16])
        self.assertEqual(ctx["pool"]["master"]["hosts"], ["192.0.2.20"])
        c = acc_render.normalise_ctx(ctx)
        self.assertEqual(len(c["p_endpoints"]), 16)
        self.assertEqual(len(c["d_endpoints"]), 16)
        # mooncake 的 master_active_clients 只算 holder（2 个段），vLLM 纯请求者不计
        self.assertEqual(c["expected_active_clients"], 2)
        self.assertGreaterEqual(c["max_concurrency"], 16)
        from kv_navigator.acceptance.render import render_accept_bundle
        render_accept_bundle(ctx, self.out)
        env = (self.out / "03_acceptance" / "00_accept_env.sh").read_text(encoding="utf-8")
        self.assertIn('BENCH_HEALTH_PATH="${BENCH_HEALTH_PATH:-/healthcheck}"', env)


if __name__ == "__main__":
    unittest.main()
