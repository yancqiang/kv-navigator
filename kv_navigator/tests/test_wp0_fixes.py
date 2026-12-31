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


if __name__ == "__main__":
    unittest.main()
