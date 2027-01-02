# -*- coding: utf-8 -*-
"""生成后脚本审计（R19/R20/R21/R22/R24/R26）回归。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kv_navigator.render import script_audit

SERVE = """#!/bin/bash
exec vllm \\
  serve \\
  /models/x \\
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_connector_extra_config":{"prefill":{"tp_size":%TP%},"connectors":[]}}' \\
  --tensor-parallel-size 1 \\
  --port 8000
"""

CONTAINER = """#!/bin/bash
docker run --device /dev/davinci_manager --device /dev/hisi_hdc --net=host \\
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /usr/local/dcmi:/usr/local/dcmi \\
  --privileged image sleep infinity
"""

PROXY = """#!/bin/bash
exec python proxy.py \\
  --prefiller-ports 8000 \\
  --decoder-ports 8000
"""

PREPARE = """#!/bin/bash
sed -i -e "s|@NODE_IP@|${NODE_IP:-}|g" configs/*.conf
"""


def _bundle(tmp: Path, tp_decl: int = 1, container: str = CONTAINER) -> Path:
    d = tmp / "02_deploy"
    (d / "configs").mkdir(parents=True)
    (d / "02_p0.sh").write_text(SERVE.replace("%TP%", str(tp_decl)), encoding="utf-8")
    (d / "03_d0.sh").write_text(SERVE.replace("%TP%", "1"), encoding="utf-8")
    (d / "00_container_N0.sh").write_text(container, encoding="utf-8")
    (d / "04_proxy.sh").write_text(PROXY, encoding="utf-8")
    (d / "00_prepare.sh").write_text(PREPARE, encoding="utf-8")
    (d / "configs" / "x.conf").write_text("ip=@NODE_IP@\n", encoding="utf-8")
    (d / "plan.json").write_text(json.dumps({"model": {"inference_image": "quay.io/ascend/vllm-ascend:v0.34.0rc1"}}),
                                 encoding="utf-8")
    return tmp


class ScriptAuditTest(unittest.TestCase):
    def test_clean_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp), tp_decl=1)
            out = script_audit.audit(root)
            self.assertTrue(out["ok"], out["findings"])

    def test_connector_declaration_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp), tp_decl=2)
            out = script_audit.audit(root)
            self.assertFalse(out["ok"])
            self.assertGreaterEqual(out["by_rule"].get("R19", 0), 1)

    def test_container_missing_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp), container="#!/bin/bash\ndocker run --net=host image sleep infinity\n")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R22", 0), 1)

    def test_config_placeholder_without_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "00_prepare.sh").write_text("#!/bin/bash\necho noop\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R21", 0), 1)

    def test_router_port_not_in_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "04_proxy.sh").write_text(
                "#!/bin/bash\nexec python proxy.py \\\n  --prefiller-ports 9999 \\\n  --decoder-ports 8000\n",
                encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R26", 0), 1)

    def test_connector_not_registered_in_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "02_p0.sh").write_text(
                "#!/bin/bash\nexec vllm serve /w "
                "--kv-transfer-config '{\"kv_connector\":\"MooncakeConnectorV2\"}' "
                "--tensor-parallel-size 1 --port 8000\n", encoding="utf-8")
            (root / "02_deploy" / "plan.json").write_text(
                json.dumps({"model": {"inference_image": "quay.io/ascend/vllm-ascend:v0.23.0"}}),
                encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R33", 0), 1)

    def test_pd_both_sides_need_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "03_d0.sh").write_text(
                "#!/bin/bash\nexec vllm serve /w --tensor-parallel-size 1 --port 8000\n",
                encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R36", 0), 1)

    def test_memcache_capacity_and_world_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            d = root / "02_deploy"
            (d / "configs" / "mmc-local.conf").write_text(
                "ock.mmc.local_service.max.dram.size = 100GB\n"
                "ock.mmc.local_service.world_size = 1\n", encoding="utf-8")
            (d / "configs" / "mmc-standalone.conf").write_text(
                "ock.mmc.local_service.dram.size = @PER_NODE_DRAM_GB@GB\n", encoding="utf-8")
            (d / "00_vars.sh").write_text("export PER_NODE_DRAM_GB=640\n", encoding="utf-8")
            (d / "00_container_N1.sh").write_text("#!/bin/bash\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R41", 0), 1)
            self.assertGreaterEqual(out["by_rule"].get("R42", 0), 1)

    def test_pool_ssd_switch_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "configs" / "mooncake_client.json").write_text(
                '{"enable_ssd_offload": true, "enable_ssd_prefetch": @X@}\n', encoding="utf-8")
            (root / "02_deploy" / "01_holder.sh").write_text(
                "#!/bin/bash\nmooncake_master --enable_offload=false\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R38", 0), 1)

    def test_hashseed_must_be_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "02_p0.sh").write_text(
                "#!/bin/bash\nexport PYTHONHASHSEED=1\n"
                "exec vllm serve /w --tensor-parallel-size 1 --port 8000\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R46", 0), 1)

    def test_master_ha_offload_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "01_master_ha.sh").write_text(
                "#!/bin/bash\nmooncake_master --enable_ha=true --offload_on_evict=true\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R47", 0), 1)

    def test_master_root_fs_with_offload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "01_master_ha.sh").write_text(
                "#!/bin/bash\nmooncake_master --enable_offload=true --root_fs_dir=/x\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R48", 0), 1)

    def test_memcache_three_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "configs" / "mmc-local.conf").write_text(
                "ock.mmc.meta_service_url = tcp://x:19000\n"
                "ock.mmc.local_service.config_store_url = tcp://x:19001\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R43", 0), 1)

    def test_ssd_offload_needs_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "configs" / "mooncake_client.json").write_text(
                '{"enable_ssd_offload": true, "enable_ssd_prefetch": @X@}\n', encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R44", 0), 1)

    def test_local_buffer_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "configs" / "mooncake_client.json").write_text(
                '{"local_buffer_size": "1GB"}\n', encoding="utf-8")
            (root / "02_deploy" / "02_p0.sh").write_text(
                "#!/bin/bash\nexport MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=2000000000\n"
                "exec vllm serve /w --tensor-parallel-size 1 --port 8000\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R45", 0), 1)

    def test_master_port_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "00_vars.sh").write_text(
                'export PORT_MASTER_RPC=50099\nexport MASTER_ADDR="10.0.0.1:50098"\n',
                encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R37", 0), 1)

    def test_forbidden_key_in_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _bundle(Path(tmp))
            (root / "02_deploy" / "02_p0.sh").write_text(
                "#!/bin/bash\nexec vllm serve /w "
                "--kv-transfer-config '{\"kv_connector\":\"MooncakeConnectorV2\","
                "\"kv_connector_extra_config\":{\"consumer_is_to_put\":true}}' "
                "--tensor-parallel-size 1 --port 8000\n", encoding="utf-8")
            out = script_audit.audit(root)
            self.assertGreaterEqual(out["by_rule"].get("R34", 0), 1)


if __name__ == "__main__":
    unittest.main()
