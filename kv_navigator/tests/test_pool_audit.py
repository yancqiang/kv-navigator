# -*- coding: utf-8 -*-
"""pool_audit 单元测试：覆盖 R60–R79 每条规则的触发/不触发，以及 mapping 一致性。

测试用最小合成 bundle（镜像 runs/bundle_pd 与 runs/bundle_pd_mooncake 的结构），
逐条改一个字段触发对应规则；另外对仓库真实生成物做“不得误报 BLOCK”的回归。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from kv_navigator.render import pool_audit as pa

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# 合成 bundle 常量
# ---------------------------------------------------------------------------

MC_VARS = """#!/bin/bash
export NODE0_IP="192.0.2.10"
export NODE1_IP="192.0.2.11"
export NODE2_IP="192.0.2.12"
export NODE3_IP="192.0.2.13"
export P0_IP="${NODE0_IP}"
export P1_IP="${NODE1_IP}"
export PROTOCOL="device_sdma"
export CLUSTER_ID="aicoding_pool_v1"
export PER_NODE_DRAM_GB=640
export SSD_ENABLED=false
export LOCAL_BUFFER="1GB"
export HOST_D0="192.0.2.12"
export HOST_D1="192.0.2.13"
export HOST_P0="192.0.2.10"
export HOST_P1="192.0.2.11"
"""

MC_LOCAL = """ock.mmc.meta_service_url = tcp://@P0_IP@:19000
ock.mmc.local_service.config_store_url = tcp://@P0_IP@:19001
ock.mmc.local_service.hcom_url = tcp://@NODE_IP@:7000
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = @PROTOCOL@
ock.mmc.local_service.dram.size = 0GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = false
"""

MC_STANDALONE = """ock.mmc.meta_service_url = tcp://@P0_IP@:19000
ock.mmc.local_service.config_store_url = tcp://@P0_IP@:19001
ock.mmc.local_service.hcom_url = tcp://@NODE_IP@:7000
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = @PROTOCOL@
ock.mmc.local_service.dram.size = @PER_NODE_DRAM_GB@GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = false
ubsio.standalone.device_count = 1
"""

MC_META = """ock.mmc.meta_service_url = tcp://@P0_IP@:19000
ock.mmc.meta_service.config_store_url = tcp://@P0_IP@:19001
ock.mmc.meta_service.metrics_url = http://@P0_IP@:19002
ock.mmc.meta.ha.enable = false
"""

MC_PROVIDER = """#!/bin/bash
source "$POOL_DIR/00_vars.sh"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MMC_LOCAL_CONFIG_PATH="$POOL_DIR/configs/mmc-standalone.conf"
exec "$KV_NAVIGATOR_PY" -u "$POOL_DIR/provider/memcache-standalone.py"
"""

MC_P0 = """#!/bin/bash
export ASCEND_ENABLE_USE_FABRIC_MEM=1
exec vllm serve /models/GLM-5.3 \\
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":true,"lookup_rpc_port":"0"}}]},"engine_id":"0"}' \\
  --additional-config '{"enable_fused_mc2":3}'
"""

MC_D0 = """#!/bin/bash
export ASCEND_ENABLE_USE_FABRIC_MEM=1
exec vllm serve /models/GLM-5.3 \\
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"lookup_rpc_port":"0"}}]},"engine_id":"1"}'
"""

CONTAINER = """#!/bin/bash
NAME="kv_navigator_kv_navigator_a3_4n_N0"
docker run -d --name "$NAME" --net=host \\
  --device /dev/davinci_manager \\
  -v /etc/hccn.conf:/etc/hccn.conf:ro \\
  --label kv_navigator.cluster=kv-navigator-a3-4n image
"""

MK_VARS = """#!/bin/bash
export NODE0_IP="192.0.2.10"
export NODE1_IP="192.0.2.11"
export NODE2_IP="192.0.2.12"
export NODE3_IP="192.0.2.13"
export P0_IP="${NODE0_IP}"
export P1_IP="${NODE1_IP}"
export ETCD_IP="$P0_IP"
export CLUSTER_ID="aicoding_pool_v1"
export MASTER_ADDR="etcd://$ETCD_IP:2379"
export PER_NODE_DRAM_GB=640
export LOCAL_BUFFER="1GB"
export HOST_D0="192.0.2.12"
export HOST_D1="192.0.2.13"
export HOST_P0="192.0.2.10"
export HOST_P1="192.0.2.11"
"""

MK_CLIENT = json.dumps({
    "mode": "standalone-store", "metadata_server": "P2PHANDSHAKE", "protocol": "ascend",
    "master_server_address": "@MASTER_ADDR@", "global_segment_size": "0",
    "local_buffer_size": "@LOCAL_BUFFER@", "enable_ssd_offload": False,
    "enable_ssd_prefetch": False,
}, indent=2)

MK_HOLDER_JSON = json.dumps({
    "mode": "standalone-store", "metadata_server": "P2PHANDSHAKE", "protocol": "ascend",
    "master_server_address": "@MASTER_ADDR@", "global_segment_size": "@PER_NODE_DRAM_GB@GB",
    "local_buffer_size": "@LOCAL_BUFFER@",
}, indent=2)

MK_MASTER = """#!/bin/bash
source "$POOL_DIR/00_vars.sh"
exec mooncake_master \\
  --rpc_port=50099 \\
  --enable_ha=true \\
  --ha_backend_type=etcd \\
  --ha_backend_connstring="$ETCD_ENDPOINT" \\
  --cluster_id="$CLUSTER_ID" \\
  --eviction_high_watermark_ratio=0.85 \\
  --default_kv_lease_ttl=60000
"""

MK_HOLDER = """#!/bin/bash
source "$POOL_DIR/00_vars.sh"
export MOONCAKE_CONFIG_PATH="$POOL_DIR/configs/mooncake_client.json"
export MC_STORE_CLUSTER_ID="$CLUSTER_ID"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
exec mooncake_client \\
  --host="$NODE_IP" \\
  --port=50052 \\
  --master_server_address="$MASTER_ADDR" \\
  --protocol=ascend \\
  --tenant_id=default
"""

MK_P0 = """#!/bin/bash
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH="$POOL_DIR/configs/mooncake_client.json"
export MC_STORE_CLUSTER_ID="$CLUSTER_ID"
exec vllm serve /models/GLM-5.3 \\
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":true,"lookup_rpc_port":"0"}}]},"engine_id":"0"}'
"""

MK_D0 = """#!/bin/bash
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH="$POOL_DIR/configs/mooncake_client.json"
export MC_STORE_CLUSTER_ID="$CLUSTER_ID"
exec vllm serve /models/GLM-5.3 \\
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":false,"lookup_rpc_port":"0"}}]},"engine_id":"1"}'
"""

RUN_ALL = """#!/bin/bash
run_on 0 container
run_on 0 etcd
run_on 0 master
run_on 0 holder
run_on 0 serve_prefill
run_on 2 serve_decode
"""


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, "patch target not found in %s" % path
    path.write_text(text.replace(old, new), encoding="utf-8")


def _memcache_bundle(tmp: Path) -> Path:
    d = tmp / "02_deploy"
    _w(d / "00_vars.sh", MC_VARS)
    _w(d / "configs/mmc-local.conf", MC_LOCAL)
    _w(d / "configs/mmc-standalone.conf", MC_STANDALONE)
    _w(d / "configs/mmc-meta.conf", MC_META)
    _w(d / "01_provider.sh", MC_PROVIDER)
    _w(d / "02_p0.sh", MC_P0)
    _w(d / "03_d0.sh", MC_D0)
    _w(d / "00_container_N0.sh", CONTAINER)
    return tmp


def _mooncake_bundle(tmp: Path) -> Path:
    d = tmp / "02_deploy"
    _w(d / "00_vars.sh", MK_VARS)
    _w(d / "configs/mooncake_client.json", MK_CLIENT)
    _w(d / "configs/mooncake_holder.json", MK_HOLDER_JSON)
    _w(d / "01_master_ha.sh", MK_MASTER)
    _w(d / "01_holder.sh", MK_HOLDER)
    _w(d / "02_p0.sh", MK_P0)
    _w(d / "03_d0.sh", MK_D0)
    _w(d / "00_container_N0.sh", CONTAINER)
    _w(d / "run_all.sh", RUN_ALL)
    return tmp


def _rules(result):
    return {f["rule"] for f in result["findings"]}


def _level(result, rule):
    levels = {f["level"] for f in result["findings"] if f["rule"] == rule}
    return levels


# ---------------------------------------------------------------------------
# 基础：干净 bundle 不误报
# ---------------------------------------------------------------------------

def test_clean_memcache_no_findings(tmp_path):
    r = pa.audit(_memcache_bundle(tmp_path))
    assert r["findings"] == []
    assert r["ok"] is True
    assert r["by_rule"] == {}


def test_clean_mooncake_no_findings(tmp_path):
    r = pa.audit(_mooncake_bundle(tmp_path))
    assert r["findings"] == []
    assert r["ok"] is True


# ---------------------------------------------------------------------------
# 规则覆盖（每条一个用例）
# ---------------------------------------------------------------------------

def test_r60_layerwise_in_additional_config(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/02_p0.sh", '{"enable_fused_mc2":3}', '{"enable_fused_mc2":3,"use_layerwise":true}')
    r = pa.audit(b)
    assert "R60" in _rules(r)
    assert _level(r, "R60") == {"RISK"}


def test_r61_master_address_mismatch(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mooncake_holder.json", '"master_server_address": "@MASTER_ADDR@"',
           '"master_server_address": "192.0.2.99:50099"')
    r = pa.audit(b)
    assert "R61" in _rules(r)
    assert _level(r, "R61") == {"RISK"}


def test_r62_watermark_out_of_range(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/01_master_ha.sh", "--eviction_high_watermark_ratio=0.85",
           "--eviction_high_watermark_ratio=85")
    r = pa.audit(b)
    assert "R62" in _rules(r)
    assert _level(r, "R62") == {"RISK"}


def test_r63_ssd_offload_without_local_buffer(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mooncake_client.json", '"enable_ssd_offload": false',
           '"enable_ssd_offload": true')
    r = pa.audit(b)
    assert "R63" in _rules(r)
    assert _level(r, "R63") == {"RISK"}


def test_r64_backend_mix(tmp_path):
    b = _memcache_bundle(tmp_path)
    # 追加一份 mooncake 池配置，制造 memcache/mooncake 并存
    _w(b / "02_deploy/configs/mooncake_client.json",
       json.dumps({"protocol": "tcp", "enable_ssd_offload": False}))
    r = pa.audit(b)
    assert "R64" in _rules(r)
    assert _level(r, "R64") == {"RISK"}


def test_r65_fabric_hugepage(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/02_p0.sh", "export ASCEND_ENABLE_USE_FABRIC_MEM=1",
           "export ASCEND_ENABLE_USE_FABRIC_MEM=1\nexport MC_STORE_USE_HUGEPAGE=1")
    r = pa.audit(b)
    assert "R65" in _rules(r)
    assert _level(r, "R65") == {"RISK"}


def test_r66_storage_enabled_without_ssd(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mmc-standalone.conf",
           "ock.mmc.local_service.storage.enabled = false",
           "ock.mmc.local_service.storage.enabled = true")
    r = pa.audit(b)
    assert "R66" in _rules(r)
    assert _level(r, "R66") == {"RISK"}


def test_r67_missing_mooncake_config_path(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/03_d0.sh",
           'export MOONCAKE_CONFIG_PATH="$POOL_DIR/configs/mooncake_client.json"\n', "")
    r = pa.audit(b)
    assert "R67" in _rules(r)
    assert _level(r, "R67") == {"BLOCK"}
    assert r["ok"] is False


def test_r68_cluster_id_mismatch(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/01_holder.sh", 'export MC_STORE_CLUSTER_ID="$CLUSTER_ID"',
           'export MC_STORE_CLUSTER_ID="other_cluster"')
    r = pa.audit(b)
    assert "R68" in _rules(r)
    assert _level(r, "R68") == {"BLOCK"}


def test_r69_a3_missing_fabricmem(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/02_p0.sh", "export ASCEND_ENABLE_USE_FABRIC_MEM=1\n", "")
    r = pa.audit(b)
    assert "R69" in _rules(r)
    assert _level(r, "R69") == {"BLOCK"}


def test_r70_local_buffer_too_big(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mooncake_client.json", '"local_buffer_size": "@LOCAL_BUFFER@"',
           '"local_buffer_size": "1024GB"')
    r = pa.audit(b)
    assert "R70" in _rules(r)
    assert _level(r, "R70") == {"RISK"}


def test_r71_global_segment_nonzero(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mooncake_client.json", '"global_segment_size": "0"',
           '"global_segment_size": "120GB"')
    r = pa.audit(b)
    assert "R71" in _rules(r)
    assert _level(r, "R71") == {"BLOCK"}


def test_r72_d_enable_lookup_true(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/03_d0.sh", '"backend":"mooncake","use_layerwise":false',
           '"backend":"mooncake","use_layerwise":false,"enable_lookup":true')
    r = pa.audit(b)
    assert "R72" in _rules(r)
    assert _level(r, "R72") == {"RISK"}


def test_r73_save_decode_cache_without_lookup(tmp_path):
    b = _mooncake_bundle(tmp_path)
    _patch(b / "02_deploy/03_d0.sh", '"backend":"mooncake","use_layerwise":false',
           '"backend":"mooncake","use_layerwise":false,"save_decode_cache":true')
    r = pa.audit(b)
    assert "R73" in _rules(r)
    assert _level(r, "R73") == {"RISK"}


def test_r74_memcache_url_host_mismatch(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mmc-local.conf",
           "ock.mmc.local_service.config_store_url = tcp://@P0_IP@:19001",
           "ock.mmc.local_service.config_store_url = tcp://192.0.2.99:19001")
    r = pa.audit(b)
    assert "R74" in _rules(r)
    assert _level(r, "R74") == {"RISK"}


def test_r75_provider_dram_zero(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mmc-standalone.conf",
           "ock.mmc.local_service.dram.size = @PER_NODE_DRAM_GB@GB",
           "ock.mmc.local_service.dram.size = 0GB")
    r = pa.audit(b)
    assert "R75" in _rules(r)
    assert _level(r, "R75") == {"BLOCK"}


def test_r76_large_dram_warn(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mmc-standalone.conf",
           "ock.mmc.local_service.dram.size = @PER_NODE_DRAM_GB@GB",
           "ock.mmc.local_service.dram.size = 768GB")
    r = pa.audit(b)
    assert "R76" in _rules(r)
    assert _level(r, "R76") == {"RISK"}


def test_r77_connector_order(tmp_path):
    b = _memcache_bundle(tmp_path)
    swapped = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":['
        '{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":true,"lookup_rpc_port":"0"}},'
        '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_connector_extra_config":{"use_layerwise":true}}'
        ']},"engine_id":"0"}')
    old = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":['
        '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_connector_extra_config":{"use_layerwise":true}},'
        '{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":true,"lookup_rpc_port":"0"}}'
        ']},"engine_id":"0"}')
    _patch(b / "02_deploy/02_p0.sh", old, swapped)
    r = pa.audit(b)
    assert "R77" in _rules(r)
    assert _level(r, "R77") == {"RISK"}


def test_r78_same_host_lookup_port(tmp_path):
    b = _memcache_bundle(tmp_path)
    # 让 D0 与 P0 同机 → 触发同机 lookup_rpc_port 必须不同的判定
    _patch(b / "02_deploy/00_vars.sh", 'export HOST_D0="192.0.2.12"',
           'export HOST_D0="192.0.2.10"')
    r = pa.audit(b)
    assert "R78" in _rules(r)
    assert _level(r, "R78") == {"BLOCK"}


def test_r79_max_dram_mismatch(tmp_path):
    b = _memcache_bundle(tmp_path)
    _patch(b / "02_deploy/configs/mmc-standalone.conf",
           "ock.mmc.local_service.max.dram.size = 1024GB",
           "ock.mmc.local_service.max.dram.size = 512GB")
    r = pa.audit(b)
    assert "R79" in _rules(r)
    assert _level(r, "R79") == {"BLOCK"}


# ---------------------------------------------------------------------------
# 覆盖度 / 映射一致性
# ---------------------------------------------------------------------------

def test_rule_ids_unique_and_contiguous():
    rules = [v[0] for v in pa.RULE_MAP.values()]
    assert len(rules) == len(set(rules))
    nums = sorted(int(r[1:]) for r in rules)
    assert nums == list(range(60, 60 + len(nums)))  # R60 起连续
    assert len(pa.RULE_MAP) + len(pa.SKIPPED) == 40


def test_skipped_shape():
    r = pa.audit("nonexistent_dir_xyz")
    ids = {s["id"] for s in r["skipped"]}
    assert ids == set(pa.SKIPPED)
    assert all(s["reason"] for s in r["skipped"])
    assert r["findings"] == []  # 空目录：无输入 → 无 finding
    assert r["ok"] is True


def test_mapping_yaml_matches_module():
    doc = yaml.safe_load((REPO / "audit" / "agent_pool_mapping.yaml").read_text(encoding="utf-8"))
    impl = {e["id"]: e["rule"] for e in doc["entries"] if e["status"] == "implemented"}
    skip = {e["id"]: e["reason"] for e in doc["entries"] if e["status"] == "skip"}
    assert impl == {k: v[0] for k, v in pa.RULE_MAP.items()}
    assert skip == pa.SKIPPED
    assert len(doc["entries"]) == 40


# ---------------------------------------------------------------------------
# 真实生成物回归：不得误报 BLOCK
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["bundle_pd", "bundle_pd_mooncake"])
def test_real_bundles_no_block(name):
    bundle = REPO / "runs" / name
    if not bundle.is_dir():
        pytest.skip("%s 不存在" % bundle)
    r = pa.audit(bundle)
    blocks = [f for f in r["findings"] if f["level"] == "BLOCK"]
    assert not blocks, "对真实生成物误报 BLOCK：%s" % blocks
    assert r["ok"] is True
