source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset HCCL_INTRA_ROCE_ENABLE
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-/etc/memcache/mmc-worker.conf}"
export MMC_STORAGE_CONFIG_PATH="${MMC_STORAGE_CONFIG_PATH:-/etc/memcache/mmc-storage.conf}"
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MMC_STORAGE_CONFIG_PATH}" <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export VLLM_PP_LAYER_PARTITION=17,15,15,13
export VLLM_USE_FASTOKENS=1
export HCCL_BUFFSIZE=512
export VLLM_HOST_IP="${HOST_P}"
export HCCL_IF_IP="${HOST_P}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ACL_OP_INIT_MODE=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_c8_pd_pool_dram__128k_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":24000,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"use_ascend_direct":true,"use_layerwise":false,"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"lookup_rpc_port":39700}}]},"engine_id":"m31flash-p-dp0","kv_load_failure_policy":"fail"}' \
  --port 19100 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --reasoning-parser minimax_m3 \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3}' \
  --data-parallel-size 1 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 16384 \
  --max-num-scheduled-tokens 16384 \
  --long-prefill-token-threshold 16384 \
  --gpu-memory-utilization 0.86 \
  --enforce-eager \
  --eplb-config '{"num_redundant_experts":4,"window_size":200,"step_interval":200,"use_async":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":true,"kv_cache_dtype":"bfloat16"}' \
  --attention-config '{"indexer_decode_cp":false}' \
  --kv-cache-dtype-skip-layers 0 1 2 57 58 59
