source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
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
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_BATCH_INVARIANT=0
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=1200
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export GLM54_PD_PAGEABLE_STAGING=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export USE_LIBUV=0
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export TMPDIR="${RUN_DIR}"/tmp
export VLLM_RPC_BASE_PATH="${RUN_DIR}"/rpc
export XDG_CACHE_HOME="${RUN_DIR}"/cache
export TRITON_CACHE_DIR="${RUN_DIR}"/cache/triton
export ASCEND_CACHE_PATH="${RUN_DIR}"/cache
export ASCEND_WORK_PATH="${RUN_DIR}"/cache
export ASCEND_PROCESS_LOG_PATH="${RUN_DIR}"/plog
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P0}"
export VLLM_HOST_IP="${HOST_P0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w8a8_1m_pd_dram_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30100","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"sdma","use_layerwise":true,"prefill":{"dp_size":2,"pcp_size":16,"tp_size":1},"decode":{"dp_size":32,"pcp_size":1,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":true,"layerwise_num_shared_buffers":4,"layerwise_prefetch_layers":3,"layerwise_independent_layers":[0]}}]},"engine_id":"0","kv_load_failure_policy":"fail"}' \
  --port 18056 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --prefill-context-parallel-size 16 \
  --data-parallel-size 2 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-size-local 1 \
  --enable-expert-parallel \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"enforce_eager":true,"quantization":"ascend"}' \
  --served-model-name glm5.4 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --block-size 128 \
  --cp-kv-cache-interleave-size 128 \
  --dtype bfloat16 \
  --kv-cache-dtype int8 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --allowed-local-media-path "${LOCAL_MEDIA_DIR}" \
  --data-parallel-rpc-port 41000 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384 \
  --enforce-eager \
  --gpu-memory-utilization 0.95 \
  --api-server-count 1 \
  --host "${HOST_P0}" \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --additional-config '{"enable_fused_mc2":2}'
