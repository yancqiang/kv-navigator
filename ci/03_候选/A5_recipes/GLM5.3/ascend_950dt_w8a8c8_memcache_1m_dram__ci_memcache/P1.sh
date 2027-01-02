source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset HCCL_INTRA_ROCE_ENABLE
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
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export VLLM_PP_LAYER_PARTITION=42,36
export HCCL_BUFFSIZE=1200
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P1}"
export VLLM_HOST_IP="${HOST_P1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8c8_memcache_1m_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/06_pool-config.sh）" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":29100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":29100,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"520","use_layerwise":true,"layerwise_num_shared_buffers":4,"layerwise_prefetch_layers":4,"layerwise_independent_layers":[0]}}]},"kv_load_failure_policy":"fail","engine_id":"0"}' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr "${HOST_P0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --headless \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --distributed-executor-backend mp \
  --master-port 7060 \
  --max-num-seqs 500 \
  --max-num-batched-tokens 16384 \
  --enforce-eager \
  --data-parallel-size 1 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 16600 \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false,"enable_kvpp":false}'
