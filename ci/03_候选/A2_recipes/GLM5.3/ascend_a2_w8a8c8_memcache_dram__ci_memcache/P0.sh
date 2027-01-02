source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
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
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export VLLM_USE_FASTOKENS=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P0}"
export VLLM_HOST_IP="${HOST_P0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w8a8c8_memcache_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/09_pool-config.sh）" >&2; exit 1; }
# =====================================================
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"0"}' \
  --port 8077 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr "${HOST_P0}" \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --distributed-executor-backend mp \
  --master-port 29501 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 12321 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --api-server-count 1 \
  --additional-config '{"enable_fused_mc2":2,"enable_cpu_binding":false}'
