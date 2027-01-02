source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3000
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHON_LIB_DIR}":"${PYTHONPATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P0}"
export VLLM_HOST_IP="${HOST_P0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w8a8_memcache_pd_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a2_w8a8_memcache_pd_dram__ci_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/05_pool-config.sh）" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":2,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":false,"lookup_rpc_port":"0"}}]}}' \
  --port 9081 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --data-parallel-size 2 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --async-scheduling \
  --prefix-cache-retention-interval None \
  --data-parallel-rpc-port 12321 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":false}'
