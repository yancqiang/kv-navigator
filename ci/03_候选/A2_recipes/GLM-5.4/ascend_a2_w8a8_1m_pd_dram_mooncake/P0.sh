source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export USE_LIBUV=0
export HCCL_BUFFSIZE=3072
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export GLM54_PD_PAGEABLE_STAGING=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
export VLLM_BATCH_INVARIANT=0
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P0}"
export VLLM_HOST_IP="${HOST_P0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w8a8_1m_pd_dram_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a2_w8a8_1m_pd_dram_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":30800,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30800,"kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","use_layerwise":true,"prefill":{"dp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":1},"decode":{"dp_size":8,"tp_size":4,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":true,"enable_lookup":true,"lookup_rpc_port":"0","layerwise_prefetch_layers":4,"layerwise_num_shared_buffers":4,"layerwise_independent_layers":[0]}}]},"engine_id":"0","kv_load_failure_policy":"fail"}' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"enforce_eager":true,"quantization":"ascend"}' \
  --served-model-name glm5.4 \
  --host 0.0.0.0 \
  --language-model-only \
  --distributed-executor-backend mp \
  --dtype bfloat16 \
  --kv-cache-dtype int8 \
  --safetensors-load-strategy lazy \
  --max-model-len 1000000 \
  --gpu-memory-utilization 0.95 \
  --block-size 128 \
  --cp-kv-cache-interleave-size 128 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --reasoning-parser glm47 \
  --data-parallel-rpc-port 29564 \
  --data-parallel-backend mp \
  --max-num-seqs 32 \
  --max-num-batched-tokens 4096 \
  --enforce-eager \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --additional-config '{"enable_fused_mc2":0}'
