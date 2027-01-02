source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
export VLLM_USE_FASTOKENS=1
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=CCU_MS
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_IP="${NODE_IP}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTHONHASHSEED=0
export HCCL_IF_BASE_PORT=55000
export VLLM_PP_LAYER_PARTITION=24,25,25,18
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_P1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8_mxfp8_pd_memcache_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_w8a8_mxfp8_pd_memcache_dram__ci_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --distributed-executor-backend mp \
  --max-model-len 1048576 \
  --max-num-batched-tokens 16384 \
  --served-model-name step \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.9 \
  --allowed-local-media-path / \
  --prefix-cache-retention-interval 2048 \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"48100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"24,25,25,18"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":true}}]}}' \
  --port 7778 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr "${HOST_P0}" \
  --headless \
  --enable-expert-parallel \
  --trust-remote-code \
  --speculative-config '{"num_speculative_tokens":3,"method":"mtp"}' \
  --host "${HOST_P1}" \
  --enable-prefix-caching \
  --master-port 7060 \
  --enforce-eager
