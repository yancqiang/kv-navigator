source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_PP_LAYER_PARTITION=32,29
export VLLM_USE_RUST_FRONTEND=0
export HCCL_IF_IP="${HOST_P1}"
export VLLM_HOST_IP="${HOST_P1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_memcache_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_memcache_dram__ci_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"32,29"},"decode":{"dp_size":32,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":true,"layerwise_prefetch_layers":3}}]},"engine_id":"0"}' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr "${HOST_P0}" \
  --headless \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --served-model-name dsv4 \
  --seed 1024 \
  --max-model-len 1048576 \
  --block-size 32 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-expert-parallel \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.94 \
  --enforce-eager \
  --enable-prefix-caching \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}'
