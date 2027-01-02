source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset https_proxy http_proxy VLLM_DEEP_GEMM_WARMUP
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP="${HOST_P}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_memcache_dp16_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_memcache_dp16_dram__ci_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/03_pool-config.sh）" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --tokenizer-mode deepseek_v41 \
  --quantization ascend \
  --trust-remote-code \
  --block-size 128 \
  --max-model-len 1048576 \
  --safetensors-load-strategy lazy \
  --seed 1024 \
  --host 0.0.0.0 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --served-model-name dsv41 \
  --port 7100 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
  --data-parallel-address "${HOST_P}" \
  --data-parallel-rpc-port 12321 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.9 \
  --enforce-eager \
  --enable-eplb \
  --eplb-config '{"window_size":100,"step_interval":200,"num_redundant_experts":16}' \
  --swa-bounded-replay \
  --enable-prefix-caching \
  --additional-config '{"enable_cpu_binding":true,"weight_nz_mode":2,"enable_fused_mc2":3,"enable_flashcomm1":false,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","engine_id":"0","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":true}}]}}' \
  --prefill-context-parallel-size 1
