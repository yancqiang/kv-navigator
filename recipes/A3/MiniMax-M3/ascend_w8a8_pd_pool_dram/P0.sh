set -eu
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_SERVER_DEV_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export HCCL_IF_IP="${HOST_P}"
export VLLM_PP_LAYER_PARTITION=16,15,15,14
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve Eco-Tech/MiniMax-M3-w8a8-0626 \
  --block-size 128 \
  --quantization ascend \
  --max-model-len 133000 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_norm_quant":false},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"weight_nz_mode":2}' \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_port":"36000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"16,15,15,14"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1},"use_ascend_direct":true},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":37000}}]}}' \
  --port 31050 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --seed 1024 \
  --data-parallel-address "${HOST_P}" \
  --data-parallel-rpc-port 6884 \
  --enforce-eager \
  --max-num-batched-tokens 8192
