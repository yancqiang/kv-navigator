set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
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
export MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S=180
export VLLM_ASCEND_HISPARSE_QSMLA_LOGICAL_INDICES=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
exec vllm serve Eco-Tech/GLM-5.4-w8a8 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"transfer_backend":"memfabric","host_pool_gib":52,"tp_shared_pool":true}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"sdma","use_layerwise":true,"prefill":{"dp_size":2,"pcp_size":16,"tp_size":1},"decode":{"dp_size":32,"pcp_size":1,"tp_size":1}}}]},"engine_id":"1"}' \
  --port 18057 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 32 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --enable-expert-parallel \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false,"quantization":"ascend"}' \
  --per-request-spec-decode-metrics detailed \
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
  --data-parallel-rpc-port 29557 \
  --max-num-seqs 24 \
  --max-num-batched-tokens 144 \
  --gpu-memory-utilization 0.94 \
  --api-server-count 1 \
  --host "${HOST_D0}" \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"device_buffer_size":14336,"eager_host_mirror":true}}' \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"enable_fused_mc2":0,"multistream_overlap_shared_expert":true}'
