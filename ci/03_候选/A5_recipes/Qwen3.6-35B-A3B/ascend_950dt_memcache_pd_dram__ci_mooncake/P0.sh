source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export IP_ADDRESS="${HOST_PD0}"
export HCCL_IF_IP="${HOST_PD0}"
export NETWORK_CARD_NAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_BUFFSIZE=1024
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=120
export VLLM_HOST_IP="${HOST_PD0}"
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_memcache_pd_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_memcache_pd_dram__ci_mooncake}"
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
  --distributed-executor-backend mp \
  --data-parallel-size 1 \
  --served-model-name qwen3.6 \
  --quantization ascend \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.90 \
  --safetensors-load-strategy lazy \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"55440","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1},"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_buffer_device":"npu","kv_role":"kv_producer","kv_port":"55440","engine_id":"4","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":true,"layerwise_prefetch_layers":3}}]},"engine_id":"4"}' \
  --port 30060 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --host "${HOST_PD0}" \
  --seed 1024 \
  --trust-remote-code \
  --data-parallel-size-local 1 \
  --max-model-len 262144 \
  --max-num-batched-tokens 65535 \
  --compilation-config '{"mode":3,"cudagraph_mode":"PIECEWISE"}' \
  --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
