source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_BUFFSIZE=3072
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_FASTOKENS=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_BUFFSIZE_EP=3072
export VLLM_MOONCAKE_CONNECTOR_TIMEOUT=1800
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NETWORK_CARD_NAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_BUFFER_POOL=0:0
export ACL_OP_INIT_MODE=1
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=204
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export IP_ADDRESS="${HOST_D}"
export HCCL_IF_IP="${HOST_D}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8c8_memcache_pd_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8c8_memcache_pd_dram__ci_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --served-model-name qwen3.5 \
  --kv-cache-dtype int8 \
  --max-model-len 262144 \
  --async-scheduling \
  --all2all-backend allgather_reducescatter \
  --mm-processor-cache-gb 0 \
  --distributed-executor-backend mp \
  --seed 1024 \
  --allowed-local-media-path / \
  --no-disable-hybrid-kv-cache-manager \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"55320","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_buffer_device":"npu","kv_role":"kv_consumer","kv_port":"55320","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":16},"decode":{"dp_size":8,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}]},"kv_buffer_device":"npu","engine_id":"2"}' \
  --port 30050 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --mm-encoder-tp-mode data \
  --host "${HOST_D}" \
  --trust-remote-code \
  --gpu-memory-utilization 0.90 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 256 \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"weight_nz_mode":1,"enable_cpu_binding":true,"enable_fused_mc2":1,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"scheduler_config":{"recompute_scheduler_enable":true}}'
