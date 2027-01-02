source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a5_w4a4_1m_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a5_w4a4_1m_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d1" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d1 --log-opt max-size=100m --log-opt max-file=1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  --ulimit memlock=-1:-1 \
  --net=host --ipc=host \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e HCCL_CONNECT_TIMEOUT=180 \
  -e HCCL_EXEC_TIMEOUT=3600 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_IF_IP=$DECODE_NODE_2 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e PYTHONHASHSEED="0" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:minimax-m3.1-flash-a5-openeuler \
  vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":26900,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":26900,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":2,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":4,"tp_size":4,"pp_size":1,"pcp_size":1,"dcp_size":1},"use_ascend_direct":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 4 \
  --data-parallel-size 4 \
  --data-parallel-size-local 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 2 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --trust-remote-code \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --dtype bfloat16 \
  --max-model-len 1048576 \
  --distributed-executor-backend mp \
  --kv-cache-dtype fp8 \
  --safetensors-load-strategy prefetch \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true,"kv_cache_dtype":"bfloat16"}' \
  --port 31060 \
  --data-parallel-rpc-port 6885 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --seed 1024 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"fuse_norm_quant":false,"fuse_qknorm_rope":true},"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"enable_flashcomm1":true}' \
  --tool-call-parser minimax_m3 \
  --enable-auto-tool-choice \
  --reasoning-parser minimax_m3 \
  --language-model-only
