source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w8a8_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a2_w8a8_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=500g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.2"}' \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e HCCL_BUFFSIZE=1024 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=3600 \
  -e HCCL_CONNECT_TIMEOUT=3000 \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e HCCL_INTRA_ROCE_ENABLE=1 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTHONHASHSEED=0 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$DECODE_NODE_1 \
  -e VLLM_HOST_IP=$DECODE_NODE_1 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1 \
  vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1,"pcp_size":8,"pp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":2,"pcp_size":1,"pp_size":1,"dcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 8 \
  --data-parallel-size-local 4 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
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
  --port 9900 \
  --data-parallel-rpc-port 12325 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_shared_expert_dp":true,"scheduler_config":{"recompute_scheduler_enable":true},"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}'
