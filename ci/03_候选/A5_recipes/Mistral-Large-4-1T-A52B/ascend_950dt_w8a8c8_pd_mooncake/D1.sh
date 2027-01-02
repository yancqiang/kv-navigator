source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8c8_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_w8a8c8_pd_mooncake}"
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
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /var/log/npu:/usr/slog \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  --ulimit memlock=-1:-1 \
  --net=host --shm-size=100g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_ENGINE_READY_TIMEOUT_S=18000 \
  -e HCCL_EXEC_TIMEOUT=3600 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$DECODE_NODE_2 \
  -e VLLM_HOST_IP=$DECODE_NODE_2 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e PYTHONHASHSEED="0" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:nightly-main-a5 \
  vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --served-model-name mistral-large-4 \
  --enable-prefix-caching \
  --max-model-len 150000 \
  --gpu-memory-utilization 0.92 \
  --safetensors-load-strategy lazy \
  --config-format mistral \
  --load-format safetensors \
  --tokenizer-mode mistral \
  --seed 1024 \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --hf-overrides '{"quantization_config":null,"text_config":{"quantization_config":null}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":30100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":4,"pp_size":1,"pcp_size":2,"dcp_size":1},"decode":{"dp_size":4,"tp_size":4,"pp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 4 \
  --data-parallel-size 4 \
  --data-parallel-size-local 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 2 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --port 8000 \
  --data-parallel-rpc-port 13389 \
  --host $NODE_IP \
  --max-num-seqs 64 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser mistral \
  --reasoning-parser mistral \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"enforce_eager":true}'
