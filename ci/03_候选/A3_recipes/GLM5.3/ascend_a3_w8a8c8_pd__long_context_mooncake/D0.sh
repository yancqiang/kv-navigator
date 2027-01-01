source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w8a8c8_pd__long_context_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w8a8c8_pd__long_context_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 --device /dev/davinci_manager --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /etc/ascend_install.info:/etc/ascend_install.info -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi --privileged --net=host --shm-size 1g -v ~/.cache/modelscope:/root/.cache/modelscope -e VLLM_USE_V2_MODEL_RUNNER=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True -e HCCL_OP_EXPANSION_MODE=AIV -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 -e GLOO_SOCKET_IFNAME=$IFACE_NAME -e VLLM_KV_CACHE_LAYOUT=HND -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 -e HCCL_EXEC_TIMEOUT=3600 -e HCCL_CONNECT_TIMEOUT=1800 -e ASCEND_TRANSFER_TIMEOUT=10000 -e MC_TRANSFER_TIMEOUT=120 -e TP_SOCKET_IFNAME=$IFACE_NAME -e HCCL_SOCKET_IFNAME=$IFACE_NAME -e PYTHONHASHSEED=0 -e ACL_OP_INIT_MODE=1 -e VLLM_HOST_IP=$DECODE_NODE_1 -e HCCL_IF_IP=$DECODE_NODE_1 -e HCCL_BUFFSIZE=1024 -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","engine_id":"2","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":16,"pp_size":2,"pcp_size":1,"dcp_size":16},"decode":{"dp_size":4,"tp_size":8,"pp_size":1,"pcp_size":1,"dcp_size":8}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --cp-kv-cache-interleave-size 128 \
  --port 8000 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --decode-context-parallel-size 8 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true}'
