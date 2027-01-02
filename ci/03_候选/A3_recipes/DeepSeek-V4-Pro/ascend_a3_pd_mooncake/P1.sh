source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-p1" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=p1 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  --net=host --shm-size=512g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e HCCL_EXEC_TIMEOUT=3600 \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_IF_IP=$NODE_IP \
  -e VLLM_HOST_IP=$NODE_IP \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_BUFFSIZE=1024 \
  -e VLLM_PP_LAYER_PARTITION=32,29 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e PYTHONHASHSEED="0" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --max-model-len 150000 \
  --block-size 32 \
  --attention_config.indexer_kv_dtype int8 \
  --trust-remote-code \
  --seed 1024 \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
  --enable-chunked-prefill \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":30000,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30000,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":2,"pp_size":2,"pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --no-disable-hybrid-kv-cache-manager \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --enforce-eager \
  --master-port 12321 \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true,"enable_fused_mc2":1}'
