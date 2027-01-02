source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_4p8d_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8_4p8d_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-p3" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=p3 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  --net=host --shm-size=300g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-} \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e FLA_STABLE_DEBUG_DESC=0 \
  -e HCCL_IF_IP=$PREFILL_NODE_4 \
  -e HCCL_BUFFSIZE=2048 \
  -e HCCL_IF_BASE_PORT=45000 \
  -e HCCL_HOST_SOCKET_PORT_RANGE=45000-45511 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=auto \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e VLLM_HOST_IP=$PREFILL_NODE_4 \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0-a3 \
  vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 16 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --tokenizer-mode kimi_k3 \
  --distributed-executor-backend mp \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name kimi-k3.1-pro \
  --max-model-len 1048576 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --mm-encoder-tp-mode data \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --port 29088 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-address $PREFILL_NODE_1 \
  --data-parallel-rpc-port 16341 \
  --master-port 29501 \
  --max-num-seqs 32 \
  --enforce-eager \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33100,"kv_connector_extra_config":{"prefill":{"pp_layer_partition":"24,24,24,21","dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":16,"dcp_size":16},"decode":{"dp_size":4,"pp_size":1,"tp_size":16,"pcp_size":1,"dcp_size":16}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":true}' \
  --use-replayssm
