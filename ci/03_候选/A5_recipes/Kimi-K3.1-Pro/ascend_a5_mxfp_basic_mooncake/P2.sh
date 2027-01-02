source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a5_mxfp_basic_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a5_mxfp_basic_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-p2" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=p2 --log-opt max-size=100m --log-opt max-file=1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  --ulimit memlock=-1:-1 \
  --net=host --shm-size=300g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$PREFILL_NODE_3 \
  -e VLLM_HOST_IP=$PREFILL_NODE_3 \
  -e HCCL_BUFFSIZE=2000 \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0 \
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
  quay.io/ascend/vllm-ascend:v0.34.0-a5 \
  vllm serve "${MODEL_PATH}" \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pp_layer_partition":"24,24,24,21","pcp_size":8,"dcp_size":8},"decode":{"dp_size":4,"tp_size":8,"pp_size":1,"pcp_size":1,"dcp_size":8}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --block-size 1536 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --max-model-len 140000 \
  --port 8000 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --master-port 29501 \
  --cp-kv-cache-interleave-size 128 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.85 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
