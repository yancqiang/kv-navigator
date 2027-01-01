source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_8p8d_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8_8p8d_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d7" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d7 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e LD_LIBRARY_PATH='/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}' \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e PYTHONHASHSEED=0 \
  -e FLA_STABLE_DEBUG_DESC=0 \
  -e HCCL_IF_IP="$DECODE_NODE_8" \
  -e VLLM_HOST_IP="$DECODE_NODE_8" \
  -e HCCL_BUFFSIZE=500 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 112 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_layer_partition":"24,24,24,21","dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":16,"dcp_size":16},"decode":{"dp_size":128,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}'
