source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_c8_pd__128k_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8_c8_pd__128k_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  --net=host --shm-size=100g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e PYTHONHASHSEED=0 \
  -e HCCL_BUFFSIZE=128 \
  -e VLLM_HOST_IP=$DECODE_NODE_1 \
  -e HCCL_IF_IP=$DECODE_NODE_1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.2"}' \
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
  quay.io/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler \
  vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":25000,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":25000,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13","pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":4,"pp_size":1,"pcp_size":1,"dcp_size":1},"use_ascend_direct":true},"kv_load_failure_policy":"fail"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 4 \
  --data-parallel-size 8 \
  --data-parallel-size-local 4 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}' \
  --port 19200 \
  --kv-cache-dtype-skip-layers 0 \
  1 \
  2 \
  57 \
  58 \
  59 \
  --data-parallel-rpc-port 16920 \
  --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":false,"kv_cache_dtype":"bfloat16"}' \
  --attention-config '{"indexer_decode_cp":true}' \
  --cp-kv-cache-interleave-size 128 \
  --no-enable-batch-sharded-sampling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":128}' \
  --max-num-seqs 16 \
  --max-num-batched-tokens 256 \
  --gpu-memory-utilization 0.97 \
  --reasoning-parser minimax_m3
