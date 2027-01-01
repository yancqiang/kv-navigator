source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w8a8_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w8a8_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=100g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e HCCL_BUFFSIZE=1024 \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}' \
  -e VLLM_USE_FASTOKENS=1 \
  -e GLOO_SOCKET_IFNAME="${NIC_NAME}" \
  -e TP_SOCKET_IFNAME="${NIC_NAME}" \
  -e HCCL_SOCKET_IFNAME="${NIC_NAME}" \
  -e PYTHONHASHSEED=0 \
  -e ACL_OP_INIT_MODE=1 \
  -e HCCL_IF_IP="$DECODE_NODE_1" \
  -e VLLM_HOST_IP="$DECODE_NODE_1" \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"36580","engine_id":"1","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --port 9900 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":false,"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"lmhead_tensor_parallel_size":4,"oproj_tensor_parallel_size":1},"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":false}'
