source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w4a8_multinode_dep_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a2_w4a8_multinode_dep_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_S.json" || { echo "缺少 $POOL_CFG_DIR/client_S.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-node2" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=node2 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e HCCL_BUFFSIZE=512 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e HCCL_CONNECT_TIMEOUT=7200 \
  -e ASCEND_CONNECT_TIMEOUT=10000 \
  -e ASCEND_TRANSFER_TIMEOUT=10000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e ACL_OP_INIT_MODE=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e PYTHONHASHSEED=0 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e NCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$NODE_IP \
  -e VLLM_HOST_IP=$NODE_IP \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_S.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.32.0rc1 \
  vllm serve "${MODEL_PATH}" \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}' \
  --quantization ascend \
  --speculative-config '{"num_speculative_tokens":7,"method":"dspark","enforce_eager":true}' \
  --trust-remote-code \
  --block-size 128 \
  --max-model-len 135000 \
  --gpu-memory-utilization 0.9 \
  --seed 1024 \
  --host 0.0.0.0 \
  --served-model-name dsv4 \
  --attention_config.indexer_kv_dtype int8 \
  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
  --enable-expert-parallel \
  --data-parallel-size 4 \
  --data-parallel-address $HEAD_IP \
  --data-parallel-start-rank 2 \
  --data-parallel-size-local 1 \
  --tensor-parallel-size 8 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true}' \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4
