source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/pd_measured_mooncake}"
: "${POOL_CLUSTER_ID:=pd_measured_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=128g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e OMP_NUM_THREADS=1 \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e VLLM_ASCEND_ENABLE_FLASHCOMM1=1 \
  -e VLLM_USE_MODELSCOPE=True \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e TASK_QUEUE_ENABLE=1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e ASCEND_RT_VISIBLE_DEVICES=4,5 \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e HCCL_IF_IP="$NODE_IP" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e PYTHONHASHSEED="0" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1 \
  vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --trust-remote-code \
  --mm-processor-cache-gb 0 \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"recompute_scheduler_enable":true}' \
  --dtype bfloat16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,180,200]}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"58180","engine_id":"100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"58180","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":2,"pp_size":1},"decode":{"dp_size":1,"tp_size":2,"pp_size":1}},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 2 \
  --quantization ascend \
  --data-parallel-size-local 1 \
  --enable-prefix-caching \
  --async-scheduling \
  --allowed-local-media-path / \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --port 18188 \
  --max-model-len 262144 \
  --max-num-batched-tokens 512 \
  --max-num-seqs 12 \
  --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}' \
  --mm-encoder-tp-mode data
