source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8c8_memcache_pd__two_decode__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8c8_memcache_pd__two_decode__ci_mooncake}"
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
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  --net=host --shm-size=1g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -v "${MEMCACHE_CONFIG_DIR}"'/mmc-local.conf':"${MEMCACHE_CONFIG_DIR}"'/mmc-local.conf':ro \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_EXEC_TIMEOUT=204 \
  -e HCCL_CONNECT_TIMEOUT=120 \
  -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=36000 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e ACL_OP_INIT_MODE=1 \
  -e ASCEND_ENABLE_USE_FABRIC_MEM=1 \
  -e PYTHONHASHSEED=0 \
  -e IP_ADDRESS="$DECODE_NODE_1" \
  -e HCCL_IF_IP="$DECODE_NODE_1" \
  -e VLLM_HOST_IP="$DECODE_NODE_1" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.90 \
  --no-disable-hybrid-kv-cache-manager \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":36400,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_buffer_device":"npu","kv_connector_extra_config":{"use_ascend_direct":true,"prefill":{"dp_size":1,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_port":36400},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","enable_lookup":false,"use_layerwise":false,"lookup_rpc_port":"51"}}]},"kv_load_failure_policy":"fail","engine_id":"d0"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --seed 1024 \
  --max-model-len 262144 \
  --served-model-name qwen3.6-35b \
  --enable-chunked-prefill \
  --host $DECODE_NODE_1 \
  --max-num-batched-tokens 512 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"enable_flashcomm1":false,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --port 8200 \
  --device-ids 4,5 \
  --data-parallel-rpc-port 13345
