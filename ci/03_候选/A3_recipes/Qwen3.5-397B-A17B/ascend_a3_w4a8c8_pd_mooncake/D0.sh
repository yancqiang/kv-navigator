source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8c8_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8c8_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  --ulimit memlock=-1:-1 \
  --net=host --shm-size=64g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_BUFFSIZE=3072 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e HCCL_BUFFSIZE_EP=3072 \
  -e VLLM_MOONCAKE_CONNECTOR_TIMEOUT=1800 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e ACL_OP_INIT_MODE=1 \
  -e HCCL_CONNECT_TIMEOUT=120 \
  -e HCCL_EXEC_TIMEOUT=204 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=auto \
  -e OMP_PROC_BIND=false \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}' \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.2"}' \
  -e IP_ADDRESS="$DECODE_NODE_1" \
  -e HCCL_IF_IP="$DECODE_NODE_1" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_HOST_IP="$DECODE_NODE_1" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e PYTHONHASHSEED="0" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --trust-remote-code \
  --quantization ascend \
  --served-model-name qwen3.5 \
  --kv-cache-dtype int8 \
  --max-model-len 262144 \
  --async-scheduling \
  --all2all-backend allgather_reducescatter \
  --mm-processor-cache-gb 0 \
  --distributed-executor-backend mp \
  --seed 1024 \
  --allowed-local-media-path / \
  --no-disable-hybrid-kv-cache-manager \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"55320","engine_id":"2","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"55320","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":16,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 8 \
  --data-parallel-size-local 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --enable-expert-parallel \
  --gpu-memory-utilization 0.90 \
  --host $DECODE_NODE_1 \
  --port 30050 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 256 \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"weight_nz_mode":1,"enable_cpu_binding":true,"enable_fused_mc2":1,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --mm-encoder-tp-mode data
