source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_910c_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_910c_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d0" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci2 --device /dev/davinci3 --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=128g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ASCEND_PLE_BACKEND=torch \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_LOGGING_LEVEL=INFO \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e ACL_OP_INIT_MODE=1 \
  -e ASCEND_ENABLE_USE_FABRIC_MEM=1 \
  -e PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_HOST_IP="$DECODE_NODE_1" \
  -e HCCL_IF_IP="$DECODE_NODE_1" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=4800 \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e OMP_PROC_BIND=false \
  -e HCCL_BUFFSIZE=768 \
  -e HCCL_BUFFSIZE_EP=1536 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=62500-62599 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -e ASCEND_RT_VISIBLE_DEVICES=2,3 \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:nightly-main-a3 \
  vllm serve "${MODEL_PATH}" \
  --trust-remote-code \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"33480","engine_id":"2","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"33480","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --served-model-name Qwen4-35B-A3B-C8 \
  --generation-config auto \
  --quantization ascend \
  --kv-cache-dtype auto \
  --max-model-len 135168 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-ssm-cache-dtype bfloat16 \
  --prefix-match-unit 128 \
  --host $DECODE_NODE_1 \
  --port 18348 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port 19346 \
  --master-addr $DECODE_NODE_1 \
  --master-port 29460 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
