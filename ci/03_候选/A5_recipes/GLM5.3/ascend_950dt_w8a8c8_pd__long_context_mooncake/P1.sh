source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8c8_pd__long_context_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_w8a8c8_pd__long_context_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-p1" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=p1 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /etc/ascend_install.info:/etc/ascend_install.info -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro -v /etc/hixlep:/etc/hixlep:ro -v /usr/local/sbin:/usr/local/sbin:ro -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro -v /lib/route.conf:/lib/route.conf:ro --privileged --net=host --shm-size 1g --env=ASCEND_RT_VISIBLE_DEVICES -v ~/.cache/modelscope:/root/.cache/modelscope -e VLLM_USE_V2_MODEL_RUNNER=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True -e TASK_QUEUE_ENABLE=1 -e GLOO_SOCKET_IFNAME=$IFACE_NAME -e VLLM_KV_CACHE_LAYOUT=HND -e ASCEND_PROCESS_LOG_PATH -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off -e HCCL_ALGO=level0:fullmesh -e TP_SOCKET_IFNAME=$IFACE_NAME -e HCCL_SOCKET_IFNAME=$IFACE_NAME -e VLLM_RPC_TIMEOUT=3600000 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 -e HCCL_EXEC_TIMEOUT=1800 -e HCCL_CONNECT_TIMEOUT=1800 -e OMP_PROC_BIND=false -e OMP_NUM_THREADS=10 -e VLLM_USE_FASTOKENS=1 -e VLLM_DISABLE_COMPILE_CACHE=1 -e 'ASCEND_LOCAL_COMM_RES={"version":"1.3"}' -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics -e PYTHONHASHSEED=0 -e VLLM_HOST_IP=$PREFILL_NODE_2 -e HCCL_IF_IP=$PREFILL_NODE_2 -e HCCL_BUFFSIZE=1200 -e VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 -e VLLM_PP_LAYER_PARTITION=42,36 -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_USE_MODELSCOPE=True -e ASCEND_PROCESS_LOG_PATH=$ASCEND_PROCESS_LOG_PATH \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":29100,"engine_id":"p0","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":29100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":2,"tp_size":8,"pp_size":1,"pcp_size":1,"dcp_size":8},"use_layerwise":false},"kv_load_failure_policy":"fail"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --async-scheduling \
  --max-model-len 1048576 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --port 18320 \
  --gpu-memory-utilization 0.83 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"enable_kvpp":true,"weight_nz_mode":1,"scheduler_config":{"recompute_scheduler_enable":true}}'
