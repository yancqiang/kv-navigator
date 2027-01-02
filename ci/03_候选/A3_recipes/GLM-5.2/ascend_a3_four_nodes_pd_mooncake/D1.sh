source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_four_nodes_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_four_nodes_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-d1" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=d1 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e ASCEND_TRANSFER_TIMEOUT=10000 \
  -e VLLM_HOST_IP=$DECODE_NODE_2 \
  -e HCCL_IF_IP=$DECODE_NODE_2 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e LD_LIBRARY_PATH=$ASCEND_LIBRARY_PATH \
  -e HCCL_BUFFSIZE=1024 \
  -e TASK_QUEUE_ENABLE=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=0 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e LOCAL_WORLD_SIZE=16 \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG=$ASCEND_COMM_CONFIG \
  -e ASCEND_LOCAL_COMM_RES=$ASCEND_LOCAL_CONFIG \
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
  quay.io/ascend/vllm-ascend:v0.30.0-a3-openeuler \
  vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","engine_id":"2","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":16,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":1,"dcp_size":1},"decode":{"dp_size":16,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1},"use_ascend_direct":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 8 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --port 8000 \
  --data-parallel-rpc-port 16600 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --max-model-len 200000 \
  --max-num-batched-tokens 256 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"multistream_overlap_shared_expert":true}' \
  --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
