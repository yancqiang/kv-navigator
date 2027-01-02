source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8_mxfp8_pd_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_w8a8_mxfp8_pd_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_P.json" || { echo "缺少 $POOL_CFG_DIR/client_P.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-p1" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=p1 --log-opt max-size=100m --log-opt max-file=1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /var/log/npu:/usr/slog \
  -v /lib64:/lib64:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --ulimit memlock=-1:-1 \
  --net=host --shm-size=60g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_FASTOKENS=1 \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=CCU_MS \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_IF_IP="$NODE_IP" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_IF_BASE_PORT=55000 \
  -e VLLM_PP_LAYER_PARTITION=24,25,25,18 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_P.json" \
  -e MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184" \
  -e MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000" \
  -e PYTHONHASHSEED="0" \
  -e ASCEND_ENABLE_USE_FABRIC_MEM="1" \
  -e ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve "${MODEL_PATH}" \
  --max-model-len 1048576 \
  --max-num-batched-tokens 16384 \
  --served-model-name step \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.9 \
  --allowed-local-media-path / \
  --prefix-cache-retention-interval 2048 \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"48100","engine_id":"prefill-0","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"48100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"24,25,25,18","pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":4,"pp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --data-parallel-size 1 \
  --data-parallel-size-local 1 \
  --data-parallel-address $PREFILL_NODE_1 \
  --data-parallel-start-rank 0 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --trust-remote-code \
  --port 7778 \
  --host $PREFILL_NODE_2 \
  --master-port 7060 \
  --data-parallel-rpc-port 13388 \
  --enforce-eager \
  --speculative-config '{"num_speculative_tokens":3,"method":"mtp"}'
