source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_two_nodes_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
docker run -d --name "${OWNER}-${CASE_ID}-node1" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=node1 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 -v /mnt/weight:/mnt/weight:ro -v /mnt/weight2:/mnt/weight2:ro --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e NCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$LOCAL_IP \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_TRANSFER_TIMEOUT=600 \
  -e HCCL_EXEC_TIMEOUT=3600 \
  -e HCCL_CONNECT_TIMEOUT=3600 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e HCCL_BUFFSIZE=400 \
  -e VLLM_ASCEND_ENABLE_MLAPO=1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MMC_LOCAL_CONFIG_PATH="$POOL_CFG_DIR/mmc-local.conf" \
  -e LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  -e PYTHONHASHSEED="0" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.30.0-a3-openeuler \
  vllm serve "${MODEL_PATH}" \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}' \
  --host 0.0.0.0 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enable-expert-parallel \
  --data-parallel-size 8 \
  --data-parallel-address $HEAD_IP \
  --data-parallel-start-rank 4 \
  --port 8000 \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12980 \
  --max-num-seqs 6 \
  --max-model-len 202752 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_dsa_cp":true,"scheduler_config":{"enable_balance_scheduling":true},"enable_fused_mc2":1,"enable_flashcomm1":true}' \
  --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
  --tensor-parallel-size 4 \
  --data-parallel-size-local 4 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --headless
