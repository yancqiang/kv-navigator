source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_w4a8_4node_mixed_memcache}"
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
  --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e NCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$NODE_IP \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e MMC_LOCAL_CONFIG_PATH="$POOL_CFG_DIR/mmc-local.conf" \
  -e LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  -e PYTHONHASHSEED="0" \
  -e VLLM_USE_MODELSCOPE="False" \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a3 \
  vllm serve "${MODEL_PATH}" \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}' \
  --quantization ascend \
  --enable-prefix-caching \
  --enable-expert-parallel \
  --max-num-seqs 16 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --mm-processor-cache-gb 0 \
  --additional-config '{"enable_cpu_binding":true, "enable_flashcomm1":true}' \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --allowed-local-media-path / \
  --tensor-parallel-size 16 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-address $HEAD_IP \
  --data-parallel-start-rank 1 \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --trust-remote-code \
  --data-parallel-rpc-port 13399 \
  --max-num-batched-tokens 8192 \
  --speculative-config '{"method":"dspark","model":"Eco-Tech/Kimi-K3-DSpark-MLA-NPU","num_speculative_tokens":7,"draft_tensor_parallel_size":16,"draft_sample_method":"greedy","enforce_eager":true}' \
  --tokenizer-mode kimi_k3 \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --headless
