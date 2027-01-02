source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_BUFFSIZE=3072
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_FASTOKENS=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_BUFFSIZE_EP=3072
export VLLM_MOONCAKE_CONNECTOR_TIMEOUT=1800
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NETWORK_CARD_NAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_BUFFER_POOL=0:0
export ACL_OP_INIT_MODE=1
export HCCL_CONNECT_TIMEOUT=120
export HCCL_EXEC_TIMEOUT=204
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export IP_ADDRESS="${HOST_P}"
export HCCL_IF_IP="${HOST_P}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8c8_memcache_pd_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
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
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"55220","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_buffer_device":"npu","kv_role":"kv_producer","kv_port":"55220","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":16},"decode":{"dp_size":8,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":true,"layerwise_prefetch_layers":3}}]},"kv_buffer_device":"npu","engine_id":"0"}' \
  --port 30060 \
  --tensor-parallel-size 16 \
  --pipeline-parallel-size 1 \
  --enable-expert-parallel \
  --mm-encoder-tp-mode data \
  --host "${HOST_P}" \
  --trust-remote-code \
  --gpu-memory-utilization 0.90 \
  --data-parallel-size 1 \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 256 \
  --enable-prefix-caching \
  --prefix-match-unit 64 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE","prefill_cudagraph_capture_token_sizes":[256,512,1024,2048,4096]}' \
  --additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_static_kernel":false},"weight_nz_mode":1,"enable_cpu_binding":true,"enable_fused_mc2":1,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"scheduler_config":{"recompute_scheduler_enable":false}}'
