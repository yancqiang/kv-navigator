source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_P}"
export VLLM_HOST_IP="${HOST_P}"
export HCCL_BUFFSIZE=3072
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a5_w8a8_mxfp8_memcache_pd_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/04_pool-config.sh）" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":true,"lookup_rpc_port":37000}}]},"engine_id":"0"}' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5}' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_P}" \
  --max-num-seqs 32 \
  --max-num-batched-tokens 32768 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2}' \
  --data-parallel-size 1
