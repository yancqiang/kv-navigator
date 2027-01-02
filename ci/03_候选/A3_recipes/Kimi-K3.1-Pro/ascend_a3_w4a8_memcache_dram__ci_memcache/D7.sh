source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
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
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D7}"
export VLLM_HOST_IP="${HOST_D7}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_memcache_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/14_pool-config.sh）" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 112 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
