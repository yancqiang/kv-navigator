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
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export HCCL_IF_IP="${HOST_P1}"
export VLLM_HOST_IP="${HOST_P1}"
export HCCL_BUFFSIZE=800
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a5_mxfp_memcache_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/09_pool-config.sh）" >&2; exit 1; }
# =====================================================
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr "${HOST_P0}" \
  --headless \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}' \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 24576 \
  --gpu-memory-utilization 0.90 \
  --num-gpu-blocks-override 246 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"pp_size":4,"pcp_size":8,"dcp_size":8,"dp_size":1,"tp_size":1},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":8,"dp_size":4,"tp_size":8}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":true}}]}}'
