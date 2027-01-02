source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset VLLM_DEEP_GEMM_WARMUP VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FASTOKENS=1
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export VLLM_USE_RUST_FRONTEND=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_deepinfer_memcache_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/03_pool-config.sh）" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONHASHSEED="0"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --tokenizer-mode deepseek_v41 \
  --max-model-len 1048576 \
  --block-size 128 \
  --quantization deepseek_v4_fp8 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --trust-remote-code \
  --port 7100 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
  --served-model-name dsv41 \
  --host "${HOST_D}" \
  --data-parallel-rpc-port 12321 \
  --renderer-num-workers 4 \
  --attention-backend FLASHMLA_MEGA_ATTN_DSV41 \
  --linear-backend deep_gemm \
  --sparse-indexer-topk-backend deep_select \
  --prefill-context-parallel-size 1 \
  --data-parallel-address "${HOST_D}" \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 86 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --no-swa-bounded-replay \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
  --kernel-config '{"moe_backend":"deep_gemm_mega_moe_opt","enable_jit_warmup":false}' \
  --additional-config '{"multistream_engram_overlap":false,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":27010},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}'
