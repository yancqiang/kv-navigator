source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset ASCEND_GLOBAL_RESOURCE_CONFIG
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-/etc/memcache/mmc-local.conf}"
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES_PATH=/etc/hixlep/
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export LD_LIBRARY_PATH="${PY_LIB}"/memfabric_hybrid/lib:"${PY_LIB}"/memcache_hybrid/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export HCCL_BUFFSIZE=1024
export HCCL_IF_IP="${HOST_D0}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a5_w4a4_pd_pool_dram_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_buffer_device":"npu","kv_role":"kv_consumer","kv_port":25000,"kv_connector_extra_config":{"use_ascend_direct":true,"ascend_local_comm_res_path":"/etc/hixlep","prefill":{"dp_size":1,"tp_size":4,"pp_size":2},"decode":{"dp_size":4,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":37100,"use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]}}' \
  --port 31060 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 4 \
  --data-parallel-size-local 2 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --trust-remote-code \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --tool-call-parser minimax_m3 \
  --enable-auto-tool-choice \
  --reasoning-parser minimax_m3 \
  --language-model-only \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.92 \
  --distributed-executor-backend mp \
  --kv-cache-dtype fp8 \
  --safetensors-load-strategy prefetch \
  --enable-prefix-caching \
  --data-parallel-rpc-port 6885 \
  --max-num-batched-tokens 8192 \
  --enable-batch-sharded-sampling \
  --seed 1024 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"fuse_qknorm_rope":false},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"enable_flashcomm1":true,"enable_fused_mc2":0}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}' \
  --data-parallel-address "${HOST_D0}" \
  --max-num-seqs 128 \
  --cp-kv-cache-interleave-size 128 \
  --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_decode_cp":true}'
