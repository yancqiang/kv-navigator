source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY VLLM_CACHE_ROOT VLLM_KV_CACHE_LAYOUT HCCL_INTRA_ROCE_ENABLE VLLM_PP_LAYER_PARTITION
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
export PYTHONUNBUFFERED=1
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
export QLI_V2_S1_FP32_QK=1
export GLM54_PD_PAGEABLE_STAGING=1
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1024
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
export OMP_NUM_THREADS=1
export ASCEND_PROCESS_LOG_PATH="${RUN_DIR}"/plog
export VLLM_USE_RUST_FRONTEND=0
export HCCL_IF_IP="${HOST_P1}"
export VLLM_HOST_IP="${HOST_P1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_mxfp8_1m_pd_dram_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/mmc-local.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --data-parallel-size 2 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-size-local 1 \
  --data-parallel-start-rank 1 \
  --headless \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":false,"quantization":"mxfp8"}' \
  --served-model-name glm54 \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --block-size 128 \
  --cp-kv-cache-interleave-size 128 \
  --quantization mxfp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --enable-chunked-prefill \
  --skip-mm-profiling \
  --data-parallel-rpc-port 29564 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384 \
  --enforce-eager \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --kv-transfer-config '{"engine_id":"glm54-1m-p1","kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":30100,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":29100,"kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma","use_layerwise":true,"prefill":{"dp_size":2,"pp_size":1,"pcp_size":8,"dcp_size":1,"tp_size":1},"decode":{"dp_size":16,"pp_size":1,"pcp_size":1,"dcp_size":1,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"1550","use_layerwise":true,"layerwise_num_shared_buffers":4,"layerwise_prefetch_layers":3,"layerwise_independent_layers":[0]}}]}}' \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --additional-config '{"ascend_fusion_config":{"fusion_ops_two_bank_mla":false,"fusion_ops_catlass_qsfa":true,"fusion_ops_catlass_qsmla_csa":true,"fusion_ops_catlass_qli":true},"enable_cpu_binding":"True","enable_flashcomm1":true,"enable_fused_mc2":3,"megamoe_backend":"cann","enable_pcp_o_proj_weight_sharding":false,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true}' \
  --attention-config '{"indexer_kv_dtype":"mxfp8"}'
