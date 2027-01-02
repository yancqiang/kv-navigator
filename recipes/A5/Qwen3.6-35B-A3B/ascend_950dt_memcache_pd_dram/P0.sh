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
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export IP_ADDRESS="${HOST_PD0}"
export HCCL_IF_IP="${HOST_PD0}"
export NETWORK_CARD_NAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_BUFFSIZE=1024
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=120
export VLLM_HOST_IP="${HOST_PD0}"
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0
exec vllm serve Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8 \
  --distributed-executor-backend mp \
  --data-parallel-size 1 \
  --served-model-name qwen3.6 \
  --quantization ascend \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.90 \
  --safetensors-load-strategy lazy \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"55440","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":1},"decode":{"dp_size":1,"tp_size":1,"pp_size":1},"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_buffer_device":"npu","kv_role":"kv_producer","kv_port":"55440","engine_id":"4","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":true,"layerwise_prefetch_layers":3}}]},"engine_id":"4"}' \
  --port 30060 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --host "${HOST_PD0}" \
  --seed 1024 \
  --trust-remote-code \
  --data-parallel-size-local 1 \
  --max-model-len 262144 \
  --max-num-batched-tokens 65535 \
  --compilation-config '{"mode":3,"cudagraph_mode":"PIECEWISE"}' \
  --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
