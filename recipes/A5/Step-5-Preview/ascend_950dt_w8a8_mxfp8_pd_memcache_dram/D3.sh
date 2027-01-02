set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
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
export VLLM_USE_FASTOKENS=1
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=CCU_MS
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_IP="${NODE_IP}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${PYLIB}"/memfabric_hybrid/lib:"${PYLIB}"/memcache_hybrid/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_IF_BASE_PORT=56000
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D3}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve Eco-Tech/Step-5-Preview-w8a8-mxfp8 \
  --distributed-executor-backend mp \
  --max-model-len 1048576 \
  --served-model-name step \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.9 \
  --allowed-local-media-path / \
  --prefix-cache-retention-interval 2048 \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"48200","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"24,25,25,18"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --port 7778 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 2 \
  --data-parallel-start-rank 6 \
  --headless \
  --enable-expert-parallel \
  --trust-remote-code \
  --speculative-config '{"num_speculative_tokens":3,"method":"mtp"}' \
  --host "${HOST_D3}" \
  --enable-prefix-caching \
  --data-parallel-rpc-port 13389 \
  --max-num-batched-tokens 2048
