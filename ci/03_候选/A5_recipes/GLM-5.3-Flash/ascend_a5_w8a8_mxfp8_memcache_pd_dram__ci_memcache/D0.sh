source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a5_w8a8_mxfp8_memcache_pd_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
# =====================================================
export LD_LIBRARY_PATH="$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_MODELSCOPE="False"
python3 -c 'import os, signal, subprocess, sys, time
workers = []
stopping = None
def stop(signum, frame):
    global stopping
    stopping = signum
def notify(sig):
    for worker in workers:
        try:
            os.killpg(worker.pid, sig)
        except ProcessLookupError:
            pass
for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, stop)
try:
    for script in sys.argv[1:]:
        if stopping is not None:
            raise SystemExit(128 + stopping)
        workers.append(subprocess.Popen(["bash", "-c", script], start_new_session=True))
    while True:
        if stopping is not None:
            raise SystemExit(128 + stopping)
        statuses = [worker.poll() for worker in workers]
        for status in statuses:
            if status not in (0, None):
                raise SystemExit(status if status > 0 else 128 - status)
        if all(status == 0 for status in statuses):
            break
        time.sleep(0.1)
finally:
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    notify(stopping or signal.SIGTERM)
    deadline = time.monotonic() + 2
    for worker in workers:
        try:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    notify(signal.SIGKILL)
    for worker in workers:
        worker.wait()' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37100}}]},"engine_id":"1"}'\'' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=1
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37101}}]},"engine_id":"1"}'\'' \
  --port 8001 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=2
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37102}}]},"engine_id":"1"}'\'' \
  --port 8002 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=3
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37103}}]},"engine_id":"1"}'\'' \
  --port 8003 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=4
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37104}}]},"engine_id":"1"}'\'' \
  --port 8004 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 4 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=5
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37105}}]},"engine_id":"1"}'\'' \
  --port 8005 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 5 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=6
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37106}}]},"engine_id":"1"}'\'' \
  --port 8006 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 6 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PYTHONHASHSEED=0
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=7
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30800","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":1,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37107}}]},"engine_id":"1"}'\'' \
  --port 8007 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 7 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --use-replayssm \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5}'\'' \
  --host 0.0.0.0 \
  --data-parallel-rpc-port 12325 \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.95 \
  --data-parallel-address "${HOST_D}" \
  --prefill-context-parallel-size 1 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}, "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\'''
