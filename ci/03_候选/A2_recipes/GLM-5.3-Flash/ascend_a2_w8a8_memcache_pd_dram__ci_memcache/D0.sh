source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w8a8_memcache_pd_dram__ci_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
# =====================================================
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
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3000
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHON_LIB_DIR}":"${PYTHONPATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60099
export HCCL_NPU_SOCKET_PORT_RANGE=60000-60099
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":2,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":"0"}}]}}'\'' \
  --port 9900 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --async-scheduling \
  --prefix-cache-retention-interval None \
  --data-parallel-rpc-port 12325 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_shared_expert_dp":true,"scheduler_config":{"recompute_scheduler_enable":true},"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3000
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHON_LIB_DIR}":"${PYTHONPATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_HOST_SOCKET_PORT_RANGE=60100-60199
export HCCL_NPU_SOCKET_PORT_RANGE=60100-60199
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":2,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":"0"}}]}}'\'' \
  --port 9901 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --async-scheduling \
  --prefix-cache-retention-interval None \
  --data-parallel-rpc-port 12325 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_shared_expert_dp":true,"scheduler_config":{"recompute_scheduler_enable":true},"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3000
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHON_LIB_DIR}":"${PYTHONPATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_HOST_SOCKET_PORT_RANGE=60200-60299
export HCCL_NPU_SOCKET_PORT_RANGE=60200-60299
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=4,5
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":2,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":"0"}}]}}'\'' \
  --port 9902 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --async-scheduling \
  --prefix-cache-retention-interval None \
  --data-parallel-rpc-port 12325 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_shared_expert_dp":true,"scheduler_config":{"recompute_scheduler_enable":true},"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\''' 'set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3000
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHON_LIB_DIR}":"${PYTHONPATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_HOST_SOCKET_PORT_RANGE=60300-60399
export HCCL_NPU_SOCKET_PORT_RANGE=60300-60399
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=6,7
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1,"pcp_size":8},"decode":{"dp_size":8,"tp_size":2,"pcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":"0"}}]}}'\'' \
  --port 9903 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '\''{"image":7,"video":0}'\'' \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --async-scheduling \
  --prefix-cache-retention-interval None \
  --data-parallel-rpc-port 12325 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --additional-config '\''{"enable_shared_expert_dp":true,"scheduler_config":{"recompute_scheduler_enable":true},"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'\'''
