source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w8a8c8_memcache_dram__ci_memcache}"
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
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8000 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 8 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8001 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 9 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=4,5
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8002 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 10 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=6,7
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8003 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 11 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=8,9
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8004 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 12 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=10,11
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8005 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 13 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=12,13
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8006 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 14 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\''' 'set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'\''PY'\''
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '\''{key} = false'\'' or its omission (SDK default)")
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_TRANSFER_TIMEOUT=10000
export MC_TRANSFER_TIMEOUT=120
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export LD_LIBRARY_PATH="${MEMFABRIC_LIB_DIR}":"${PYTHON_LIB_DIR}":/usr/local/lib"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=14,15
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '\''{"indexer_kv_dtype":"int8"}'\'' \
  --tokenizer-mode auto \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30200","kv_connector_extra_config":{"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}'\'' \
  --port 8007 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 15 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"mtp","num_speculative_tokens":5,"enforce_eager":false}'\'' \
  --host 0.0.0.0 \
  --served-model-name glm5 \
  --max-model-len 135000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 288 \
  --additional-config '\''{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":3,"enable_shared_expert_dp":true}'\'''
