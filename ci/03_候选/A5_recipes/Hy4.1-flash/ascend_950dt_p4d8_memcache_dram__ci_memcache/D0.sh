source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_p4d8_memcache_dram__ci_memcache}"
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
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=47600
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=0
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19200 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=47700
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=1
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19201 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=47800
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=2
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19202 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=47900
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=3
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19203 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=48000
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=4
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19204 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 4 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=48100
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=5
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19205 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 5 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=48200
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=6
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19206 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 6 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\''' 'set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf <<'\''PY'\''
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
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-worker.conf
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MF_CONFIG_STORE_PORT_START=42000
export MF_CONFIG_STORE_PORT_END=43000
export MF_DEVICE_URMA_ENABLE_UBOE=1
export ACL_OP_INIT_MODE=2
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=CCU_MS
export HCCL_USE_NET_LAYER=0
export HCCL_CONNECT_TIMEOUT=180
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_BASE_PORT=48300
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=7
exec vllm serve "${MODEL_PATH}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --quantization ascend \
  --max-model-len 1048576 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --engram-config '\''{"cpu_offload":true,"dp_shared_memory":true}'\'' \
  --served-model-name hy4.1-flash \
  --seed 1024 \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128],"max_decode_cudagraph_capture_tokens":768}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":32100,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":32100,"kv_buffer_device":"npu","kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1},"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}]},"engine_id":"hy41-decode","kv_load_failure_policy":"fail"}'\'' \
  --port 19207 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 7 \
  --enable-expert-parallel \
  --speculative-config '\''{"method":"dfly","num_speculative_tokens":5}'\'' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --api-server-count 1 \
  --host "${HOST_D}" \
  --data-parallel-address 127.0.0.1 \
  --data-parallel-rpc-port 25645 \
  --cudagraph-metrics \
  --additional-config '\''{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}'\'''
