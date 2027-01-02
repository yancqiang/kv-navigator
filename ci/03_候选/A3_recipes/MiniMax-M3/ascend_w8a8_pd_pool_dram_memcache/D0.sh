source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（MemCache standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_w8a8_pd_pool_dram_memcache}"
: "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
export MMC_LOCAL_CONFIG_PATH="$POOL_CFG_DIR/mmc-local.conf"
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
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_SERVER_DEV_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export HCCL_IF_IP="${HOST_D0}"
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve "${MODEL_PATH}" \
  --block-size 128 \
  --quantization ascend \
  --max-num-batched-tokens 32768 \
  --max-model-len 133000 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"enable_cpu_binding":true,"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_norm_quant":false},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_fused_mc2":0}'\'' \
  --disable-hybrid-kv-cache-manager \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer","kv_port":"36100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"16,15,15,14"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1},"use_ascend_direct":true},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":37100}}]}}'\'' \
  --port 31260 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '\''{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --seed 1024 \
  --data-parallel-rpc-port 31422 \
  --max-num-seqs 128' 'set -eu
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_SERVER_DEV_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export HCCL_IF_IP="${HOST_D0}"
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve "${MODEL_PATH}" \
  --block-size 128 \
  --quantization ascend \
  --max-num-batched-tokens 32768 \
  --max-model-len 133000 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"enable_cpu_binding":true,"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_norm_quant":false},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_fused_mc2":0}'\'' \
  --disable-hybrid-kv-cache-manager \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer","kv_port":"36100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"16,15,15,14"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1},"use_ascend_direct":true},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":37101}}]}}'\'' \
  --port 31261 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '\''{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --seed 1024 \
  --data-parallel-rpc-port 31422 \
  --max-num-seqs 128' 'set -eu
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_SERVER_DEV_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export HCCL_IF_IP="${HOST_D0}"
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve "${MODEL_PATH}" \
  --block-size 128 \
  --quantization ascend \
  --max-num-batched-tokens 32768 \
  --max-model-len 133000 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"enable_cpu_binding":true,"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_norm_quant":false},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_fused_mc2":0}'\'' \
  --disable-hybrid-kv-cache-manager \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer","kv_port":"36100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"16,15,15,14"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1},"use_ascend_direct":true},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":37102}}]}}'\'' \
  --port 31262 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '\''{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --seed 1024 \
  --data-parallel-rpc-port 31422 \
  --max-num-seqs 128' 'set -eu
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=2048
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_SERVER_DEV_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export HCCL_IF_IP="${HOST_D0}"
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=12,13,14,15
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve "${MODEL_PATH}" \
  --block-size 128 \
  --quantization ascend \
  --max-num-batched-tokens 32768 \
  --max-model-len 133000 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '\''{"image":1,"video":0}'\'' \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"enable_cpu_binding":true,"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_norm_quant":false},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"weight_nz_mode":2,"enable_fused_mc2":0}'\'' \
  --disable-hybrid-kv-cache-manager \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer","kv_port":"36100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"16,15,15,14"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1},"use_ascend_direct":true},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":37103}}]}}'\'' \
  --port 31263 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '\''{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --seed 1024 \
  --data-parallel-rpc-port 31422 \
  --max-num-seqs 128'
