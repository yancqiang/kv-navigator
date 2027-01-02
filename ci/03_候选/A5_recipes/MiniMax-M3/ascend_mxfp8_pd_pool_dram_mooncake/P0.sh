source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_mxfp8_pd_pool_dram_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_mxfp8_pd_pool_dram_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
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
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE ASCEND_GLOBAL_RESOURCE_CONFIG
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=256
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=AIV
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export ASCEND_LOCAL_COMM_RES_PATH=/etc/hixlep/
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:/usr/local/Ascend/ascend-toolkit/latest/lib64"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_IF_IP="${HOST_P}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve "${MODEL_PATH}" \
  --block-size 128 \
  --dtype bfloat16 \
  --quantization mxfp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 133000 \
  --safetensors-load-strategy prefetch \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.92 \
  --additional-config '\''{"enable_cpu_binding":true,"ascend_compilation_config":{"fuse_qknorm_rope":true,"fuse_norm_quant":true},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"enable_flashcomm1":true}'\'' \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":4,"pp_size":1},"decode":{"dp_size":2,"tp_size":4,"pp_size":1},"use_ascend_direct":true,"ascend_local_comm_res_path":"/etc/hixlep"},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":37000}}]}}'\'' \
  --port 31050 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '\''{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --data-parallel-address "${HOST_P}" \
  --data-parallel-rpc-port 6884 \
  --enforce-eager \
  --max-num-seqs 128 \
  --max-num-batched-tokens 32768' 'set -eu
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE ASCEND_GLOBAL_RESOURCE_CONFIG
export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake.json}"
export HCCL_BUFFSIZE=256
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_OP_EXPANSION_MODE=AIV
export MOONCAKE_CONFIG_PATH
export PYTHONHASHSEED=0
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=1073741824
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=10737418240
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=10737418240
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export ASCEND_LOCAL_COMM_RES_PATH=/etc/hixlep/
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:/usr/local/Ascend/ascend-toolkit/latest/lib64"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HCCL_IF_IP="${HOST_P}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }
exec vllm serve "${MODEL_PATH}" \
  --block-size 128 \
  --dtype bfloat16 \
  --quantization mxfp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 133000 \
  --safetensors-load-strategy prefetch \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.92 \
  --additional-config '\''{"enable_cpu_binding":true,"ascend_compilation_config":{"fuse_qknorm_rope":true,"fuse_norm_quant":true},"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true,"enable_flashcomm1":true}'\'' \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":4,"pp_size":1},"decode":{"dp_size":2,"tp_size":4,"pp_size":1},"use_ascend_direct":true,"ascend_local_comm_res_path":"/etc/hixlep"},"kv_buffer_device":"npu"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":37001}}]}}'\'' \
  --port 31051 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --speculative-config '\''{"model":"nv-community/MiniMax-M3-DSpark","method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --served-model-name minimax-m3 \
  --data-parallel-address "${HOST_P}" \
  --data-parallel-rpc-port 6884 \
  --enforce-eager \
  --max-num-seqs 128 \
  --max-num-batched-tokens 32768'
