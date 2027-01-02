source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8c8_memcache_1m_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_w8a8c8_memcache_1m_dram__ci_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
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
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=0
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 8 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=1
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8001 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 9 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=2
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8002 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 10 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=3
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8003 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 11 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=4
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8004 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 12 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=5
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8005 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 13 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=6
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8006 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 14 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\''' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.3"}'\''
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=7
exec vllm serve "${MODEL_PATH}" \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '\''{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":14336}}'\'' \
  --enable-prefix-caching \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY"}'\'' \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_module_path":"vllm_ascend.hisparse.connector","kv_connector_extra_config":{"host_pool_gib":56}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":29200,"kv_connector_extra_config":{"use_layerwise":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pcp_size":8,"pp_layer_partition":"42,36"},"decode":{"dp_size":16,"tp_size":1,"dcp_size":1},"transfer_backend":"memfabric"}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"engine_id":"3"}'\'' \
  --port 8007 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 15 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '\''{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'\'' \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --block-size 128 \
  --max-model-len 1048576 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 \
  --additional-config '\''{"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'\'''
