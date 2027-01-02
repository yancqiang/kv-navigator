source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_c8_pd_pool_dram__4k_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_a3_w4a8_c8_pd_pool_dram__4k_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
# =====================================================
export TP_SOCKET_IFNAME="$IFACE_NAME"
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
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=256
export VLLM_HOST_IP="${HOST_D0}"
export HCCL_IF_IP="${HOST_D0}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
exec vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":25000,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"use_ascend_direct":true,"use_layerwise":false,"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"kv_load_failure_policy":"fail"}'\'' \
  --port 19200 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --reasoning-parser minimax_m3 \
  --limit-mm-per-prompt '\''{"image":8,"video":0}'\'' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'\'' \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-rpc-port 16920 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.94 \
  --eplb-config '\''{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}'\'' \
  --speculative-config '\''{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":false,"kv_cache_dtype":"bfloat16"}'\'' \
  --attention-config '\''{"indexer_decode_cp":true}'\'' \
  --cp-kv-cache-interleave-size 128 \
  --no-enable-batch-sharded-sampling \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":512}'\'' \
  --kv-cache-dtype-skip-layers 0 1 2 57 58 59' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=256
export VLLM_HOST_IP="${HOST_D0}"
export HCCL_IF_IP="${HOST_D0}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
exec vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":25032,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"use_ascend_direct":true,"use_layerwise":false,"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"kv_load_failure_policy":"fail"}'\'' \
  --port 19201 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --reasoning-parser minimax_m3 \
  --limit-mm-per-prompt '\''{"image":8,"video":0}'\'' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'\'' \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-rpc-port 16920 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.94 \
  --eplb-config '\''{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}'\'' \
  --speculative-config '\''{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":false,"kv_cache_dtype":"bfloat16"}'\'' \
  --attention-config '\''{"indexer_decode_cp":true}'\'' \
  --cp-kv-cache-interleave-size 128 \
  --no-enable-batch-sharded-sampling \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":512}'\'' \
  --kv-cache-dtype-skip-layers 0 1 2 57 58 59' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=256
export VLLM_HOST_IP="${HOST_D0}"
export HCCL_IF_IP="${HOST_D0}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11
exec vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":25064,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"use_ascend_direct":true,"use_layerwise":false,"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"kv_load_failure_policy":"fail"}'\'' \
  --port 19202 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --reasoning-parser minimax_m3 \
  --limit-mm-per-prompt '\''{"image":8,"video":0}'\'' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'\'' \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-rpc-port 16920 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.94 \
  --eplb-config '\''{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}'\'' \
  --speculative-config '\''{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":false,"kv_cache_dtype":"bfloat16"}'\'' \
  --attention-config '\''{"indexer_decode_cp":true}'\'' \
  --cp-kv-cache-interleave-size 128 \
  --no-enable-batch-sharded-sampling \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":512}'\'' \
  --kv-cache-dtype-skip-layers 0 1 2 57 58 59' 'set -eu
unset HCCL_INTRA_ROCE_ENABLE
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export HCCL_BUFFSIZE=256
export VLLM_HOST_IP="${HOST_D0}"
export HCCL_IF_IP="${HOST_D0}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export ASCEND_LOCAL_COMM_RES='\''{"version":"1.2"}'\''
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=12,13,14,15
exec vllm serve "${MODEL_PATH}" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '\''{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":25096,"kv_load_failure_policy":"fail","kv_connector_extra_config":{"use_ascend_direct":true,"use_layerwise":false,"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13"},"decode":{"dp_size":8,"tp_size":4,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]},"kv_load_failure_policy":"fail"}'\'' \
  --port 19203 \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --reasoning-parser minimax_m3 \
  --limit-mm-per-prompt '\''{"image":8,"video":0}'\'' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '\''{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3,"finegrained_tp_config":{"lmhead_tensor_parallel_size":4,"embedding_tensor_parallel_size":4}}'\'' \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-rpc-port 16920 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.94 \
  --eplb-config '\''{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true}'\'' \
  --speculative-config '\''{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":false,"kv_cache_dtype":"bfloat16"}'\'' \
  --attention-config '\''{"indexer_decode_cp":true}'\'' \
  --cp-kv-cache-interleave-size 128 \
  --no-enable-batch-sharded-sampling \
  --compilation-config '\''{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":512}'\'' \
  --kv-cache-dtype-skip-layers 0 1 2 57 58 59'
