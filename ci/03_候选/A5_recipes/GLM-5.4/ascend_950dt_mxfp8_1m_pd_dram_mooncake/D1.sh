source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
set -eu
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY VLLM_CACHE_ROOT VLLM_KV_CACHE_LAYOUT HCCL_INTRA_ROCE_ENABLE VLLM_PP_LAYER_PARTITION
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
export PYTHONUNBUFFERED=1
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
export QLI_V2_S1_FP32_QK=1
export GLM54_PD_PAGEABLE_STAGING=1
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export PYTHONHASHSEED=0
export ASCEND_PROCESS_LOG_PATH="${RUN_DIR}"/plog
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export HCCL_ALGO=level0:fullmesh
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_BUFFSIZE=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export TASK_QUEUE_ENABLE=1
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_RUST_FRONTEND=0
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# ===== KV 池（Mooncake standalone）：本机参数，可用同名环境变量覆盖 =====
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_mxfp8_1m_pd_dram_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_mxfp8_1m_pd_dram_mooncake}"
test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }
test -r "$POOL_CFG_DIR/client_D.json" || { echo "缺少 $POOL_CFG_DIR/client_D.json（先跑 steps/01_pool-config.sh）" >&2; exit 1; }
# =====================================================
export MOONCAKE_CONFIG_PATH="$POOL_CFG_DIR/client_D.json"
export MC_STORE_CLUSTER_ID="$POOL_CLUSTER_ID"
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="17179869184"
export MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="2000"
export ASCEND_ENABLE_USE_FABRIC_MEM="1"
export ASCEND_GLOBAL_RESOURCE_CONFIG="{\"comm_resource_config.protocol_desc\":[\"hccs:device\"]}"
export VLLM_USE_MODELSCOPE="False"
exec vllm serve "${MODEL_PATH}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":30800,"kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"host_pool_gib":60,"tp_shared_pool":false}},{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30800,"kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_urma","use_layerwise":true,"prefill":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"1","use_layerwise":false}}]}}' \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 8 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":false,"quantization":"mxfp8"}' \
  --served-model-name glm54 \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --block-size 128 \
  --cp-kv-cache-interleave-size 128 \
  --quantization mxfp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --enable-chunked-prefill \
  --skip-mm-profiling \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --attention-config '{"indexer_kv_dtype":"mxfp8","hisparse_config":{"eager_host_mirror":true}}' \
  --additional-config '{"ascend_fusion_config":{"fusion_ops_two_bank_mla":false,"fusion_ops_catlass_qsfa":true,"fusion_ops_catlass_qsmla_csa":true,"fusion_ops_catlass_qli":true},"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"weight_nz_mode":1,"enable_cpu_binding":"True","ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"recompute_scheduler_enable":"True","multistream_overlap_shared_expert":"True","enable_mlapo":true,"enable_shared_expert_dp":true}'
