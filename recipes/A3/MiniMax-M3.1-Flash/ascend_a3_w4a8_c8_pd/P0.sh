docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  --net=host --shm-size=100g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e PYTHONHASHSEED=0 \
  -e VLLM_PP_LAYER_PARTITION=17,15,15,13 \
  -e VLLM_USE_FASTOKENS=1 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_HOST_IP=$PREFILL_NODE_1 \
  -e HCCL_IF_IP=$PREFILL_NODE_1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.2"}' \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler \
  vllm serve Eco-Tech/MiniMax-M3.1-Flash-w4a8c8 \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":24000,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":4,"pp_size":4,"pp_layer_partition":"17,15,15,13","pcp_size":1,"dcp_size":1},"decode":{"dp_size":8,"tp_size":4,"pp_size":1,"pcp_size":1,"dcp_size":1},"use_ascend_direct":true},"kv_load_failure_policy":"fail","engine_id":"m31flash-p-dp0"}' \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --quantization ascend \
  --host 0.0.0.0 \
  --served-model-name minimax-m3.1-flash \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --enable-request-id-headers \
  --dtype bfloat16 \
  --enable-eplb \
  --seed 1024 \
  --max-model-len 133000 \
  --block-size 128 \
  --kv-cache-dtype int8 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --additional-config '{"eplb_config":{"mode":"dynamic","load_collection_phase":"all"},"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"weight_nz_mode":1,"enable_flashcomm1":true,"enable_fused_mc2":3}' \
  --port 19100 \
  --kv-cache-dtype-skip-layers 0 \
  1 \
  2 \
  57 \
  58 \
  59 \
  --data-parallel-size 1 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 16384 \
  --max-num-scheduled-tokens 16384 \
  --long-prefill-token-threshold 16384 \
  --gpu-memory-utilization 0.86 \
  --enforce-eager \
  --eplb-config '{"num_redundant_experts":4,"window_size":200,"step_interval":200,"use_async":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"rejection_sample_method":"standard","enforce_eager":true,"kv_cache_dtype":"bfloat16"}' \
  --attention-config '{"indexer_decode_cp":false}' \
  --reasoning-parser minimax_m3
