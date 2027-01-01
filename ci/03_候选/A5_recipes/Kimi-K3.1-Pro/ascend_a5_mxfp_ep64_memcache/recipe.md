# moonshotai/Kimi-K3.1-Pro — vLLM serving recipe

> 2.8T-parameter native multimodal MoE with Kimi Delta Attention, sparse MLA, and a 1M-token context window

Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_mxfp` (MXFP (Ascend)) · features `tool_calling`, `reasoning`, `spec_decoding` · PD router `ascend` · preset `ascend_a5_mxfp_ep64`

- Interactive page: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro?hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_ep64
- This configuration as JSON: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.json?hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_ep64

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_950dt`
- `variant`: `default`, `nvfp4`, `ascend_w4a8`, `ascend_mxfp`
- `strategy`: `single_node_tp`, `single_node_tep`, `multi_node_tp`, `multi_node_tep`, `multi_node_dep`, `multi_node_tp_pp`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding` (default: `tool_calling`, `reasoning`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.
- `prefill_mode`, `decode_mode`: `tp`, `tep`, `dep`.
- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node.
- `pd_router`: `vllm`, `dynamo`, `smg`, `ascend`. Hardware and pool compatibility applies.
- `pd_connector`: `nixl`, `mooncake`, `mooncake_ascend`, `moriio`. Select independently of the router; catalog hardware/router compatibility still applies.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `mi355x_agentx_pd` — AgentX MoRI P/D (mi355x · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=mi355x&strategy=pd_cluster&preset=mi355x_agentx_pd`
  - `mi355x_agentx` — AgentX TP8 (mi355x · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=mi355x&strategy=single_node_tp&preset=mi355x_agentx`
  - `b300_agentx` — AgentX TP8 + DCP8 (b300 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&strategy=single_node_tp&preset=b300_agentx`
  - `b300_agentx_mixed_graphs` — AgentX TP8 + DCP8, mixed-step graphs (b300 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&strategy=single_node_tp&preset=b300_agentx_mixed_graphs`
  - `b300_agentx_ep` — AgentX TP8 + DCP8 + EP8 (b300 · TEP · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&strategy=single_node_tep&preset=b300_agentx_ep`
  - `b300_agentx_pd` — AgentX xPyD TP8 + DCP8 (b300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&strategy=pd_cluster&preset=b300_agentx_pd`
  - `v7x_validated` — Validated TEP32 (v7x) (ironwood · Multi-node TEP · Accuracy validation (GSM8K) · opt-in): `hardware=ironwood&strategy=multi_node_tep&nodes=4&preset=v7x_validated`
  - `v7x_dcp8` — Validated TEP32 + DCP8 (v7x) (ironwood · Multi-node TEP · Accuracy validation (GSM8K) · opt-in): `hardware=ironwood&strategy=multi_node_tep&nodes=4&preset=v7x_dcp8`
  - `gb300_agentx_pd` — AgentX 1P5D TP8 + DCP8 (gb300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&strategy=pd_cluster&preset=gb300_agentx_pd`
  - `gb300_agentx_pd_hybrid` — AgentX 1P1D DEP16 prefill, DP4 x TP8 decode (gb300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&variant=nvfp4&strategy=pd_cluster&preset=gb300_agentx_pd_hybrid`
  - `gb300_agentx_pd_dep24` — AgentX 1P1D DP8 prefill, DEP24 decode (gb300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&variant=nvfp4&strategy=pd_cluster&preset=gb300_agentx_pd_dep24`
  - `gb300_agentx_c1` — AgentX TP16 + DCP16, concurrency 1 (gb300 · Multi-node TP · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&strategy=multi_node_tp&nodes=4&preset=gb300_agentx_c1`
  - `gb200_agentx_tp16` — AgentX TP16 + DCP16 (gb200 · Multi-node TP · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&strategy=multi_node_tp&nodes=4&preset=gb200_agentx_tp16`
  - `gb200_agentx_pd_tp16` — AgentX 1P1D TP16 + DCP16 (gb200 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&strategy=pd_cluster&preset=gb200_agentx_pd_tp16`
  - `gb200_agentx_pd_pp2` — AgentX 1P1D, TP8 x PP2 prefill (gb200 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&strategy=pd_cluster&preset=gb200_agentx_pd_pp2`
  - `b200_agentx` — AgentX TP8 x PP2 + DCP8 (b200 · TP+PP · Agentic (InferenceX AgentX) · opt-in): `hardware=b200&strategy=multi_node_tp_pp&nodes=2&preset=b200_agentx`
  - `ascend_a5_mxfp_ep64` — MXFP PP4/PCP8 + DP64/EP64 (local TP8) (ascend_950dt · PD · default): `hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_ep64`
  - `ascend_a3_w4a8_8p8d` — W4A8 8P+8D · 2 × PP4/PCP16 + DP128 (ascend_910c · PD · default): `hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_w4a8_8p8d`
  - `ascend_a5_mxfp_4p4d` — MXFP PP4/PCP8 + DP4 (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_4p4d`
  - `ascend_a3_w4a8_memcache` — A3 W4A8 8P+8D · 1M with MemCache (start Prefill group 2 manually) (ascend_910c · PD · opt-in): `hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_w4a8_memcache`
  - `ascend_a5_mxfp_memcache` — 950DT MXFP 4P4D · 1M with MemCache (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_memcache`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Docker build: vLLM 0.34.0.

Docker image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

DP=1 · PP=4 · PCP=8 · TP=1 · 4 node(s) per replica.

#### $PREFILL_NODE_1 (node rank 0)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$PREFILL_NODE_1
export VLLM_HOST_IP=$PREFILL_NODE_1
export HCCL_BUFFSIZE=2000
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$PREFILL_NODE_1 \
  -e VLLM_HOST_IP=$PREFILL_NODE_1 \
  -e HCCL_BUFFSIZE=2000 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $PREFILL_NODE_2 (node rank 1)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$PREFILL_NODE_2
export VLLM_HOST_IP=$PREFILL_NODE_2
export HCCL_BUFFSIZE=2000
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$PREFILL_NODE_2 \
  -e VLLM_HOST_IP=$PREFILL_NODE_2 \
  -e HCCL_BUFFSIZE=2000 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $PREFILL_NODE_3 (node rank 2)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$PREFILL_NODE_3
export VLLM_HOST_IP=$PREFILL_NODE_3
export HCCL_BUFFSIZE=2000
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$PREFILL_NODE_3 \
  -e VLLM_HOST_IP=$PREFILL_NODE_3 \
  -e HCCL_BUFFSIZE=2000 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $PREFILL_NODE_4 (node rank 3)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$PREFILL_NODE_4
export VLLM_HOST_IP=$PREFILL_NODE_4
export HCCL_BUFFSIZE=2000
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$PREFILL_NODE_4 \
  -e VLLM_HOST_IP=$PREFILL_NODE_4 \
  -e HCCL_BUFFSIZE=2000 \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":4,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":false}' \
  --port 8000 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

TP 1 · PCP 1 · DP 64 (8 local ranks per node).

#### $DECODE_NODE_1 (node rank 0)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_1
export VLLM_HOST_IP=$DECODE_NODE_1
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_1 \
  -e VLLM_HOST_IP=$DECODE_NODE_1 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_2 (node rank 1)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_2
export VLLM_HOST_IP=$DECODE_NODE_2
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_2 \
  -e VLLM_HOST_IP=$DECODE_NODE_2 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_3 (node rank 2)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_3
export VLLM_HOST_IP=$DECODE_NODE_3
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 16 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_3 \
  -e VLLM_HOST_IP=$DECODE_NODE_3 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 16 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_4 (node rank 3)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_4
export VLLM_HOST_IP=$DECODE_NODE_4
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 24 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_4 \
  -e VLLM_HOST_IP=$DECODE_NODE_4 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 24 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_5 (node rank 4)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_5
export VLLM_HOST_IP=$DECODE_NODE_5
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 32 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_5 \
  -e VLLM_HOST_IP=$DECODE_NODE_5 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 32 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_6 (node rank 5)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_6
export VLLM_HOST_IP=$DECODE_NODE_6
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 40 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_6 \
  -e VLLM_HOST_IP=$DECODE_NODE_6 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 40 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_7 (node rank 6)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_7
export VLLM_HOST_IP=$DECODE_NODE_7
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 48 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_7 \
  -e VLLM_HOST_IP=$DECODE_NODE_7 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 48 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

#### $DECODE_NODE_8 (node rank 7)

```bash
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export ASCEND_LOCAL_COMM_RES
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$DECODE_NODE_8
export VLLM_HOST_IP=$DECODE_NODE_8
export HCCL_BUFFSIZE=512
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 56 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=SD \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e ASCEND_LOCAL_COMM_RES \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e HCCL_EXEC_TIMEOUT=2040 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e HCCL_IF_IP=$DECODE_NODE_8 \
  -e VLLM_HOST_IP=$DECODE_NODE_8 \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --data-parallel-size 64 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 56 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-multi-port-external-lb \
  --host 0.0.0.0 \
  --served-model-name kimi-k3.1-pro \
  --allowed-local-media-path / \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --block-size 1536 \
  --cp-kv-cache-interleave-size 1536 \
  --port 18564 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --data-parallel-rpc-port 22564 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 18572 \
  --decode-context-parallel-size 1 \
  --safetensors-load-strategy lazy \
  --max-num-seqs 9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 128 \
  --gpu-memory-utilization 0.93 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":40}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"dcp_size":8},"decode":{"dp_size":64,"pp_size":1,"tp_size":1,"pcp_size":1,"dcp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}]}}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":8,"gproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":8,"mlp_tensor_parallel_size":8,"embedding_tensor_parallel_size":8,"lmhead_tensor_parallel_size":8,"shared_expert_tensor_parallel_size":8},"enable_mlapo":true,"enable_shared_expert_dp":false,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto","draft_tensor_parallel_size":1}'
```

### Ascend Router

```bash
export ROUTER_PORT="${ROUTER_PORT:-30000}"
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 8000 --decoder-hosts $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_5 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_6 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_7 $DECODE_NODE_8 $DECODE_NODE_8 $DECODE_NODE_8 $DECODE_NODE_8 $DECODE_NODE_8 $DECODE_NODE_8 $DECODE_NODE_8 $DECODE_NODE_8 --decoder-ports 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571 18564 18565 18566 18567 18568 18569 18570 18571
```

## Tuned preset: MXFP PP4/PCP8 + DP64/EP64 (local TP8)

Twelve hosts with eight NPUs per host: four PP4/PCP8 Prefill hosts and eight DP64/TP1/EP64 Decode hosts. Seven Decode components use local TP8. Each Decode rank supports up to nine sequences with a 1048576-token context limit and a 4 GiB CPU offload budget.

- Key: `ascend_a5_mxfp_ep64` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_950dt` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_mxfp`
- Source: [950DT high-throughput PD deployment (four Prefill and eight Decode hosts)](https://github.com/vllm-project/vllm-ascend/blob/bc2b242f9b2630e3cee7ff5ccf20185de5148785/docs/source/tutorials/models/Kimi-K3.1-Pro.md#L2299-L2649) (lane `kimi-k31-pro-a5-pp4-pcp8-dp64-ep64-local-tp8`)
- Builder choices it implies (already in the command above): `frontend=python`, `pd_router=ascend`, `pd_connector=mooncake_ascend`, `kv_offload=off`, `tool_calling` on, `reasoning` on, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro/presets/ascend_a5_mxfp_ep64.json

### Runbook

Use four Prefill hosts and eight Decode hosts, each with eight NPUs
(12 hosts and 96 NPUs total). Prefill uses TP1 / DP1 / PP4 / PCP8 / DCP8,
layer partition 24,24,24,21, BLHNC layout and up to 12288 batched tokens.

Set PREFILL_NODE_1 through PREFILL_NODE_4 and DECODE_NODE_1 through
DECODE_NODE_8 to the data-network IPs, and IFACE_NAME to the network
interface. Start P0 first; P1-P3 are headless and share P0:29501.
P0 serves port 8000. Use the ModelScope target and
the [DSpark sliding-window draft](https://www.modelscope.cn/models/Inferact/Kimi-K3.1-Pro-DSpark) on every host.

Decode uses DP64 / TP1 / EP64 / DCP1 / PCP1 / PP1. Each host runs eight
local DP ranks with external multi-port load balancing. Start D0 first,
then the other Decode hosts. Global start ranks are 0,8,16,24,32,40,48,56.
All Decode hosts use D0:22564 as the DP coordinator. NPU IDs 0-7 map
to HTTP ports 18564-18571; port 18572 is supervisor health only.
Select Ascend Router for this preset. It registers P0:8000 and all
64 Decode rank endpoints on ports 18564-18571. The vLLM Router
option generates a different endpoint list. Set `ROUTER_HOST` to the
router host's IP reachable by clients and `ROUTER_PORT` to `30000`.
Start the router once all 64 rank endpoints are ready.

The seven fine-grained TP sizes (qkv_iproj, gproj, oproj, mlp,
embedding, lmhead, shared_expert) are all 8. These split work over
the local DP group; the global tensor-parallel size remains 1.
Decode uses the HND layout, `--gpu-memory-utilization 0.93`,
FULL_DECODE_ONLY with one warmup, MLAPO, shared-expert overlap,
and the recompute scheduler.
The DSpark draft uses TP1 and three speculative tokens.

MooncakeConnectorV2 transfers the actual Prefill KV. Decode composes
it with PreemptOffloadConnector so fine-grained TP requests can retain
KV on preemption. The CPU offload budget is 4 GiB per rank or 32 GiB
per eight-rank Decode host. Allow additional RAM for the processes.
Check the offload allocation in the Decode startup logs. The container's
`--shm-size=1g` limit applies separately to shared memory.
The runtime must support fine-grained TP and multi-port external DP.

Set `ASCEND_LOCAL_COMM_RES` to `{"version":"1.3"}` before launching
each worker. Decode uses a 1536-token interleave, a maximum graph
capture size of 40, nine sequences and 128 batched tokens per rank.
The 1M limit counts both input and output tokens.

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

Kimi-K3.1 keeps the Kimi-K3 layout (Kimi Delta Attention, 896 routed experts with 16 active
per token, a latent MoE projection and a vision encoder) and adds sparse
attention (DSA, top-2048 indexer) to 24 of its MLA layers. The checkpoint ships MXFP4
routed-expert weights; everything else is BF16.

The baseline is the simplest working setup on NVIDIA: one tensor-parallel group of 8 GPUs,
either two GB300 trays or one B300 node. Throughput was not tuned. On B300 it sets
`--max-num-seqs 128`, since the KV cache can't hold the default 1,024 sequences, and turns
FlashInfer autotuning off, which would otherwise add about two hours to startup.

VR200 (preview) takes the same TP8 layout on two trays, in the `vllm/vllm-openai:kimi-k31-cu134`
image (CUDA 13.4). It uses the Blackwell flags and hasn't been tuned or verified on Rubin.

On one B300 node, three AgentX presets follow InferenceX's B300 vLLM AgentX lane
(SemiAnalysisAI/InferenceX#4871), all with TP8 + DCP8 attention, the K3.1 DSpark draft, the
low-latency decode backend and host KV offload:
[AgentX TP8 + DCP8](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=b300&strategy=single_node_tp&preset=b300_agentx) at concurrency 1 and 6,
[concurrency 12 and 24](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=b300&strategy=single_node_tp&preset=b300_agentx_mixed_graphs) with CUDA graphs for prefill and mixed steps, and,
with routed experts EP8 on MegaMoE, [AgentX TP8 + DCP8 + EP8](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=b300&strategy=single_node_tep&preset=b300_agentx_ep) at concurrency 48 and 64.

On MI355X, one node takes the same TP8 layout with the AMD profile's AITER environment, in the
`vllm/vllm-openai-rocm:kimi-k31-020490a` image. The [AgentX TP8](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=mi355x&strategy=single_node_tp&preset=mi355x_agentx) preset
follows InferenceX's MI355X vLLM AgentX lane (SemiAnalysisAI/InferenceX#5196) with one point per
concurrency, all with the K3.1 DSpark draft: plain TP8 with GPU KV and the low-latency decode
backend at concurrency 1, DCP8 with GPU KV and the low-latency decode backend at 4, and DCP8
with host KV offload from 16 to 48. It needs the image the preset pins.

On MI325X (gfx942), one 8-GPU node runs TP8 with DCP8 from
`amdsiloai/vllm:vllm-openai-rocm-kimi-k31-gfx942`, with the routed experts requantized online
to groupwise INT4 and the KV cache in `fp8_ds_mla`.

- **Accuracy.** INT6 quick all-reduce is lossy and may lower accuracy slightly. In our runs
  it matched BF16 all-reduce on GSM8K (0.977) and on passkey retrieval up to 120k. Set
  `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE` for BF16 all-reduce.
- **Performance.** About 240 output tok/s at 2k input and concurrency 8. INT6 cuts time to
  first token by about 5% on long prompts, and DCP8 grows the KV cache from 1.5M to 8.3M
  tokens for a few percent of decode speed.

On Zhenwu PPUs, the default MXFP4 checkpoint runs without speculative decoding on
two 16-PPU 810E nodes with TP32 / EP32, or four 8-PPU M890 nodes with TP8 / DP4 / EP32.
On 810E, `ppu_deep_gemm_w4a16` loads the checkpoint with a W4A16 compute path.
Use the PPU image specified for each hardware configuration.

On TPU, the model is served by [vLLM torch-TPU](https://github.com/vllm-project/vllm-torchtpu),
text-only: the vision tower is not loaded. The validated layout is TP32 with expert
parallelism on a 2x2x4 TPU v7x slice (16 chips, 32 devices, on 4 hosts). See [TPU serving](#tpu-serving).

### Tensor + expert parallelism

On one B300 node, the **Tensor + Expert Parallel** strategy keeps attention at TP8 and runs
the routed experts with expert parallelism on the MegaMoE kernel. It has the lowest
long-prompt time to first token of the single-node layouts: a single 340K-token prompt
prefills in about 10 s, against about 15 s at plain TP8 (8x B300, one request at a time,
pre-release checkpoint).

### Long context: decode context parallelism

The **Decode Context Parallelism** row shards the MLA latent and indexer-key caches across
the 8 GPUs of the TP group instead of replicating them, so DCP8 holds about 7x the KV cache
tokens of TP8 (about 18.5M vs 2.6M tokens with FP8 KV on 8x B300). Prefill is as fast as
at TP8. Decode steps are 7–25% slower than TP8 at the same batch, so use DCP when KV
capacity is the limit: very long contexts or many long-lived agentic sessions.

### Low-latency decode

The **Low-latency decode** feature switches decode steps to a fused CuTe DSL path tuned for
small batches; prefill and mixed steps still run the default path. On 8x B300 at TP8 it cuts
the decode step by 1.6–1.7x at batch 1 and 1.2–1.3x at batch 32–64. Under DCP8 it brings decode
to within 6% of TP8. It requires the V2 model runner and FULL decode CUDA graphs (the
defaults), and TP8 or TP8 + DCP8. The feature toggle is offered only without expert
parallelism; the B300 AgentX preset with routed experts EP8 on MegaMoE
([concurrency 48 and 64](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=b300&strategy=single_node_tep&preset=b300_agentx_ep)) sets
the same `decode_backend` in its own args.

On MI355X the same switch selects fused FlyDSL decode kernels. They cover only pure decode
steps of up to 16 rows, so among other checks they also need speculative decoding,
`--max-num-seqs` 1, 2, 4 or 8 with `--max-num-seqs` × (1 + draft tokens) ≤ 16, BF16 KDA
projections, an FP32 KDA recurrent state (`--mamba-ssm-cache-dtype float32`) and no KV
offload. Without DCP they serve only 3 or 7 draft tokens at `--max-num-seqs` 1 or 2, so the
MI355X default of 5 draft tokens needs DCP8. The concurrency-1 (no DCP) and 4 (DCP8) points
of the [AgentX TP8 preset](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=mi355x&strategy=single_node_tp&preset=mi355x_agentx) show working setups, on the image it pins;
current vLLM main does not yet run K3.1 on this path without DCP. Its points from
concurrency 16 do not qualify, so leave the feature off there.

### NVFP4 KV cache

The **NVFP4 KV cache** feature stores the MLA latent in NVFP4 (352 bytes per token per layer
instead of 576) and holds about 1.5x the KV cache tokens of FP8. The indexer keys stay FP8,
so the top-2048 token selection is unchanged. GSM8K matched FP8 on 8x GB300 (96.1% vs 96.2%);
long-context accuracy has not been measured yet.

### TPU serving

TPU serving runs through [vLLM torch-TPU](https://github.com/vllm-project/vllm-torchtpu) and
is text-only: the vision tower is not loaded. K3.1 support is under review as
[vllm-torchtpu#2775](https://github.com/vllm-project/vllm-torchtpu/pull/2775); until it merges,
the Install tab on TPU builds from the `kimi-k31pro` staging branch (Python 3.12, uv). No
published image or wheel carries it yet.

The generated command uses vllm-torchtpu's default multiprocessing multi-host backend: run the
head command on the slice's first host and the worker commands on the remaining hosts (the
builder renders both). The **Multi-Node TEP** strategy at 4 nodes matches the validated flags of
[vllm-torchtpu#2775](https://github.com/vllm-project/vllm-torchtpu/pull/2775) with two
differences: #2775 ran one driver over a Ray cluster (`TPU_MULTIHOST_BACKEND=ray`), and its
GSM8K validation used the completions API, so the default-on chat and tool-call parsers were not
exercised on TPU. Validated on a 2x2x4 TPU v7x slice with an FP8 latent KV cache, the unified
block pool and prefix caching: the complete GSM8K split scored 97.50% (TP32) and 97.42%
(TP32 + DCP8), prefix-cache hits returned identical tokens and logprobs, and the BEAM-1M
long-context benchmark matched the GPU reference. The run-specific sizing of that validation
(10K context, 16 sequences, compile sizes) is not the TPU default — it lives in the two
**Validated** presets: [TEP32](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=ironwood&strategy=multi_node_tep&nodes=4&preset=v7x_validated) and
[TEP32 + DCP8](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=ironwood&strategy=multi_node_tep&nodes=4&preset=v7x_dcp8) for KV-capacity-bound workloads.

**Spec decoding is gated off on TPU for now**: DSpark with `--async-scheduling` (always on in
this configuration) needs [vllm-torchtpu#2770](https://github.com/vllm-project/vllm-torchtpu/pull/2770),
still open. #2775 validated DSpark with 7 draft tokens once that fix is in.

### Prefill/decode disaggregation

The **Prefill/Decode Disaggregation** strategy runs one TP8 prefill pool (with expert
parallelism) and one DEP16 decode pool (TP1 x DP16 with expert parallelism), and decode
pulls each request's KV from prefill over NIXL. Every PD worker sets
`VLLM_SSM_CONV_STATE_LAYOUT=DS`: NIXL transfers the Kimi Delta Attention conv state in three
reads, which needs that layout, and the NIXL connector refuses to start without it.


### AMD MI355X: MoRI prefill/decode deployment

Select the [AgentX MoRI P/D preset](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md?hardware=mi355x&strategy=pd_cluster&preset=mi355x_agentx_pd) for the five InferenceX points.
Its runbook covers independent worker replicas, router policies and distributed UMBP startup.

### KV cache offloading

The **Simple** option on the KV Offload row adds `SimpleCPUOffloadConnector`, a host-DRAM
prefix tier for each GPU. Under Prefill/Decode Disaggregation it is added to the prefill pool
only, next to NIXL in a MultiConnector; decode keeps plain NIXL. The tier pins
`cpu_bytes_to_use_per_rank` of host memory for every GPU, so size it from the host DRAM that
is free after the engines are up. The tested GB300 prefill workers used 128 GiB per GPU
(512 GiB per tray).

### Strict tool calls

Without a grammar, K3.1 sometimes calls a tool with empty or placeholder arguments. The opt-in
**Strict tool calls** feature adds `--tool-strict-level parameter`, which constrains every
tool call to a declared tool and to that tool's declared argument names and types, as if each
tool had set `strict: true`. On the
[Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) Tool Call benchmark
(70 samples x 5 epochs, 8x MI355X, single-node TP8, Python frontend) K3.1 Pro scored 0.786
without the flag and 0.980 with it. The Rust frontend builds its own grammar and was not
measured. The limits are those in the
[Kimi-K3 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3)'s Tool calling note: a tool
schema the grammar cannot compile fails the whole request, and arguments still need
validating on the client. The feature is not offered for prefill/decode disaggregation:
Dynamo workers do not accept the flag and constrain tool calls through their own
`--dyn-enable-structural-tag`, which the AgentX PD presets set.

### Client usage

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moonshotai/Kimi-K3.1-Pro",
    "messages": [{"role": "user", "content": "Explain sparse attention in two sentences."}]
  }'
```

The model card reports its results at `temperature = 1.0` and `top-p = 0.95`, but the
checkpoint's `generation_config.json` sets no sampling defaults, so the command passes them
as server defaults with `--override-generation-config`. They apply only to the parameters a
request omits; a value sent by the client still wins. Without the flag vLLM serves such a
request at `top_p = 1.0`: on DeepSWE (113 tasks, 8x MI355X, one run each) a coding agent that
sends neither parameter resolved 75 tasks at that fallback and 88 with `temperature = 1.0`
and `top_p = 0.95` set in the agent.

### References

- [Model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- [Kimi-K3 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3)

#### Kimi K3.1 Pro on Ascend

Use the [platform-specific RC1 image](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Kimi-K3.1-Pro.html#41-docker-image-installation)
on every host. The [Ascend tutorial](https://github.com/vllm-project/vllm-ascend/blob/bc2b242f9b2630e3cee7ff5ccf20185de5148785/docs/source/tutorials/models/Kimi-K3.1-Pro.md#L29-L62)
covers [A3 W4A8](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8)
and [950DT W4A8 MXFP](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp).
Use the [DSpark sliding-window draft](https://www.modelscope.cn/models/Inferact/Kimi-K3.1-Pro-DSpark) on both platforms.
The direct commands resolve both checkpoints through ModelScope. To use
local copies, mount them at identical paths on every node and update both
the serve path and the draft `model` in `--speculative-config`.
On 950DT, run `export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` in the
shell launching each worker, including before `docker run`.
The A3 and 950DT examples allow local media under `/`. Before exposing the API,
remove `--allowed-local-media-path /` or restrict it to a trusted directory.

The direct presets default to 1M tokens. A3 uses 8P+8D and 950DT uses 4P+4D.
The Basic point uses 204800 tokens on A3 and 140000 on 950DT. On A3,
reserve 64 GiB per Decode host for CPU KV offload. The separate
[high-throughput 950DT preset](https://github.com/vllm-project/vllm-ascend/blob/bc2b242f9b2630e3cee7ff5ccf20185de5148785/docs/source/tutorials/models/Kimi-K3.1-Pro.md#L2299-L2649)
uses eight Decode hosts. Budget 32 GiB of CPU offload memory per Decode
host in addition to process and OS memory. Both platforms use
the tutorial's `--shm-size=1g`. Before starting A3 Decode containers, check the
[Docker shared memory requirements](https://github.com/vllm-project/vllm-ascend/blob/58b2f721ab94220f3fd800d4720cf1ca0994113a/docs/source/user_guide/feature_guide/preempt_offload_connector.md#docker-shared-memory)
for `PreemptOffloadConnector`. Increase `--shm-size` if 1g is insufficient.
Too little shared memory can prevent the service from starting.

The direct proxy relies on the RC1 default
of one worker. When running the proxy from a source checkout, append
`--workers 1` to the direct proxy command to match the tutorial.
The pooled proxy sets `--workers 1` explicitly.

##### MemCache presets

Choose the dedicated 1M MemCache preset on A3 or 950DT. Prepare
the MF libraries and source `runtime_env.sh` in each pool client shell
following [section 5.3](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Kimi-K3.1-Pro.html#53-pooled-pd).
Check [KV pool prerequisites](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/user_guide/feature_guide/kv_cache_pool_ascend_store.html)
and either reuse a healthy pool or prepare fresh files.

- On A3, reserve a separate host for the proxy and new MetaService.
  Each engine host runs one 1 GiB provider over `device_sdma`, giving
  16 GiB total. Use the zero-capacity client file on both P and D.
- On 950DT, a new MetaService runs on P0. Only Prefill uses
  `device_urma`. The `1GB` DRAM setting applies per LocalService instance.
  Check actual registrations before estimating total capacity.
  Decode uses only MooncakeConnectorV2 for live KV transfer.
- Start each Prefill master, its three headless peers, D0, the other Decode ranks and
  the proxy in order. Repeat a long prefix and verify the lookup, load
  and save logs as well as the model response.
