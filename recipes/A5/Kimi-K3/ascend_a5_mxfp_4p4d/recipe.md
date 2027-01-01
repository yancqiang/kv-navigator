# moonshotai/Kimi-K3 — vLLM serving recipe

> Pre-release 2.8T-parameter native multimodal MoE with Kimi Delta Attention, Gated MLA, Attention Residuals, and a 1M-token context window

Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_mxfp` (MXFP (Ascend)) · features `tool_calling`, `reasoning`, `spec_decoding` · PD router `ascend` · preset `ascend_a5_mxfp_4p4d`

- Interactive page: https://recipes.vllm.ai/moonshotai/Kimi-K3?hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_4p4d
- This configuration as JSON: https://recipes.vllm.ai/moonshotai/Kimi-K3.json?hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_4p4d

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_950dt`
- `variant`: `default`, `nvfp4`, `fp8`, `ascend_w4a8`, `ascend_mxfp`
- `strategy`: `single_node_tp`, `multi_node_tp`, `multi_node_tep`, `multi_node_tp_pp`, `multi_node_dep`, `multi_node_tp_dp`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding`, `text_only`, `strict_tool_calls` (default: `tool_calling`, `reasoning`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.
- `prefill_mode`, `decode_mode`: `tp`, `tep`, `dep`.
- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node.
- `pd_router`: `vllm`, `dynamo`, `smg`, `ascend`. Hardware and pool compatibility applies.
- `pd_connector`: `nixl`, `mooncake`, `mooncake_ascend`, `moriio`. Select independently of the router; catalog hardware/router compatibility still applies.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `gb200_agentx_agg` — AgentX aggregated (gb200 · TP+PP · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&strategy=multi_node_tp_pp&nodes=2&preset=gb200_agentx_agg`
  - `gb200_agentx_pd` — AgentX 1P1D (gb200 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&strategy=pd_cluster&preset=gb200_agentx_pd`
  - `gb300_agentx_pd` — AgentX xPyD (gb300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&strategy=pd_cluster&preset=gb300_agentx_pd`
  - `gb300_agentx_pd_dep16` — AgentX 3P1D DEP16 (gb300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&strategy=pd_cluster&preset=gb300_agentx_pd_dep16`
  - `gb300_low_latency` — Low latency (gb300 · Multi-node TP · Low latency (client concurrency 1-4) · opt-in): `hardware=gb300&strategy=multi_node_tp&nodes=4&preset=gb300_low_latency`
  - `b300_agentx_agg` — AgentX aggregated (Mooncake) (b300 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&strategy=single_node_tp&preset=b300_agentx_agg`
  - `b200_agentx_agg` — AgentX aggregated (Mooncake) (b200 · TP+PP · Agentic (InferenceX AgentX) · opt-in): `hardware=b200&strategy=multi_node_tp_pp&nodes=2&preset=b200_agentx_agg`
  - `mi355x_agentx` — AgentX TP8 (mi355x · TP · Agentic (InferenceX AgentX) · default): `hardware=mi355x&strategy=single_node_tp&preset=mi355x_agentx`
  - `mi355x_agentx_cells` — AgentX cells (mi355x · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=mi355x&strategy=single_node_tp&preset=mi355x_agentx_cells`
  - `ascend_a5_mxfp_4p4d` — 950DT MXFP 4P4D 1M (PP4 Prefill / DP4 Decode) (ascend_950dt · PD · default): `hardware=ascend_950dt&variant=ascend_mxfp&strategy=pd_cluster&preset=ascend_a5_mxfp_4p4d`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Requires vLLM >= 0.29.0.

Docker image: `quay.io/ascend/vllm-ascend:v0.32.0rc1-a5`

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

#### $PREFILL_NODE_1 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$PREFILL_NODE_1
export VLLM_HOST_IP=$PREFILL_NODE_1
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$PREFILL_NODE_1 \
  -e VLLM_HOST_IP=$PREFILL_NODE_1 \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
```

#### $PREFILL_NODE_2 (node rank 1)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$PREFILL_NODE_2
export VLLM_HOST_IP=$PREFILL_NODE_2
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$PREFILL_NODE_2 \
  -e VLLM_HOST_IP=$PREFILL_NODE_2 \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
```

#### $PREFILL_NODE_3 (node rank 2)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$PREFILL_NODE_3
export VLLM_HOST_IP=$PREFILL_NODE_3
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$PREFILL_NODE_3 \
  -e VLLM_HOST_IP=$PREFILL_NODE_3 \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
```

#### $PREFILL_NODE_4 (node rank 3)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$PREFILL_NODE_4
export VLLM_HOST_IP=$PREFILL_NODE_4
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTHONHASHSEED=0
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$PREFILL_NODE_4 \
  -e VLLM_HOST_IP=$PREFILL_NODE_4 \
  -e VLLM_PP_LAYER_PARTITION=24,24,24,21 \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30100,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --enable-expert-parallel \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-size 1 \
  --distributed-executor-backend mp \
  --master-port 41000 \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.80 \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":true,"draft_tensor_parallel_size":8}'
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

#### $DECODE_NODE_1 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$DECODE_NODE_1
export VLLM_HOST_IP=$DECODE_NODE_1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$DECODE_NODE_1 \
  -e VLLM_HOST_IP=$DECODE_NODE_1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
```

#### $DECODE_NODE_2 (node rank 1)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$DECODE_NODE_2
export VLLM_HOST_IP=$DECODE_NODE_2
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$DECODE_NODE_2 \
  -e VLLM_HOST_IP=$DECODE_NODE_2 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
```

#### $DECODE_NODE_3 (node rank 2)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$DECODE_NODE_3
export VLLM_HOST_IP=$DECODE_NODE_3
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$DECODE_NODE_3 \
  -e VLLM_HOST_IP=$DECODE_NODE_3 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
```

#### $DECODE_NODE_4 (node rank 3)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=800
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_IF_IP=$DECODE_NODE_4
export VLLM_HOST_IP=$DECODE_NODE_4
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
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
  --privileged --net=host --shm-size=16g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=800 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_OP_EXPANSION_MODE=CCU_SCHED \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_IF_IP=$DECODE_NODE_4 \
  -e VLLM_HOST_IP=$DECODE_NODE_4 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-a5 \
  vllm serve Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot \
  --trust-remote-code \
  --quantization ascend \
  --enable-prefix-caching \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"vision_chunk": 2}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30300,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4},"decode":{"dp_size":4,"tp_size":8,"pp_size":1}}}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name kimi-k3 \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --skip-mm-profiling \
  --data-parallel-rpc-port 12321 \
  --decode-context-parallel-size 8 \
  --block-size 768 \
  --cp-kv-cache-interleave-size 768 \
  --max-num-batched-tokens 768 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3-DSpark-Block5","num_speculative_tokens":7,"draft_sample_method":"greedy","enforce_eager":false,"draft_tensor_parallel_size":8}'
```

### Ascend Router

```bash
export ROUTER_PORT="${ROUTER_PORT:-1999}"
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 8000 --decoder-hosts $DECODE_NODE_1 $DECODE_NODE_2 $DECODE_NODE_3 $DECODE_NODE_4 --decoder-ports 8000 8000 8000 8000
```

## Tuned preset: 950DT MXFP 4P4D 1M (PP4 Prefill / DP4 Decode)

Four Prefill and four Decode hosts with eight NPUs per host. Prefill uses DP1 / TP8 / PP4 with one HTTP endpoint. Decode uses DP4 / TP8 / DCP8 with one external DP rank and one HTTP endpoint per host.

- Key: `ascend_a5_mxfp_4p4d` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_950dt` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_mxfp`
- Source: [vLLM Ascend Kimi-K3 deployment tutorial](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.html#53-long-context-and-1m-pd-separation-deployment)
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `frontend=python`, `kv_offload=off`, `tool_calling` on, `reasoning` on, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/moonshotai/Kimi-K3/presets/ascend_a5_mxfp_4p4d.json

### Runbook

Assign `PREFILL_NODE_1` through `PREFILL_NODE_4` and `DECODE_NODE_1` through
`DECODE_NODE_4` to the hosts' data-network IPs. Set `IFACE_NAME` to the
data interface.

Before starting vLLM manually, add the Mooncake library directory
inside each worker container.

```bash
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If an HTTP proxy is configured, include the worker and Router addresses
in both `NO_PROXY` and `no_proxy` for direct HTTP traffic between hosts.

Start all four Prefill pipeline stages with the shared rendezvous at
`PREFILL_NODE_1:41000`. Only the rank-0 Prefill node serves HTTP on port
8000. Start one Decode DP rank per host with `DECODE_NODE_1:12321` as the
DP coordinator. All four Decode ranks serve HTTP on port 8000. Mooncake
KV port bases are 30100 for Prefill and 30300 for Decode.

Stage the Kimi-K3 MXFP checkpoint and the Kimi-K3 DSpark draft on every
host. If serving from disk, mount both directories at the same container
paths on every host and substitute those paths for the model IDs in the
worker commands. Once all eight workers are healthy, start the Ascend
Router on port `1999`, then send a request with model `kimi-k3` and
confirm KV transfer.

Section 5.3 of the linked tutorial configures 1,048,576 tokens for input
and output combined and enables DCP8 on Decode. Reserve space for the
generated response when validating long-context requests.

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

Kimi K3 is a 2.8-trillion-parameter Mixture-of-Experts model (16 of 896 experts active per token) built on the Kimi Delta Attention (KDA) and Attention Residuals (AttnRes), with a 1M-token context window and native vision. 

### Prerequisites

- **vLLM:** Use the vllm/vllm-openai:kimi-k3 docker
- **CUDA:** The kimi-k3 image ships as a CUDA 13 (cu130) build only — there is no -cu129 tag, and the K3-enabled wheels are not on the cu129 nightly index. The host needs an r580+ NVIDIA driver; on a CUDA 12.9 (r575) host, upgrade the driver or build vLLM from the K3 branch against cu129 PyTorch yourself.
- **Hardware:** At least 8x GB300. Multi-node for real production traffic.
- **Rubin (preview):** VR200 runs the rolling `vllm/vllm-openai:cu134-nightly` image (CUDA 13.4), with no pip path, and at least 8 GPUs (two trays). It uses the Blackwell flags and hasn't been tuned on Rubin; GB200/GB300's MegaMoE DEP path and the AgentX presets don't apply.
- **ROCm:** At least 8x MI355X/MI350X. On MI355X the command builder uses the ROCm 10.0 nightly image `vllm/vllm-openai-rocm:nightly-rocm100`; the day-0 `vllm/vllm-openai-rocm:kimi-k3` image predates the DSpark and MoE fixes that path needs (see the [MI355X AgentX preset](https://recipes.vllm.ai/moonshotai/Kimi-K3.md?hardware=mi355x&strategy=single_node_tp&preset=mi355x_agentx)).

### Client Usage

Once the vLLM server is running, consume it via the OpenAI-compatible API:

```python
import time
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
    timeout=3600
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://ofasys-multimodal-wlcb-3-toshanghai.oss-accelerate.aliyuncs.com/wpf272043/keepme/image/receipt.png"
                }
            },
            {
                "type": "text",
                "text": "Read all the text in the image."
            }
        ]
    }
]

start = time.time()
response = client.chat.completions.create(
    model="moonshotai/Kimi-K3",
    messages=messages,
    max_tokens=2048
)
print(f"Response costs: {time.time() - start:.2f}s")
print(f"Generated text: {response.choices[0].message.content}")
```

### Notes

- **Cross node communitcation**: Use `--all2all-backend deepep_v2` for RDMA and `--all2all-backend flashinfer_nvlink_one_sided` for NVLink.
- **MoE backend**: Recommend to use `deep_gemm_mega_moe` for DEP deployments with cross-node NVLink e.g. GB200 and GB300. Note that DeepGEMM MegaMoE is not compatible with cross-node RDMA.
- **Rust Frontend**: Selected by default in the command builder. Switch to Python if you encounter unsupported features or compatibility issues.
- **Model Runner v2**: `VLLM_USE_V2_MODEL_RUNNER=1`: Model Runner v2 fully supports this model and can be enabled if needed.
- **Tool calling**: Without a grammar, K3 sometimes calls a tool with no arguments. The opt-in **Strict tool calls** toggle adds `--tool-strict-level parameter` (vLLM 0.31.0 or newer; the day-0 `kimi-k3` images predate it), which constrains every tool call to a declared tool and to that tool's declared argument names and types, as if each tool had set `strict: true`. On the [Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) Tool Call benchmark (70 samples x 5 epochs, 8x MI355X, single-node TP8, Python frontend) K3 scored 0.851 without the flag and 0.983 with it. The Rust frontend builds its own grammar and was not measured; the limits that follow were checked on the Python frontend. The grammar is not a full schema check, so keep validating arguments on the client and retry. A tool schema it cannot compile, such as a `$ref` into the schema's own `properties` or contradictory bounds, fails the whole request (HTTP 400, or an error in the stream of a streaming request), also for tools that do not set `strict`; `--tool-strict-level function` constrains only the call format and the tool name. With the flag, a `tool_choice="auto"` request that also sets `response_format` can return a tool call instead of the structured answer. The toggle is not offered for prefill/decode disaggregation: Dynamo workers do not accept the flag and constrain tool calls through their own `--dyn-enable-structural-tag`.
- **AMD (MI355X / MI350X, CDNA4 gfx950)**: the routed experts run on AITER's SiTUv2 FlyDSL MoE kernels, and `VLLM_ROCM_USE_AITER_MOE_SITUV2` selects their activation precision: `a4w4` (MXFP4 activations; the default, also selected by leaving it unset, by `auto` and by the legacy `1` set above), `a8w4` (FP8 activations) or `a16w4` (BF16 activations, also the legacy `0`). The default is 4-bit activations, below the MXFP8 activations the checkpoint was trained with. An A/B of `a4w4` against `a8w4` on 8x MI355X (TP8, FP8 KV cache) found no detectable accuracy difference: OCRBench 0.887 vs 0.893 (n=1000) and Kimi Vendor Verifier Tool Call 0.851 vs 0.866 (n=350), both within sampling noise; `a16w4` was not part of that comparison. The startup log line `Using AITER_MXFP4_BF16 for Kimi-K3 SiTU MXFP4 MoE` names the selected mode; on builds where that line carries no mode, it shows only in the AITER kernel names (for example `afp4_wfp4`). The three modes need v0.31.0 or newer (vllm-project/vllm#58201). v0.30.0 ignores the variable and runs a16w4 unless `VLLM_ROCM_USE_AITER_MOE_SITUV2_A8W4=1` selects a8w4; newer builds no longer read that variable. Do not set `AITER_SITUV2_A8W4` or `AITER_SITUV2_A4W4` directly: vLLM overwrites both at startup to match its own setting.
- **max-model-len**: Adjust max-model-len for different benchmark scenarios for best performance.
- **RDMA**: If RDMA is enabled, set `UCX_TLS="rc,cuda_copy"` to make sure KV Cache transfer goes through RDMA.
- **MNNVL environments** (GB200/GB300 NVL): recommend adding `NCCL_MNNVL_ENABLE=1`, `NCCL_CUMEM_ENABLE=1`, and `NCCL_NVLS_ENABLE=1`.
- **mlx5 dmabuf registration failures**: if engine init fails with "NCCL error: unhandled system error" and the log shows `mlx5dv_reg_dmabuf_mr` errno 524, the kernel/driver lacks mlx5 dmabuf support (NCCL 2.28 registers dmabuf by default). Set `NCCL_DMABUF_ENABLE=0` to fall back to `nvidia_peermem` (must be loaded on the nodes) — still GPUDirect RDMA.
- **FP8 KV**: If FP8 KV cache is needed, please also add `--attention-config '{"use_prefill_query_quantization":true,"mla_prefill_backend":"TOKENSPEED_MLA"}'` when serving vLLM. `TOKENSPEED_MLA` is what the Blackwell profile above emits (paired with `--attention-backend TOKENSPEED_MLA` for decode), but it is not the only supported choice: vLLM 0.27.1 registers three MLA prefill backends — `FLASHINFER`, `TRTLLM_RAGGED` and `TOKENSPEED_MLA` (see `vllm/v1/attention/backends/mla/prefill/registry.py`) — and any of them may be substituted for `mla_prefill_backend` alongside `use_prefill_query_quantization`. Which one wins depends on the input-length distribution, so benchmark before switching. Those backends do not run on ROCm: on MI355X the builder pairs FP8 KV with `--attention-config '{"mla_prefill_backend":"ROCM_AITER_FA"}'` instead.
- **Prefix-match unit**: K3 is a hybrid model: its MLA attention layers and KDA (Mamba-like) layers form two KV-cache groups under the hybrid KV-cache manager. With prefix caching on, vLLM pads the attention block size up to match the Mamba state page, so both groups resolve to one (large) block size and the default prefix-cache hit boundary lands on that block — very coarse. The Blackwell profile sets `--prefix-match-unit 128`: the inflation formula always yields a multiple of 128, so 128 divides whatever block size results, and it aligns with the MLA kernel's native block boundary, giving finer prefix-hit granularity. The value is only effective when prefix caching (or a KV connector) is active; it is a no-op otherwise, and it is safe under all tensor-parallel layouts.
- **Decode context parallelism (DCP)**: the qualified DCP layouts are part of the presets that ran them: DCP8 on the GB200 aggregated TP8 x PP2 and GB300 disaggregated TP8 pools, DCP16 on the GB200 TP16 disaggregated pools, DCP16/DCP8 at the GB300 low-latency points, and DCP8 in the MI355X AgentX cells. Each pairs `--decode-context-parallel-size` (a divisor of the tensor-parallel size) with `--dcp-comm-backend a2a` and an MLA attention backend that supports it (`TOKENSPEED_MLA` with `mla_prefill_backend: TRTLLM_RAGGED` on Blackwell, `ROCM_AITER_MLA` with `mla_prefill_backend: ROCM_AITER_FA` on MI355X). On builds that carry them, the `VLLM_USE_DIRECT_DCP_A2A`, `VLLM_USE_DIRECT_DCP_Q_GATHER` and `VLLM_USE_DIRECT_DCP_KV_GATHER` knobs default to auto; set them to `1` to pin the direct DCP ops or `0` to disable them, as the MI355X cells do.
- Ascend W4A8 checkpoint (ModelScope): https://www.modelscope.cn/models/Eco-Tech/Kimi-K3-w4a8
- vLLM Ascend tutorial: https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Kimi-K3.html

### AMD MI355X: disaggregated prefill and decode

This example uses one TP8/DCP8 prefill worker and one TP8/DCP8 decode worker on separate 8-GPU MI355X nodes. MoRIIO transfers the KV cache in READ mode; `MultiConnector` combines it with `SimpleCPUOffloadConnector` on prefill only. Both roles use the same target and DSpark draft checkpoints and FP8 KV.

These standalone commands are based on the 1P1D c48 configuration in [InferenceX#4391](https://github.com/SemiAnalysisAI/InferenceX/pull/4391), with real block verification for serving and accuracy evaluation. They are separate from the command builder's NIXL PD configuration.

#### Prerequisites

- Make [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) and [Inferact/Kimi-K3-DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark) available inside every worker container. The commands below use `/models/Kimi-K3` and `/models/Inferact-Kimi-K3-DSpark` as example container paths; adjust them to match your deployment. Use identical checkpoint revisions on all workers.
- Use the worker and router images below, with the same worker image build on every node. The worker image contains the required vLLM support; no source patches are needed.
- Expose all eight GPUs, `/dev/infiniband`, host networking, and sufficient shared memory to each worker container. Allow locked memory for RDMA. The container's verbs provider must be compatible with the host NIC and driver.
- The prefill offload budget is 2,399 GB of host DRAM **across all eight ranks**, in addition to weight-loading and runtime memory. Reduce `CPU_OFFLOAD_BYTES` if the host cannot accommodate that allocation; the documented configurations use `2399000000000`.
- Set `SOCKET_IFNAME` and `RDMA_DEVICES` to your network interface and HCA list. `ROUTER_IP` and each `WORKER_IP` must be reachable addresses, not `0.0.0.0`. Allow router TCP ports 8000 and 36367, worker HTTP port 6100, and MoRIIO handshake/notification ports 26000–26007 and 27000–27007, plus the site's RDMA traffic.

```bash
WORKER_IMAGE=vllm/vllm-openai-rocm:nightly
ROUTER_IMAGE=vllm/vllm-router:nightly
```

#### Start the router

Start one router before the workers. Discovery registers workers automatically; do not add static `--prefill` or `--decode` endpoints.

```bash
docker run --rm --network host --entrypoint vllm-router "$ROUTER_IMAGE" \
  --vllm-pd-disaggregation \
  --kv-connector moriio \
  --vllm-discovery-address 0.0.0.0:36367 \
  --host 0.0.0.0 --port 8000 \
  --worker-startup-timeout-secs 7200 \
  --policy consistent_hash \
  --prefill-policy consistent_hash \
  --decode-policy consistent_hash \
  --log-level info
```

#### Start the workers

Save the following as `kimi-k3-pd.sh` on each worker. Run it with Bash **inside the worker image**, with the devices and model paths described above.

```bash
#!/usr/bin/env bash
set -euo pipefail

ROLE=${1:?Usage: bash kimi-k3-pd.sh prefill|decode}
: "${ROUTER_IP:?Set the router reachable IP}"
: "${WORKER_IP:?Set this worker reachable IP}"
: "${SOCKET_IFNAME:?Set the host network interface}"
: "${RDMA_DEVICES:?Set the comma-separated HCA list}"
CPU_OFFLOAD_BYTES=${CPU_OFFLOAD_BYTES:-2399000000000}

export NCCL_SOCKET_IFNAME="$SOCKET_IFNAME" GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
export NCCL_IB_HCA="$RDMA_DEVICES"
export VLLM_ROCM_USE_AITER=1
export AITER_FLYDSL_STAGE2_FP8=1
export VLLM_ROCM_AITER_MLA_ASM_PADDING=asm VLLM_ROCM_AITER_MLA_DCP_VERIFY=asm
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
export VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256
export SAFETENSORS_FAST_GPU=1
export VLLM_SSM_CONV_STATE_LAYOUT=DS VLLM_KV_CACHE_LAYOUT=HND
export NCCL_DMABUF_ENABLE=0 HSA_ENABLE_IPC_MODE_LEGACY=1 HIP_FORCE_DEV_KERNARG=1
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1
export VLLM_USE_DIRECT_DCP_A2A=0 VLLM_USE_DIRECT_DCP_Q_GATHER=0 VLLM_USE_DIRECT_DCP_KV_GATHER=0
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export MORI_IO_SQ_BACKOFF_TIMEOUT_US=50000
export MORI_IO_QP_MAX_SEND_WR=16384 MORI_IO_QP_MAX_CQE=32768 MORI_IO_QP_MAX_SGE=2
export MORI_IO_TC_DISABLE=0

CUSTOM_OPS='["+fused_rms_norm_gated","+quant_fp8","+grouped_topk","+sparse_attn_indexer","none"]'
case "$ROLE" in
  prefill)
    MAX_SEQS=96
    BATCHED=8192
    KV_ROLE=kv_producer
    export HSA_NO_SCRATCH_RECLAIM=0
    COMPILATION="{\"mode\":3,\"cudagraph_mode\":\"NONE\",\"max_cudagraph_capture_size\":0,\"custom_ops\":$CUSTOM_OPS}"
    ;;
  decode)
    MAX_SEQS=96
    BATCHED=512
    KV_ROLE=kv_consumer
    CAPTURES="$(seq -s, 1 128),$(seq -s, 130 10 240)"
    COMPILATION="{\"mode\":3,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_cudagraph_capture_size\":240,\"cudagraph_capture_sizes\":[$CAPTURES],\"custom_ops\":$CUSTOM_OPS}"
    ;;
  *) echo "Role must be prefill or decode" >&2; exit 1 ;;
esac

MORI="{\"kv_connector\":\"MoRIIOConnector\",\"kv_role\":\"$KV_ROLE\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"backend\":\"rdma\",\"read_mode\":true,\"proxy_ip\":\"$ROUTER_IP\",\"proxy_ping_port\":\"36367\",\"host_ip\":\"$WORKER_IP\",\"http_port\":\"6100\",\"handshake_port\":\"26000\",\"notify_port\":\"27000\"}}"
KV_CONFIG=$MORI
if [ "$ROLE" = prefill ]; then
  CPU="{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$CPU_OFFLOAD_BYTES,\"lazy_offload\":false}}"
  KV_CONFIG="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"connectors\":[$MORI,$CPU]}}"
fi

exec vllm serve /models/Kimi-K3 \
  --host 0.0.0.0 --port 6100 \
  --served-model-name moonshotai/Kimi-K3 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --decode-context-parallel-size 8 \
  --cp-kv-cache-interleave-size 1 \
  --dcp-comm-backend a2a \
  --moe-backend auto \
  --load-format fastsafetensors \
  --gpu-memory-utilization 0.90 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 --reasoning-parser kimi_k3 \
  --max-model-len 1048576 \
  --stream-interval 10 \
  --enable-prefix-caching --prefix-match-unit 128 \
  --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 \
  --block-size 128 \
  --attention-backend ROCM_AITER_MLA \
  --attention-config '{"mla_prefill_backend":"ROCM_AITER_FA","use_prefill_query_quantization":true}' \
  --speculative-config '{"model":"/models/Inferact-Kimi-K3-DSpark","method":"dspark","num_speculative_tokens":4,"attention_backend":"ROCM_AITER_MLA","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$BATCHED" \
  --compilation-config "$COMPILATION" \
  --kv-transfer-config "$KV_CONFIG"
```

On the prefill worker, replace the example addresses, interface, and HCAs with your site's values:

```bash
export ROUTER_IP=192.0.2.10 WORKER_IP=192.0.2.11
export SOCKET_IFNAME=eth0 RDMA_DEVICES=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7
bash kimi-k3-pd.sh prefill
```

On the decode worker:

```bash
export ROUTER_IP=192.0.2.10 WORKER_IP=192.0.2.12
export SOCKET_IFNAME=eth0 RDMA_DEVICES=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7
bash kimi-k3-pd.sh decode
```

Prefill uses an 8,192-token batch budget without CUDA graphs; decode uses a 512-token budget with `FULL_DECODE_ONLY` graphs. Both roles use a 96-sequence limit and four DSpark draft tokens, with BF16 SSM. INT4 QuickReduce is a quantized collective optimization; validate accuracy for your workload and keep the same setting on all workers. The RDMA queue backoff is 50,000 microseconds (50 ms).

Prefill scratch reclamation is enabled with `HSA_NO_SCRATCH_RECLAIM=0`, matching the c48 configurations.

#### Scaling and concurrency tuning

For 1P2D or 1P3D, run the decode command on additional nodes with their own `WORKER_IP`. Discovery registers each worker automatically; the port ranges can be reused on separate hosts. These are router-balanced replicas, not a cross-node TP group.

For the offload configurations, let `C` be global client concurrency, `N` the number of decode workers, and `K` the draft length:

```text
P max-num-seqs = 2 * C
D max-num-seqs = ceil(2 * C / N)
D graph max G = (K + 1) * C
```

These are tuning starting points; sequence limits provide scheduling headroom. Keep P/D SSM dtypes, DCP settings, and cache layouts matched.

| Topology | Global concurrency | P / per-D max sequences | Draft tokens | SSM state | P CPU offload | D graph dense / max |
| --- | ---: | --- | ---: | --- | --- | --- |
| 1P1D | 8 | 1 / 1 | 7 | FP32 | None | Explicit `[1, 8]` |
| 1P1D | 48 | 96 / 96 | 4 | BF16 | 2399 GB | 128 / 240 |
| 1P2D | 24 | 48 / 24 | 4 | BF16 | 2399 GB | 64 / 120 |
| 1P2D | 48 | 96 / 48 | 4 | BF16 | 2399 GB | 128 / 240 |
| 1P3D | 24 | 48 / 16 | 4 | BF16 | 2399 GB | 64 / 120 |

For c8, set both sequence limits to 1, use K7 and FP32 SSM, and remove prefill CPU offload (use MoRIIO alone). On decode only, set `VLLM_USE_V2_MODEL_RUNNER=1`, add `--additional-config '{"decode_backend":"latency_specialized"}'`, and use graph sizes `[1, 8]` with maximum 8.

Benchmark concurrency sweeps and harness settings remain in the linked InferenceX configuration. Benchmark runs use its measured golden acceptance curve; the serving commands retain real block verification.

#### Verify routed inference

Wait for every worker to load and register with the router. Check each worker's `/health` endpoint and the router's `/v1/models`, then send a request through the router:

```bash
curl --fail-with-body "http://${ROUTER_IP}:8000/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"moonshotai/Kimi-K3","messages":[{"role":"user","content":"What is 17 + 25?"}],"reasoning_effort":"low","temperature":0.6,"max_tokens":4096}'
```

Confirm that a final answer is returned, and inspect the prefill/decode logs for successful KV transfers and transfer errors. Health checks alone do not exercise RDMA. Preserve `reasoning_content` and tool calls when building multi-turn conversations, as described in the [model card](https://huggingface.co/moonshotai/Kimi-K3#6-model-usage).

### Ascend mixed Prefill/Decode deployment

For the four-node A3/A5 mixed deployment, follow the
[official mixed deployment reference](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/tutorials/models/Kimi-K3.html#51-prefilldecode)
for the per-node launch commands, communication settings, and startup order.
Only node 0 serves HTTP. Append `--headless` to the generated commands for
nodes 1–3.

Download the [A3 W4A8](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3-w4a8)
or [950DT MXFP](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3-w4a8-mxfp-QuaRot)
checkpoint from ModelScope. The worker environment uses ModelScope for
model IDs, including the draft model when speculative decoding is enabled.

The 950DT MXFP 4P4D preset provides a separate eight-node configuration
with direct Mooncake KV transfer. See the preset runbook for startup and
verification steps.
