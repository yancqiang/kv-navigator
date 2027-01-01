# zai-org/GLM-5.2 — vLLM serving recipe

> GLM-5.2 — frontier-scale MoE language model (~743B total parameters, 39B active) with up to 5-token MTP speculative decoding and thinking mode

Configuration: hardware `ascend_910b` (8× Ascend 910B) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8c8` (W8A8C8 (ASCEND)) · features `tool_calling`, `reasoning` · PD router `ascend` · preset `ascend_a2_w8a8c8_pd`

- Interactive page: https://recipes.vllm.ai/zai-org/GLM-5.2?hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_pd
- This configuration as JSON: https://recipes.vllm.ai/zai-org/GLM-5.2.json?hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_pd

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910b`
- `variant`: `default`, `mxfp4`, `nvfp4`, `redhat_nvfp4`, `bf16`, `redhat_fp8`, `redhat_nvfp4_plain`, `ascend_w8a8c8`, `ascend_w8a8c8_mxfp8`
- `strategy`: `single_node_tp`, `single_node_tep`, `multi_node_tp`, `multi_node_tp_pp`, `multi_node_tep`, `multi_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning` (default: `tool_calling`, `reasoning`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.
- `prefill_mode`, `decode_mode`: `tp`, `tep`, `dep`.
- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node.
- `pd_router`: `vllm`, `dynamo`, `smg`, `ascend`. Hardware and pool compatibility applies.
- `pd_connector`: `nixl`, `mooncake`, `mooncake_ascend`, `moriio`. Select independently of the router; catalog hardware/router compatibility still applies.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `ascend_a2_w8a8c8_pd` — W8A8C8 PD (1P + 1D) (ascend_910b · PD · Prefill/decode disaggregation, 1M context, 8 nodes x 8 Ascend 910B · default): `hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_pd`
  - `ascend_a5_w8a8c8_mxfp8_pd` — W8A8C8 MXFP8 PD (1P + 1D) (ascend_950dt · PD · Prefill/decode disaggregation, 135000 tokens context, 4 nodes x 8 Ascend 950DT · default): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_a5_w8a8c8_mxfp8_pd`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/GLM-5.2-w8a8c8).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Requires vLLM >= 0.30.0.

Docker image: `quay.io/ascend/vllm-ascend:v0.30.0`

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

#### $PREFILL_NODE_1 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export HCCL_IF_IP=$PREFILL_NODE_1
export VLLM_HOST_IP=$PREFILL_NODE_1
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_PP_LAYER_PARTITION=20,20,20,18 \
  -e HCCL_IF_IP=$PREFILL_NODE_1 \
  -e VLLM_HOST_IP=$PREFILL_NODE_1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

#### $PREFILL_NODE_2 (node rank 1)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export HCCL_IF_IP=$PREFILL_NODE_2
export VLLM_HOST_IP=$PREFILL_NODE_2
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_PP_LAYER_PARTITION=20,20,20,18 \
  -e HCCL_IF_IP=$PREFILL_NODE_2 \
  -e VLLM_HOST_IP=$PREFILL_NODE_2 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

#### $PREFILL_NODE_3 (node rank 2)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export HCCL_IF_IP=$PREFILL_NODE_3
export VLLM_HOST_IP=$PREFILL_NODE_3
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_PP_LAYER_PARTITION=20,20,20,18 \
  -e HCCL_IF_IP=$PREFILL_NODE_3 \
  -e VLLM_HOST_IP=$PREFILL_NODE_3 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

#### $PREFILL_NODE_4 (node rank 3)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export HCCL_IF_IP=$PREFILL_NODE_4
export VLLM_HOST_IP=$PREFILL_NODE_4
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_PP_LAYER_PARTITION=20,20,20,18 \
  -e HCCL_IF_IP=$PREFILL_NODE_4 \
  -e VLLM_HOST_IP=$PREFILL_NODE_4 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8001 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"0"}' \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 4 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr $PREFILL_NODE_1 \
  --headless \
  --distributed-executor-backend mp \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"enable_shared_expert_dp":true,"ascend_compilation_config":{"fuse_muls_add":true}}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 1, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

#### $DECODE_NODE_1 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export HCCL_IF_IP=$DECODE_NODE_1
export VLLM_HOST_IP=$DECODE_NODE_1
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$DECODE_NODE_1 \
  -e VLLM_HOST_IP=$DECODE_NODE_1 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 0 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

#### $DECODE_NODE_2 (node rank 1)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export HCCL_IF_IP=$DECODE_NODE_2
export VLLM_HOST_IP=$DECODE_NODE_2
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 4 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$DECODE_NODE_2 \
  -e VLLM_HOST_IP=$DECODE_NODE_2 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 4 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

#### $DECODE_NODE_3 (node rank 2)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export HCCL_IF_IP=$DECODE_NODE_3
export VLLM_HOST_IP=$DECODE_NODE_3
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$DECODE_NODE_3 \
  -e VLLM_HOST_IP=$DECODE_NODE_3 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

#### $DECODE_NODE_4 (node rank 3)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export HCCL_IF_IP=$DECODE_NODE_4
export VLLM_HOST_IP=$DECODE_NODE_4
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 12 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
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
  --privileged --net=host --shm-size=512g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$DECODE_NODE_4 \
  -e VLLM_HOST_IP=$DECODE_NODE_4 \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.30.0 \
  vllm serve Eco-Tech/GLM-5.2-w8a8c8 \
  --enable-chunked-prefill \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 200000 \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype": "int8"}' \
  --enable-prefix-caching \
  --tokenizer-mode auto \
  --async-scheduling \
  --port 8002 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8,"pp_size":4,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2,"pp_size":1},"use_ascend_direct":true},"engine_id":"1"}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 16 \
  --data-parallel-size-local 4 \
  --data-parallel-start-rank 12 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --max-num-seqs 32 \
  --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"recompute_scheduler_enable":true,"enable_sparse_sfa_c8":true,"enable_sparse_li_c8":true,"enable_shared_expert_dp":true}' \
  --speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47
```

### Ascend Router

```bash
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 8001 --decoder-hosts $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_3 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 $DECODE_NODE_4 --decoder-ports 8002 8003 8004 8005 8002 8003 8004 8005 8002 8003 8004 8005 8002 8003 8004 8005
```

## Tuned preset: W8A8C8 PD (1P + 1D)

- Key: `ascend_a2_w8a8c8_pd` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_910b` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w8a8c8`
- Workload: Prefill/decode disaggregation, 1M context, 8 nodes x 8 Ascend 910B
- vLLM image: `quay.io/ascend/vllm-ascend:v0.30.0` (the Docker command above uses it)
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `frontend=python`, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/zai-org/GLM-5.2/presets/ascend_a2_w8a8c8_pd.json

### Runbook

Transcribed from a validated 8-node x 8 NPU (Ascend 910B) W8A8C8 PD deployment: 
prefill pool 4 nodes DP1 x TP8 x PP4, decode pool 4 nodes DP16 x TP2.

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

GLM-5.2 is the newest model in the GLM-5 series — a ~743B-parameter MoE (39B active) from
Z-AI. The
headline change over GLM-5 / 5.1 is that **Multi-Token Prediction (MTP) is extended from 3 to
5 draft tokens**, lifting end-to-end throughput on reasoning, coding, and agentic workloads.
It ships as BF16, native-FP8, and AMD Quark MXFP4 checkpoints, and keeps the GLM
thinking-mode behavior.

This recipe targets the **FP8** checkpoint, the practical default: it fits on a single
8xH200 / 8xH20 node and — with FP8 KV cache — reaches the full 1M-token context on 8xB200.
On AMD MI355X hardware, use the **MXFP4** variant when HBM footprint is the priority.

### Prerequisites

- **vLLM >= 0.24.0** for the `glm47` reasoning parser. If you need tool calling and MTP at the same time, use the latest
  `main` branch.
- **GPU:** 8xH200 or 8xH20 (141 GB each) for single-node FP8; 8xB200 (180 GB each) for the
  full 1M context.
- **MXFP4:** use the AMD Quark checkpoint on MI355X with ROCm and AITER enabled.
  TP=8 is recommended for the full MXFP4 model on an 8x MI355X node; TP=4 is
  also supported when memory headroom allows.

### Installation

#### Docker

```bash
docker run --gpus all \
  -p 8000:8000 \
  --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:v0.28.0 zai-org/GLM-5.2-FP8 \
    --tensor-parallel-size 8 \
    --tool-call-parser glm47 \
    --reasoning-parser glm47 \
    --enable-auto-tool-choice \
    --served-model-name glm-5.2-fp8 \
    --max-model-len 131072
```

On CUDA 12.x, swap the image for `vllm/vllm-openai:v0.28.0-cu129`.

#### From source

```bash
uv venv
source .venv/bin/activate
uv pip install "vllm==0.28.0" --torch-backend=auto
uv pip install "transformers>=5.9.0"
```

### Launching the server

#### FP8 on 8xH200 (standard)

```bash
vllm serve zai-org/GLM-5.2-FP8 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --speculative-config.method mtp \
  --speculative-config.num_speculative_tokens 5 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name glm-5.2-fp8
```
#### FP8 on 8xH20 (dspark with best practices)
```bash
vllm serve zai-org/GLM-5.2-FP8 \
   --tensor-parallel-size 8 \
   --tool-call-parser glm47 \
   --reasoning-parser glm47 \
   --enable-auto-tool-choice \
   --max-model-len 200000 \
   --max-num-seqs 16 \
   --max-num-batched-tokens 32768 \
   --speculative-config '{"model": "RedHatAI/GLM-5.2-speculator.dspark","num_speculative_tokens": 7,"method": "dspark"}' \
   --served-model-name glm-5.2-fp8
```
tps up to 70+ for single request

#### FP8 on AMD MI300X/MI325X/MI350X/MI355X (full 1M context)

GLM-5.2 has a native 1M-token window. Whether the full window fits on ROCm is a
KV-cache VRAM question, so the levers are `--max-model-len` and `--max-num-seqs`.
Start with the values below, then scale them with your node's HBM and workload:
raise the context window when startup reports KV-cache headroom, or lower the
sequence cap if long prompts OOM under concurrency.

```bash
VLLM_ROCM_USE_AITER=1 \
VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
vllm serve zai-org/GLM-5.2-FP8 \
  --kv-cache-dtype fp8_e4m3 \
  --tensor-parallel-size 8 \
  --speculative-config.method mtp \
  --speculative-config.num_speculative_tokens 5 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --gpu-memory-utilization 0.80 \
  --max-model-len 524288 \
  --max-num-seqs 32 \
  --linear-backend aiter \
  --moe-backend aiter
```

- **`--max-model-len`** — caps the served context window; raise it toward the native
  1M window when your HBM budget and workload leave KV-cache headroom.
- **`--max-num-seqs 32`** — the main knob for fitting long context under concurrency;
  start at 32 and tune it to your HBM (up on headroom, down on OOM).
- **`--gpu-memory-utilization 0.80`** — leaves ROCm runtime headroom for MTP graph capture
  and inference; raise it only after a representative concurrent smoke test.
- **`--speculative-config.num_speculative_tokens 5`** — enables GLM-5.2's 5-token MTP
  path; reduce it if your workload shows low acceptance or higher latency.
- **`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`** — enables the shared-expert fused
  MoE path. `VLLM_ROCM_USE_AITER_LINEAR` and `VLLM_ROCM_USE_AITER_MOE` default to enabled
  when `VLLM_ROCM_USE_AITER=1`.

On 8x MI325X this command serves the full `--max-model-len 524288` at
`--gpu-memory-utilization 0.80`, reporting a 1,564,016-token KV cache and 2.98x maximum
concurrency. MTP is healthy there: a mean acceptance length of 4.00 out of 5 drafted
tokens on a short greedy generation.

On 8x MI350X it reports a 2,205,424-token KV cache and 4.21x maximum concurrency at the
same settings, and MTP's mean acceptance length is 3.62 out of 5 drafted tokens on a
512-token greedy generation.

#### MXFP4 on AMD MI355X

The AMD Quark MXFP4 checkpoint quantizes the MoE weights while leaving non-MoE modules in
higher precision. The recipe UI only enables this variant for supported AMD MI355X
hardware. Use ROCm AITER kernels:

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ROCM_USE_AITER_FP8BMM=0
export VLLM_ROCM_USE_AITER_FP4BMM=0

vllm serve amd/GLM-5.2-MXFP4 \
  --trust-remote-code \
  --kv-cache-dtype fp8_e4m3 \
  --tensor-parallel-size 8 \
  --max-model-len 32768 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --no-enable-prefix-caching \
  --served-model-name glm-5.2-mxfp4
```

For TP=4 validation runs, use `HIP_VISIBLE_DEVICES=0,1,2,3` and
`--tensor-parallel-size 4`.

#### FP8 on 8xB200 (full 1M context)

GLM-5.2 has a native 1M-token window. Whether the full window fits is a KV-cache VRAM
question, so the lever is `--max-num-seqs` — it bounds how many sequences share the KV budget
at once, leaving room for each to hold a long context. **Start at 32** and scale with your
node's VRAM: raise it on larger trays (e.g. 8xB300) or short-prompt traffic, lower it if you
OOM at full context. FP8 KV cache (`--kv-cache-dtype fp8_e4m3`, already in the base flags)
roughly halves that budget, which is what makes 1M reachable at all.

```bash
VLLM_DEEP_GEMM_WARMUP=skip vllm serve zai-org/GLM-5.2-FP8 \
  --kv-cache-dtype fp8_e4m3 \
  --tensor-parallel-size 8 \
  --speculative-config.method mtp \
  --speculative-config.num_speculative_tokens 5 \
  --max-num-seqs 32 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name glm-5.2-fp8
```

- **`--max-num-seqs 32`** — the single knob for fitting 1M context; start at 32 and tune it to
  your VRAM (up on headroom, down on OOM).
- **`VLLM_DEEP_GEMM_WARMUP=skip`** — skips DeepGEMM JIT warmup for a faster startup; the first
  few requests compile kernels on demand instead.
- **BF16** needs multi-node plus an extra loader flag — see [Troubleshooting](#troubleshooting).

#### NVFP4 on Blackwell (B200/B300)

The `nvidia/GLM-5.2-NVFP4` variant is NVIDIA's modelopt re-quantization: only the MoE
expert linears drop to NVFP4 while shared experts, attention, embeddings, and the early
dense layers stay FP8/BF16, with FP8 KV cache. The ~465 GB checkpoint fits comfortably on
Blackwell — vLLM auto-detects the quantization from the checkpoint, so no `--quantization`
flag is needed. Select the **NVFP4** variant above (Blackwell-only) or run NVIDIA's command:

```bash
vllm serve nvidia/GLM-5.2-NVFP4 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --reasoning-parser glm47 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype fp8_e4m3 \
  --served-model-name glm-5.2-nvfp4
```

### Reasoning modes

Thinking is **on by default**. GLM-5.2 reuses the DeepSeek-V4 `reasoning_effort` mechanism,
with two effort levels driven by the `reasoning_effort` field:

| Mode | How to request | Behavior |
|------|----------------|----------|
| **Think Max** (default) | omit `reasoning_effort`, or set `"max"` | Deepest reasoning — hard math, multi-step planning, agentic tasks. Highest token cost. |
| **Think High** | `"reasoning_effort": "high"` | Balanced depth and latency. |
| **Non-think** | `chat_template_kwargs.enable_thinking: false` | Fast, no chain-of-thought. |

The chat template resolves effort to **`max` unless `reasoning_effort` is explicitly `"high"`**,
so Max is the default and High is opt-in. Pass it through `chat_template_kwargs` (the
DeepSeek-V4 path) or the top-level OpenAI `reasoning_effort` field; it has no effect when
thinking is disabled.

### Client usage

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
msgs = [{"role": "user", "content": "Summarize GLM-5.2 in one sentence."}]

# Think Max (default) — just omit reasoning_effort
client.chat.completions.create(model="glm-5.2-fp8", messages=msgs, max_tokens=4096)

# Think High — explicitly request reasoning_effort: "high"
client.chat.completions.create(
    model="glm-5.2-fp8",
    messages=msgs,
    max_tokens=4096,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
)

# Non-think
client.chat.completions.create(
    model="glm-5.2-fp8",
    messages=msgs,
    max_tokens=4096,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

#### cURL — Think High

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.2-fp8",
    "messages": [{"role": "user", "content": "Summarize GLM-5.2 in one sentence."}],
    "temperature": 1,
    "max_tokens": 4096,
    "chat_template_kwargs": {"reasoning_effort": "high"}
  }'
```

#### cURL — non-think

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.2-fp8",
    "messages": [{"role": "user", "content": "Summarize GLM-5.2 in one sentence."}],
    "temperature": 1,
    "max_tokens": 4096,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### Benchmarking

Add `--no-enable-prefix-caching` to the server command for a clean measurement.

```bash
vllm bench serve \
  --model zai-org/GLM-5.2-FP8 \
  --dataset-name random \
  --random-input 8000 \
  --random-output 1024 \
  --request-rate 10 \
  --num-prompts 32 \
  --ignore-eos
```

> **Note:** pure throughput benchmarks tend to under-report real speed, because MTP's
> acceptance rate is usually low in synthetic runs.

### Troubleshooting

- **FP8 performance:** DeepGEMM is required — it is bundled in vLLM wheels, so no separate install is needed.
- **MTP performance:** We fixed some MTP acceptance rate issue in [This PR](https://github.com/vllm-project/vllm/pull/45895). If you encounter MTP acceptance rate issue, please update your branch or refer to [GLM-5.2 Docker Image](https://hub.docker.com/r/vllm/vllm-openai/tags?name=glm52).

### References

- [Model card](https://huggingface.co/zai-org/GLM-5.2)
- [FP8 checkpoint](https://huggingface.co/zai-org/GLM-5.2-FP8)
- [MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.2-MXFP4)
- [NVFP4 checkpoint (NVIDIA)](https://huggingface.co/nvidia/GLM-5.2-NVFP4)
