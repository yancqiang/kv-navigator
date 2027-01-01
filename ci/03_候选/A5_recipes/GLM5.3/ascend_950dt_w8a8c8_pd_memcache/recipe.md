# zai-org/GLM-5.3 — vLLM serving recipe

> GLM-5.3 — Frontier Coding with Emergent Cyber Capabilities

Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 6 nodes total · variant `ascend_w8a8c8_mxfp8` (W8A8C8 MXFP8 (950DT)) · features `tool_calling`, `reasoning`, `spec_decoding` · PD router `ascend` · preset `ascend_950dt_w8a8c8_pd` at point `standard`

- Interactive page: https://recipes.vllm.ai/zai-org/GLM-5.3?hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_w8a8c8_pd
- This configuration as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3.json?hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_w8a8c8_pd

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_950dt`
- `variant`: `default`, `nvfp4`, `w4a8`, `bf16`, `ascend_w8a8c8`, `ascend_w8a8c8_mxfp8`, `ascend_w4a4c8_mxfp4`
- `strategy`: `single_node_tp`, `single_node_tep`, `multi_node_tp`, `multi_node_tp_pp`, `multi_node_tep`, `multi_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated nodes per instance in each role.
- `prefill_mode`, `decode_mode`: `tp`, `tep`, `dep`.
- `prefill_instance`, `decode_instance`: zero-based instance index in the preset's role list. `instances[].node_commands[]` includes every instance and node.
- `prefill_rank`, `decode_rank`: zero-based node index within the selected instance. `node_commands[]` includes that instance's nodes.
- This preset uses `pd_router=ascend` and `pd_connector=mooncake_ascend` for its instance lists.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `ascend_910b_core_python` — A2 core checkpoints (Python) (ascend_910b · default): `hardware=ascend_910b&preset=ascend_910b_core_python`
  - `ascend_910c_core_python` — A3 core checkpoints (Python) (ascend_910c · default): `hardware=ascend_910c&preset=ascend_910c_core_python`
  - `ascend_950dt_core_python` — 950DT core checkpoints (Python) (ascend_950dt · default): `hardware=ascend_950dt&preset=ascend_950dt_core_python`
  - `ascend_950pr_8x_core_python` — 950PR core checkpoints (Python) (ascend_950pr_8x · default): `hardware=ascend_950pr_8x&variant=bf16&preset=ascend_950pr_8x_core_python`
  - `ascend_950pr_fp8` — Native FP8 on 950PR (ascend_950pr_8x · TP · Legacy TP8 layout. Check native FP8 compatibility with RC1 before deployment. · default): `hardware=ascend_950pr_8x&strategy=single_node_tp&preset=ascend_950pr_fp8`
  - `ascend_a2_w8a8c8_colocated` — A2 W8A8C8 on four nodes (ascend_910b · Multi-node DEP · 135,000 tokens on four A2 nodes with one TP8 rank per node. · default): `hardware=ascend_910b&variant=ascend_w8a8c8&strategy=multi_node_dep&nodes=4&preset=ascend_a2_w8a8c8_colocated`
  - `ascend_a3_w8a8c8_single` — A3 W8A8C8 on one node (ascend_910c · TEP · Reduced 32,768-token context on 16 A3 devices. · default): `hardware=ascend_910c&variant=ascend_w8a8c8&strategy=single_node_tep&preset=ascend_a3_w8a8c8_single`
  - `ascend_a3_w8a8c8_colocated` — A3 W8A8C8 on two nodes (ascend_910c · Multi-node DEP · 202,752 tokens with four TP4 ranks per A3 node. · default): `hardware=ascend_910c&variant=ascend_w8a8c8&strategy=multi_node_dep&nodes=2&preset=ascend_a3_w8a8c8_colocated`
  - `ascend_950dt_w8a8c8_colocated` — 950DT W8A8C8 MXFP8 on two nodes (ascend_950dt · TP+PP · 135,000 tokens with TP8 on each PP stage and a 42/36 layer split. · default): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=multi_node_tp_pp&nodes=2&preset=ascend_950dt_w8a8c8_colocated`
  - `ascend_a2_w8a8c8_pcp` — A2 W8A8C8 PD (PCP8 × PP4) (ascend_910b · PD · default): `hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_pcp`
  - `ascend_a3_w8a8c8_pd` — A3 W8A8C8 PD (four hosts) (ascend_910c · PD · default): `hardware=ascend_910c&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a3_w8a8c8_pd`
  - `ascend_950dt_w8a8c8_pd` — 950DT W8A8C8 MXFP8 PD (PP2 × PCP8) (ascend_950dt · PD · default): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_w8a8c8_pd`
  - `ascend_a2_w8a8c8_memcache` — A2 W8A8C8 PD with MemCache (ascend_910b · PD · opt-in): `hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_memcache`
  - `ascend_a3_w8a8c8_memcache` — A3 W8A8C8 PD with MemCache (ascend_910c · PD · opt-in): `hardware=ascend_910c&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a3_w8a8c8_memcache`
  - `ascend_950dt_w8a8c8_memcache` — 950DT W8A8C8 MXFP8 PD with MemCache (135K) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_w8a8c8_memcache`
  - `ascend_950dt_w8a8c8_memcache_1m` — 950DT 1M PD with MemCache Prefill and HiSparse Decode (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_w8a8c8_memcache_1m`
  - `ascend_a2_w8a8c8_pd` — A2 W8A8C8 PD (legacy TP8) (ascend_910b · PD · Eight A2 nodes, 200,000 tokens, four PP stages for Prefill and 16 TP2 Decode ranks. · opt-in): `hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_pd`
  - `ascend_a5_w8a8c8_mxfp8_pd` — 950DT W8A8C8 MXFP8 PD (legacy DP2 × PCP8) (ascend_950dt · PD · Four 950DT hosts, 135,000 tokens, DP2 × PCP8 Prefill and DP16 × TP1 Decode. · opt-in): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_a5_w8a8c8_mxfp8_pd`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/GLM-5.3-W8A8C8-mxfp8).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Docker build: vLLM 0.34.0.

Docker image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

DP=1 · PP=2 · PCP=8 · TP=1 · 2 node(s) per replica.

#### Instance 1 · engine_id "0"

##### $PREFILL_NODE_1 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_KV_CACHE_LAYOUT=HND
export ASCEND_PROCESS_LOG_PATH
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export VLLM_HOST_IP="$PREFILL_NODE_1"
export HCCL_IF_IP="$PREFILL_NODE_1"
export HCCL_BUFFSIZE=1200
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_PP_LAYER_PARTITION=42,36
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"0"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e ASCEND_PROCESS_LOG_PATH \
  -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off \
  -e HCCL_ALGO=level0:fullmesh \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics \
  -e VLLM_HOST_IP="$PREFILL_NODE_1" \
  -e HCCL_IF_IP="$PREFILL_NODE_1" \
  -e HCCL_BUFFSIZE=1200 \
  -e VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 \
  -e VLLM_PP_LAYER_PARTITION=42,36 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"0"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

##### $PREFILL_NODE_2 (node rank 1)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_KV_CACHE_LAYOUT=HND
export ASCEND_PROCESS_LOG_PATH
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export VLLM_HOST_IP="$PREFILL_NODE_2"
export HCCL_IF_IP="$PREFILL_NODE_2"
export HCCL_BUFFSIZE=1200
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_PP_LAYER_PARTITION=42,36
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"0"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e ASCEND_PROCESS_LOG_PATH \
  -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off \
  -e HCCL_ALGO=level0:fullmesh \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics \
  -e VLLM_HOST_IP="$PREFILL_NODE_2" \
  -e HCCL_IF_IP="$PREFILL_NODE_2" \
  -e HCCL_BUFFSIZE=1200 \
  -e VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 \
  -e VLLM_PP_LAYER_PARTITION=42,36 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"0"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_1 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

#### Instance 2 · engine_id "1"

##### $PREFILL_NODE_3 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_KV_CACHE_LAYOUT=HND
export ASCEND_PROCESS_LOG_PATH
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export VLLM_HOST_IP="$PREFILL_NODE_3"
export HCCL_IF_IP="$PREFILL_NODE_3"
export HCCL_BUFFSIZE=1200
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_PP_LAYER_PARTITION=42,36
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"1"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_3 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e ASCEND_PROCESS_LOG_PATH \
  -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off \
  -e HCCL_ALGO=level0:fullmesh \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics \
  -e VLLM_HOST_IP="$PREFILL_NODE_3" \
  -e HCCL_IF_IP="$PREFILL_NODE_3" \
  -e HCCL_BUFFSIZE=1200 \
  -e VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 \
  -e VLLM_PP_LAYER_PARTITION=42,36 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"1"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr $PREFILL_NODE_3 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

##### $PREFILL_NODE_4 (node rank 1)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_KV_CACHE_LAYOUT=HND
export ASCEND_PROCESS_LOG_PATH
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export VLLM_HOST_IP="$PREFILL_NODE_4"
export HCCL_IF_IP="$PREFILL_NODE_4"
export HCCL_BUFFSIZE=1200
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_PP_LAYER_PARTITION=42,36
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"1"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_3 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e ASCEND_PROCESS_LOG_PATH \
  -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off \
  -e HCCL_ALGO=level0:fullmesh \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics \
  -e VLLM_HOST_IP="$PREFILL_NODE_4" \
  -e HCCL_IF_IP="$PREFILL_NODE_4" \
  -e HCCL_BUFFSIZE=1200 \
  -e VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 \
  -e VLLM_PP_LAYER_PARTITION=42,36 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"29100","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"1"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr $PREFILL_NODE_3 \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --headless \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --master-port 7060 \
  --max-num-seqs 500 \
  --enforce-eager \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":2,"multistream_overlap_shared_expert":false}'
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

DP=16 · PP=1 · PCP=1 · TP=1 · 1 node(s) per replica.

#### Instance 1 · engine_id "3"

##### $DECODE_NODE_1 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_KV_CACHE_LAYOUT=HND
export ASCEND_PROCESS_LOG_PATH
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export VLLM_HOST_IP="$DECODE_NODE_1"
export HCCL_IF_IP="$DECODE_NODE_1"
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"29200","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"3"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e ASCEND_PROCESS_LOG_PATH \
  -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off \
  -e HCCL_ALGO=level0:fullmesh \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics \
  -e VLLM_HOST_IP="$DECODE_NODE_1" \
  -e HCCL_IF_IP="$DECODE_NODE_1" \
  -e HCCL_BUFFSIZE=1800 \
  -e VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"29200","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"3"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'
```

##### $DECODE_NODE_2 (node rank 1)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_KV_CACHE_LAYOUT=HND
export ASCEND_PROCESS_LOG_PATH
export HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off
export HCCL_ALGO=level0:fullmesh
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_FASTOKENS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
export VLLM_HOST_IP="$DECODE_NODE_2"
export HCCL_IF_IP="$DECODE_NODE_2"
export HCCL_BUFFSIZE=1800
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"29200","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"3"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 8 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  --privileged --net=host --shm-size=1g \
  --env=ASCEND_RT_VISIBLE_DEVICES \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e TASK_QUEUE_ENABLE=1 \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_KV_CACHE_LAYOUT=HND \
  -e ASCEND_PROCESS_LOG_PATH \
  -e HCCL_DFS_CONFIG=task_exception:off,inconsistent_check:off \
  -e HCCL_ALGO=level0:fullmesh \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 \
  -e HCCL_EXEC_TIMEOUT=1800 \
  -e HCCL_CONNECT_TIMEOUT=1800 \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=10 \
  -e VLLM_USE_FASTOKENS=1 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics \
  -e VLLM_HOST_IP="$DECODE_NODE_2" \
  -e HCCL_IF_IP="$DECODE_NODE_2" \
  -e HCCL_BUFFSIZE=1800 \
  -e VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/GLM-5.3-W8A8C8-mxfp8 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"29200","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pp_layer_partition":"42,36","pcp_size":8,"dcp_size":1},"decode":{"dp_size":16,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"engine_id":"3"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 8 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --host 0.0.0.0 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --port 8000 \
  --data-parallel-rpc-port 16600 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 360 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{"finegrained_tp_config":{"lmhead_tensor_parallel_size":8},"weight_nz_mode":1,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true},"multistream_overlap_shared_expert":true,"enable_mlapo":true}'
```

### Ascend Router

```bash
export ROUTER_PORT="${ROUTER_PORT:-8000}"
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 $PREFILL_NODE_3 --prefiller-ports 8000 8000 --decoder-hosts $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_1 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 $DECODE_NODE_2 --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 8000 8001 8002 8003 8004 8005 8006 8007
```

## Tuned preset: 950DT W8A8C8 MXFP8 PD (PP2 × PCP8)

For 135K, set engine_id to "0" on P0 and P2 and "1" on P1 and P3. For 1M, keep the generated IDs.

- Key: `ascend_950dt_w8a8c8_pd` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_950dt` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w8a8c8_mxfp8`
- Source: [https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.2.md#L892-L1717](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.2.md#L892-L1717)
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `frontend=python`, `spec_decoding` on (`mtp` mode), `reasoning` on, `tool_calling` on, `kv_offload=off`
- Every point rendered as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3/presets/ascend_950dt_w8a8c8_pd.json

### Points

Each point is a delta on the preset; select one with `point=<key>`.

| Point | Select |
|---|---|
| 135K on six hosts (2P1D) (**in use**, default) | `point=standard` |
| 1M on four hosts (1P1D) | `point=long_context` |

### Runbook

At 135K, P0/P1 and P2/P3 are separate PP2 engines. Only P0 and P2 serve HTTP.
The generated commands share an `engine_id` within each pair. Save the P1 and P2
commands as `p1.sh` and `p2.sh`. Apply these edits to `--kv-transfer-config`
and launch the resulting scripts on their respective hosts.

```sh
sed 's/"engine_id":"0"/"engine_id":"1"/' p1.sh > p1-ready.sh
sed 's/"engine_id":"1"/"engine_id":"0"/' p2.sh > p2-ready.sh
```

At [1M](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.2.md#L4532-L5105),
keep the generated IDs. The proxy runs on a separate host and routes
to P0 on 18320 and D0 and D1 on 8000.

In each worker shell, run the following before launch.

```sh
unset HCCL_INTRA_ROCE_ENABLE ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
export ASCEND_PROCESS_LOG_PATH="${LOG_DIR:-$PWD/logs}"
mkdir -p /dev/shm/vllm_metrics "$ASCEND_PROCESS_LOG_PATH"
```

The one-step Docker command uses a private `/dev/shm`. Export the log
path on the host, then insert `--entrypoint /bin/sh` before the image
and replace only `vllm serve` after the image with the following fragment.
Keep the checkpoint and all remaining arguments after `sh`.

```sh
-c 'mkdir -p "$PROMETHEUS_MULTIPROC_DIR" "$ASCEND_PROCESS_LOG_PATH" && exec vllm serve "$@"' sh
```

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

**GLM-5.3** is the newest model in the GLM-5 series — a ~743B-parameter MoE (39B active) from **Z-AI**.
The **default `zai-org/GLM-5.3` checkpoint is native FP8** — BF16 weights live under the suffixed `zai-org/GLM-5.3-BF16` repo.

The FP8 checkpoint fits on a single 8xH200 / 8xH20 node and — with FP8 KV cache — reaches the full 1M-token context on 8xB200.
An NVFP4 checkpoint for Blackwell is published by Inferact (`Inferact/GLM-5.3-NVFP4`).

### Prerequisites

- **vLLM:** a build containing [native GLM5Next support (#62424)](https://github.com/vllm-project/vllm/pull/62424), including the matching Rust frontend binary.
- **Transformers:** 5.15.0 or newer.
- **GPU:** 8xH200 or 8xH20 (141 GB each) for single-node FP8; 8xB200 (180 GB each) for the full 1M context.

### Installation

Use a wheel or container built with #62424 for the Rust commands below.
The older release and hardware-specific image pins record prior model validation;
they need an updated build to use `--tokenizer-mode glm5_next`.

### Frontends

The command builder defaults to **Rust** and adds `--tokenizer-mode glm5_next`.
With `VLLM_USE_RUST_FRONTEND=1`, this selects native GLM5Next chat rendering for
GLM-5.3, including tool calls and reasoning options.

Select **Python** in the command builder, or set `VLLM_USE_RUST_FRONTEND=0`,
to use the Hugging Face renderer on the same build. On older builds that do not
recognize `glm5_next`, also replace `--tokenizer-mode glm5_next` with
`--tokenizer-mode auto`.

### Launching the server

#### FP8 on 8xH200 (standard)

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3 \
  --tokenizer-mode glm5_next \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --speculative-config.method mtp \
  --speculative-config.num_speculative_tokens 5 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name glm-5.3
```

#### FP8 on AMD MI300X/MI325X/MI350X/MI355X

```bash
VLLM_ROCM_USE_AITER=1 \
VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
VLLM_USE_RUST_FRONTEND=1 \
vllm serve zai-org/GLM-5.3 \
  --tokenizer-mode glm5_next \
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

On MI350X/MI355X (gfx950), the command builder also sets `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`,
which runs sparse MLA on AITER's Triton kernel. On vLLM builds that include
[vllm-project/vllm#70230](https://github.com/vllm-project/vllm/pull/70230), this also lets long
prefills shard by token across TP ranks (ShardQ).

Earlier validation on 8x MI325X with `vllm/vllm-openai-rocm:v0.29.0` served
`--max-model-len 524288` at `--gpu-memory-utilization 0.80`, reporting a 1,477,168-token
KV cache and 2.82x maximum concurrency. MTP is healthy there: a mean acceptance length of
2.77 with 5 tokens drafted per step on a ~500-token greedy generation.

On 8x MI350X with the same image and settings, it reports a 2,013,072-token KV cache and
3.84x maximum concurrency, and MTP's mean acceptance length is 3.19 with 5 tokens drafted
per step on a 512-token greedy generation.

#### FP8 on 8x Hygon BW1100 DCU

Select **BW1100 8x** under **Hygon** in the command builder above to generate the full DTK 26.04
`docker run` launch command (`harbor.sourcefind.cn:5443/dcu/admin/base/vllm:0.18.1-ubuntu22.04-dtk26.04-py3.10`).
On 8x BW1100 (144 GiB HBM per DCU, 1152 GiB total), the official `zai-org/GLM-5.3` FP8
checkpoint (704 GiB on disk) runs at TP8 with `VLLM_HCU_USE_FLASHMLA=1` (`FLASHMLA_SPARSE`
attention, `--kv-cache-dtype fp8_ds_mla`, and Triton FP8 MoE). Loaded model weights
(including MTP and TP8 replicated layers) occupy 94.5 GiB per DCU, leaving 35.0 GiB per DCU
for a 601,472-token KV cache (2.00x maximum concurrency at `--max-model-len 300000` and
`--gpu-memory-utilization 0.92`). Note that vLLM 0.18.1 serves with the Python frontend
(ignoring `VLLM_USE_RUST_FRONTEND=1`). Enabling **Speculative Decoding (MTP)** drafts 2 tokens
per step (`num_speculative_tokens: 2`), achieving a measured mean acceptance length of 2.08–2.34
across concurrent chat traffic. For multi-turn chat, pass `"chat_template_kwargs": {"clear_thinking": true}`
so prior turns' reasoning blocks are not re-prefilled.

#### FP8 on 8xB200 (full 1M context)

GLM-5.3 has a native 1M-token window. Whether the full window fits is a KV-cache VRAM
question, so the lever is `--max-num-seqs` — it bounds how many sequences share the KV
budget at once. **Start at 32** and scale with your node's VRAM. FP8 KV cache
(`--kv-cache-dtype fp8_e4m3`, already in the base flags) roughly halves that budget.

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3 \
  --tokenizer-mode glm5_next \
  --kv-cache-dtype fp8_e4m3 \
  --tensor-parallel-size 8 \
  --speculative-config.method mtp \
  --speculative-config.num_speculative_tokens 5 \
  --max-num-seqs 32 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name glm-5.3
```

- **`--max-num-seqs 32`** — the single knob for fitting 1M context; start at 32 and tune it
  to your VRAM (up on headroom, down on OOM).
- **BF16** weights are served from `zai-org/GLM-5.3-BF16` and need multi-node deployment.

#### NVFP4 on Blackwell (B200/B300)

The `Inferact/GLM-5.3-NVFP4` variant is Inferact's NVFP4 re-quantization : only the MoE expert linears drop to NVFP4 while shared experts,
attention, embeddings, and the early dense layers stay BF16. The ~465 GB checkpoint fits comfortably on Blackwell
Select the **NVFP4** variant above (Blackwell-only) or run:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve Inferact/GLM-5.3-NVFP4 \
  --tokenizer-mode glm5_next \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --reasoning-parser glm47 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype fp8_e4m3 \
  --served-model-name glm-5.3-nvfp4
```

#### DSpark (opt-in)

DSpark is an external confidence-scheduled drafter. Serve `zai-org/GLM-5.3` and attach
[RedHatAI/GLM-5.3-speculator.dspark](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dspark)
with eight speculative tokens:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3 \
  --tokenizer-mode glm5_next \
  --tensor-parallel-size 8 \
  --speculative-config '{"method":"dspark","model":"RedHatAI/GLM-5.3-speculator.dspark","num_speculative_tokens":8}'
```

### Reasoning modes

Thinking is always on — the generation prompt opens a `<think>` block unconditionally.
GLM-5.3 offers **three reasoning effort levels** driven by the `reasoning_effort`
field; the default is **`max`**:

| Mode | How to request | Behavior |
|------|----------------|----------|
| **Think Max** (default) | omit `reasoning_effort`, or set `"max"` | Deepest reasoning — hard math, multi-step planning, agentic tasks. Highest token cost. |
| **Think High** | `"reasoning_effort": "high"` | Balanced depth and latency. |
| **Think Low** | `"reasoning_effort": "low"` | Lightest reasoning — simple Q&A, lowest latency and token cost. |

The chat template resolves effort to **`max` unless `reasoning_effort` is explicitly
`"low"` or `"high"`** (any other value falls back to `max`), then injects
`Reasoning Effort: Low|High|Max` into the system prompt. Pass it through
`chat_template_kwargs` or the top-level OpenAI `reasoning_effort` field.

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
msgs = [{"role": "user", "content": "Summarize GLM-5.3 in one sentence."}]

# Think Max (default) — just omit reasoning_effort
client.chat.completions.create(model="glm-5.3", messages=msgs, max_tokens=4096)

# Think High / Think Low — explicitly request the effort level
client.chat.completions.create(
    model="glm-5.3",
    messages=msgs,
    max_tokens=4096,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.3",
    "messages": [{"role": "user", "content": "Summarize GLM-5.3 in one sentence."}],
    "temperature": 1,
    "max_tokens": 4096,
    "chat_template_kwargs": {"reasoning_effort": "high"}
  }'
```

### Client usage

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
response = client.chat.completions.create(
    model="glm-5.3",
    messages=[{"role": "user", "content": "Summarize GLM-5.3 in one sentence."}],
    temperature=1.0,
    max_tokens=256,
)
print(response.choices[0].message.content)
```

### Benchmarking

Add `--no-enable-prefix-caching` to the server command for a clean measurement.

```bash
vllm bench serve \
  --model zai-org/GLM-5.3 \
  --dataset-name random \
  --random-input-len 8000 \
  --random-output-len 1024 \
  --request-rate 10 \
  --num-prompts 32 \
  --ignore-eos
```

> **Note:** pure throughput benchmarks tend to under-report real speed, because MTP's
> acceptance rate is usually low in synthetic runs.

### Troubleshooting

- **FP8 performance:** DeepGEMM is required — it is bundled in vLLM wheels, so no separate install is needed.

### References

- [Model card](https://huggingface.co/zai-org/GLM-5.3)
- [BF16 checkpoint](https://huggingface.co/zai-org/GLM-5.3-BF16)
- [NVFP4 checkpoint (Inferact)](https://huggingface.co/Inferact/GLM-5.3-NVFP4)
- [DSpark draft](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dspark)
- [SourceFind Hygon DCU ModelZoo (GLM-5.3)](https://developer.sourcefind.cn/codes/modelzoo/glm-5.3)

#### GLM-5.3 on Ascend

The A2 PD presets follow the [eight-host examples](https://github.com/vllm-project/vllm-ascend/blob/cb9e65f90cc68b9d7add9b3d1f16e78e7fb96424/docs/source/tutorials/models/GLM5.2.md#glm53-pd-a2).
The other configurations follow the [v0.34.0rc tutorial](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.2.md).
All presets pin vLLM Ascend v0.34.0rc1. Use the Python frontend and keep
thinking enabled. Use the same image and checkpoint on all nodes.
The container overrides for core checkpoints preserve explicit links.
Use the ModelScope checkpoints below for the tutorial configurations.

| Hardware | ModelScope checkpoint | Deployment |
| --- | --- | --- |
| A2 | [W8A8C8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) | Four nodes, DP4 × TP8, 135,000 tokens |
| A3 | [W8A8C8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) | One node, TP16, 32,768 tokens or two nodes, DP8 × TP4, 202,752 tokens |
| 950DT | [W8A8C8 MXFP8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-W8A8C8-mxfp8) | Two nodes, TP8 × PP2, 135,000 tokens |
| 950DT | [W4A4C8 MXFP4](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w4a4c8-mxfp4) | One node, TP8, 135,000 tokens. Review the [accuracy warning](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#glm53-w4a4c8-accuracy-notice) before use. |

Set `HEAD_IP` to the first node's address, `NODE_IP` to each node's
local address and `IFACE_NAME` to its network interface. The A2 and A3
multi-node presets use internal DP load balancing on RPC port 12980.
Keep rank 0 implicit on the API node. Run the other nodes headless.

#### Prefill and Decode disaggregation

| Hardware | Prefill | Decode | Context |
| --- | --- | --- | --- |
| A2, direct or with MemCache | PCP8 × PP4 on four hosts | DP16 × TP2 on four hosts | 200,000 |
| A2, direct | PCP8 × PP4 with DCP8 on four hosts | DP8 × TP4 with DCP4 on four hosts | 1,048,576 |
| A3 | PCP16 × PP2 on two hosts | DP16 × TP2 on two hosts | 135,000 |
| 950DT | Two independent PCP8 × PP2 pairs on four hosts | DP16 × TP1 on two hosts | 135,000 |
| 950DT with MemCache | PCP8 × PP2 on two hosts | DP16 × TP1 on two hosts | 135,000 |
| A3 | TP16 × PP2 with DCP16 on two hosts | DP4 × TP8 with DCP8 on two hosts | 1,048,576 |
| 950DT | PCP8 × PP2 with KVPP on two hosts | DP2 × TP8 with DCP8 on two hosts | 1,048,576 |
| 950DT with MemCache | PCP8 × PP2 without KVPP on two hosts | DP16 × TP1 with HiSparse on two hosts | 1,048,576 |

A2 uses direct PD by default. Select `ascend_a2_w8a8c8_memcache`
for 200K pooling on both roles. For 1M, select `long_context`
under `ascend_a2_w8a8c8_pcp`. This point uses direct transfer only.

A3 Decode uses shared-expert DP. Both 135K direct PD and MemCache
use asynchronous EPLB on A3 Prefill. Check that `cann_ops_transformer`
is installed before using fused MC2 mode 3. MemCache prefetches four
layers. For 4K inputs, choose `input_4k` in the A3 direct preset.

On 950DT, the PD presets set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`.
Follow the preset runbook to create `/dev/shm/vllm_metrics` in each
worker container. The direct 1M point uses KVPP and TP8 Decode.
Select the named pool preset when sharing links. For 135K, choose
`ascend_950dt_w8a8c8_memcache` for pooling on both roles. For
[1M pooling](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.2.md#L5107-L5690),
select `ascend_950dt_w8a8c8_memcache_1m` for MemCache on Prefill only,
MemFabric transfer and DP16 × TP1 HiSparse Decode.

For [direct PD](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#513-prefill-decode-disaggregation),
set the Prefill and Decode node addresses in launch order. Only the
first host of each Prefill group serves HTTP. Select the long-context
point for [1M](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#52-1m-context-configuration).
For [MemCache](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#514-memcache-kv-cache-pool-deployment),
install the MemCache and MemFabric libraries and set their runtime paths
in every launch shell. Use an absolute `MEMCACHE_CONFIG_DIR` on every
host and set `MMC_LOCAL_CONFIG_PATH` inside that directory for each
MemCache worker.
Use the existing pool checks for approved files. To prepare a new pool,
choose unused local file paths and set `MEMCACHE_CONFIG_DIR` on P0 and
the A3 provider host. All clients must reach P0 at `HOST_P0`. Start
MetaService on P0 and any standalone provider before the engines.
Verify saves and loads in the Store logs by repeating a request with
the same prefix.

**950DT pool capacity.** Both presets default to HBM and DRAM. Use
20 GB per worker (160 GB per participating host) on P0 and P1, and also
D0 and D1 for 135K. For the optional [SSD tier](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.2.md#L2782-L2805),
reserve 10 GB more per worker for UBS IO. Set `SSD_DEVICE_PATH` on each
participating host to a dedicated, empty, unmounted block device.
**Starting with `ubsio.standalone.force_new_disk = true` erases that device.**
Set it to `false` before reuse or restart. The SSD configuration uses
eviction thresholds of 40 (high) and 30 (low).
