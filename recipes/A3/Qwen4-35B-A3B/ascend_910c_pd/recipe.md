# Qwen/Qwen4-35B-A3B — vLLM serving recipe

> Qwen4 multimodal MoE (35B with 3B active, plus 20B N-gram embeddings and 2B MTP) with a native NVFP4 KV cache, built-in MTP and a 1M-token context window

Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 2 nodes total · variant `ascend_w4a8c8` (W4A8C8 (Ascend 910C)) · features `tool_calling`, `reasoning`, `spec_decoding` · PD router `ascend` · preset `ascend_910c_pd`

- Interactive page: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=ascend_910c&variant=ascend_w4a8c8&strategy=pd_cluster&preset=ascend_910c_pd
- This configuration as JSON: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.json?hardware=ascend_910c&variant=ascend_w4a8c8&strategy=pd_cluster&preset=ascend_910c_pd

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910c`
- `variant`: `default`, `bf16`, `nvfp4`, `w8a8`, `mlx_oq4e`, `ascend_w4a8`, `ascend_w4a8c8`, `ascend_a5_w4a8c8_mxfp`
- `strategy`: `single_node_tp`, `single_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding`, `text_only`, `hisparse` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated nodes per instance in each role.
- `prefill_mode`, `decode_mode`: `tp`, `dep`.
- `prefill_instance`, `decode_instance`: zero-based instance index in the preset's role list. `instances[].node_commands[]` includes every instance and node.
- `prefill_rank`, `decode_rank`: zero-based node index within the selected instance. `node_commands[]` includes that instance's nodes.
- This preset uses `pd_router=ascend` and `pd_connector=mooncake_ascend` for its instance lists.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `mi355x_agentic` — Agentic: prefill graphs + probabilistic MTP drafts (mi355x · TP · Agentic multi-turn (AgentX traces) · opt-in): `hardware=mi355x&variant=bf16&strategy=single_node_tp&preset=mi355x_agentic`
  - `ascend_910b_measured` — Measured config - single-node TP2 + EP (MTP, W4A8) (ascend_910b · TP · default): `hardware=ascend_910b&variant=ascend_w4a8&strategy=single_node_tp&preset=ascend_910b_measured`
  - `ascend_910b_bf16_measured` — Measured config - single-node TP2 + EP (MTP, BF16) (ascend_910b · TP · opt-in): `hardware=ascend_910b&variant=bf16&strategy=single_node_tp&preset=ascend_910b_bf16_measured`
  - `a3_single_node` — A3 single service (W4A8C8, TP2) (ascend_910c · TP · default): `hardware=ascend_910c&variant=ascend_w4a8c8&strategy=single_node_tp&preset=a3_single_node`
  - `ascend_910c_pd` — A3 W4A8C8 direct 1P1D (one host, PP2 Prefill + DP2 Decode) (ascend_910c · PD · default): `hardware=ascend_910c&variant=ascend_w4a8c8&strategy=pd_cluster&preset=ascend_910c_pd`
  - `a5_single_node` — 950DT single service (W4A8C8-MXFP, TP1) (ascend_950dt · TP · default): `hardware=ascend_950dt&variant=ascend_a5_w4a8c8_mxfp&strategy=single_node_tp&preset=a5_single_node`
  - `ascend_950dt_pd` — 950DT W4A8C8 MXFP8 direct 1P1D (one host) (ascend_950dt · PD · default): `hardware=ascend_950dt&variant=ascend_a5_w4a8c8_mxfp&strategy=pd_cluster&preset=ascend_950dt_pd`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8c8).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Requires vLLM >= 0.36.0.

Docker image: `quay.io/ascend/vllm-ascend:nightly-main-a3`

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

Devices on each prefill node: 0, 1.

DP=1 · PP=2 · PCP=1 · TP=1 · 1 node(s) per replica.

#### Instance 1 · engine_id "0"

##### $PREFILL_NODE_1 (node rank 0)

```bash
export PYTHONHASHSEED=0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_PLE_BACKEND=torch
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_LOGGING_LEVEL=INFO
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ACL_OP_INIT_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_HOST_IP="$PREFILL_NODE_1"
export HCCL_IF_IP="$PREFILL_NODE_1"
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_USE_FASTOKENS=1
export HCCL_BUFFSIZE=1024
export HCCL_NPU_SOCKET_PORT_RANGE=62400-62499
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1
vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
  --trust-remote-code \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"33470","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_buffer_device":"npu","engine_id":"0"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --served-model-name Qwen4-35B-A3B-C8 \
  --generation-config auto \
  --quantization ascend \
  --kv-cache-dtype auto \
  --max-model-len 135168 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-ssm-cache-dtype bfloat16 \
  --prefix-match-unit 128 \
  --host $PREFILL_NODE_1 \
  --port 18347 \
  --data-parallel-address $PREFILL_NODE_1 \
  --data-parallel-rpc-port 19345 \
  --master-addr $PREFILL_NODE_1 \
  --master-port 29450 \
  --enable-prefix-caching \
  --enforce-eager \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=128g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ASCEND_PLE_BACKEND=torch \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_LOGGING_LEVEL=INFO \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e ACL_OP_INIT_MODE=1 \
  -e ASCEND_ENABLE_USE_FABRIC_MEM=1 \
  -e PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_HOST_IP="$PREFILL_NODE_1" \
  -e HCCL_IF_IP="$PREFILL_NODE_1" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=2400 \
  -e VLLM_USE_FASTOKENS=1 \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=62400-62499 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
  quay.io/ascend/vllm-ascend:nightly-main-a3 \
  vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
  --trust-remote-code \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"33470","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_buffer_device":"npu","engine_id":"0"}' \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 2 \
  --served-model-name Qwen4-35B-A3B-C8 \
  --generation-config auto \
  --quantization ascend \
  --kv-cache-dtype auto \
  --max-model-len 135168 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-ssm-cache-dtype bfloat16 \
  --prefix-match-unit 128 \
  --host $PREFILL_NODE_1 \
  --port 18347 \
  --data-parallel-address $PREFILL_NODE_1 \
  --data-parallel-rpc-port 19345 \
  --master-addr $PREFILL_NODE_1 \
  --master-port 29450 \
  --enable-prefix-caching \
  --enforce-eager \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}'
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

Devices on each decode node: 2, 3.

DP=2 · PP=1 · PCP=1 · TP=1 · 1 node(s) per replica.

#### Instance 1 · engine_id "2"

##### $DECODE_NODE_1 (node rank 0)

```bash
export PYTHONHASHSEED=0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_PLE_BACKEND=torch
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_LOGGING_LEVEL=INFO
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ACL_OP_INIT_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export TP_SOCKET_IFNAME="$IFACE_NAME"
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_HOST_IP="$DECODE_NODE_1"
export HCCL_IF_IP="$DECODE_NODE_1"
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=false
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=1536
export HCCL_NPU_SOCKET_PORT_RANGE=62500-62599
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=2,3
vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
  --trust-remote-code \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"33480","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_buffer_device":"npu","engine_id":"2"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --served-model-name Qwen4-35B-A3B-C8 \
  --generation-config auto \
  --quantization ascend \
  --kv-cache-dtype auto \
  --max-model-len 135168 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-ssm-cache-dtype bfloat16 \
  --prefix-match-unit 128 \
  --host $DECODE_NODE_1 \
  --port 18348 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port 19346 \
  --master-addr $DECODE_NODE_1 \
  --master-port 29460 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci2 --device /dev/davinci3 --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=128g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTHONHASHSEED=0 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ASCEND_PLE_BACKEND=torch \
  -e VLLM_KV_CACHE_LAYOUT=BLHNC \
  -e VLLM_LOGGING_LEVEL=INFO \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e ACL_OP_INIT_MODE=1 \
  -e ASCEND_ENABLE_USE_FABRIC_MEM=1 \
  -e PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True \
  -e GLOO_SOCKET_IFNAME="$IFACE_NAME" \
  -e TP_SOCKET_IFNAME="$IFACE_NAME" \
  -e HCCL_SOCKET_IFNAME="$IFACE_NAME" \
  -e VLLM_HOST_IP="$DECODE_NODE_1" \
  -e HCCL_IF_IP="$DECODE_NODE_1" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=4800 \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e OMP_PROC_BIND=false \
  -e HCCL_BUFFSIZE=768 \
  -e HCCL_BUFFSIZE_EP=1536 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=62500-62599 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -e ASCEND_RT_VISIBLE_DEVICES=2,3 \
  quay.io/ascend/vllm-ascend:nightly-main-a3 \
  vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
  --trust-remote-code \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"33480","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1,"pp_size":2,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":1,"pp_size":1,"pcp_size":1,"dcp_size":1}},"kv_buffer_device":"npu","engine_id":"2"}' \
  --tensor-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --served-model-name Qwen4-35B-A3B-C8 \
  --generation-config auto \
  --quantization ascend \
  --kv-cache-dtype auto \
  --max-model-len 135168 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-ssm-cache-dtype bfloat16 \
  --prefix-match-unit 128 \
  --host $DECODE_NODE_1 \
  --port 18348 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-rpc-port 19346 \
  --master-addr $DECODE_NODE_1 \
  --master-port 29460 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
```

### Ascend Router

```bash
export ROUTER_PORT="${ROUTER_PORT:-18510}"
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 18347 --decoder-hosts $DECODE_NODE_1 --decoder-ports 18348
```

## Tuned preset: A3 W4A8C8 direct 1P1D (one host, PP2 Prefill + DP2 Decode)

Run Prefill (PP2/TP1/DP1) on NPUs 0,1 and Decode (DP2/TP1/PP1) on NPUs 2,3 of one A3 host. Set PREFILL_NODE_1 and DECODE_NODE_1 to the same service IP.

- Key: `ascend_910c_pd` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_910c` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w4a8c8`
- Source: [Qwen4-35B-A3B deployment tutorial](https://github.com/vllm-project/vllm-ascend/blob/cd5e4c3c6ff136f9f0a514e1d8a5662f58780e46/docs/source/tutorials/models/Qwen4-35B-A3B.md#L468) (revision `cd5e4c3c6ff1`)
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `frontend=python`, `kv_offload=off`, `reasoning` on, `tool_calling` on, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B/presets/ascend_910c_pd.json

### Runbook

Run both workers on one A3 host even if the page counts two nodes.
In Endpoints, set `PREFILL_NODE_1` and `DECODE_NODE_1` to the same
reachable service IP and `IFACE_NAME` to its data network interface.
Use NPUs 0,1 for Prefill (PP2/TP1/DP1) and NPUs 2,3 for Decode (DP2/TP1/PP1).

1. Start the container with host `/etc/hccn.conf` mounted read-only and prepare [Mooncake](https://github.com/vllm-project/vllm-ascend/blob/cd5e4c3c6ff136f9f0a514e1d8a5662f58780e46/docs/source/tutorials/models/Qwen4-35B-A3B.md#L313-L315).
2. Initialize CANN and ATB in each serving shell, unset proxy variables, and prepend the Mooncake library path:

   ```bash
   export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"
   ```

3. Start Prefill (port `18347`, NPUs `0,1`) and Decode (port `18348`, NPUs `2,3`) in separate shells, then verify both backends list `Qwen4-35B-A3B-C8`:

   ```bash
   curl --fail "http://${PREFILL_NODE_1}:18347/v1/models"
   curl --fail "http://${DECODE_NODE_1}:18348/v1/models"
   ```

4. Start the Ascend Router on port `18510` and send a test request:

   ```bash
   curl --fail "http://${PREFILL_NODE_1}:18510/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model":"Qwen4-35B-A3B-C8","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
   ```

## Notes for this configuration

### A3 W4A8C8 setup

Start the [tutorial container](https://github.com/vllm-project/vllm-ascend/blob/a11c6e82cd8d9f203d703f2a0daba670a4b3425f/docs/source/tutorials/models/Qwen4-35B-A3B.md#L72-L87) with `docker run`, 128g of shared memory, and the `hccn_tool` mount. Mount `/etc/hccn.conf` read-only for P/D. The mount is optional for colocated service.
Inside the container, initialize CANN and ATB. Set `LOCAL_SERVICE_IP` to the host IP and `SERVICE_NIC` to the host interface. Unset `http_proxy`, `https_proxy`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, and `all_proxy`.
Run the [QSA/GBSA import check](https://github.com/vllm-project/vllm-ascend/blob/a11c6e82cd8d9f203d703f2a0daba670a4b3425f/docs/source/tutorials/models/Qwen4-35B-A3B.md#L127-L133) in the serving shell, then run the generated shell `vllm serve` command in that shell.
The colocated preset uses two dies on one A3 card. It accepts text or one 448×448 image, with video disabled.

Check the colocated service from the serving host:

```bash
curl --fail http://127.0.0.1:18440/v1/models
```

### Optional static kernel for higher decode performance

For PD disaggregation, `enable_static_kernel` is set to `false` on Decode by default to shorten cold-start compilation time. To further improve decode performance in long-running deployments, set `"enable_static_kernel": true` under `ascend_compilation_config` in Decode's `--additional-config` (expect longer initial graph capture and static-kernel compilation).

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a multimodal
Mixture-of-Experts model: 35B parameters with 3B activated, plus 20B N-gram
embeddings and a 2B MTP module, with a native 1,048,576-token context
window. Highlights from the model card:

- **Efficient architecture:** the Qwen4 architecture, introduced in
  [Qwen3.8-Flash-Next](../Qwen3.8-Flash-Next), interleaves Gated DeltaNet
  linear attention with Qwen Sparse Attention (3:1) for fast long-context
  inference and a small cache. N-gram embeddings add quality without extra
  compute or GPU memory.
- **Long-horizon agentic work:** stronger sustained, multi-step task
  delivery, and stronger coding for visual and creative deliverables.
- **Token efficiency:** more concise thinking at every effort level and
  fewer rounds per task.

### Native NVFP4 KV cache

The model is trained with quantization-aware training for a native NVFP4 KV
cache (`--kv-cache-dtype nvfp4`), about 3.6x smaller than BF16 K/V; the QSA
indexer cache uses FP8 (`--attention-config.indexer_kv_dtype fp8`).

### Prerequisites

- **Hardware:** one NVIDIA GPU, such as H200 or datacenter Blackwell (B200,
  B300, GB200, GB300), one AMD MI350X or MI355X, one Hygon BW1100 HCU
  (96 GB, W8A8), one Zhenwu M890 PPU, or two Zhenwu 810E PPUs
  (TP2 with expert parallelism); H100 and DGX Spark (GB10) fit
  the FP8 checkpoint.
  GPU-resident weights take 39.7 GB (FP8) or 72.7 GB (BF16).
- **Host memory:** 20.5 GB (FP8) or 41 GB (BF16) for the N-gram table, which
  is offloaded to host RAM by default, plus runtime headroom.
- **vLLM:** the `vllm/vllm-openai:qwen4` Docker image or a nightly wheel
  on NVIDIA, `vllm/vllm-openai-rocm:qwen4` on AMD MI350X and MI355X,
  the Hygon HCU image on BW1100, and the Zhenwu PPU image on M890 and 810E.

### Serving notes

- **Context length:** `--max-model-len auto` uses the full window when KV
  cache allows and otherwise lowers it to fit (logged at startup); pass an
  explicit `--max-model-len` to pin a limit.
- **Features:** tool calling and reasoning use the `qwen4` parsers on both
  the Rust and Python frontends; MTP supports 3 draft tokens; enable
  **Text only** to skip the vision encoder for text-only workloads.
- **Startup speed:** on NVIDIA, `--disable-flashinfer-autotune` speeds up
  startup; remove it for the best prefill speed.
- **DGX Spark (GB10):** the NVFP4 K/V cache needs a nightly build, so the
  Docker command uses the nightly image; the `qwen4` image predates
  NVFP4 QSA support on SM121 and needs `--kv-cache-dtype fp8`. The vision
  encoder needs an R595+ driver (CUDA 13.2). GPU and CPU share memory, so
  `--gpu-memory-utilization 0.75` leaves room for the host.
- **RedHatAI NVFP4:** the `redhat_nvfp4` variant quantizes routed experts to
  NVFP4 and other eligible linear layers to FP8. It also enables the native
  NVFP4 QSA K/V cache; DGX Spark uses the nightly image for SM121 support.
- **RTX PRO 6000:** add `"draft_lm_head_quantization":"nvfp4"` to
  `--speculative-config` to speed up decode: MTP drafts with an NVFP4
  `lm_head` while the target still verifies with its BF16 head, so the
  output distribution is unchanged.
- **MI350X / MI355X:** both checkpoints serve the routed experts as MXFP4. The
  default command serves the BF16 checkpoint with `--quantization mxfp4`,
  which quantizes them at load; its `--quantization-config` keeps attention
  and the other linear layers in BF16. The FP8 command re-quantizes its
  block-FP8 experts (`--quantization-config '{"moe":"mxfp4"}'`) and keeps
  the other layers FP8 as shipped. AITER kernels are on
  (`VLLM_ROCM_USE_AITER=1`). MTP drafts with an FP8 `lm_head`
  (`draft_lm_head_quantization`). `--monokernel` runs decode steps of up to
  16 rows (4 requests with MTP) as persistent kernel launches, -22% per
  decode step at concurrency 1; larger steps and prefill take the standard
  path, so it stays on for every workload. On MI355X the command also
  captures prefill CUDA graphs up to 8192 tokens instead of 512
  (`max_prefill_cudagraph_capture_tokens`), -65% time to first token for a
  1,500-token prompt at concurrency 1, for 0.6 GiB of graph memory.
- **Zhenwu:** M890 (TP1) serves BF16 and FP8 on the Zhenwu PPU image.
  810E (TP2 with expert parallelism) offers BF16 only.
- **Hygon:** BW1100 (TP1) serves W8A8 on the HCU/DTK image.

### Client usage

- **Thinking:** set `reasoning_effort` to `xhigh`, `high` (default),
  `low`, or `none` to turn thinking off.
- **Sampling:** thinking mode uses `temperature=1.0`, `top_p=0.95`,
  `top_k=20` (the checkpoint default); with thinking off, use
  `temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty=1.5`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}},
            {"type": "text", "text": "Summarize this chart."},
        ],
    }],
    reasoning_effort="high",  # xhigh / high / low; "none" (not "off") disables thinking
)
print(resp.choices[0].message.content)
```

### References

- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
- [RedHatAI Qwen4-35B-A3B-NVFP4](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4)
- [Hygon SlimQuant W8A8 checkpoint (ModelScope)](https://www.modelscope.cn/models/hygon/Qwen4-35B-A3B-channel-w8a8-slimquant)
- [HCU plugin source](https://github.com/guanyu1998/vllm-plugin-das)

#### Huawei Atlas 800I A2 (Ascend 910B) W4A8 (vLLM Ascend)

Verified with `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` (A2 image) on Atlas 800I A2 (Ascend 910B), TP2, W4A8 (ModelSlim) checkpoint via ModelScope. Reference: official A2 deployment tutorial.

```bash
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export OMP_PROC_BIND=false
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --data-parallel-size 1 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --served-model-name qwen4-35B \
  --max-num-seqs 32 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-prefix-caching \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, "enable_shared_expert_dp": true}'
```
