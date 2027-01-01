# Qwen/Qwen3.8-Flash-Next — vLLM serving recipe

> Qwen4 architecture preview with a 125B-parameter main model, supplemented by an additional 51B N-gram embeddings, with 6B parameters activated per token.

Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_a5_w4a8c8_mxfp` (W4A8C8-MXFP (Ascend 950DT)) · features `spec_decoding` · PD router `ascend` · preset `ascend_950dt_pd`

- Interactive page: https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next?hardware=ascend_950dt&variant=ascend_a5_w4a8c8_mxfp&strategy=pd_cluster&preset=ascend_950dt_pd
- This configuration as JSON: https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next.json?hardware=ascend_950dt&variant=ascend_a5_w4a8c8_mxfp&strategy=pd_cluster&preset=ascend_950dt_pd

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_950dt`
- `variant`: `default`, `fp8`, `bf16`, `mxfp4`, `ascend_w4a8c8`, `ascend_a5_w4a8c8_mxfp`, `ascend_w4a8`
- `strategy`: `single_node_tp`, `single_node_tep`, `single_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding`, `text_only`, `long_context` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.
- `prefill_mode`, `decode_mode`: `tp`, `tep`, `dep`.
- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node.
- `pd_router`: `vllm`, `dynamo`, `smg`, `ascend`. Hardware and pool compatibility applies.
- `pd_connector`: `nixl`, `mooncake`, `mooncake_ascend`, `moriio`. Select independently of the router; catalog hardware/router compatibility still applies.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `a2_single_node` — A2 single service, TP8 (W4A8) (ascend_910b · TP · default): `hardware=ascend_910b&variant=ascend_w4a8&strategy=single_node_tp&preset=a2_single_node`
  - `ascend_a2_w4a8_pd` — A2 W4A8 PD Separation (two-node 1P1D) (ascend_910b · PD · Prefill/decode disaggregation, 141312 context, MTP · default): `hardware=ascend_910b&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a2_w4a8_pd`
  - `a3_single_node` — A3 single service, TP8 (ascend_910c · TP · default): `hardware=ascend_910c&variant=ascend_w4a8c8&strategy=single_node_tp&preset=a3_single_node`
  - `ascend_910c_pd` — A3 W4A8C8 direct 1P1D (one host, TP2xPP4 Prefill + TP2xDP4 Decode) (ascend_910c · PD · default): `hardware=ascend_910c&variant=ascend_w4a8c8&strategy=pd_cluster&preset=ascend_910c_pd`
  - `a5_single_node` — 950DT single service, TP4 (ascend_950dt · TP · default): `hardware=ascend_950dt&variant=ascend_a5_w4a8c8_mxfp&strategy=single_node_tp&preset=a5_single_node`
  - `ascend_950dt_pd` — 950DT W4A8C8-MXFP direct 1P1D (one host, TP2xDP2 Prefill + TP2xDP2 Decode) (ascend_950dt · PD · default): `hardware=ascend_950dt&variant=ascend_a5_w4a8c8_mxfp&strategy=pd_cluster&preset=ascend_950dt_pd`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Requires vLLM >= 0.34.0.

Docker image: `quay.io/ascend/vllm-ascend:nightly-main-a5`

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

Devices on each prefill node: 0, 1, 2, 3.

DP=2 · PP=1 · PCP=1 · TP=2 · 1 node(s) per replica.

#### $PREFILL_NODE_1 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=1024
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export VLLM_HOST_IP=$PREFILL_NODE_1
export HCCL_IF_IP=$PREFILL_NODE_1
export VLLM_ENGINE_READY_TIMEOUT_S=10800
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
vllm serve Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp \
  --host 0.0.0.0 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype mxfp8 \
  --block-size 1792 \
  --kv-cache-dtype-skip-layers 48 \
  --mamba-ssm-cache-dtype bfloat16 \
  --async-scheduling \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --compilation-config '{"cudagraph_mode":"NONE"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":false,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --data-parallel-address $PREFILL_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --served-model-name qwen38-flash-next-a5 \
  --max-model-len 141312 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --port 28088 \
  --data-parallel-rpc-port 13388 \
  --data-parallel-supervisor-port 28090 \
  --enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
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
  --privileged --net=host --shm-size=500g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=auto \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_HOST_IP=$PREFILL_NODE_1 \
  -e HCCL_IF_IP=$PREFILL_NODE_1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=10800 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  quay.io/ascend/vllm-ascend:nightly-main-a5 \
  vllm serve Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp \
  --host 0.0.0.0 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype mxfp8 \
  --block-size 1792 \
  --kv-cache-dtype-skip-layers 48 \
  --mamba-ssm-cache-dtype bfloat16 \
  --async-scheduling \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --compilation-config '{"cudagraph_mode":"NONE"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":false,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --data-parallel-address $PREFILL_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --served-model-name qwen38-flash-next-a5 \
  --max-model-len 141312 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --port 28088 \
  --data-parallel-rpc-port 13388 \
  --data-parallel-supervisor-port 28090 \
  --enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}'
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

Devices on each decode node: 4, 5, 6, 7.

DP=2 · PP=1 · PCP=1 · TP=2 · 1 node(s) per replica.

#### $DECODE_NODE_1 (node rank 0)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_BUFFSIZE=1024
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export VLLM_HOST_IP=$DECODE_NODE_1
export HCCL_IF_IP=$DECODE_NODE_1
export VLLM_ENGINE_READY_TIMEOUT_S=10800
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
vllm serve Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp \
  --host 0.0.0.0 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype mxfp8 \
  --block-size 1792 \
  --kv-cache-dtype-skip-layers 48 \
  --mamba-ssm-cache-dtype bfloat16 \
  --async-scheduling \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --served-model-name qwen38-flash-next-a5 \
  --max-model-len 141312 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --port 28092 \
  --data-parallel-rpc-port 13389 \
  --data-parallel-supervisor-port 28094 \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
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
  --privileged --net=host --shm-size=500g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_PROC_BIND=false \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=auto \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e VLLM_HOST_IP=$DECODE_NODE_1 \
  -e HCCL_IF_IP=$DECODE_NODE_1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=10800 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -e ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
  quay.io/ascend/vllm-ascend:nightly-main-a5 \
  vllm serve Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp \
  --host 0.0.0.0 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype mxfp8 \
  --block-size 1792 \
  --kv-cache-dtype-skip-layers 48 \
  --mamba-ssm-cache-dtype bfloat16 \
  --async-scheduling \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1},"decode":{"dp_size":2,"tp_size":2,"pp_size":1,"pcp_size":1,"dcp_size":1}}}' \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --data-parallel-address $DECODE_NODE_1 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --served-model-name qwen38-flash-next-a5 \
  --max-model-len 141312 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --port 28092 \
  --data-parallel-rpc-port 13389 \
  --data-parallel-supervisor-port 28094 \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}'
```

### Ascend Router

```bash
export ROUTER_PORT="${ROUTER_PORT:-28087}"
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 $PREFILL_NODE_1 --prefiller-ports 28088 28089 --decoder-hosts $DECODE_NODE_1 $DECODE_NODE_1 --decoder-ports 28092 28093
```

## Tuned preset: 950DT W4A8C8-MXFP direct 1P1D (one host, TP2xDP2 Prefill + TP2xDP2 Decode)

Run Prefill (TP2 x DP2) on NPUs 0-3 and Decode (TP2 x DP2) on NPUs 4-7 of one 950DT host. Set PREFILL_NODE_1 and DECODE_NODE_1 to the same service IP.

- Key: `ascend_950dt_pd` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_950dt` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_a5_w4a8c8_mxfp`
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `frontend=python`, `kv_offload=off`, `reasoning` off, `tool_calling` off, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next/presets/ascend_950dt_pd.json

### Runbook

Run both workers on one 950DT host even if the page counts two nodes.
In Endpoints, set `PREFILL_NODE_1` and `DECODE_NODE_1` to the same
reachable service IP and `IFACE_NAME` to its data network interface.
Use NPUs 0-3 for Prefill (`TP2 x DP2`, HTTP ports `28088, 28089`) and
NPUs 4-7 for Decode (`TP2 x DP2`, HTTP ports `28092, 28093`).

1. Start the 950DT container (`--shm-size=500g`, `/dev/ummu` and `/dev/uburma` mapped) and prepare Mooncake.
2. Initialize CANN, AscendNPU IR, and ATB in each serving shell, unset proxy variables, and prepend the Mooncake library path:

   ```bash
   export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"
   ```

   Both roles set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`. If per-rank device isolation causes HIXL automatic discovery to fail with `No endpoint edges generated`, prepare the host HIXL endpoint files, mount `/etc/hixlep`, and add `"ascend_local_comm_res_path":"/etc/hixlep"` to `kv_connector_extra_config` (or launch each DP rank separately with `/etc/hccl/prefill.json` and `/etc/hccl/decode.json` as shown in Section 5.2 of the tutorial).

3. Start Prefill (ports `28088, 28089`) and Decode (ports `28092, 28093`) in separate shells, then verify all four endpoints list `qwen38-flash-next-a5`:

   ```bash
   for port in 28088 28089 28092 28093; do
     curl --fail "http://${PREFILL_NODE_1}:${port}/v1/models" || exit 1
   done
   ```

4. Start the generated Ascend Router (or MindIE Coordinator: `python -m coord --host "${PREFILL_NODE_1}" --port 28087 --prefill "${PREFILL_NODE_1}:28088,28089" --decode "${DECODE_NODE_1}:28092,28093" --dispatch-mode cpcd`) on port `28087` and send a test request:

   ```bash
   curl --fail "http://${PREFILL_NODE_1}:28087/v1/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model":"qwen38-flash-next-a5","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":1024,"temperature":0}'
   ```

## Notes for this configuration

### Optional static kernel for higher decode performance

`enable_static_kernel` is set to `false` by default to shorten cold-start compilation time. To further improve decode performance in long-running deployments, set `"enable_static_kernel": true` under `ascend_compilation_config` in `--additional-config` on single-node services or on the PD Decode role (expect longer initial graph capture and static-kernel compilation).

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) is a
multimodal, ultra-sparse Mixture-of-Experts model. It has 125B parameters, 
including an additional 51B N-gram embedding table, while activating 6B 
parameters per token.

The architecture combines four main ideas:

- **GDN + QSA:** three of every four layers use Gated DeltaNet to compress history;
  the fourth uses Qwen Sparse Attention for precise long-range retrieval.
- **Gated Residual:** four residual branches dynamically control cross-layer reads
  and writes.
- **N-gram Embedding:** a 51B lookup memory adds capacity with little per-token
  compute and can be asynchronously offloaded to host memory. (note that offload
  currently only runs on Nvidia devices)
- **MTP:** the built-in Multi-Token Prediction module supports speculative decoding.

The checkpoint natively supports 262,144 tokens. Qwen reports that QSA reaches up
to 10.2x prefill and 6.6x decode attention-kernel speedups at one million tokens.
On GB300, TEP4 is the recommended full-tray configuration. On an 8x H200 node,
use TEP8 for the official FP8 checkpoint; plain TP8 is incompatible with its
128-wide quantization blocks.

### Prerequisites

- **Runtime:** vLLM 0.30.0 or newer runs the model. This recipe was tuned and
  verified on nightly builds that have since shipped, so use the latest release
  (`vllm/vllm-openai:latest` on NVIDIA, `vllm/vllm-openai-rocm:latest` on AMD).
- **Hardware:** NVIDIA CUDA and AMD ROCm instructions are provided below.
- **FP8 memory:** the checkpoint is 172.78 GiB; it fits on a single GB300 GPU
  (288 GB HBM3e).
- **BF16 memory:** the checkpoint is 335.28 GiB. The validated TP2 configuration
  used about 190 GiB per GB300 GPU.
- **MXFP4 memory:** the AMD Quark MXFP4 checkpoint is 169.8 GiB; it fits on a
  single MI355X GPU (288 GB HBM3E).
- **Host memory for N-gram Embedding offload:** at least 51 GB plus
  runtime headroom.

The Install block above generates the pip and Docker launch flows.

### Serving

#### Recommended FP8 configuration on 4x GB300

Use the official
[`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)
checkpoint tested by this recipe.

```bash
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-seqs 256 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

TEP4 is the recommended full-tray configuration — we recommend it over plain
TP4 because expert parallelism is consistently faster for this model. TP4 and
TEP4 are both validated full-tray configurations, including with MTP3.

To serve BF16, use the `Qwen/Qwen3.8-Flash-Next` checkpoint with the same
arguments.

#### Single-GPU deployment on GB200/GB300

The model fits on a single GPU: the FP8 checkpoint on one GB300 (288 GB
HBM3e), and the NVFP4 variant on GB200 as well. Single-GPU TP1 suits
evaluation and development; multi-GPU TEP remains the recommended deployment
for serving throughput.

#### Recommended FP8 configuration on 8x H200

Use TEP8 with the Triton MoE backend on Hopper:

```bash
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend triton \
  --max-num-seqs 256 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

Plain TP8 is incompatible with the FP8 checkpoint; use TEP8.

#### Recommended FP8 configuration on 8x H100

H100's 80GB/GPU is not enough headroom for the 51B N-gram/PLE embedding table
— it relies on PLE CPU offload, which vLLM enables by default. Use TEP8 with
the Triton MoE backend; as on other hardware, expert parallelism is faster
than plain TP, and plain TP8 is incompatible with the FP8 checkpoint's
128-wide quantization blocks.

```bash
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend triton \
  --max-num-seqs 256 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

Benchmark MTP with SPEED-Bench (`--dataset-name speed_bench`), not `random`.

#### MXFP4 on MI355X

On MI355X, the MXFP4 variant serves AMD's
[`amd/Qwen3.8-Flash-Next-Quark-MXFP4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4)
checkpoint, which quantizes the routed experts to MXFP4 with AMD Quark. The
variant sets:

- `VLLM_ROCM_USE_AITER=1`, which turns on the AITER kernels.
- `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`, which fuses the shared
  expert into the routed-expert MoE kernel.
- `AITER_USE_FLYDSL_MOE_SORTING=1`, which sorts MoE tokens with a FlyDSL
  kernel.
- `--gdn-prefill-backend aiter_flydsl`, which runs Gated DeltaNet prefill
  with a FlyDSL kernel.

The default deployment is TEP8, and the TP strategy runs TP2. The checkpoint
also fits on a single MI355X (288 GB HBM3E), so TP1 with the same flags
serves one replica per GPU; the builder offers one TP size per variant, so
set `--tensor-parallel-size 1` yourself. TP2 leaves more memory for KV cache
and gives slightly lower per-token latency; TP1 gives more throughput per
GPU.

Validated on `vllm/vllm-openai-rocm:nightly-83c078d955cd6e0c63d3b12abe669c8de936a370`
with the builder's TEP8 and TP2 commands, and TP1 as the TP2 command with
`--tensor-parallel-size 1`. GSM8K is 5-shot over 1,319 questions through
chat completions with thinking off; throughput uses random 8k-token prompts
and 1k-token outputs.

| MXFP4 on MI355X | GSM8K | Output tok/s, concurrency 8 / 32 |
| --- | --- | --- |
| TEP8 | 0.965 | 665 / 1831 |
| TP2 | 0.967 | 801 / 1384 |
| TP1 | 0.967 | 751 / 1282 |

For agentic multi-turn traffic, capture prefill CUDA graphs up to 16384
tokens. Most turns add a short prefill on top of a cached prefix, and those
steps then replay a graph instead of launching each kernel:

```bash
--compilation-config '{"max_prefill_cudagraph_capture_tokens": 16384}'
```

Measured on MI355X TP1 with the MXFP4 checkpoint, MTP 3 and
`--max-num-seqs 12`, on the InferenceX AgentX trace at concurrency 12, one
flag apart on the same node and image:

| MI355X TP1 | P90 output tok/s per user | output tok/s per GPU | TTFT P50 |
| --- | --- | --- | --- |
| without | 115.3 | 62,603 | 0.36-0.39 s |
| prefill graphs to 16384 | 122.7 (+6.4%) | 65,034 | 0.29-0.31 s |

GSM8K 5-shot was 0.9765 with the flag and 0.9810 without (stderr 0.004), so
the change is accuracy-neutral. Startup takes about 50 s longer and the
graphs take about 16 GiB from the KV cache. It does not combine with
`--use-replayssm`.

The same flag was measured on the FP8 4x MI355X configuration below: 108.8 to
111.8 P90 output tok/s per user (+2.8%), TTFT P50 0.29 to 0.25 s, GSM8K
0.9788 to 0.9795, with all 69 prefill graphs captured. That was one hour per
arm, so the TP4 gain is smaller and less certain than the TP1 result.

#### BF16 on MI325X

The BF16 variant sets `VLLM_ROCM_USE_AITER=1` and
`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`. With AITER on, Gated DeltaNet
prefill uses the AITER FlyDSL kernel (`requested=auto`), and the shared expert
runs inside the routed-expert MoE kernel.

#### FP8 configuration on a 4x MI355X GPU
```bash
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_MOE=0

vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
--tensor-parallel-size 4 \
--max-model-len auto
```

MTP is opt-in on MI355X; to turn it on, add the option from the MTP
speculative decoding section below.

#### Full native context

The checkpoint advertises a native 262,144-token context, which vLLM uses when
`--max-model-len` is omitted. Startup and bounded evaluation were validated with
this limit configured, but a single 262K-token request was not tested.

#### MTP speculative decoding

Add the following option:

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

#### Offload the 51B N-gram embedding table

Builds containing N-gram Embedding offload can keep the N-gram lookup
memory in host RAM and asynchronously prefetch the required rows. The initial
implementation supports both ModelRunner V1 and V2. PLE CPU offload is required
for DEP, and also required for TP/TEP on 80GB-class GPUs (H100) where the
embedding table alone exceeds available headroom — optional only on GPUs with
more VRAM per rank (H200 and above). vLLM enables it by default; set it
explicitly with `--engram-config '{"cpu_offload":true}'`.

```bash
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 262144 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

#### Extend to one million tokens with YaRN

The checkpoint is native at 262K. For a one-million-token workload, turn on the
**Long Context** feature above: it applies the model card's YaRN RoPE
configuration under `text_config` (where this checkpoint carries
`rope_parameters`) and raises `--max-model-len` to 1,000,000. Evaluate
shorter-context quality before making it the default — static YaRN holds the
scaling factor constant regardless of input length.

### Verifying

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
response = client.chat.completions.create(
    model="Qwen/Qwen3.8-Flash-Next-FP8",
    messages=[{
        "role": "user",
        "content": "Explain how Gated DeltaNet and Qwen Sparse Attention complement each other.",
    }],
    max_tokens=8196,
)
print(response.choices[0].message.content)
```

A correct response should explain that GDN maintains a compact recurrent summary,
while QSA selectively retrieves important regions from the full token history.

### Troubleshooting

- **FP8 on eight GPUs:** use TEP8; plain TP8 is incompatible with this
  checkpoint. TP4 is also supported if GPU memory capacity allows.
- **Mamba-cache capacity error at startup:** keep `--max-num-seqs 256`.
- **Runtime OOM on large multimodal batches:** lower `--max-num-batched-tokens`
  or `--limit-mm-per-prompt`. On CUDA and ROCm, vLLM sizes the KV cache from
  memory measured after warmup, so leave `--gpu-memory-utilization` unset
  unless the GPU is shared
  ([details](https://docs.vllm.ai/en/latest/configuration/optimization/#gpu-memory-utilization)).
- **Out of memory while loading:** enable N-gram Embedding CPU offload, increase
  TP size, or reduce `--max-model-len` to reserve less KV cache. On 4x H100
  80GB, plain TP4 OOMs at engine startup without PLE CPU offload — keep the
  default `--engram-config '{"cpu_offload":true}'`.
- **XPU/TPU startup error:** these platforms are not supported by the initial
  implementation.
- **Pipeline-parallel startup error:** N-gram Embedding does not initially support
  pipeline parallelism; use single-node TP or TEP instead.
- **DEP startup failure:** DEP requires PLE CPU offload (on by default); DEP
  without it is not supported.
- **MTP memory pressure:** reduce `num_speculative_tokens` below 3.
- **PLE:** a network layer that injects N-gram Embeddings into the main model. 

### KV cache offloading

Offloading is available upstream since vLLM v0.30.0 ([vllm-project/vllm#57145](https://github.com/vllm-project/vllm/pull/57145)).
Validation used [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) on 4×H200 (TP4),
vLLM commit `d1b4028d7e`, the Python frontend, `--enforce-eager`,
`--max-model-len 16384`, `--max-num-seqs 16` and `--max-num-batched-tokens 8192`.
Qwen validation used the FP8 variant with `--limit-mm-per-prompt '{"image":0,"video":0}'`.
Validation used `TieringOffloadingSpec`: 8 GiB total CPU tier, `blocks_per_chunk: 1`,
a persistent filesystem `root_dir`, eight read/write threads and `PYTHONHASHSEED=0`.
Three CPU-tier reloads and three filesystem reloads after restarting the server passed.
Reloaded responses matched the cold output, including the reasoning field.
The five-shot GSM8K diagnostic scored 31/32; this is a small sample, not the full benchmark.
These results cover this text-only configuration, not the builder's larger tier/chunk defaults or other variants.

### References

- [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- [Qwen3.8-Flash-Next FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)
- [Qwen3.8-Flash-Next: A New Architecture, Towards Ultimate Cost-Efficiency](https://qwen.ai/blog?id=qwen3.8-flash-next)
- [Qwen3-Next recipe](../Qwen3-Next-80B-A3B-Instruct)

#### Ascend deployment

This overlay aligns with the `Qwen3.8-Flash-Next` deployment tutorial across **Atlas A2**
(`ascend_910b`), **Atlas A3** (`ascend_910c`), and **Ascend 950DT** (`ascend_950dt`):

- **Atlas A3 (`ascend_910c`, default `W4A8C8`)**: `Eco-Tech/Qwen3.8-Flash-Next-w4a8c8` on
  `quay.io/ascend/vllm-ascend:nightly-main-a3` (`--shm-size=128g`). Single-host 1P1D runs
  Prefill (`TP2 x PP4 x DP1`, PCP1, port `18347`) on NPUs `0-7` and Decode (`TP2 x PP1 x DP4`,
  port `18348`) on NPUs `8-15` over `MooncakeConnectorV2`, fronted by the Ascend Router on
  port `18349`.
- **Ascend 950DT (`ascend_950dt`, default `W4A8C8-MXFP`)**:
  `Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp` on `quay.io/ascend/vllm-ascend:nightly-main-a5`
  (`--shm-size=500g`, `--kv-cache-dtype mxfp8`, `--block-size 1792`,
  `--kv-cache-dtype-skip-layers 48`, `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`). Single-host
  1P1D runs Prefill (`TP2 x DP2`, ports `28088, 28089`) on NPUs `0-3` and Decode (`TP2 x DP2`,
  ports `28092, 28093`) on NPUs `4-7`, fronted by the Ascend Router or MindIE Coordinator on
  port `28087`.
- **Atlas A2 (`ascend_910b`, default `W4A8`)**: `Eco-Tech/Qwen3.8-Flash-Next-w4a8` on
  `quay.io/ascend/vllm-ascend:nightly-main` (`--shm-size=128g`), supporting single-node `TP8`
  and two-node 1P1D (`TP4 x PP2` Prefill on node 1 + `TP2 x DP4` Decode on node 2).

`enable_static_kernel` is set to `false` across all presets by default to avoid multi-hour
cold-start compilation; enable `"enable_static_kernel": true` on Decode or single-node services
when tuning steady-state decode throughput.

##### Two-node A2 1P1D prerequisites and placeholders

- **`--shm-size 128g` and `/etc/hccn.conf`**: the decode pool's Engram table (51B rows)
  consumes ~95.4 GiB in `/dev/shm` across two TP shards; mount `-v /etc/hccn.conf:/etc/hccn.conf:ro`
  on both nodes for Mooncake RoCE P2P transfer.
- **Communication environment** (set explicitly on multi-homed hosts if auto-detection mismatches):

  ```bash
  export VLLM_HOST_IP=<this-node-ip> HCCL_IF_IP=<this-node-ip>
  export HCCL_SOCKET_IFNAME=<business-nic>
  export GLOO_SOCKET_IFNAME=<business-nic> TP_SOCKET_IFNAME=<business-nic>
  export no_proxy=localhost,127.0.0.1,<prefill-ip>,<decode-ip>
  export NO_PROXY=$no_proxy
  ```

- **Placeholders in PD commands**: `$PREFILL_NODE_1` (Prefill host IP; on single-host A3/950DT
  1P1D, set both `$PREFILL_NODE_1` and `$DECODE_NODE_1` to the same host service IP),
  `$DECODE_NODE_1` (Decode host IP), `$DECODE_DP_RPC_PORT` (free TCP port for external DP
  coordination on A2 Decode, e.g. `13345`), `$IFACE_NAME` (data NIC owning the service IP),
  and `$ROUTER_PORT` (router listening port).
