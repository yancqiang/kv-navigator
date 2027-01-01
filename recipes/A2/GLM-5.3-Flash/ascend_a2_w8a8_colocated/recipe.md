# zai-org/GLM-5.3-Flash — vLLM serving recipe

> GLM-5.3-Flash is a 320B-total / 18B-active multimodal MoE with hybrid KDA and sparse MLA attention, native FP8 weights, MTP, and a 1M-token context window.

Configuration: hardware `ascend_910b` (8× Ascend 910B) · strategy `multi_node_dep` (Multi-Node Data + Expert Parallel) · 2 nodes · variant `ascend_w8a8` (W8A8 (Ascend)) · features `spec_decoding` · preset `ascend_a2_w8a8_colocated`

- Interactive page: https://recipes.vllm.ai/zai-org/GLM-5.3-Flash?hardware=ascend_910b&variant=ascend_w8a8&strategy=multi_node_dep&nodes=2&preset=ascend_a2_w8a8_colocated
- This configuration as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3-Flash.json?hardware=ascend_910b&variant=ascend_w8a8&strategy=multi_node_dep&nodes=2&preset=ascend_a2_w8a8_colocated

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910c`, `ascend_910b`
- `variant`: `default`, `nvfp4`, `bf16`, `ascend_w8a8`, `ascend_w8a8_mxfp8`
- `strategy`: `single_node_tp`, `single_node_tep`, `single_node_dep`, `multi_node_tp`, `multi_node_tp_pp`, `multi_node_tep`, `multi_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.
- `prefill_mode`, `decode_mode`: `tp`, `tep`, `dep`.
- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node.
- `pd_router`: `vllm`, `dynamo`, `smg`, `ascend`. Hardware and pool compatibility applies.
- `pd_connector`: `nixl`, `mooncake`, `mooncake_ascend`, `moriio`. Select independently of the router; catalog hardware/router compatibility still applies.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `h200_dep_mega_moe` — Mega MoE (h200 · DEP · opt-in): `hardware=h200&strategy=single_node_dep&preset=h200_dep_mega_moe`
  - `ascend_910b_core_python` — A2 core checkpoints (Python) (ascend_910b · default): `hardware=ascend_910b&preset=ascend_910b_core_python`
  - `ascend_910c_core_python` — A3 core checkpoints (Python) (ascend_910c · default): `hardware=ascend_910c&preset=ascend_910c_core_python`
  - `ascend_950dt_core_python` — 950DT core checkpoints (Python) (ascend_950dt · default): `hardware=ascend_950dt&preset=ascend_950dt_core_python`
  - `ascend_a2_w8a8_colocated` — A2 W8A8 · 2 nodes · TP8 × DP2 (ascend_910b · Multi-node DEP · default): `hardware=ascend_910b&variant=ascend_w8a8&strategy=multi_node_dep&nodes=2&preset=ascend_a2_w8a8_colocated`
  - `ascend_a2_w8a8_pd` — A2 W8A8 · 2P + 2D · external Prefill DP (ascend_910b · PD · default): `hardware=ascend_910b&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a2_w8a8_pd`
  - `ascend_a2_w8a8_memcache_pd` — A2 W8A8 · 2P + 2D · Memcache (ascend_910b · PD · opt-in): `hardware=ascend_910b&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a2_w8a8_memcache_pd`
  - `ascend_a3_w8a8_single` — A3 W8A8 · TP16 on one node (ascend_910c · TEP · default): `hardware=ascend_910c&variant=ascend_w8a8&strategy=single_node_tep&preset=ascend_a3_w8a8_single`
  - `ascend_a3_w8a8_pd` — A3 W8A8 · PCP16 Prefill and DP16 Decode (ascend_910c · PD · default): `hardware=ascend_910c&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a3_w8a8_pd`
  - `ascend_a3_w8a8_memcache_pd` — A3 W8A8 · PCP16 Prefill and DP16 Decode with Memcache (ascend_910c · PD · opt-in): `hardware=ascend_910c&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a3_w8a8_memcache_pd`
  - `ascend_a5_w8a8_mxfp8_single` — 950DT W8A8 MXFP8 · TP8 with EP (ascend_950dt · TEP · default): `hardware=ascend_950dt&variant=ascend_w8a8_mxfp8&strategy=single_node_tep&preset=ascend_a5_w8a8_mxfp8_single`
  - `ascend_a5_w8a8_mxfp8_pd` — 950DT W8A8 MXFP8 · 1P1D (ascend_950dt · PD · default): `hardware=ascend_950dt&variant=ascend_w8a8_mxfp8&strategy=pd_cluster&preset=ascend_a5_w8a8_mxfp8_pd`
  - `ascend_a5_w8a8_mxfp8_memcache_pd` — 950DT W8A8 MXFP8 · 1P1D with Memcache (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=ascend_w8a8_mxfp8&strategy=pd_cluster&preset=ascend_a5_w8a8_mxfp8_memcache_pd`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Docker build: vLLM 0.34.0.

For non-pooled A2 containers add `-v /etc/hccn.conf:/etc/hccn.conf:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro -v /usr/local/sbin:/usr/local/sbin:ro` before the image name. Check the host path to npu-smi.

Docker image: `quay.io/ascend/vllm-ascend:v0.34.0rc1`

## Serve

Run one command per node: the head (node rank 0) plus 1 worker. Each node's command differs — don't replay one on every node.

### Head (node 0)

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_V2_MODEL_RUNNER=1
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export NCCL_SOCKET_IFNAME=$IFACE_NAME
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_IF_IP=$NODE_IP
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-Flash-w8a8 \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --enable-expert-parallel \
  --data-parallel-size 2 \
  --data-parallel-address $HEAD_IP \
  --host 0.0.0.0 \
  --port 8000 \
  --api-server-count 1 \
  --data-parallel-rpc-port 12321 \
  --tensor-parallel-size 8 \
  --data-parallel-size-local 1 \
  --max-model-len 133120 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.85 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":true}'
```

### Node 1

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_V2_MODEL_RUNNER=1
export GLOO_SOCKET_IFNAME=$IFACE_NAME
export NCCL_SOCKET_IFNAME=$IFACE_NAME
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export TP_SOCKET_IFNAME=$IFACE_NAME
export HCCL_SOCKET_IFNAME=$IFACE_NAME
export HCCL_IF_IP=$NODE_IP
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/GLM-5.3-Flash-w8a8 \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --enable-expert-parallel \
  --data-parallel-size 2 \
  --data-parallel-address $HEAD_IP \
  --data-parallel-start-rank 1 \
  --host 0.0.0.0 \
  --port 8000 \
  --data-parallel-rpc-port 12321 \
  --tensor-parallel-size 8 \
  --data-parallel-size-local 1 \
  --max-model-len 133120 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.85 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --headless
```

Docker equivalent:

```bash
# Head
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=500g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e GLOO_SOCKET_IFNAME=$IFACE_NAME \
  -e NCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e HCCL_BUFFSIZE=1024 \
  -e VLLM_RPC_TIMEOUT=3600000 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e HCCL_EXEC_TIMEOUT=3600 \
  -e HCCL_CONNECT_TIMEOUT=1200 \
  -e TP_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_SOCKET_IFNAME=$IFACE_NAME \
  -e HCCL_IF_IP=$NODE_IP \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1 \
  vllm serve Eco-Tech/GLM-5.3-Flash-w8a8 \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --enable-expert-parallel \
  --data-parallel-size 2 \
  --data-parallel-address $HEAD_IP \
  --host 0.0.0.0 \
  --port 8000 \
  --api-server-count 1 \
  --data-parallel-rpc-port 12321 \
  --tensor-parallel-size 8 \
  --data-parallel-size-local 1 \
  --max-model-len 133120 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.85 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":true}'
```

## Tuned preset: A2 W8A8 · 2 nodes · TP8 × DP2

Two 8-NPU A2 hosts share one API endpoint. Each host runs one TP8 rank with MTP3.

- Key: `ascend_a2_w8a8_colocated` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_910b` · strategy `multi_node_dep` (Multi-Node Data + Expert Parallel) · variants `ascend_w8a8`
- Source: [GLM-5.3-Flash §5.2 · A2](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html#glm53-flash-5-2-a2) (revision `ce59f5c57770`)
- vLLM image: `quay.io/ascend/vllm-ascend:v0.34.0rc1` (the Docker command above uses it)
- Builder choices it implies (already in the command above): `frontend=python`, `nodes=2`, `kv_offload=off`, `reasoning` off, `tool_calling` off, `spec_decoding` on (`mtp` mode)
- Every point rendered as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3-Flash/presets/ascend_a2_w8a8_colocated.json

### Runbook

Use two 8-NPU A2 servers with one TP8 rank each. Set HEAD_IP to node 0 on both servers, and set NODE_IP and IFACE_NAME locally. Start node 0 with `--api-server-count 1` and run node 1 headless. Send requests to node 0 on port 8000.

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

GLM-5.3-Flash is a multimodal mixture-of-experts model with approximately 321B
total parameters and 18B active parameters per token. Its 45-layer language model
combines KDA linear-attention layers with NoPE sparse MLA layers, routes each token
through 8 of 288 experts, and supports image and video inputs. The checkpoint declares
a maximum context length of 1,048,576 tokens and includes one MTP draft layer.

The implementation supports NVIDIA Hopper and newer GPUs, AMD Instinct
gfx950 via ROCm, and Huawei Ascend 950PR (8 NPUs, one node) via vLLM
Ascend. On NVIDIA/AMD it can scale with tensor, pipeline, expert, or
data+expert parallelism. The Ascend path is validated as single-node TP=8
only.

### Prerequisites

- **Weights:** about 306 GiB for the default native FP8 checkpoint before runtime
  and KV-cache overhead; the BF16 variant requires roughly twice the weight memory
- **vLLM:** an image containing [native GLM5Next support (#62424)](https://github.com/vllm-project/vllm/pull/62424), including the matching Rust frontend binary. Older images need an updated build for the commands below.
- **FlashInfer:** 0.6.17 or newer is required for NoPE sparse MLA

The default model ID, `zai-org/GLM-5.3-Flash`, is the FP8 checkpoint. Select the BF16
variant to serve `zai-org/GLM-5.3-Flash-BF16`, or the NVFP4 variant to serve
`RedHatAI/GLM-5.3-Flash-NVFP4`. Its MoE experts are quantized to 4-bit (NVFP4),
and it requires NVIDIA Blackwell GPUs.

### Frontends

The command builder defaults to **Rust** and adds `--tokenizer-mode glm5_next`.
With `VLLM_USE_RUST_FRONTEND=1`, this selects native GLM5Next chat rendering for
the GLM-5.3-Flash template, including tool calls and reasoning options. Image and
video inputs are not yet supported on the Rust frontend; use the Python frontend
for multimodal requests.

Select **Python** in the command builder, or set `VLLM_USE_RUST_FRONTEND=0`,
to use the Hugging Face renderer and processor on the same build. On older builds
that do not recognize `glm5_next`, also replace `--tokenizer-mode glm5_next` with
`--tokenizer-mode auto`.

### Launching the server

#### FP8 with TP4 and MTP on one GB200 tray

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3-Flash \
  --tokenizer-mode glm5_next \
  --tensor-parallel-size 4 \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name zai-org/GLM-5.3-Flash
```

#### Low-latency decode on GB300 (TP4 or TP8)

On GB300, `--additional-config '{"decode_backend":"latency_specialized"}'`
([vLLM #63102](https://github.com/vllm-project/vllm/pull/63102)) runs decode and uniform MTP
verify steps of up to 64 tokens on fused CuTe DSL kernels; prefill, mixed and larger steps keep
the stock path. Automatic selection falls back to stock. Explicit selection requires a Blackwell
GPU, TP4 or TP8 without pipeline, data, expert or context parallelism, FULL decode
CUDA graphs (the default `FULL_AND_PIECEWISE`), FP8 KV cache, no LoRA or sleep mode, and
either no speculation or MTP with at most 7 draft tokens.

```bash
vllm serve zai-org/GLM-5.3-Flash \
  --tensor-parallel-size 4 \
  --kv-cache-dtype fp8 \
  --numa-bind \
  --additional-config '{"decode_backend":"latency_specialized"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name zai-org/GLM-5.3-Flash
```

`--numa-bind` keeps each worker on its GPU's Grace socket; unbound, a worker on the other
socket adds about 2.4 ms per step at concurrency 1. Median ITL from `vllm bench serve` (random
8K-token prompts, 512 output tokens, no prefix caching, `--numa-bind` on both), stock vs
specialized decode on 4×GB300 (TP4):

| concurrency | 1 | 8 | 32 | 64 | MTP3, 1 | MTP3, 8 | MTP3, 16 |
|---|---|---|---|---|---|---|---|
| stock | 5.15 ms | 7.23 ms | 11.11 ms | 13.92 ms | 6.64 ms | 11.61 ms | 14.72 ms |
| `latency_specialized` | 2.93 ms | 5.53 ms | 9.04 ms | 12.00 ms | 4.98 ms | 9.28 ms | 12.00 ms |

GSM8K stays within stock's range (0.918 vs 0.914; 0.915 vs 0.912 with MTP3). To bisect a stage,
`additional_config.policy` overrides its per-token-count entry; for example
`{"decode_backend":"latency_specialized","policy":{"boundary":""}}` runs the fused all-reduce +
mHC boundary stock.

#### FP8 Mega MoE on H200 (DP + EP)

`--moe-backend deep_gemm_mega_moe` runs the FP8 routed and shared experts in one DeepGEMM
kernel ([vLLM #66812](https://github.com/vllm-project/vllm/pull/66812)). It needs DP + EP with
TP1 and is the opt-in **Mega MoE** preset of the **Data + Expert Parallel** strategy. On 8×H200
it served 22-44% more output tokens/s than the default MoE backend. It is text only for now:
with image or video input, H200 DP ranks fail encoder profiling. On 4 GPUs, also pass
`--max-num-seqs 948`.

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3-Flash \
  --tokenizer-mode glm5_next \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend deep_gemm_mega_moe \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --disable-flashinfer-autotune \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --served-model-name zai-org/GLM-5.3-Flash
```

#### Chunked-prefill KDA conv kernel (SM10x)

On compute-capability 10.x GPUs (B200, GB200, GB300) the KDA layers' q|k|v short convolution
in chunked prefill runs a planar Triton kernel by default
([vLLM #66884](https://github.com/vllm-project/vllm/pull/66884)); a per-step guard keeps the
stock kernel for short prefill chunks and decode-heavy steps, and decode steps are unchanged.
`--additional-config '{"kda_prefill_conv":"causal_conv1d"}'` restores the stock kernel
everywhere; `"planar"` forces the new one on other CUDA GPUs (bf16 activations with bf16 conv
states, or fp32 states under fp32 conv weights).

#### Prefill/Decode disaggregation (single node, TP4 + TP4)

Split one 8-GPU node into a prefill pool (GPUs 0-3) and a decode pool (GPUs 4-7),
bridged by NIXL KV transfer. The KDA conv-state and KV-cache layouts must be pinned
identically on both pools, and MTP drafts run on both sides. On Blackwell you can add
`--kv-cache-dtype fp8` to both pools; Hopper does not support FP8 KV cache for this
model and must run BF16 KV.

> Note: `num_speculative_tokens` must be the same in prefill and decode instance

```bash
# Prefill pool
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_SSM_CONV_STATE_LAYOUT=DS \
VLLM_KV_CACHE_LAYOUT=HND \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5557 \
VLLM_USE_RUST_FRONTEND=1 \
vllm serve zai-org/GLM-5.3-Flash \
  --tokenizer-mode glm5_next \
  --port 8001 \
  --tensor-parallel-size 4 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --compilation-config '{"cudagraph_mm_encoder": true}' \
  --enforce-eager \
  --no-disable-hybrid-kv-cache-manager \
  --served-model-name zai-org/GLM-5.3-Flash

# Decode pool
CUDA_VISIBLE_DEVICES=4,5,6,7 \
VLLM_SSM_CONV_STATE_LAYOUT=DS \
VLLM_KV_CACHE_LAYOUT=HND \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5558 \
VLLM_USE_RUST_FRONTEND=1 \
vllm serve zai-org/GLM-5.3-Flash \
  --tokenizer-mode glm5_next \
  --port 8002 \
  --tensor-parallel-size 4 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --max-num-seqs 512 \
  --no-disable-hybrid-kv-cache-manager \
  --served-model-name zai-org/GLM-5.3-Flash

# Router
vllm-router --policy round_robin --vllm-pd-disaggregation \
  --prefill http://127.0.0.1:8001 \
  --decode http://127.0.0.1:8002 \
  --host 0.0.0.0 --port 8000 \
  --intra-node-data-parallel-size 1
```

### Reasoning modes

Thinking is always on — the generation prompt opens a `<think>` block unconditionally.
GLM-5.3-Flash offers **three reasoning effort levels** driven by the `reasoning_effort`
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
msgs = [{"role": "user", "content": "Summarize sparse attention in one sentence."}]

# Think Max (default) — just omit reasoning_effort
client.chat.completions.create(model="zai-org/GLM-5.3-Flash", messages=msgs, max_tokens=4096)

# Think High / Think Low — explicitly request the effort level
client.chat.completions.create(
    model="zai-org/GLM-5.3-Flash",
    messages=msgs,
    max_tokens=4096,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zai-org/GLM-5.3-Flash",
    "messages": [{"role": "user", "content": "Summarize sparse attention in one sentence."}],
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
    model="zai-org/GLM-5.3-Flash",
    messages=[{"role": "user", "content": "Summarize sparse attention in one sentence."}],
    temperature=1.0,
    max_tokens=256,
)
print(response.choices[0].message.content)
```

#### Multimodal input (image / video)

Standard OpenAI multi-part content — list `image_url` / `video_url` items alongside the
text. The chat template expands each into its `<|begin_of_image|>…` / `<|begin_of_video|>…`
placeholder tokens, and the same image token is reused for video frames (frame spans are
delimited by the video start/end tokens).

```python
from openai import OpenAI
client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")

# Image
client.chat.completions.create(
    model="zai-org/GLM-5.3-Flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            {"type": "text", "text": "Describe the image."},
        ],
    }],
    max_tokens=512,
)
```

```python
from openai import OpenAI
client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")

# Video
client.chat.completions.create(
    model="zai-org/GLM-5.3-Flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
            {"type": "text", "text": "What happens in this video?"},
        ],
    }],
    max_tokens=512,
)
```

```bash
# Image
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zai-org/GLM-5.3-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe the image."}
      ]
    }],
    "max_tokens": 512
  }'
```

```bash
# Video
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zai-org/GLM-5.3-Flash",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
        {"type": "text", "text": "What happens in this video?"}
      ]
    }],
    "max_tokens": 512
  }'
```

### Running on AMD Instinct

Use a `vllm/vllm-openai-rocm:nightly` build containing #62424 for native Rust
rendering. Model support landed in [vLLM #53906](https://github.com/vllm-project/vllm/pull/53906).

```bash
export VLLM_ROCM_USE_AITER=1
# gfx950 (MI350X/MI355X) only
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1
export VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3-Flash \
  --tokenizer-mode glm5_next \
  --served-model-name zai-org/GLM-5.3-Flash \
  --tensor-parallel-size 4 \
  --max-num-seqs 512 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --attention-backend ROCM_AITER_MLA_SPARSE
```

At TP=4 the FP8 checkpoint reports a 14.92M-token KV pool and ~113.81x max
concurrency at 128K context; the BF16 checkpoint reports an 8.87M-token KV
pool at the same TP and context.

MTP speculative decoding is supported on MI355X by vLLM builds containing
[vLLM #55239](https://github.com/vllm-project/vllm/pull/55239), validated on 4×MI355X
with TP=4 and MTP5. Enable **Spec Decoding** and select **MTP** in the command builder
to add the required configuration.

#### Long-context indexer top-k (gfx950)

If your traffic is mostly long context (>=64k tokens) and using gfx950 
(MI350X/MI355X), using the topk indexer backend from AITER is recommended:

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3-Flash \
  --tokenizer-mode glm5_next \
  --attention-backend ROCM_AITER_MLA_SPARSE \
  --sparse-indexer-topk-backend aiter
```

### Benchmarking

```bash
vllm bench serve \
  --backend vllm \
  --model zai-org/GLM-5.3-Flash \
  --served-model-name zai-org/GLM-5.3-Flash \
  --dataset-name random \
  --random-input-len 8192 \
  --random-output-len 1024 \
  --max-concurrency 16 \
  --num-prompts 64
```

### Troubleshooting

- **Sparse-MLA initialization error:** verify that the image contains FlashInfer
  0.6.18 or newer.

### KV cache offloading

Offloading requires a build containing [vllm-project/vllm#57145](https://github.com/vllm-project/vllm/pull/57145).
Validation used [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) on 4×H200 (TP4),
vLLM commit `d1b4028d7e`, the Python frontend, `--enforce-eager`,
`--max-model-len 16384`, `--max-num-seqs 16` and `--max-num-batched-tokens 8192`.
Validation used `TieringOffloadingSpec`: 8 GiB total CPU tier, `blocks_per_chunk: 1`,
a persistent filesystem `root_dir`, eight read/write threads and `PYTHONHASHSEED=0`.
Three CPU-tier reloads and three filesystem reloads after restarting the server passed.
GLM returned matching final answers; its arithmetic reasoning field varied on filesystem reload.
The five-shot GSM8K diagnostic scored 31/32; this is a small sample, not the full benchmark.
These results cover this text-only configuration, not the builder's larger tier/chunk defaults or other variants.

### References

- [Model card](https://huggingface.co/zai-org/GLM-5.3-Flash)
- [vLLM](https://github.com/vllm-project/vllm)
- [ROCm MTP sparse-MLA fix](https://github.com/vllm-project/vllm/pull/55239)
- **FlashInfer:** 0.6.17 or newer is required for NoPE sparse MLA
- **Ascend 950PR:** native FP8 checkpoint (~306 GiB). On 950 the block
  scales are re-grouped to MXFP8 at load (weights stay 1 byte/element).
  Do not pass `--quantization ascend`. `--block-size 512` is required
  (kpool indexer). A2/A3 and the official BF16 checkpoint are not
  validated in this recipe.

#### GLM-5.3-Flash on Ascend

The [deployment guide](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.3-Flash.md#L104-L211)
lists the container settings for each platform. These presets use the RC1 images for A2, A3 and 950DT
with Model Runner V2 and the Python frontend. The separate 950PR native FP8 example retains its original image.

Download [W8A8 for A2 and A3](https://modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8)
or [W8A8 MXFP8 for 950DT](https://modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8).
Use the same checkpoint on all engine hosts. For local weights mount the host directory at
`/models` and pass `/models` to `vllm serve`. Send requests to the service or proxy with model `glm`.

For non-pooled A2 and A3 containers add `-v /etc/hccn.conf:/etc/hccn.conf:ro`.
On A2 also mount `/usr/local/Ascend/firmware` and `/usr/local/sbin` at their host paths.
Section 4 lists the required files for each host. The MemCache presets include the extra mounts.

For multi-host deployments, run `route -n` and `ifconfig -a` from `net-tools`
in each container. Use the peer route's `Iface` for `NIC_NAME` on A3 or
`IFACE_NAME` on A2 and 950DT. Use that interface's peer-reachable IPv4
address for the local node so `HCCL_IF_IP` and `VLLM_HOST_IP` agree.

The presets follow the MTP examples in section 5. The optional A3 DFlash2 configuration
requires a separate draft checkpoint and is outside these presets.
