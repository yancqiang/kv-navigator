# Qwen/Qwen4-35B-A3B — vLLM serving recipe

> Qwen4 multimodal MoE (35B with 3B active, plus 20B N-gram embeddings and 2B MTP) with a native NVFP4 KV cache, built-in MTP and a 1M-token context window

Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `single_node_tp` (Tensor Parallel) · variant `ascend_w4a8c8` (W4A8C8 (Ascend 910C)) · features `tool_calling`, `reasoning`, `spec_decoding` · preset `a3_single_node`

- Interactive page: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=ascend_910c&variant=ascend_w4a8c8&strategy=single_node_tp&preset=a3_single_node
- This configuration as JSON: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.json?hardware=ascend_910c&variant=ascend_w4a8c8&strategy=single_node_tp&preset=a3_single_node

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910c`
- `variant`: `default`, `bf16`, `nvfp4`, `w8a8`, `mlx_oq4e`, `ascend_w4a8`, `ascend_w4a8c8`, `ascend_a5_w4a8c8_mxfp`
- `strategy`: `single_node_tp`, `single_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding`, `text_only`, `hisparse` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.
- `prefill_mode`, `decode_mode`: `tp`, `dep`.
- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node.
- `pd_router`: `vllm`, `dynamo`, `smg`, `ascend`. Hardware and pool compatibility applies.
- `pd_connector`: `nixl`, `mooncake`, `mooncake_ascend`, `moriio`. Select independently of the router; catalog hardware/router compatibility still applies.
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

```bash
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_HOST_IP=$LOCAL_SERVICE_IP
export HCCL_IF_IP=$LOCAL_SERVICE_IP
export GLOO_SOCKET_IFNAME=$SERVICE_NIC
export TP_SOCKET_IFNAME=$SERVICE_NIC
export HCCL_SOCKET_IFNAME=$SERVICE_NIC
export HCCL_NPU_SOCKET_PORT_RANGE=61300-61399
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 2 \
  --host 127.0.0.1 \
  --port 18440 \
  --served-model-name Qwen4-35B-A3B \
  --quantization ascend \
  --dtype bfloat16 \
  --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}' \
  --data-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --enable-expert-parallel \
  --data-parallel-address $LOCAL_SERVICE_IP \
  --data-parallel-rpc-port 19850 \
  --master-addr $LOCAL_SERVICE_IP \
  --master-port 29950 \
  --block-size 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --enable-chunked-prefill \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

Docker equivalent:

```bash
docker run --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=128g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTHONHASHSEED=0 \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
  -e VLLM_HOST_IP=$LOCAL_SERVICE_IP \
  -e HCCL_IF_IP=$LOCAL_SERVICE_IP \
  -e GLOO_SOCKET_IFNAME=$SERVICE_NIC \
  -e TP_SOCKET_IFNAME=$SERVICE_NIC \
  -e HCCL_SOCKET_IFNAME=$SERVICE_NIC \
  -e HCCL_NPU_SOCKET_PORT_RANGE=61300-61399 \
  -e ASCEND_ENABLE_USE_FABRIC_MEM=1 \
  -e HCCL_BUFFSIZE=768 \
  -e HCCL_BUFFSIZE_EP=768 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True \
  -e VLLM_ENGINE_READY_TIMEOUT_S=2400 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:nightly-main-a3 \
  vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 2 \
  --host 127.0.0.1 \
  --port 18440 \
  --served-model-name Qwen4-35B-A3B \
  --quantization ascend \
  --dtype bfloat16 \
  --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}' \
  --data-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --enable-expert-parallel \
  --data-parallel-address $LOCAL_SERVICE_IP \
  --data-parallel-rpc-port 19850 \
  --master-addr $LOCAL_SERVICE_IP \
  --master-port 29950 \
  --block-size 1024 \
  --max-model-len 1048576 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --enable-chunked-prefill \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

## Tuned preset: A3 single service (W4A8C8, TP2)

- Key: `a3_single_node` · applied by default on this hardware and strategy (`preset=baseline` drops it)
- Qualified on: hardware `ascend_910c` · strategy `single_node_tp` (Tensor Parallel) · variants `ascend_w4a8c8`
- Source: [Qwen4-35B-A3B deployment tutorial](https://github.com/vllm-project/vllm-ascend/blob/a11c6e82cd8d9f203d703f2a0daba670a4b3425f/docs/source/tutorials/models/Qwen4-35B-A3B.md#L198) (revision `a11c6e82cd8d`)
- Builder choices it implies (already in the command above): `frontend=python`, `reasoning` on, `tool_calling` on, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B/presets/a3_single_node.json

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
