# Qwen/Qwen3.8-27B — vLLM serving recipe

> 27B-parameter dense hybrid-attention model with linear attention on 48 of 64 layers, a vision tower, a built-in MTP draft head, 262K native context window and extensible to 1M context

Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 5 nodes total · variant `ascend_w8a8c8_mxfp8` (W8A8C8 MXFP8 (950DT / 950PR)) · features `encoder_parallel` · PD router `ascend` · preset `ascend_950dt_4p1d`

- Interactive page: https://recipes.vllm.ai/Qwen/Qwen3.8-27B?hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_4p1d
- This configuration as JSON: https://recipes.vllm.ai/Qwen/Qwen3.8-27B.json?hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_4p1d

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_950pr`, `ascend_950dt`, `ascend_950pr_8x`
- `variant`: `default`, `fp8`, `nvfp4`, `nvfp4_nvidia`, `int4`, `mxfp4`, `ascend_w8a8`, `ascend_w8a8c8`, `ascend_w8a8c8_mxfp8`, `ascend_w8a8_mxfp8`
- `strategy`: `single_node_tp`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `text_only`, `encoder_parallel` (default: `encoder_parallel`). Use `features=none` to turn them all off.
- `prefill_nodes`, `decode_nodes`: dedicated nodes per instance in each role.
- `prefill_mode`, `decode_mode`: `tp`.
- `prefill_instance`, `decode_instance`: zero-based instance index in the preset's role list. `instances[].node_commands[]` includes every instance and node.
- `prefill_rank`, `decode_rank`: zero-based node index within the selected instance. `node_commands[]` includes that instance's nodes.
- This preset uses `pd_router=ascend` and `pd_connector=mooncake_ascend` for its instance lists.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `ascend_910b_python` — A2 Python frontend (ascend_910b · default): `hardware=ascend_910b&preset=ascend_910b_python`
  - `ascend_910b_short` — A2 W8A8 (133120 tokens) (ascend_910b · opt-in): `hardware=ascend_910b&variant=ascend_w8a8&preset=ascend_910b_short`
  - `ascend_910c_python` — A3 Python frontend (ascend_910c · default): `hardware=ascend_910c&preset=ascend_910c_python`
  - `ascend_950pr_python` — 950PR Python frontend (ascend_950pr · default): `hardware=ascend_950pr&preset=ascend_950pr_python`
  - `ascend_950pr_8x_python` — 950PR 8x Python frontend (ascend_950pr_8x · default): `hardware=ascend_950pr_8x&preset=ascend_950pr_8x_python`
  - `ascend_950dt_python` — 950DT Python frontend (ascend_950dt · default): `hardware=ascend_950dt&preset=ascend_950dt_python`
  - `ascend_a2_w8a8c8` — A2 W8A8C8 · TP2 with INT8 KV cache (ascend_910b · TP · default): `hardware=ascend_910b&variant=ascend_w8a8c8&strategy=single_node_tp&preset=ascend_a2_w8a8c8`
  - `ascend_a3_w8a8c8` — A3 W8A8C8 · TP2 with INT8 KV cache (ascend_910c · TP · default): `hardware=ascend_910c&variant=ascend_w8a8c8&strategy=single_node_tp&preset=ascend_a3_w8a8c8`
  - `ascend_a3_3p1d` — A3 W8A8C8 3P1D (one host, manual Prefill devices) (ascend_910c · PD · opt-in): `hardware=ascend_910c&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a3_3p1d`
  - `ascend_950dt_4p1d` — 950DT W8A8C8 MXFP8 4P1D (one host, manual Prefill devices) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950dt_4p1d`
  - `ascend_950pr_4p1d` — 950PR 8x W8A8C8 MXFP8 4P1D (one host, manual Prefill devices) (ascend_950pr_8x · PD · default): `hardware=ascend_950pr_8x&variant=ascend_w8a8c8_mxfp8&strategy=pd_cluster&preset=ascend_950pr_4p1d`
  - `pd_measured` — PD Disaggregation (Measured Config) (ascend_910b · PD · default): `hardware=ascend_910b&variant=ascend_w8a8&strategy=pd_cluster&preset=pd_measured`

## Install

Checkpoint: [ModelScope](https://modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8).

ModelScope is process-wide and also applies to external draft models and tokenizers.

Docker build: vLLM 0.34.0.

Check the UB devices /dev/ummu and /dev/uburma and host files /usr/bin/urma_admin and /lib/route.conf before launch. The UB profile mounts /etc/hccl_rootinfo.json, /etc/hixlep and /usr/local/sbin. Add -v /usr/lib64:/usr/lib64 per section 4.1.

Docker image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`

Extra dependencies:

- Matches the transformers version config.json was written by (5.8.0), for the Qwen3-VL processor classes. vLLM parses the config with its own Qwen3_5Config.

```bash
uv pip install -U "transformers>=5.8.0"
```

## Serve

Disaggregated prefill/decode (KV transfer: `mooncake_ascend`). Start both pools, then the router.

### Prefill

Run each command on its named node. Ranks differ; do not repeat one command on every node.

#### Instance 1 · engine_id "3"

##### $PREFILL_NODE_1 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=1
export HCCL_IF_IP=127.0.0.1
export ASCEND_BUFFER_POOL=0:0
export NETWORK_CARD_NAME="$IFACE_NAME"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58010","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"3"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9090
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
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e ASCEND_RT_VISIBLE_DEVICES \
  -e OMP_NUM_THREADS=1 \
  -e HCCL_IF_IP=127.0.0.1 \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=AI_CPU \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58010","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"3"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9090
```

#### Instance 2 · engine_id "4"

##### $PREFILL_NODE_2 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=1
export HCCL_IF_IP=127.0.0.1
export ASCEND_BUFFER_POOL=0:0
export NETWORK_CARD_NAME="$IFACE_NAME"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58020","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"4"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9092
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
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e ASCEND_RT_VISIBLE_DEVICES \
  -e OMP_NUM_THREADS=1 \
  -e HCCL_IF_IP=127.0.0.1 \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=AI_CPU \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58020","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"4"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9092
```

#### Instance 3 · engine_id "5"

##### $PREFILL_NODE_3 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=1
export HCCL_IF_IP=127.0.0.1
export ASCEND_BUFFER_POOL=0:0
export NETWORK_CARD_NAME="$IFACE_NAME"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58030","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"5"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9094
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
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e ASCEND_RT_VISIBLE_DEVICES \
  -e OMP_NUM_THREADS=1 \
  -e HCCL_IF_IP=127.0.0.1 \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=AI_CPU \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58030","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"5"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9094
```

#### Instance 4 · engine_id "6"

##### $PREFILL_NODE_4 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=1
export HCCL_IF_IP=127.0.0.1
export ASCEND_BUFFER_POOL=0:0
export NETWORK_CARD_NAME="$IFACE_NAME"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58040","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"6"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9096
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
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e ASCEND_RT_VISIBLE_DEVICES \
  -e OMP_NUM_THREADS=1 \
  -e HCCL_IF_IP=127.0.0.1 \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=AI_CPU \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"58040","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"6"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --mm-encoder-tp-mode data \
  --port 9096
```

### Decode

Run each command on its named node. Ranks differ; do not repeat one command on every node.

Devices on each decode node: 4.

#### $DECODE_NODE_1 (node rank 0)

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export OMP_NUM_THREADS=1
export HCCL_IF_IP=127.0.0.1
export ASCEND_BUFFER_POOL=0:0
export NETWORK_CARD_NAME="$IFACE_NAME"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=4
vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"58080","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"2"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --port 10000 \
  --max-num-seqs 64 \
  --mm-encoder-tp-mode data
```

Docker equivalent:

```bash
docker run --device /dev/davinci4 --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/ummu \
  --device /dev/uburma \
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
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e OMP_NUM_THREADS=1 \
  -e HCCL_IF_IP=127.0.0.1 \
  -e ASCEND_BUFFER_POOL=0:0 \
  -e NETWORK_CARD_NAME="$IFACE_NAME" \
  -e ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
  -e TASK_QUEUE_ENABLE=1 \
  -e HCCL_OP_EXPANSION_MODE=AI_CPU \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_USE_MODELSCOPE=True \
  -e ASCEND_RT_VISIBLE_DEVICES=4 \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"58080","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}},"kv_buffer_device":"npu","engine_id":"2"}' \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mm-processor-cache-gb 3 \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --port 10000 \
  --max-num-seqs 64 \
  --mm-encoder-tp-mode data
```

### Ascend Router

```bash
export ROUTER_PORT="${ROUTER_PORT:-8090}"
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 $PREFILL_NODE_2 $PREFILL_NODE_3 $PREFILL_NODE_4 --prefiller-ports 9090 9092 9094 9096 --decoder-hosts $DECODE_NODE_1 --decoder-ports 10000
```

## Tuned preset: 950DT W8A8C8 MXFP8 4P1D (one host, manual Prefill devices)

Use one eight-NPU host and the same IP for all five workers. Before starting each Prefill, export ASCEND_RT_VISIBLE_DEVICES in a separate shell for NPU 0, 1, 2 or 3. Decode uses NPU 4.

- Key: `ascend_950dt_4p1d` · opt-in
- Qualified on: hardware `ascend_950dt` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w8a8c8_mxfp8`
- Source: [Qwen3.8-27B, section 5.3](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Qwen3.8-27B.html#53-prefill-decode-disaggregation-950pr950dt-products)
- Builder choices it implies (already in the command above): `frontend=python`, `pd_router=ascend`, `pd_connector=mooncake_ascend`, `kv_offload=off`, `encoder_parallel` on
- Every point rendered as JSON: https://recipes.vllm.ai/Qwen/Qwen3.8-27B/presets/ascend_950dt_4p1d.json

### Runbook

Run all workers and the Pull proxy on one eight-NPU 950DT or 950PR host.
Use the same W8A8C8 MXFP8 revision, tokenizer and quantization metadata
for all five workers. Keep the default C8 block size of 512. In Endpoints,
set `PREFILL_NODE_1` through `PREFILL_NODE_4` and `DECODE_NODE_1` to
`127.0.0.1`. Set `IFACE_NAME` to the active service NIC, never `lo`.
Run `unset ftp_proxy http_proxy https_proxy` in each shell and load
Mooncake. Follow section 5.3 for host tuning. Add
`-v /usr/lib64:/usr/lib64` before the image in every worker's Docker
command as in section 4.1.

```bash
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
```

- On 950PR 8x also add `-v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json`,
  `-v /etc/hixlep:/etc/hixlep` and `-v /usr/local/sbin:/usr/local/sbin`
  (including `npu-smi`) to every worker container.
- On 950DT those three mounts are included. The generated UB options
  also require `/dev/ummu`, `/dev/uburma`, `/usr/bin/urma_admin` and
  `/lib/route.conf` on the host.

Open a separate shell per Prefill. Run the corresponding export
**before** each generated command. Prefill Docker commands expose
all host NPUs and pass through the mask from the launching shell.

| Worker | HTTP port | Run in this shell |
| --- | --- | --- |
| P1 | 9090 | `export ASCEND_RT_VISIBLE_DEVICES=0` |
| P2 | 9092 | `export ASCEND_RT_VISIBLE_DEVICES=1` |
| P3 | 9094 | `export ASCEND_RT_VISIBLE_DEVICES=2` |
| P4 | 9096 | `export ASCEND_RT_VISIBLE_DEVICES=3` |

Start Decode on NPU 4 in another shell. Check `/health` on all four
Prefill ports and Decode port 10000, then start the proxy on port
8090 and send requests for `qwen3.8`. For local media, restrict
`--allowed-local-media-path` to a trusted mounted directory.

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

Qwen3.8-27B is the 27-billion-parameter dense member of the Qwen3.8 family, on the same
hybrid-attention backbone as the 2.4T MoE flagship.

**The layer mix is the interesting part.** Only 16 of the 64 layers run full attention
(`full_attention_interval: 4`); the other 48 run linear attention with a constant
recurrent state. Unlike the 2.4T this is a multimodal model: the architecture is
`Qwen3_5ForConditionalGeneration` and `config.json` carries a `vision_config`. Text
serving is what this recipe covers and what has been verified. Quantized builds (NVFP4, FP8,
INT4, and Red Hat AI's MXFP4) are offered as variants alongside the base checkpoint.

### Prerequisites

- **transformers >= 5.8.0**, matching the version `config.json` was written by. vLLM parses
  the config with its own `Qwen3_5Config`, so this is really about the Qwen3-VL processor.

### Launch commands

#### Low latency

NVFP4, TP1:

```bash
vllm serve Inferact/Qwen3.8-27B-NVFP4 \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

FP8, TP4 (one GB300 tray) for the largest KV cache:

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --reasoning-parser qwen3
```

Add `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` for MTP.

#### MXFP4 (W4A4) — Blackwell

```bash
vllm serve RedHatAI/Qwen3.8-27B-MXFP4 \
  --tensor-parallel-size 1 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

True W4A4 on Blackwell. The in-checkpoint MTP head, long-context YaRN and tool calling all
carry over from the base recipe.

#### 2x RTX 5090 (consumer Blackwell, sm120)

Verified on vLLM `0.26.1rc1.dev608+g99a10304d`, TP2 across two cards.

**NVFP4 uses the real kernel here.** vLLM selects
`FlashInferCutlassNvFp4LinearKernel for NVFP4 GEMM` on sm120 — a cutlass path, not an
emulation fallback — for both the `Inferact` build above and `unsloth/Qwen3.8-27B-NVFP4`.

**The block-scaled FP8 checkpoint needs no workaround.** vLLM auto-disables DeepGemm for
`model_type=qwen3_5_text` on Blackwell and falls back to CUTLASS, so it loads unaided.
Verified by running *without* `VLLM_USE_DEEP_GEMM=0`: identical 377,456-token KV pool.

```bash
vllm serve unsloth/Qwen3.8-27B-NVFP4 \
  --tensor-parallel-size 2 \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

At 262,144 context, GPU KV cache size as reported at startup:

| precision | KV tokens | weights/GPU | MTP acceptance |
|---|---|---|---|
| FP8 | 377,456 | 14.28 GiB | 0.771 |
| NVFP4 (Inferact) | 445,875 | 12.02 GiB | 0.897 |
| NVFP4 (unsloth) | 920,517 | 10.64 GiB | 0.788 |

The two NVFP4 builds are not interchangeable on 32 GB cards: `unsloth` is
mixed-precision (FP8 channel-wise alongside the 4-bit groups) and leaves room for roughly
twice the KV cache, while the uniform-W4A4 `Inferact` build drafts better. Both serve
correctly.

The in-checkpoint MTP head works in every precision above. Acceptance is measured from
`vllm:spec_decode_num_{accepted,draft}_tokens_total`, since throughput alone cannot
distinguish a working drafter from one that loaded and was ignored.

#### 1x RTX 5090 — NVFP4 needs `--enforce-eager`

One card has **31.4 GiB usable**, not 32, and NVFP4 fits only with CUDA graphs off:

```bash
vllm serve Inferact/Qwen3.8-27B-NVFP4 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --enforce-eager \
  --reasoning-parser qwen3
```

Without `--enforce-eager`, startup dies in CUDA graph capture with
`torch.OutOfMemoryError: Tried to allocate 784.00 MiB`. **Raising or lowering
`--gpu-memory-utilization` does not help** — 0.80 and 0.93 both leave the same 47.06 MiB
free, because that budget covers weights and KV while graph capture allocates outside it.

KV pool at 32K context: 91,022 tokens with `--enforce-eager` alone; 135,926 adding
`--language-model-only`; 152,917 also capping `--max-num-seqs 8`; 76,458 with bf16 KV
instead of fp8 — so fp8 KV is a choice here, not a requirement. The MTP head still fits
(90,112 tokens, 0.754 acceptance). Those two flags are levers for a bigger pool, not fixes
for the OOM: only `--enforce-eager` decides whether the server starts.

#### Intel XPU B60 / B70

Validated on 4x Intel Arc Pro B60 / B70 (B60 24 GB, B70 32 GB per card) with the
official vLLM XPU image `vllm/vllm-openai-xpu:latest`. `--enforce-eager` is required on this
backend. Select Arc Pro B60/B70 in the hardware picker above for the exact command.

#### AMD MI300X and MI325X

Verified on one MI300X and one MI325X at TP1 with the FP8 checkpoint and
`vllm/vllm-openai-rocm:nightly` (`nightly-7c3a9302`). BF16 and TP > 1 were not run on these GPUs.

GSM8K 0.951 (MI300X) and 0.952 (MI325X); RULER `niah_single_2` at 128K 1.00 on both.

```bash
docker run --device=/dev/kfd --device=/dev/dri \
  --security-opt seccomp=unconfined --group-add video \
  --privileged --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai-rocm:nightly Qwen/Qwen3.8-27B-FP8 \
  --attention-backend ROCM_AITER_FA \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 1 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --mm-encoder-tp-mode data
```

#### Huawei Atlas 800I A2 (Ascend 910B) w8a8 (vLLM Ascend)

Verified with `vllm-ascend:nightly-ci-releases-v0.34.0-a2-openeuler-cann9.3.0_20261203200000-20261209-r271` on Atlas 800I A2 (Ascend 910B), as a prefill/decode PD cluster (measured pools: 1 prefill + 1 decode nodes); full per-role runbook below.

Served W8A8 checkpoint: [Eco-Tech/Qwen3.8-27B-w8a8](https://modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8).

Weights are published on ModelScope (not Hugging Face): either set `VLLM_USE_MODELSCOPE=true`
(as exported in the runbook below), or pre-download the checkpoint and pass a local
model path to `vllm serve`.

##### Prefill role — run on every prefill node

The prefill pool runs 1 engine(s) in total; every engine needs a distinct
`--data-parallel-rank` (the measured script below carries rank <n>), plus the pool's
`--data-parallel-address` / `--data-parallel-rpc-port` of the rendezvous node — these
site-specific values are stripped from the published command.

```bash
export IFACE_NAME=<cluster-nic-name>   # e.g. eth7 / bond0 of the RoCE plan
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=2
export OMP_NUM_THREADS=1
export ASCEND_BUFFER_POOL=0:0
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export TP_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_USE_MODELSCOPE=true
vllm serve Eco-Tech/Qwen3.8-27B-w8a8 \
  --data-parallel-size-local 1 \
  --served-model-name qwen3.8 \
  --data-parallel-size 1 \
  --tensor-parallel-size 2 \
  --max-model-len 131072 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":4}' \
  --trust-remote-code \
  --async-scheduling \
  --allowed-local-media-path / \
  --quantization ascend \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"gdn_prefill_backend":"fla_npu"}' \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{ "kv_connector": "MooncakeConnectorV2", "kv_buffer_device": "npu", "kv_role": "kv_producer", "kv_port": "58010", "engine_id": "0", "kv_connector_extra_config": { "prefill": { "tp_size": 2, "dp_size": 1 }, "decode": { "dp_size": 1, "tp_size": 2 } } }'
```

##### Decode role — run on every decode node

The decode pool runs 1 engine(s) in total; every engine needs a distinct
`--data-parallel-rank` (the measured script below carries rank <n>), plus the pool's
`--data-parallel-address` / `--data-parallel-rpc-port` of the rendezvous node — these
site-specific values are stripped from the published command.

```bash
export IFACE_NAME=<cluster-nic-name>   # e.g. eth7 / bond0 of the RoCE plan
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
export ASCEND_BUFFER_POOL=0:0
export HCCL_SOCKET_IFNAME="$IFACE_NAME"
export GLOO_SOCKET_IFNAME="$IFACE_NAME"
export TP_SOCKET_IFNAME="$IFACE_NAME"
export VLLM_USE_MODELSCOPE=true
vllm serve Eco-Tech/Qwen3.8-27B-w8a8 \
  --data-parallel-size-local 1 \
  --served-model-name qwen3.8 \
  --data-parallel-size 1 \
  --tensor-parallel-size 2 \
  --max-model-len 262144 \
  --max-num-batched-tokens 512 \
  --max-num-seqs 12 \
  --gpu-memory-utilization 0.92 \
  --compilation-config '{"cudagraph_capture_sizes":[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,180,200],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-prefix-caching \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":4}' \
  --trust-remote-code \
  --async-scheduling \
  --allowed-local-media-path / \
  --quantization ascend \
  --dtype bfloat16 \
  --mm-processor-cache-gb 0 \
  --mm-encoder-tp-mode data \
  --mm-processor-cache-type shm \
  --additional-config '{"enable_cpu_binding":true,"recompute_scheduler_enable":true}' \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{ "kv_connector": "MooncakeConnectorV2", "kv_buffer_device": "npu", "kv_role": "kv_consumer", "kv_port": "58180", "engine_id": "100", "kv_connector_extra_config": { "prefill": { "tp_size": 2, "dp_size": 1 }, "decode": { "dp_size": 1, "tp_size": 2 } } }'
```

##### Router — single client entry in front of the pools

Recommended defaults below (`round_robin`, per the vLLM PD guide). Add one `--prefill` / `--decode`
flag per engine endpoint — the measured topology implies 1 prefill and 1 decode endpoints;
replace `<...>` placeholders with the real host:port (vLLM default port 8000).

```bash
vllm-router --policy round_robin --vllm-pd-disaggregation \
  --prefill http://<prefill-host-1>:8000 \
  --decode http://<decode-host-1>:8000 \
  --host 0.0.0.0 --port 8080
```

#### Single-node serving with vLLM Ascend 0.34

Follow the [container and checkpoint setup](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Qwen3.8-27B.html).
The examples serve `qwen3.8` with a 262144-token window. On A2, choose
the 133120-token preset if the longer window exceeds your KV budget.
For local media, mount a trusted directory and set `--allowed-local-media-path`
to that directory only.

A2 and A3 default to [W8A8](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8)
with TP2 and AIV on RC1. For long prompts, select **W8A8C8 INT8** and follow
the [single-node INT8 KV cache section](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html#51-single-node-online-deployment)
in the matching single-node preset. This option uses a later 0.34 build and
requires separate W8A8C8 weights. The A3 3P1D preset uses the same
W8A8C8 INT8 weights.

On 950DT and 950PR (single-NPU or 8x profiles), use
[W8A8C8](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8)
for long prompts. With `--kv-cache-dtype mxfp8`, `--block-size` must
be a multiple of 512 (it defaults to 512 if unset). For shorter
prompts, select
[W8A8 MXFP8](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8-mxfp8-mtp)
to use the default KV dtype. Both 950-series commands include three-token
MTP. FlashComm1 requires TP greater than one. The tutorial does not
cover the optional BF16 and native FP8 checkpoints.

The 950PR and 950DT profiles also offer the reasoning opt-in.
`--reasoning-parser qwen3` enables the reasoning output parser for
the OpenAI-compatible API: it splits the model's thinking content
from the final answer and returns it in the `reasoning_content`
field of `chat.completions` responses, so clients get the answer
body without the thinking inline.

#### Single-host disaggregation

Choose the named preset with Ascend Router and MooncakeConnectorV2.
The page counts each worker as a node. Run all workers on one host,
set all proxy backend addresses to `127.0.0.1` and unset `ftp_proxy`,
`http_proxy` and `https_proxy` in each shell. Follow the runbook to
export a different `ASCEND_RT_VISIBLE_DEVICES` for each Prefill.
Each instance has its own HTTP port, KV port and engine ID.

- [A3 3P1D](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Qwen3.8-27B.html#52-prefill-decode-disaggregation-atlas-800i-a3)
  uses `ascend_a3_3p1d` with TP2 per instance. Assign devices 8–9,
  10–11 and 12–13 to Prefill and 14–15 to Decode. Send requests to
  the proxy on port 8199.
- [950DT and 950PR 8x 4P1D](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Qwen3.8-27B.html#53-prefill-decode-disaggregation-950pr950dt-products)
  use `ascend_950dt_4p1d` or `ascend_950pr_4p1d` with TP1 per instance.
  Select the eight-NPU profile for 950PR (128 GB per NPU). Assign devices
  0 through 3 to four Prefill instances and device 4 to Decode. Use proxy
  port 8090 and the section 4.1 Docker mounts listed in the runbook.

#### DFlash2 (opt-in)

DFlash2 is not a standalone model. Serve `Qwen/Qwen3.8-27B` and attach
[incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)
as the drafter. Requires vLLM >=0.28.0, which shipped
[vllm#52816](https://github.com/vllm-project/vllm/pull/52816).
```bash
vllm serve Qwen/Qwen3.8-27B \
  --speculative-config '{"method":"dflash","model":"incoai/Qwen3.8-27B-DFlash2","num_speculative_tokens":7}'
```

#### DSpark (opt-in)

DSpark is an external confidence-scheduled drafter. Serve `Qwen/Qwen3.8-27B` and attach
[RedHatAI/Qwen3.8-27B-speculator.dspark](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dspark)
with eight speculative tokens:

```bash
vllm serve Qwen/Qwen3.8-27B \
  --speculative-config '{"method":"dspark","model":"RedHatAI/Qwen3.8-27B-speculator.dspark","num_speculative_tokens":8}'
```

### Client usage

`generation_config.json` ships `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`.

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1", timeout=3600)

resp = client.chat.completions.create(
    model="Qwen/Qwen3.8-27B",
    messages=[{"role": "user", "content": "Give me three primes above 100."}],
    temperature=1.0, top_p=0.95, max_tokens=2048,
)
print(resp.choices[0].message.content)
```

#### Thinking modes

The model supports no-think and adaptive thinking through `chat_template_kwargs`, per
request or server-wide via `--default-chat-template-kwargs`:

- `{"enable_thinking": false}` — no thinking, the model answers directly.
- `{"reasoning_effort": "low"}` — adaptive thinking. `xhigh` (default), `medium`, `low`.

### Processing Ultra-Long Texts

The model is native at 262k. To extend it to 1M, turn on the **Long Context**
feature above: it applies the model card's YaRN RoPE configuration via
`--hf-overrides` and raises `--max-model-len` to 1,000,000. Static YaRN holds
the scaling factor constant regardless of input length, so leave it off unless
you actually serve long prompts; for a ~524K workload, halve the card's
`factor` to `2.0`.

Note the override is nested under `text_config` here, where the 2.4T takes it flat.

See the [model card](https://huggingface.co/Qwen/Qwen3.8-27B#processing-ultra-long-texts) for the full parameter reference.

### Troubleshooting

**Two different "MXFP4" paths.** The *native* `Mxfp4Config` path (gpt-oss-style weight-only
checkpoints) has no linear-layer method and falls back to `UnquantizedLinearMethod`, so it does
not run. This recipe's **RedHatAI MXFP4** variant instead uses the *compressed-tensors*
`mxfp4-pack-quantized` format, which maps to `CompressedTensorsW4A4Mxfp4` — a real W4A4 method
on Blackwell (SM100+) and W4A16-via-Marlin elsewhere. That path loads and serves correctly on
Nvidia; pick the **MXFP4** variant (or NVFP4) when you want the 4-bit build.

### References

- Model card: https://huggingface.co/Qwen/Qwen3.8-27B
- FP8 checkpoint: https://huggingface.co/Qwen/Qwen3.8-27B-FP8
- NVFP4 build (NVIDIA): https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4
- NVFP4 build (Inferact): https://huggingface.co/Inferact/Qwen3.8-27B-NVFP4
- MXFP4 build (RedHatAI): https://huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4
- Ascend INT8 checkpoint (ModelScope): https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8
- vLLM documentation: https://docs.vllm.ai/
- vLLM Ascend tutorial: https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html
- DFlash2 draft: https://huggingface.co/incoai/Qwen3.8-27B-DFlash2
- DSpark draft: https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dspark
- DFlash2 blog: https://inco.ai/blog/dflash2/
- vLLM DFlash2 PR: https://github.com/vllm-project/vllm/pull/52816
- Native FP8 support on Ascend: https://github.com/vllm-project/vllm-ascend/pull/14852
