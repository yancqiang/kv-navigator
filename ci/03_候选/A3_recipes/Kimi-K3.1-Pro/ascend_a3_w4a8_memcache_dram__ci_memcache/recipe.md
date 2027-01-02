# moonshotai/Kimi-K3.1-Pro — vLLM serving recipe

> 2.8T-parameter native multimodal MoE with Kimi Delta Attention, sparse MLA, and a 1M-token context window

Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w4a8` (W4A8 (Ascend)) · features `tool_calling`, `reasoning`, `spec_decoding` · KV offload `ascend_store_memcache` · PD router `ascend` · preset `ascend_a3_w4a8_memcache`

- Interactive page: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro?hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_w4a8_memcache
- This configuration as JSON: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.json?hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_w4a8_memcache

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910c`
- `variant`: `default`, `nvfp4`, `ascend_w4a8`, `ascend_mxfp`
- `strategy`: `single_node_tp`, `single_node_tep`, `multi_node_tp`, `multi_node_tep`, `multi_node_dep`, `multi_node_tp_pp`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding` (default: `tool_calling`, `reasoning`). Use `features=none` to turn them all off.
- This pool preset fixes the physical hosts, devices, role sizes, Ascend proxy, and transfer connector.
- `pool_mode=existing` checks an existing Memcache pool. `pool_mode=new` prepares fresh configurations for the selected deployment.
- `prefill_rank` and `decode_rank` select the displayed role node. `node_commands[]` includes all hosts and their processes.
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

Start the container on each host as shown under Serve, then continue with the pool configuration and service.

[Pool setup guide](<https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Kimi-K3.1-Pro.html#53-pooled-pd>)

## Serve

Connect to the existing Memcache pool using its approved LocalService files and running endpoints.

Start one container on each host. The remaining steps run inside those containers, in a separate shell for each process.

### Container on p0 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on p1 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on p2 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on p3 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d0 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d1 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d2 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d3 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d4 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d5 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d6 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d7 (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on meta (on the host)

```bash
# Use this NPU container on P0–P7 and D0–D7. Prepare the DSpark draft in the ModelScope cache.
# Before starting each Decode container, check whether 1g of shared memory is sufficient
# for PreemptOffloadConnector. Increase --shm-size if needed.
# Follow §5.3.1 to install the MF packages and source runtime_env.sh in each pool client shell.
# Repeat the P0–P3 container steps on P4–P7. For a new pool, create mmc-local.conf and
# mmc-local-standalone.conf on each of these hosts and start one provider per host.
# For an existing pool, verify both files and reuse the running providers.
# On meta, skip the worker container. Use a prepared proxy and MetaService environment
# with MEMCACHE_CONFIG_DIR and runtime_env.sh. No checkpoint is needed there.
# Before starting the proxy on meta, set HOST_P0 and HOST_P4 to the two master IPs.
# Replace only the Prefill arguments in the proxy command with the following flags.
# --prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Pool config: mmc-local.conf on p0

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on p0 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on p0

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on p0 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on p1

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on p1 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on p1

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on p1 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on p2

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on p2 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on p2

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on p2 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on p3

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on p3 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on p3

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on p3 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d0

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d0 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d0

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d0 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d1

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d1 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d1

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d1 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d2

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d2 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d2

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d2 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d3

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d3 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d3

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d3 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d4

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d4 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d4

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d4 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d5

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d5 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d5

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d5 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d6

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d6 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d6

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d6 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local.conf on d7

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d7 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Pool config: mmc-local-standalone.conf on d7

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d7 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
```

### Check existing pool endpoints on p0

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on p1

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on p2

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on p3

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d0

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d1

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d2

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d3

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d4

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d5

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d6

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Check existing pool endpoints on d7

Read the MetaService and ConfigStore addresses from each approved LocalService config. For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.

```bash
# For a new pool, also start one provider on each of P4–P7. Reuse running providers for an existing pool. Wait for all 16 providers to report "Successfully initialized memcache." before starting either Prefill group.
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")
PY
```

### Prefill on p0

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 0 · local DP 1 · pp node rank 0 · HTTP 29088

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_P0}"
export VLLM_HOST_IP="${HOST_P0}"
export HCCL_BUFFSIZE=2048
export HCCL_IF_BASE_PORT=45000
export HCCL_HOST_SOCKET_PORT_RANGE=45000-45511
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 16 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr "${HOST_P0}" \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --decode-context-parallel-size 16 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --data-parallel-backend mp \
  --data-parallel-size-local 1 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 16341 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --port 29088 \
  --enable-prefix-caching \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33100,"kv_connector_extra_config":{"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Prefill on p1

Start the prefill workers in this group together.

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 0 · local DP 1 · pp node rank 1 · Headless

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_P1}"
export VLLM_HOST_IP="${HOST_P1}"
export HCCL_BUFFSIZE=2048
export HCCL_IF_BASE_PORT=45000
export HCCL_HOST_SOCKET_PORT_RANGE=45000-45511
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 16 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr "${HOST_P0}" \
  --headless \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --decode-context-parallel-size 16 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --data-parallel-backend mp \
  --data-parallel-size-local 1 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 16341 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --port 29088 \
  --enable-prefix-caching \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33100,"kv_connector_extra_config":{"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Prefill on p2

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 0 · local DP 1 · pp node rank 2 · Headless

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_P2}"
export VLLM_HOST_IP="${HOST_P2}"
export HCCL_BUFFSIZE=2048
export HCCL_IF_BASE_PORT=45000
export HCCL_HOST_SOCKET_PORT_RANGE=45000-45511
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 16 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr "${HOST_P0}" \
  --headless \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --decode-context-parallel-size 16 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --data-parallel-backend mp \
  --data-parallel-size-local 1 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 16341 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --port 29088 \
  --enable-prefix-caching \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33100,"kv_connector_extra_config":{"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Prefill on p3

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 0 · local DP 1 · pp node rank 3 · Headless

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_P3}"
export VLLM_HOST_IP="${HOST_P3}"
export HCCL_BUFFSIZE=2048
export HCCL_IF_BASE_PORT=45000
export HCCL_HOST_SOCKET_PORT_RANGE=45000-45511
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_PP_LAYER_PARTITION=24,24,24,21
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 16 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr "${HOST_P0}" \
  --headless \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --decode-context-parallel-size 16 \
  --master-port 29501 \
  --data-parallel-size 1 \
  --data-parallel-backend mp \
  --data-parallel-size-local 1 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 16341 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --port 29088 \
  --enable-prefix-caching \
  --enforce-eager \
  --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":33100,"kv_connector_extra_config":{"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

Wait for the prefill (p0) HTTP endpoints to be ready.

### Decode on d0

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 0 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d1

Start the decode workers in this group together.

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 16 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 16 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d2

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 32 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D2}"
export VLLM_HOST_IP="${HOST_D2}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 32 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d3

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 48 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D3}"
export VLLM_HOST_IP="${HOST_D3}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 48 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d4

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 64 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D4}"
export VLLM_HOST_IP="${HOST_D4}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 64 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d5

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 80 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D5}"
export VLLM_HOST_IP="${HOST_D5}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 80 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d6

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 96 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D6}"
export VLLM_HOST_IP="${HOST_D6}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 96 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

### Decode on d7

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 112 · local DP 16 · HTTP 29000, 29001, 29002, 29003, 29004, 29005, 29006, 29007, 29008, 29009, 29010, 29011, 29012, 29013, 29014, 29015

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
    for kind in ("dram", "hbm"):
        capacity = "ock.mmc.local_service." + kind + ".size"
        entries = [line for line in lines if re.match(r"\s*" + re.escape(capacity) + r"(?=[\s:=]|$)", line, re.IGNORECASE)]
        zero = r"\s*" + re.escape(capacity) + r"\s*=\s*0+(?:\.0+)?(?:B|KB|MB|GB|TB)?\s*"
        if (kind == "dram" or entries) and (len(entries) != 1 or not re.fullmatch(zero, entries[0])):
            sys.exit(f"{path}: a client-only LocalService requires zero {capacity}")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
def check_memory_config(path, lines):
    key = "ock.mmc.local_service.storage.enabled"
    setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
    safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
    entries = [line for line in lines if setting.match(line)]
    if entries and (len(entries) != 1 or not safe.fullmatch(entries[0])):
        sys.exit(f"{path}: DRAM-only mode requires '{key} = false' or its omission (SDK default)")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_SSM_CONV_STATE_LAYOUT=SD
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_KV_CACHE_LAYOUT=BLHNC
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:"${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTHONHASHSEED=0
export FLA_STABLE_DEBUG_DESC=0
export HCCL_IF_IP="${HOST_D7}"
export VLLM_HOST_IP="${HOST_D7}"
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
exec vllm serve "${MODEL_PATH}" \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 128 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 16 \
  --data-parallel-start-rank 112 \
  --data-parallel-multi-port-external-lb \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --use-replayssm \
  --speculative-config '{"method":"dspark","model":"Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":3,"draft_sample_method":"greedy","kv_cache_dtype":"bfloat16","draft_tensor_parallel_size":1,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --distributed-executor-backend mp \
  --served-model-name kimi-k3.1-pro \
  --trust-remote-code \
  --enable-expert-parallel \
  --seed 1024 \
  --max-model-len 1048576 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --tokenizer-mode kimi_k3 \
  --mm-processor-cache-gb 1 \
  --mm-encoder-tp-mode data \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"vision_chunk":2}' \
  --block-size 768 \
  --allowed-local-media-path / \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
  --port 29000 \
  --api-server-count 1 \
  --data-parallel-supervisor-port 29016 \
  --data-parallel-rpc-port 16331 \
  --decode-context-parallel-size 1 \
  --max-num-batched-tokens 128 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --no-enable-prefix-caching \
  --enable-eplb \
  --eplb-config.window_size 512 \
  --eplb-config.step_interval 1024 \
  --eplb-config.num_redundant_experts 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"finegrained_tp_config":{"qkv_iproj_tensor_parallel_size":16,"gproj_tensor_parallel_size":16,"oproj_tensor_parallel_size":16,"mlp_tensor_parallel_size":16,"shared_expert_tensor_parallel_size":16,"embedding_tensor_parallel_size":16,"lmhead_tensor_parallel_size":16},"enable_shared_expert_dp":false,"enable_mlapo":true,"multistream_overlap_shared_expert":true,"enable_force_eplb":false,"scheduler_config":{"recompute_scheduler_enable":true},"eplb_config":{"mode":"dynamic"}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":33500,"kv_connector_extra_config":{"transfer_max_workers":4,"prefill":{"pp_size":4,"pcp_size":16,"dcp_size":16,"dp_size":1,"tp_size":1,"pp_layer_partition":"24,24,24,21"},"decode":{"pp_size":1,"pcp_size":1,"dcp_size":1,"dp_size":128,"tp_size":1}}},{"kv_connector":"PreemptOffloadConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"memcache","use_layerwise":false}}]}}'
```

Wait for the decode HTTP endpoints to be ready.

### Ascend Router on meta

```bash
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port 30000 --prefiller-hosts "${HOST_P0}" --prefiller-ports 29088 --decoder-hosts "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D4}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D5}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D6}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" "${HOST_D7}" --decoder-ports 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 29000 29001 29002 29003 29004 29005 29006 29007 29008 29009 29010 29011 29012 29013 29014 29015 --workers 1
```

## Verify

```bash
curl --fail-with-body -sS -X POST http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-raw '{
  "model": "kimi-k3.1-pro",
  "messages": [
    {
      "role": "user",
      "content": "Hello"
    }
  ],
  "max_tokens": 16
}'
```

## Benchmark

```bash
vllm bench serve \
  --model '${MODEL_PATH}' \
  --host localhost \
  --port 30000 \
  --backend openai-chat \
  --dataset-name random \
  --endpoint /v1/chat/completions \
  --served-model-name kimi-k3.1-pro
```

Run these clients on the proxy host (meta) or bind its address in the interactive page for a remote client.

## Tuned preset: A3 W4A8 8P+8D · 1M with MemCache (start Prefill group 2 manually)

The generated Prefill commands cover only P0–P3. Repeat them on P4–P7 with P4 as master. Before starting the proxy, register both P0 and P4 on port 29088. Sixteen A3 engine hosts each run one 1 GiB provider and a zero-capacity engine client. A separate host runs the proxy and, for a new pool, MetaService.

- Key: `ascend_a3_w4a8_memcache` · opt-in
- Qualified on: hardware `ascend_910c` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w4a8`
- Source: [Kimi K3.1 Pro §5.3 pooled PD](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Kimi-K3.1-Pro.html#53-pooled-pd) (revision `bc2b242f9b26`)
- vLLM image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-a3` (the Docker command above uses it)
- Builder choices it implies (already in the command above): `frontend=python`, `pd_router=ascend`, `pd_connector=mooncake_ascend`, `kv_offload=ascend_store_memcache`, `tool_calling` on, `reasoning` on, `spec_decoding` on
- Every point rendered as JSON: https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro/presets/ascend_a3_w4a8_memcache.json

### Runbook

Set `HOST_META` to the proxy host's address. For a new pool, start
MetaService there first. All 16 P/D hosts need access to ports
5000 and 6000. Check port 8099 for sixteen 1 GiB segments before
starting the engines. Each engine must use `mmc-local.conf`, separate
from the provider's `mmc-local-standalone.conf`.
Check `world_size` for the installed runtime. Allow at least 272
participants if all 256 workers and 16 providers register separately.
For an existing pool, keep both approved configuration files readable
on each engine host for the preflight checks. Reuse the running
providers and MetaService. On the proxy host, point the proxy command
at the matching Ascend checkout if the image path is unavailable.

On P4–P7 only, set `HOST_P0` through `HOST_P3` to the P4–P7 IPs in order.
Repeat the P0–P3 container and configuration steps there. For a new pool,
start one provider per host, including P4–P7. Once all 16 providers are
ready, start both Prefill groups with P0 and P4 as their respective
masters. Start D0–D7 only once.

Before starting the proxy, set `HOST_P0` and `HOST_P4` on the proxy host
to the actual master IPs. Replace the generated Prefill arguments with
`--prefiller-hosts "$HOST_P0" "$HOST_P4" --prefiller-ports 29088 29088`.
Keep all 128 Decode endpoints. Start the proxy once both Prefill APIs
and all Decode APIs are ready.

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
