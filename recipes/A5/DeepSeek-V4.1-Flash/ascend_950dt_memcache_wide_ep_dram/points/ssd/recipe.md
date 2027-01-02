# deepseek-ai/DeepSeek-V4.1-Flash — vLLM serving recipe

> DeepSeek V4.1 Flash vision-language MoE (552B backbone; 8B active per prompt token, 16B per output token) combining sliding-window plus compressed sparse attention with a two-level indexer, engram n-gram memory, hyper-connections, and a DSpark multi-token draft head.

Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `default` (FP8 (1017)) · features `tool_calling`, `reasoning`, `spec_decoding` · KV offload `ascend_store_memcache` · PD router `ascend` · preset `ascend_950dt_memcache_wide_ep` at point `ssd`

- Interactive page: https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash?hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_memcache_wide_ep&point=ssd
- This configuration as JSON: https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash.json?hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_memcache_wide_ep&point=ssd

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `h100`, `h200`, `b200`, `gb200`, `b300`, `gb300`, `dgx_station_gb300`, `mi300x`, `mi325x`, `mi350x`, `mi355x`, `ascend_950dt`, `ascend_910c`, `ascend_910b`
- `variant`: `default`, `fp8_1214`, `fp8`, `ascend_w4a8`, `ascend_w4a8_1214`
- `strategy`: `single_node_tp`, `single_node_tep`, `single_node_dep`, `multi_node_tp`, `multi_node_tep`, `multi_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding`, `text_only`, `encoder_parallel` (default: `tool_calling`, `reasoning`, `encoder_parallel`). Use `features=none` to turn them all off.
- This pool preset fixes the physical hosts, devices, role sizes, Ascend proxy, and transfer connector.
- `pool_mode=existing` checks an existing Memcache pool. `pool_mode=new` prepares fresh configurations for the selected deployment.
- `prefill_rank` and `decode_rank` select the displayed role node. `node_commands[]` includes all hosts and their processes.
- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:
  - `b200_agentx_tp` — AgentX TP (b200 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=b200&variant=fp8&strategy=single_node_tp&preset=b200_agentx_tp`
  - `b200_agentx_dep` — AgentX DEP (b200 · DEP · Agentic (InferenceX AgentX) · opt-in): `hardware=b200&variant=fp8&strategy=single_node_dep&preset=b200_agentx_dep`
  - `gb200_agentx_tp` — AgentX TP (gb200 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&variant=fp8&strategy=single_node_tp&preset=gb200_agentx_tp`
  - `gb200_agentx_dep` — AgentX DEP (gb200 · DEP · Agentic (InferenceX AgentX) · opt-in): `hardware=gb200&variant=fp8&strategy=single_node_dep&preset=gb200_agentx_dep`
  - `b300_agentx_tp` — AgentX TP4 (b300 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&variant=fp8&strategy=single_node_tp&preset=b300_agentx_tp`
  - `b300_agentx_dep` — AgentX DEP2 (b300 · DEP · Agentic (InferenceX AgentX) · opt-in): `hardware=b300&variant=fp8&strategy=single_node_dep&preset=b300_agentx_dep`
  - `mi325x_agentx` — AgentX TP8 / TP4 / TP2 (mi325x · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=mi325x&variant=fp8&strategy=single_node_tp&preset=mi325x_agentx`
  - `mi300x_agentx` — AgentX TP8 / TP4 (mi300x · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=mi300x&variant=fp8&strategy=single_node_tp&preset=mi300x_agentx`
  - `mi355x_agentx` — AgentX TP (mi355x · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=mi355x&variant=fp8&strategy=single_node_tp&preset=mi355x_agentx`
  - `mi355x_agentx_dp` — AgentX DEP8 (mi355x · DEP · Agentic (InferenceX AgentX) · opt-in): `hardware=mi355x&variant=fp8&strategy=single_node_dep&preset=mi355x_agentx_dp`
  - `mi355x_agentx_pd` — AgentX DEP2 prefill / DEP8 decode (Mooncake) (mi355x · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=mi355x&variant=fp8&strategy=pd_cluster&preset=mi355x_agentx_pd`
  - `gb300_agentx_tp` — AgentX TP4 (Dynamo) (gb300 · TP · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&variant=fp8&strategy=single_node_tp&preset=gb300_agentx_tp`
  - `gb300_agentx_pd` — AgentX DEP2 prefill / DEP decode (Dynamo) (gb300 · PD · Agentic (InferenceX AgentX) · opt-in): `hardware=gb300&variant=fp8&strategy=pd_cluster&preset=gb300_agentx_pd`
  - `ascend_a2_w4a8_colocated` — DP2 × TP8 (ascend_910b · Multi-node DEP · default): `hardware=ascend_910b&variant=ascend_w4a8&strategy=multi_node_dep&nodes=2&preset=ascend_a2_w4a8_colocated`
  - `ascend_a3_w4a8_colocated` — DP4 × TP4 (ascend_910c · DEP · default): `hardware=ascend_910c&variant=ascend_w4a8&strategy=single_node_dep&preset=ascend_a3_w4a8_colocated`
  - `ascend_a5_mxfp_colocated` — DP8 × TP1 (ascend_950dt · DEP · default): `hardware=ascend_950dt&strategy=single_node_dep&preset=ascend_a5_mxfp_colocated`
  - `ascend_a2_w4a8_pd` — 1P1D(DP2/PCP4 + DP8/TP1) (ascend_910b · PD · default): `hardware=ascend_910b&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a2_w4a8_pd`
  - `ascend_a3_w4a8_pd` — 1P1D(DP4/PCP4 or DP16/PCP1 + DP16/TP1) (ascend_910c · PD · default): `hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_w4a8_pd`
  - `ascend_a5_pd` — 1P1D(DP8/TP1 + DP8/TP1) (ascend_950dt · PD · default): `hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_a5_pd`
  - `ascend_950dt_deepinfer` — DeepInfer 1P1D(DP8/TP1 + DP8/TP1) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=fp8_1214&strategy=pd_cluster&preset=ascend_950dt_deepinfer`
  - `ascend_950dt_memcache_pool` — Memcache 1P1D(DP8/TP1 + DP8/TP1) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_memcache_pool`
  - `ascend_950dt_deepinfer_memcache` — DeepInfer Memcache 1P1D(DP8/TP1 + DP8/TP1) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&variant=fp8_1214&strategy=pd_cluster&preset=ascend_950dt_deepinfer_memcache`
  - `ascend_950dt_memcache_pcp8` — Memcache 1P1D(DP1/PCP8, experimental + DP8/TP1) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_memcache_pcp8`
  - `ascend_950dt_memcache_wide_ep` — Memcache 1P1D(DP8/TP1 + DP16/TP1) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_memcache_wide_ep`
  - `ascend_950dt_mooncake_pool` — Mooncake 1P1D(DP8/TP1 + DP8/TP1) (ascend_950dt · PD · opt-in): `hardware=ascend_950dt&strategy=pd_cluster&preset=ascend_950dt_mooncake_pool`
  - `ascend_a3_memcache_pool` — Memcache 1P1D(DP4/PCP4 + DP16/TP1) (ascend_910c · PD · opt-in): `hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_memcache_pool`
  - `ascend_a3_memcache_dp16` — Memcache 1P1D(DP16/PCP1 + DP16/TP1) (ascend_910c · PD · opt-in): `hardware=ascend_910c&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a3_memcache_dp16`
  - `ascend_a2_memcache_pool` — Memcache 1P1D(DP2/PCP4 + DP8/TP1) (ascend_910b · PD · opt-in): `hardware=ascend_910b&variant=ascend_w4a8&strategy=pd_cluster&preset=ascend_a2_memcache_pool`

## Install

Start the container on each host as shown under Serve, then continue with the pool configuration and service.

[Pool setup guide](<https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5311-prepare-memcache>)

## Serve

Connect to the existing Memcache pool using its approved LocalService files and running endpoints.

Start one container on each host. The remaining steps run inside those containers, in a separate shell for each process.

### Container on p (on the host)

```bash
# Prepare the 950DT host routes, HDK and kernel. Install memfabric-hybrid and memcache-hybrid (both >=1.3.0) in each container. Verify that npu-smi info lists eight NPUs and the checkpoint is readable at the mounted path. This example uses Device UB.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${SSD_DEVICE_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
export NAME="deepseek-v41-950dt"
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing existing Memcache config directory" >&2; exit 1; }
test -b "${SSD_DEVICE_PATH}" || { echo "SSD_DEVICE_PATH must name a block device" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=512g \
  --device /dev/ummu \
  --device /dev/uburma \
  --device "${SSD_DEVICE_PATH}":"${SSD_DEVICE_PATH}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /var/log/npu:/usr/slog \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e MODEL_PATH \
  -e MEMCACHE_CONFIG_DIR \
  -e SSD_DEVICE_PATH \
  "$IMAGE" bash
```

### Container on d (on the host)

```bash
# Prepare the 950DT host routes, HDK and kernel. Install memfabric-hybrid and memcache-hybrid (both >=1.3.0) in each container. Verify that npu-smi info lists eight NPUs and the checkpoint is readable at the mounted path. This example uses Device UB.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${SSD_DEVICE_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
export NAME="deepseek-v41-950dt"
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing existing Memcache config directory" >&2; exit 1; }
test -b "${SSD_DEVICE_PATH}" || { echo "SSD_DEVICE_PATH must name a block device" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=512g \
  --device /dev/ummu \
  --device /dev/uburma \
  --device "${SSD_DEVICE_PATH}":"${SSD_DEVICE_PATH}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /var/log/npu:/usr/slog \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e MODEL_PATH \
  -e MEMCACHE_CONFIG_DIR \
  -e SSD_DEVICE_PATH \
  "$IMAGE" bash
```

### Container on d1 (on the host)

```bash
# Prepare the 950DT host routes, HDK and kernel. Install memfabric-hybrid and memcache-hybrid (both >=1.3.0) in each container. Verify that npu-smi info lists eight NPUs and the checkpoint is readable at the mounted path. This example uses Device UB.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${SSD_DEVICE_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
export NAME="deepseek-v41-950dt"
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing existing Memcache config directory" >&2; exit 1; }
test -b "${SSD_DEVICE_PATH}" || { echo "SSD_DEVICE_PATH must name a block device" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=512g \
  --device /dev/ummu \
  --device /dev/uburma \
  --device "${SSD_DEVICE_PATH}":"${SSD_DEVICE_PATH}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /var/log/npu:/usr/slog \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e MODEL_PATH \
  -e MEMCACHE_CONFIG_DIR \
  -e SSD_DEVICE_PATH \
  "$IMAGE" bash
```

### Pool config: mmc-local.conf on p

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on p without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
```

### Pool config: mmc-local.conf on d

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
```

### Pool config: mmc-local.conf on d1

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d1 without modifying it.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
```

### Check existing pool endpoints on p

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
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

### Check existing pool endpoints on d

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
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

### Prefill · p0 on p

Start the prefill and decode workers in this group together.

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 0 · local DP 8 · HTTP 7100, 7101, 7102, 7103, 7104, 7105, 7106, 7107

```bash
set -eu
unset VLLM_DEEP_GEMM_WARMUP VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export VLLM_USE_FASTOKENS=1
export HCCL_IF_IP="${HOST_P}"
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_BUFFSIZE=1024
export VLLM_USE_RUST_FRONTEND=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve "${MODEL_PATH}" \
  --tokenizer-mode deepseek_v41 \
  --max-model-len 1048576 \
  --block-size 128 \
  --quantization deepseek_v4_fp8 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --trust-remote-code \
  --port 7100 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
  --served-model-name dsv41 \
  --host "${HOST_P}" \
  --data-parallel-rpc-port 12321 \
  --renderer-num-workers 4 \
  --enable-prefix-caching \
  --data-parallel-address "${HOST_P}" \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --swa-bounded-replay \
  --enforce-eager \
  --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":26010},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
  --prefill-context-parallel-size 1 \
  --max-num-batched-tokens 8192
```

### Decode · d0 on d

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 0 · local DP 8 · HTTP 7100, 7101, 7102, 7103, 7104, 7105, 7106, 7107

```bash
set -eu
unset VLLM_DEEP_GEMM_WARMUP VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export VLLM_USE_FASTOKENS=1
export HCCL_IF_IP="${HOST_D}"
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_BUFFSIZE=1600
export VLLM_USE_RUST_FRONTEND=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve "${MODEL_PATH}" \
  --tokenizer-mode deepseek_v41 \
  --max-model-len 1048576 \
  --block-size 128 \
  --quantization deepseek_v4_fp8 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --trust-remote-code \
  --port 7100 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 0 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
  --served-model-name dsv41 \
  --host "${HOST_D}" \
  --data-parallel-rpc-port 12321 \
  --renderer-num-workers 4 \
  --enable-prefix-caching \
  --prefill-context-parallel-size 1 \
  --data-parallel-address "${HOST_D}" \
  --max-num-batched-tokens 384 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --no-swa-bounded-replay \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":false,"enable_fused_mc2":3,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":27010},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}'
```

### Decode on d1

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 8 · local DP 8 · HTTP 7100, 7101, 7102, 7103, 7104, 7105, 7106, 7107

```bash
set -eu
unset VLLM_DEEP_GEMM_WARMUP VLLM_ENGINE_READY_TIMEOUT_S
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
export MMC_LOCAL_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}"/mmc-local.conf
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export VLLM_USE_FASTOKENS=1
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_BUFFSIZE=1600
export VLLM_USE_RUST_FRONTEND=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve "${MODEL_PATH}" \
  --tokenizer-mode deepseek_v41 \
  --max-model-len 1048576 \
  --block-size 128 \
  --quantization deepseek_v4_fp8 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --trust-remote-code \
  --port 7100 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 8 \
  --data-parallel-start-rank 8 \
  --data-parallel-multi-port-external-lb \
  --enable-expert-parallel \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
  --served-model-name dsv41 \
  --host "${HOST_D1}" \
  --data-parallel-rpc-port 12321 \
  --renderer-num-workers 4 \
  --enable-prefix-caching \
  --prefill-context-parallel-size 1 \
  --data-parallel-address "${HOST_D}" \
  --max-num-batched-tokens 384 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --no-swa-bounded-replay \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":false,"enable_fused_mc2":3,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":27010},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}'
```

Wait for the prefill and decode HTTP endpoints to be ready.

### Ascend Router on p

```bash
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port 1999 --prefiller-hosts "${HOST_P}" "${HOST_P}" "${HOST_P}" "${HOST_P}" "${HOST_P}" "${HOST_P}" "${HOST_P}" "${HOST_P}" --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 --decoder-hosts "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107 7100 7101 7102 7103 7104 7105 7106 7107 --workers 4
```

## Verify

```bash
curl --fail-with-body -sS -X POST http://localhost:1999/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-raw '{
  "model": "dsv41",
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
  --port 1999 \
  --backend openai-chat \
  --dataset-name random \
  --endpoint /v1/chat/completions \
  --served-model-name dsv41
```

Run these clients on the proxy host (p) or bind its address in the interactive page for a remote client.

## Tuned preset: Memcache 1P1D(DP8/TP1 + DP16/TP1)

One DP8 Prefill host and two eight-NPU Decode hosts form a three-host Memcache deployment.

- Key: `ascend_950dt_memcache_wide_ep` · opt-in
- Qualified on: hardware `ascend_950dt` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `default`, `fp8_1214`
- Source: [DeepSeek-V4.1-Flash · 950DT wide EP Decode with Memcache](https://github.com/vllm-project/vllm-ascend/blob/a201a3291b3fb925d58f099c480f2f969a763f9a/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L907-L941) (revision `a201a3291b3f`)
- vLLM image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5` (the Docker command above uses it)
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `kv_offload=ascend_store_memcache`, `frontend=python`, `tool_calling` on, `reasoning` on, `spec_decoding` on, `encoder_parallel` off
- Every point rendered as JSON: https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash/presets/ascend_950dt_memcache_wide_ep.json

### Points

Each point is a delta on the preset; select one with `point=<key>`.

| Point | Select |
|---|---|
| DRAM (default) | `point=dram` |
| DRAM + SSD (**in use**) | `point=ssd` |

### Runbook

Prepare [Memcache](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5311-prepare-memcache) on all three hosts. Use the first Decode host (`HOST_D`) as DP master. Set the local IP and interface on each host. Start both Decode servers with ranks 0–7 and 8–15 before checking readiness. Mooncake uses KV ports 27010–27025 across the Decode ranks. Verify ports 7100–7107 on each of the three hosts before starting the proxy on 1999.

## Guide

> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.

### Overview

DeepSeek-V4.1 is a vision-language Mixture-of-Experts model: **552B backbone parameters
plus 196B of Engram memory, 8B active per prompt token and 16B per output token**, 40
transformer layers at hidden size 5120, with a 32-layer ViT and aligner in front of the
text stack. Six things distinguish it from V4:

- **Causal encoder-decoder.** The 40 layers split into a 20-layer encoder and a
  20-layer decoder, and the decoder's global KV is projected from the encoder's final
  hidden state instead of being computed layer by layer. Prefill therefore only runs
  the encoder half, which is where the 8B-prefill / 16B-decode split comes from.
- **Two-tier sparse attention.** Every layer attends over a 128-token sliding window.
  Layers that carry a compression ratio add compressed KV latents reaching further
  back, pooled by a learned softmax gate. A small side attention — the *indexer*,
  inherited from V3.2-Exp — scores those latents and keeps the best 512 per query,
  pre-filtered by a candidate stage that selects 2048 blocks of 8. Only four layers
  (2, 8, 14, 20) actually compress their own KV; the rest read that cache. V4.1 uses
  only compression ratios 1 and 2, where V4 used 4 and 128.
- **Engram n-gram memory.** Layers 1 and 14 each own a hash table of ~384M rows x 256
  dims, looked up by 2-, 3- and 4-gram hashes of the input and written into the residual
  stream through a learned gate. These two tables alone are **196.6B parameters (~183 GiB)** —
  plan capacity for them, they dominate everything except the experts.
- **Hyper-Connections.** The residual stream is carried as 4 parallel copies; each
  sublayer derives its own pre/post/combine coefficients from the stream, with the
  combine matrix made doubly stochastic by 20 Sinkhorn iterations.
- **DSpark draft head.** Three stages (128 routed experts each, 3 activated) draft a
  block of 5 tokens, reading the attention input of layers 37-39, with a Markov bias
  head and a confidence head on the last stage.
- **Mixed MXFP4/MXFP8 checkpoint.** Routed expert weights are MXFP4; everything else is
  MXFP8 block-quantized, UE8M0 scales throughout. Embedding and LM head are BF16.

Routing is 6 of 384 experts per token plus one shared expert, scored with
`sqrtsoftplus` and a `noaux_tc` bias — with a **separate routing bias for tokens
inside an image span**, so vision and text tokens do not compete for the same experts.

### Checkpoints

| Variant | Checkpoint | Notes |
|---|---|---|
| **FP8 (1017)** (default) | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 2026-10-17 weight update — recommended |
| **FP8 (1214)** | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 2026-12-14 weight update |
| **FP8 (0909)** | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | Launch release (2026-09-09) |

**1017 is the default here.** It is a minor update with the same architecture,
`config.json`, tokenizer and prompt encoding as the launch checkpoint — only the
weights change. DeepSeek reports gains across reasoning, coding, agentic and visual
benchmarks (e.g. Terminal-Bench 4.0 31.2 → 42.3, HLE w/o tools 36.8 → 42.6) along with
shorter outputs. Both serve with the same command; the Variant row only swaps the model
id. Like the launch repo it ships no Jinja chat template, which the
`--tokenizer-mode deepseek_v41` flag already covers. Pick **FP8 (0909)** to reproduce
earlier results.

**FP8 (1214)** is the next weight update, with the same architecture, `config.json`
and tokenizer. DeepSeek reports agentic and coding gains over 1017 (e.g. Terminal-Bench
4.1 39.2 → 61.1, OSWorld V2.1 74.9 → 83.3), and the model now makes parallel tool
calls, which cut tool round trips and end-to-end task time at a comparable output
length. Its model card recommends `top_p=1.0`. The repo adds a Jinja chat template
that DeepSeek marks reference-only; the `--tokenizer-mode deepseek_v41` flag encodes
prompts without it. Its reference `encoding.py` renders the same prompt text as 1017
and only changes tokenization: special-token spellings in user text and tool results
encode as ordinary text. When serving it, use
`deepseek-ai/DeepSeek-V4.1-Flash-1214` as the model name in the client examples below.

The verified hardware badges and the measured numbers in the sections below
(benchmarks, KV offloading validation) were taken on the 0909 launch checkpoint; the
1017 and 1214 weights share its config and footprint but have not been separately re-run.

### Context length

1,048,576 tokens, reached by YaRN with factor 16 over a 65,536-token training window.
Compressed KV rotates at its own RoPE theta (160,000) because one latent stands for
several tokens, so its positions are further apart than the raw stream's.

### Images

Images enter the prompt as `<|deepseek_image|>` spans; every position in the span
carries the image token id, and the per-position role (start / newline / end / image)
comes from the processor. The vision tower is a 32-layer ViT at hidden size 1024, patch
14, with a 3x downsampling aligner and a cap of 1024 tokens per image (minimum 295,936
pixels). There is **no limit on images per prompt**. Merged embeddings enter the text
model as `inputs_embeds`, before the hyper-connection stream expansion, while raw token
ids still flow through so the router can apply the image routing bias.

Tick **Encoder parallel** to run the ViT data-parallel (`--mm-encoder-tp-mode data`)
instead of tensor-parallel: at 32 layers / hidden 1024 the encoder is small enough
that TP communication costs more than it saves, which can significantly reduce TTFT
for multi-image requests. It is mutually exclusive with **Text only**.

### Reasoning and tool calling

Two thinking modes and a **numeric reasoning budget** rather than discrete tiers.
Send them as `chat_template_kwargs`:

| key | values |
|---|---|
| `thinking` / `enable_thinking` | boolean; if you send both they must agree |
| `reasoning_effort` | `low` (25), `high` (50), `xhigh` (75), `max` (100), **or an integer 1-100** |

The top-level OpenAI `reasoning_effort` field also works, where `"none"` turns
thinking off. `"minimal"` and `"medium"` are rejected — they are not part of this
model's set.

Note that the DeepSeek API maps its `low` / `high` / `max` tiers to 50 / 75 / 100,
while the open-source prompt encoder (and therefore vLLM) maps `low` / `high` /
`xhigh` / `max` to 25 / 50 / 75 / 100. A request tuned at `high` on the API runs at
effort 50 here; pass an integer if you need parity.

> **With both keys unset, thinking is ON at effort 50.** The do-nothing config is
> the most verbose one, so a request with a small `max_tokens` spends its budget on
> the trace and returns empty `content` with `finish_reason=length`. That reads as a
> broken model and is not. Either pin `thinking: false` or give the budget room.

In thinking mode the budget is rendered into the prompt as a `Reasoning Effort: N`
prefix on the first turn only.

```python
resp = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
    messages=[{"role": "user", "content": "What is 17*19?"}],
    extra_body={"chat_template_kwargs": {"thinking": True, "reasoning_effort": 25}},
)
```

DeepSeek's published numbers use `temperature=1.0`, `top_p=0.95` and effort 100 with
`max_tokens` of at least 256K. The tech report notes that efforts of 60-80 recover most
of that accuracy at well under half the tokens, so reserve `max` for hard tasks.

Tool calls are wrapped in DSML tag blocks rather than JSON fences, and tool output
comes back in `<tool_result>` tags.

### Speculative decoding

DSpark is the only speculative method for this checkpoint. V4.1 dropped the MTP module
that V3 and V4 trained alongside the backbone. **Speculative decoding** enables a 5-token
block. On NVIDIA, MI300X, MI325X, MI350X and MI355X it also turns on adaptive
verification (see the feature description); AgentX presets keep fixed verification.
Acceptance depends on the workload, so measure it on your own traffic before
sizing a deployment around it.
The drafter's experts add roughly 14B parameters to the load.

### Serving text-only

Tick **Text only** to add `--language-model-only`, which skips the vision encoder
entirely. Worth it whenever the workload is text: it drops the ViT and aligner from
the load and frees that VRAM for KV cache. It is mutually exclusive with
`encoder_parallel`. The verified GB200 runs (TP4 and 1P1D) were text-only.

### Prefill/Decode disaggregation

The **Prefill/Decode Disaggregation** strategy is the verified 1P1D layout on GB200
NVL4: one tray (4 GPUs) per role, TP4 in each pool, KV handed over through NIXL,
fronted by `vllm-router --vllm-pd-disaggregation`. Both pools disable FlashInfer
autotune plus JIT and CuTeDSL warmup via `--kernel-config`, skip the DeepGEMM warmup
(`VLLM_DEEP_GEMM_WARMUP=skip`), and cap `--max-num-seqs` at 32. On 8-GPU nodes the
same layout becomes TP8 per role.

With **Speculative decoding** on, DSpark runs in both pools so the transferred KV
stays compatible.

#### GB300

GB300's **AgentX DEP2 prefill / DEP decode (Dynamo)** preset runs both pools as DEP,
per [SemiAnalysisAI/InferenceX#5015](https://github.com/SemiAnalysisAI/InferenceX/pull/5015):
5 to 12 DEP2 prefill workers and one DEP16 or DEP32 decode worker. Keep them on DEP;
MegaMoE needs expert parallelism. The preset's runbook covers the worker layout, the
Engram peer group across prefill workers, and the Dynamo frontend.

### Memory

The checkpoint is roughly **511 GB on disk** (476 GiB), which breaks down as:

| Component | Entries | Stored |
|---|---:|---:|
| Routed + DSpark experts (MXFP4) | 557.2B | 259.5 GiB |
| Engram tables (FP8) | 196.6B | 183.1 GiB |
| Attention, dense projections, routers (FP8) | 7.4B | 6.9 GiB |
| Embedding + LM head (BF16), norms (FP32) | 2.0B | 3.9 GiB |
| UE8M0 block scales | 23.6B | 21.9 GiB |

DeepSeek's 552B backbone figure covers the routed experts, attention and embeddings;
the Engram tables, the ~14B DSpark drafter and the block scales sit outside it.

`vram_minimum_gb: 614` is that total times the schema's 1.2 headroom factor. It fits
one GB200 NVL4 tray (768 GB) at TP4, or one 8-GPU H200 node (1128 GB) with room for
KV cache.

KV cache is a small share of that budget. The compressed latents are shared across
layers and trained to be stored in FP4, and DeepSeek puts the resulting global KV at
**890 bytes per token**, about a quarter of V4-Flash; by that accounting a full 1M-token
prompt holds under 1 GB of global KV, plus a fixed 128-token sliding window per layer.
Weights and batch size, not cache, set the capacity limit — still, measure before
assuming a given context/batch fits.

### Prerequisites

- vLLM 0.31.0+, from the pip wheel or the release image. The architecture shipped in
  0.30.0 ([vllm-project/vllm#56228](https://github.com/vllm-project/vllm/pull/56228));
  0.31.0 adds the KV-offload fix ([vllm-project/vllm#57145](https://github.com/vllm-project/vllm/pull/57145))
  and the ROCm Engram host-memory gate ([vllm-project/vllm#57491](https://github.com/vllm-project/vllm/pull/57491)).
  The launch-day `deepseekv41-flash-0909` image is no longer needed.
- On AMD the Docker tab uses `vllm/vllm-openai-rocm:nightly-rocm100`, the ROCm 10.0
  nightly the AMD rows were verified on. **MI355X and MI325X need it**: their
  commands pass `--monokernel`, and MI355X also passes the ROCm MXFP4 indexer.
  Both are on `main` but not in 0.31.0, so the Install block offers only Docker
  on those two SKUs. MI300X and MI350X also run from the ROCm pip wheel.
- The Rust OpenAI frontend is selected by default in the command builder. Switch
  to Python if you encounter unsupported features or compatibility issues.
- Expect a long first load: `VLLM_ENGINE_READY_TIMEOUT_S=3600` is set for that reason.
- On AMD, the generated command sets `VLLM_USE_BREAKABLE_CUDAGRAPH=1`. DeepSeek-V4.1-Flash does not support `torch.compile`, and the ROCm sparse SWA backend only supports uniform-batch CUDA graphs. Without breakable CUDA graphs, default `FULL_AND_PIECEWISE` dies at capture.
- On AMD, the generated command passes `--moe-backend aiter` rather than naming a kernel. Naming `aiter_triton_mxfp4_bf16` pins the Triton W4A16 `_moe_gemm_a16w4` kernel; the plain name lets vLLM select the Composable Kernel a8w4 experts, used in the MI355X benchmark below. It also sets `AITER_TRITON_LOG_LEVEL=ERROR` to drop AITER's per-call "Gluon unavailable" warning, which is constant on gfx950 and dominated the server log.
- On MI355X, **Tensor Parallel** inherits vLLM's scheduler limits. Tune `--max-num-seqs` for your traffic and memory budget if needed. The benchmark configuration below records an explicit limit for reproducibility.

### Verifying

Serve, then send one text request and one image request — the vision tower is a
separate path and a text-only smoke test will not exercise it:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash-1017",
       "messages":[{"role":"user","content":"What is 17*19? Return only the integer."}]}'
```

A correct answer is `323`.

### Performance tuning

Start with vLLM's defaults and tune one parameter at a time for your workload:

- `--max-num-seqs`: raise the running-sequence limit if it causes queueing and
  memory permits; lower it if larger batches hurt latency or memory use.
- `--max-num-batched-tokens`: balance prefill throughput against decode latency
  and memory use by adjusting the token budget per scheduling iteration.
- `--max-cudagraph-capture-size`: cover expected decode batches, including DSpark
  draft tokens, while accounting for graph memory and startup cost: 128 sequences
  with five drafts need `128 * (1 + 5) = 768` tokens, which the MI355X AgentX
  presets round up to 1024.
- `--max-model-len`: size the context limit for your prompt plus output lengths.

### MI355X Tensor Parallel

On MI355X, **Tensor Parallel** defaults to **TP2** with Engram CPU offload
(`--engram-config '{"cpu_offload":true}'`). The Engram tables cost 47.2 GiB of
device memory per rank at TP4 and 94.4 GiB at TP2; on a 288 GiB card the TP2
figure does not fit beside half the checkpoint, so the tables move to pinned
host memory. TP2 halves the GPUs per server and so doubles the servers per
node. For TP4, pass `--tensor-parallel-size 4` and
`--engram-config '{"cpu_offload":false}'` to keep the tables resident.

The offload resolves on gfx950 only on builds carrying
[vllm-project/vllm#57491](https://github.com/vllm-project/vllm/pull/57491),
which widened two `is_cuda()` gates to `is_cuda_alike()`. Those builds also
default `cpu_offload` on through `VLLM_PLE_CPU_OFFLOAD`, so set it explicitly
rather than inheriting the default.

`--monokernel` selects the mono decode layer from
[vllm-project/vllm#60397](https://github.com/vllm-project/vllm/pull/60397),
which [vllm-project/vllm#61082](https://github.com/vllm-project/vllm/pull/61082)
extended to all 40 backbone layers and moved from the
`VLLM_ROCM_MONO_DECODE` environment variable to this flag. Two persistent
launches cover a layer for decode steps of up to 48 rows, which with five
DSpark drafts is concurrency 8; larger steps fall back to the regular path, so
the gain is largest at low concurrency and fades as concurrency rises.

Decoder SWA bounded replay
([vllm-project/vllm#59039](https://github.com/vllm-project/vllm/pull/59039))
is on by default on ROCm, so the recipe no longer passes
`--no-swa-bounded-replay`. Use a nightly from 2026-10-13 or later; earlier
ROCm builds lack the replay window clamp and fault at the first prefix hit.

#### AgentX on MI355X

Two opt-in presets render the single-node lanes of
[InferenceX #5416](https://github.com/SemiAnalysisAI/InferenceX/pull/5416) on the
vLLM main ROCm nightly they pin, one point per benchmark concurrency.
[AgentX TP](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash.md?hardware=mi355x&variant=fp8&strategy=single_node_tp&preset=mi355x_agentx) serves TP8 and TP4 at concurrency 1 with
resident Engram tables, and TP2 at 4 to 16 with Engram CPU offload.
[AgentX DEP8](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash.md?hardware=mi355x&variant=fp8&strategy=single_node_dep&preset=mi355x_agentx_dp) serves DEP8 with MoRI all-to-all, AITER
MegaMoE, the amd_kernels routes, dynamic lpt_2d expert load balancing and the cross-DP
prefill hold at 256 to 1280. Their points carry the corresponding sequence caps,
prefill budgets and graph sizes. The lanes served **FP8 (0909)**. These limits are
workload-specific, not generic defaults.

[AgentX DEP2 prefill / DEP8 decode (Mooncake)](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash.md?hardware=mi355x&variant=fp8&strategy=pd_cluster&preset=mi355x_agentx_pd) renders the disaggregated lane of
[InferenceX #5603](https://github.com/SemiAnalysisAI/InferenceX/pull/5603): two or three
DEP2 prefill workers with a host KV tier and one DEP8 decode server,
KV over Mooncake RDMA, behind the ATOMesh router. Its runbook covers the image, the
worker layout and the router settings.

### MI300X Tensor Parallel

On MI300X, **Tensor Parallel** takes the recipe default of **TP4** with the
Engram tables offloaded to pinned host memory
(`--engram-config '{"cpu_offload":true}'`). At TP4 the resident weights are
roughly 81 GiB per rank, which leaves a healthy KV pool on a 192 GB card.

**TP2 does not fit on this SKU.** At TP2 the offloaded weights rise to roughly
145 GiB per rank, and a measured run reported
`Available KV cache memory: -13.51 GiB`, so the engine refused to start with
`No available memory for the cache blocks`. That was already with the
sparse-attention indexer buffer halved to 4096 batched tokens. Raising
`--gpu-memory-utilization` and halving the buffer again recover roughly 13 GiB
between them, which still leaves no usable KV for a 1M-context model, so TP2
is not offered here. MI325X runs the same TP2 configuration successfully on
its larger 256 GB card.

MI300X is gfx942 and needs the same two workarounds as MI325X: no FP4 MFMA, so
the MXFP4 experts run through a Triton kernel and device memory is better spent
on KV than on resident Engram tables; and piecewise graph capture segfaults
every worker, so this recipe sets `VLLM_USE_BREAKABLE_CUDAGRAPH=0` and captures
only full decode graphs
(`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`), with prefill
eager.

This recipe does not pass `--monokernel`. With the kernels' weight copies
included, #60731 measured 170.11 GiB of weights a rank. At
`--gpu-memory-utilization 0.9` a 192 GiB MI300X leaves about 2.7 GiB beside
those weights.

The offload resolves on gfx942 only on builds carrying
[vllm-project/vllm#57491](https://github.com/vllm-project/vllm/pull/57491),
the same gate MI325X and MI355X need. Those builds also default `cpu_offload`
on through `VLLM_PLE_CPU_OFFLOAD`, so set it explicitly rather than inheriting
the default.

### MI325X Tensor Parallel

On MI325X, **Tensor Parallel** takes the recipe default of **TP4**, with the
Engram tables offloaded to pinned host memory
(`--engram-config '{"cpu_offload":true}'`). A 256 GB card leaves roughly
81 GiB per rank of resident weights at TP4 and roughly 145 GiB at TP2; TP2
fits but leaves the smallest KV pool of any arm in this recipe, so TP4 is the
default here rather than the TP2 that MI355X uses on its larger 288 GiB card.
For TP2, pass `--tensor-parallel-size 2`.

MI325X is gfx942, which differs from gfx950 in two ways that matter. It has no
FP4 MFMA, so the MXFP4 experts run through a Triton kernel and device memory is
better spent on KV than on resident Engram tables. It also segfaults in every
worker during piecewise graph capture, so this recipe sets
`VLLM_USE_BREAKABLE_CUDAGRAPH=0` and captures only full decode graphs
(`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`); prefill runs
eagerly.

`--monokernel` selects the gfx942 mono decode kernels from
[vllm-project/vllm#60731](https://github.com/vllm-project/vllm/pull/60731).
They run at TP4 only, on decode steps of up to 42 rows (7 requests with
five DSpark drafts). Larger steps, prefill, and mixed batches take the
regular path, and TP2 stays on vLLM's path. With their weight copies
included, #60731 measured 170.11 GiB of weights a rank, up from 98.88 GiB.
At `--gpu-memory-utilization 0.9` the KV pool still held 11.18 million
tokens. Use a ROCm nightly from 2026-10-20 or later;
`nightly-rocm100-df3bd094aeea829f27baa0a5282830464f601d9f` is the first.
Earlier builds have the flag for gfx950 only and refuse to start on MI325X.

The offload resolves on gfx942 only on builds carrying
[vllm-project/vllm#57491](https://github.com/vllm-project/vllm/pull/57491),
the same gate MI355X needs. Those builds also default `cpu_offload` on through
`VLLM_PLE_CPU_OFFLOAD`, so set it explicitly rather than inheriting the
default.

### H200 Tensor Parallel

On H200, **Tensor Parallel** uses the TP4 default with Engram CPU offload
(`--engram-config '{"cpu_offload":true}'`). The Engram tables move to pinned
host DRAM and are read through UVA, so the output is unchanged. On 141 GB
cards that offload is what makes TP4 practical: it moves 23.6 GiB per rank off
the GPU, leaving 81.2 GiB of resident weights and 38.5 GiB of KV per GPU
(about 20M tokens). No scheduler caps are needed at this replica size.

### Blackwell TP and DEP

On B200, B300, GB200 and GB300, **Tensor Parallel** uses **TP2** with
`FLASHINFER_MLA_SPARSE_DSV41` and Engram CPU offload
(`--engram-config '{"cpu_offload":true}'`), which moves the Engram tables to
pinned host DRAM and reads them through UVA; the output is unchanged.
**Data + Expert Parallel** uses the hardware's
GPU count: DEP4 on GB200/GB300 trays, DEP8 on B200/B300 nodes. It enables
`--enable-expert-parallel`, `FLASHMLA_MEGA_ATTN_DSV41`,
`--kernel-config '{"moe_backend":"deep_gemm_mega_moe"}'`, and
`--engram-config '{"embedding_across_dp":true}'`.

Both configurations set `indexer_kv_dtype` to `mxfp4`, `indexer_sparse_logits`
to `true`, `--kv-cache-dtype fp8`, and `--max-num-seqs 128`. Reasoning uses
`--reasoning-parser deepseek_v41`.

Each Blackwell SKU carries an exact-GPU override that takes precedence over
the shared Blackwell defaults. B300 keeps its existing CUDA Graph capture
configuration (`--max-cudagraph-capture-size 8190`),
`--max-num-batched-tokens 8192` and `--max-num-seqs 256`; B200, GB200 and
GB300 add Engram CPU offload and otherwise inherit the shared Blackwell
settings. On B200 and GB200 both strategies open on the InferenceX AgentX presets (see
**AgentX tuning on NVIDIA GPUs**); pick **Baseline** in the Preset row for the
shared Blackwell settings.
Scheduler limits are workload-dependent at TP2, so size
`--max-num-batched-tokens` and `--max-cudagraph-capture-size` for your own
serving profile. For high interactivity on any of them, use
`--tensor-parallel-size 4`.

### AgentX tuning on NVIDIA GPUs

The InferenceX AgentX lanes that run as one server are presets, each with the lane's
concurrency points (see the **Presets** tab):

- **GB200**: **AgentX TP** (TP4 at concurrency 4, 10 and 16) and **AgentX DEP**
  (DEP4 at 64 to 256), the defaults on GB200
  ([InferenceX #4783](https://github.com/SemiAnalysisAI/InferenceX/pull/4783)).
- **B200**: **AgentX TP** (TP4 at concurrency 4 to 24) and **AgentX DEP**
  (DEP4 at 66, DEP8 at 224 to 576), the defaults on B200
  ([InferenceX #4786](https://github.com/SemiAnalysisAI/InferenceX/pull/4786)).
- **B300**: **AgentX TP4** and **AgentX DEP2** on the specialized decode image
  ([InferenceX #4332](https://github.com/SemiAnalysisAI/InferenceX/pull/4332)).
- **GB300**: **AgentX TP4 (Dynamo)** (TP4 at concurrency 1, 4 and 8, with
  latency-specialized decode)
  ([InferenceX #5015](https://github.com/SemiAnalysisAI/InferenceX/pull/5015)).

The lanes served the 0909 launch checkpoint, **FP8 (0909)**. Where a DEP point uses
fewer than the node's GPUs (DEP4 on B200), run one server per GPU group, each behind
its own vLLM Router.

#### Dynamo disaggregated serving on B300

The AgentX lane in
[InferenceX #4231](https://github.com/SemiAnalysisAI/InferenceX/pull/4231) runs
N DEP2 prefill engines and one DEP decode engine, each with its own sidecar, behind one
KV-routing frontend. Prefill pushes KV to decode with NIXL and keeps a host KV tier.
The `push_as_nixl` connector and `VLLM_MAX_ASYNC_KV_ADMITS_PER_STEP` come from the dev
image `vllm/vllm-openai:nightly-x86_64-dev-20261012-59e75f4`. GB300's Dynamo lane is
the **AgentX DEP2 prefill / DEP decode (Dynamo)** preset (see **GB300** under
Prefill/Decode disaggregation).

| Clients | Prefill engines | Decode | Decode `--max-num-seqs` | `VLLM_MAX_ASYNC_KV_ADMITS_PER_STEP` |
|---|---:|---|---|---|
| 256, 768, 1280, 2048, 3584 | 2, 2, 3, 4, 5 | DEP8 | 18, 40, 72, 132, 168 | 4 |

Both roles use TP1 with expert parallelism and these settings:

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1 NCCL_CUMEM_ENABLE=1
export UCX_MEMTYPE_CACHE=n UCX_MEMTYPE_REG_WHOLE=n UCX_RNDV_PIPELINE_ERROR_HANDLING=y
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_RPC_TIMEOUT=600000
--attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}'
--kernel-config '{"enable_flashinfer_autotune":true,"moe_backend":"deep_gemm_mega_moe","sparse_indexer_topk_backend":"deep_select"}'
--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","enable_adaptive_verification":false}'
--kv-cache-dtype fp8 --gpu-memory-utilization 0.95 --prefill-schedule-interval 2 --enable-ep-weight-filter --numa-bind
```

| Setting | B300 |
|---|---|
| NIXL backend | `LIBFABRIC` over EFA |
| Env | `FI_PROVIDER=efa FI_EFA_USE_DEVICE_RDMA=1 FI_EFA_FORK_SAFE=1 UCX_TLS=cuda_copy,cuda_ipc,srd,tcp NIXL_UCX_SGL_ENABLE=0` |
| Allocator | `--no-enable-cumem-allocator` (EFA cannot register VMM memory) |
| DSpark | adds `"rejection_sample_method":"block"` |
| Engram | `{"cpu_offload":true,"embedding_across_dp":true,"use_thp":false}` |
| Host KV per prefill rank | 70 GiB |
| Prefill `--max-num-batched-tokens` | 16384 |
| Decode EPLB redundant experts | 16 |
| Decode `--numa-bind-nodes` | `0 0 0 0 1 1 1 1` |

On B300, set `--cpu-distributed-timeout-seconds 7200` for the Engram load. NIXL's
LIBFABRIC plugin also needs libfabric and rdma-core from the AWS EFA installer and the
CUDA 12 runtime (`nvidia-cuda-runtime-cu12`), which the image lacks.

Prefill runs `--data-parallel-size 2` per GPU pair with `--max-num-seqs 64`,
`--long-prefill-token-threshold 8192` and `--prefix-cache-retention-interval 32768`. Its
KV config:

```json
{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[
  {"kv_connector":"NixlConnector","kv_connector_module_path":"vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_as_nixl","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"backends":["LIBFABRIC"],"enforce_handshake_compat":false,"kv_lease_duration":120}},
  {"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":75161927680,"lazy_offload":true}}]}}
```

Prefill graphs:
`{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2046],"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2048],"max_cudagraph_capture_size":2046}`.

Decode uses the `NixlConnector` entry alone with `"kv_role":"kv_consumer"` and
`--no-enable-prefix-caching`. It sets `--max-num-batched-tokens` to ten times
`--max-num-seqs` and captures FULL decode-only graphs in steps of 6 up to six times
`--max-num-seqs`. It balances experts with `--enable-eplb` and
`--eplb-config '{"communicator":"symm_mem","num_redundant_experts":16,"window_size":1000,"step_interval":3000,"use_async":true}'`.

Launch the sidecars as in **Dynamo sidecar serving**, with
`--grpc-startup-deadline-secs 3600`. Start the frontend so that every request prefills
on a prefill engine and each session stays on one prefill engine's prefix and host KV
cache.

```bash
export DYN_ROUTER_TEMPERATURE=0 DYN_ROUTER_QUEUE_THRESHOLD=None DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS=3600
export DYN_TOKENIZER=fastokens DYN_TOKENIZER_CACHE=1 DYN_TOKENIZER_CACHE_BYTES=8000000000
export DYN_TCP_CHANNEL_BUFFER=128 DYN_TCP_REQUEST_TIMEOUT=60
uv run --no-project python -m dynamo.frontend --http-port 8000 --router-mode kv \
  --router-session-affinity-ttl-secs 14400 --active-decode-blocks-threshold None \
  --active-prefill-tokens-threshold None --active-prefill-tokens-threshold-frac None
```

### Dynamo sidecar serving

Dynamo can route requests to vLLM's native gRPC server through a colocated
sidecar. Choose the checkpoint, hardware and parallelism in the command
builder above. For compatible runtime installation and complete launch
examples, see the [Dynamo vLLM sidecar guide](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/vllm/sidecar.md).

The B300 deployment in [InferenceX #4231](https://github.com/SemiAnalysisAI/InferenceX/pull/4231)
validated this integration with the original
[DeepSeek-V4.1-Flash checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).
The builder defaults to DeepSeek-V4.1-Flash-1017; neither it nor 1214 was
covered by this deployment's validation.

#### Connect the engine and sidecar

Use the generated model and hardware arguments with `vllm-rs serve`.
Add `--grpc-port 19000` and set `--reasoning-parser None`; omit the engine's
`--tool-call-parser` and `--enable-auto-tool-choice` flags because the
sidecar handles reasoning and tool parsing. For KV-aware routing, enable
KV events on the engine with `--kv-events-config`:

```json
{"publisher":"zmq","topic":"kv-events","enable_kv_cache_events":true,"endpoint":"tcp://*:5200"}
```

With etcd running, set its reachable address in each frontend and sidecar
shell, along with the shared request and event planes:

```bash
export ETCD_ENDPOINTS=http://ETCD_HOST:2379
export DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
```

In a separate shell on the engine host, connect one sidecar to the engine:

```bash
export DYN_VLLM_KV_EVENT_PORT=5200
uv run --no-project python -m dynamo.vllm.sidecar \
  --grpc-endpoint 127.0.0.1:19000 \
  --dyn-tool-call-parser deepseek_v41 --dyn-reasoning-parser deepseek_v41
```

Start a shared frontend:

```bash
uv run --no-project python -m dynamo.frontend --http-port 8000 --router-mode kv
```

For disaggregated serving, configure the engines as in
**Dynamo disaggregated serving on B300** (GB300: its preset runbook). Add `--disaggregation-mode prefill --component prefill` to prefill sidecars
and `--disaggregation-mode decode` to decode sidecars. Allocate distinct
gRPC and KV-event ports when running several engines on the same host.

Check the frontend after the workers register:

```bash
curl --fail http://FRONTEND_HOST:8000/health
curl --fail http://FRONTEND_HOST:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

Set the request's `model` to the served model name selected for the engine.

### DGX Station (GB300) Tensor Parallel

One GB300 exposes 252 GB of HBM next to 496 GB of Grace LPDDR5X, and the
476 GiB checkpoint does not fit the HBM. The Station row serves TP1 with
both Engram tables (189 GiB) and 60 GiB of routed experts in pinned host
memory, read through UVA. At `--gpu-memory-utilization 0.97` the KV pool
holds about 3.09M tokens at full 1M context. 60 GiB is the lowest
verified offload at 1M context with speculative decoding on (55 fails the
minimum-KV check). For more concurrent 1M contexts, raise
`--cpu-offload-gb` to 70 and accept ~10% lower single-stream decode.

Measured on `vllm/vllm-openai:nightly-dee37d89`:

| | 1 stream | 2 | 4 | 8 | 12 | 16 |
|---|--:|--:|--:|--:|--:|--:|
| aggregate tok/s, prose | 90.5 | 124 | 168 | 302 | 378 | 416–423 |

- **Autotune.** The first boot on a new flag set or image runs a 75–90
  minute FlashInfer autotune. Mount `/root/.cache/vllm` on a persistent
  volume; later boots start in about 7 minutes.
- **Host memory.** With the server loaded, ~430 of the 494 GiB Grace pool
  is in use (pinned weights plus loader shared memory).
  `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1` frees ~66 GB at about 7%
  lower single-stream decode.

Launch scripts and full measurements:
[J-M-Recipes/recipes](https://github.com/J-M-Recipes/recipes/tree/main/recipes/dgx-station-gb300/deepseek-v4.1-flash-vllm-uva-dspark).

### KV cache offloading

Offloading requires vLLM 0.31.0+, the first release containing [vllm-project/vllm#57145](https://github.com/vllm-project/vllm/pull/57145).
Validation used [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) on 4×H200 (TP4),
vLLM commit `d1b4028d7e`, the Python frontend, `--enforce-eager`,
`--max-model-len 16384`, `--max-num-seqs 16` and `--max-num-batched-tokens 8192`.
DeepSeek validation used `--gpu-memory-utilization 0.95`.
Validation used `TieringOffloadingSpec`: 8 GiB total CPU tier, `blocks_per_chunk: 1`,
a persistent filesystem `root_dir`, eight read/write threads and `PYTHONHASHSEED=0`.
Three CPU-tier reloads and three filesystem reloads after restarting the server passed.
Reloaded responses matched the cold output, including the reasoning field.
The five-shot GSM8K diagnostic scored 31/32; this is a small sample, not the full benchmark.
These results cover this text-only configuration, not the builder's larger tier/chunk defaults or other variants.

### References

- [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [DeepSeek-V4.1-Flash-1017 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- [DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- [Technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [DeepSeek-V4-Flash recipe](/deepseek-ai/DeepSeek-V4-Flash) — the V4 sibling this diverges from
- [DeepSeek-V3.2-Exp recipe](/deepseek-ai/DeepSeek-V3.2-Exp) — where the indexer first appeared

### Ascend

The following sections apply to Ascend NPU deployments.

#### Colocated and disaggregated serving

Use [the v0.34 RC container setup](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)
and mount the same checkpoint path on every host. Choose
[W4A8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8)
or [W4A8 (1214)](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8)
on A2/A3 and [1017 MXFP](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
or [1214 MXFP](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
on 950DT. The W4A8 and 1214 W4A8 commands and KV budgets are specific to those weights.

- **Colocated** uses two eight-device A2 hosts, one sixteen-device A3
  host or one eight-device 950DT host. Send requests for `dsv41` to
  port 8900 on A3 and 8000 on A2 or 950DT.
- **Direct PD** uses separate Prefill and Decode servers. Set the node addresses,
  interface and router host in Cluster env.
  For wide EP, set `LOCAL_IP` and `NODE_IP` on each Decode host to its
  own service and communication IPs. The two Decode hosts share the
  first host's DP address and use start ranks 0 and 8.
- Check `/health` on each endpoint before starting the proxy. Append
  `--workers 4` to the A3 and 950DT proxy command and use port 1999.
  A2 uses port 2999.

##### KV cache pools

Choose the Memcache preset for 910B/910C/950DT, or the Mooncake preset
for 950DT. The workers use MooncakeConnectorV2 for live KV transfer
and AscendStoreConnector for prefix reuse. Follow
Container, Pool Config and Pool Service before launching the workers.
For [950DT extensions](https://github.com/vllm-project/vllm-ascend/blob/a201a3291b3fb925d58f099c480f2f969a763f9a/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L853-L941),
select the dedicated PCP8 Prefill or two-host DP16 Decode Memcache preset.
A3 offers [DP16 Prefill](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#923-a3-prefill-dp16)
for both direct and pooled deployments. Both A3 Prefill topologies enable
EPLB with 16 redundant experts across the EP group. The examples use
`window_size: 100` and `step_interval: 200` for short benchmarks. For
production, use `window_size: 1000` and `step_interval: 3000`.

Memcache defaults to an existing DRAM pool. For a new pool, select
**Prepare new pool** and use a fresh configuration directory on every host.
**Starting a new SSD pool clears the selected cache devices.** Reserve
dedicated empty SSDs and change `ubsio.standalone.force_new_disk` to
`false` before reuse. For an existing pool, check each LocalService
configuration and select **Use existing pool**.

- [950DT Memcache (§5.3.1)](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#531-memcache-kv-cache-pool) starts one MetaService. Each worker contributes memory through its embedded LocalService. Once Meta is ready, start all worker groups.
- [A3 Memcache (§5.3.2)](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#532-memcache-kv-cache-pool) starts one capacity provider on each model host. Wait for both providers to log `Successfully initialized Memcache` before starting Prefill, then Decode. The engine clients contribute zero DRAM. For SSD reuse, check the provider's configuration on each host.
- [A2 Memcache (§5.3.3)](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#533-memcache-kv-cache-pool) starts one MetaService on Prefill. W4A8 (1017 and 1214) uses Prefill (DP2/PCP4) and Decode (DP8) on two hosts.
- [950DT Mooncake (§5.3.4, experimental)](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#deepseek-v41-950dt-mooncake-pool) uses the CPU memory pool. Start the Master, Decode, Prefill and proxy in order. The preset disables local prefix caching for the external-hit verification run. After verification, follow the tutorial to restore local prefix caching.
