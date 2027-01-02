# zai-org/GLM-5.3-Flash — vLLM serving recipe

> GLM-5.3-Flash is a 320B-total / 18B-active multimodal MoE with hybrid KDA and sparse MLA attention, native FP8 weights, MTP, and a 1M-token context window.

Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8` (W8A8 (Ascend)) · features `tool_calling`, `reasoning`, `spec_decoding` · KV offload `ascend_store_memcache` · PD router `ascend` · preset `ascend_a3_w8a8_memcache_pd`

- Interactive page: https://recipes.vllm.ai/zai-org/GLM-5.3-Flash?hardware=ascend_910c&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a3_w8a8_memcache_pd
- This configuration as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3-Flash.json?hardware=ascend_910c&variant=ascend_w8a8&strategy=pd_cluster&preset=ascend_a3_w8a8_memcache_pd

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910c`, `ascend_910b`
- `variant`: `default`, `nvfp4`, `bf16`, `ascend_w8a8`, `ascend_w8a8_mxfp8`
- `strategy`: `single_node_tp`, `single_node_tep`, `single_node_dep`, `multi_node_tp`, `multi_node_tp_pp`, `multi_node_tep`, `multi_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- This pool preset fixes the physical hosts, devices, role sizes, Ascend proxy, and transfer connector.
- `pool_mode=existing` checks an existing Memcache pool. `pool_mode=new` prepares fresh configurations for the selected deployment.
- `prefill_rank` and `decode_rank` select the displayed role node. `node_commands[]` includes all hosts and their processes.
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

Start the container on each host as shown under Serve, then continue with the pool configuration and service.

[Pool setup guide](<https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.3-Flash.md#L1563-L1865>)

## Serve

Connect to the existing Memcache pool using its approved LocalService files and running endpoints.

Start one container on each host. The remaining steps run inside those containers, in a separate shell for each process.

### Container on p (on the host)

```bash
# Memcache uses device_sdma and requires LingQu Computing Network 1.5 or later. Check the HDK and CANN versions, fastokens, memfabric-hybrid and memcache-hybrid on both hosts. Set MODEL_PATH and MEMCACHE_CONFIG_DIR to local absolute paths.
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing W8A8 model directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing Memcache configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=100g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Container on d (on the host)

```bash
# Memcache uses device_sdma and requires LingQu Computing Network 1.5 or later. Check the HDK and CANN versions, fastokens, memfabric-hybrid and memcache-hybrid on both hosts. Set MODEL_PATH and MEMCACHE_CONFIG_DIR to local absolute paths.
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing W8A8 model directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing Memcache configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=100g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
```

### Pool config: mmc-local.conf on p

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on p without modifying it.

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

### Pool config: mmc-local-standalone.conf on p

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on p without modifying it.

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

### Pool config: mmc-local.conf on d

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local.conf in the container on d without modifying it.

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

### Pool config: mmc-local-standalone.conf on d

Check existing ${MEMCACHE_CONFIG_DIR}/mmc-local-standalone.conf in the container on d without modifying it.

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

### Check existing pool endpoints on p

Read the MetaService and ConfigStore addresses from each approved LocalService config. Wait for both providers to print “Successfully initialized Memcache” and keep them running.

```bash
# Wait for both providers to print “Successfully initialized Memcache” and keep them running.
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

### Check existing pool endpoints on d

Read the MetaService and ConfigStore addresses from each approved LocalService config. Wait for both providers to print “Successfully initialized Memcache” and keep them running.

```bash
# Wait for both providers to print “Successfully initialized Memcache” and keep them running.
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

### Decode · d0 on d

Start the decode workers in this group together.

NPU 0 · DP start 0 · local DP 1 · HTTP 9900

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=0
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37100}}]},"engine_id":"1"}' \
  --port 9900 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d1 on d

NPU 1 · DP start 1 · local DP 1 · HTTP 9901

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=1
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37101}}]},"engine_id":"1"}' \
  --port 9901 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d2 on d

NPU 2 · DP start 2 · local DP 1 · HTTP 9902

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=2
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37102}}]},"engine_id":"1"}' \
  --port 9902 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d3 on d

NPU 3 · DP start 3 · local DP 1 · HTTP 9903

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=3
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37103}}]},"engine_id":"1"}' \
  --port 9903 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d4 on d

NPU 4 · DP start 4 · local DP 1 · HTTP 9904

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=4
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37104}}]},"engine_id":"1"}' \
  --port 9904 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 4 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d5 on d

NPU 5 · DP start 5 · local DP 1 · HTTP 9905

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=5
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37105}}]},"engine_id":"1"}' \
  --port 9905 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 5 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d6 on d

NPU 6 · DP start 6 · local DP 1 · HTTP 9906

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=6
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37106}}]},"engine_id":"1"}' \
  --port 9906 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 6 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d7 on d

NPU 7 · DP start 7 · local DP 1 · HTTP 9907

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=7
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37107}}]},"engine_id":"1"}' \
  --port 9907 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 7 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d8 on d

NPU 8 · DP start 8 · local DP 1 · HTTP 9908

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=8
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37108}}]},"engine_id":"1"}' \
  --port 9908 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 8 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d9 on d

NPU 9 · DP start 9 · local DP 1 · HTTP 9909

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=9
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37109}}]},"engine_id":"1"}' \
  --port 9909 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 9 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d10 on d

NPU 10 · DP start 10 · local DP 1 · HTTP 9910

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=10
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37110}}]},"engine_id":"1"}' \
  --port 9910 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 10 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d11 on d

NPU 11 · DP start 11 · local DP 1 · HTTP 9911

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=11
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37111}}]},"engine_id":"1"}' \
  --port 9911 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 11 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d12 on d

NPU 12 · DP start 12 · local DP 1 · HTTP 9912

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=12
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37112}}]},"engine_id":"1"}' \
  --port 9912 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 12 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d13 on d

NPU 13 · DP start 13 · local DP 1 · HTTP 9913

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=13
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37113}}]},"engine_id":"1"}' \
  --port 9913 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 13 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d14 on d

NPU 14 · DP start 14 · local DP 1 · HTTP 9914

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=14
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37114}}]},"engine_id":"1"}' \
  --port 9914 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 14 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

### Decode · d15 on d

NPU 15 · DP start 15 · local DP 1 · HTTP 9915

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_D}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_D}"
export ASCEND_RT_VISIBLE_DEVICES=15
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"36580","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"enable_lookup":false,"lookup_rpc_port":37115}}]},"engine_id":"1"}' \
  --port 9915 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-size-local 1 \
  --data-parallel-rank 15 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_D}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}'
```

Wait for the decode HTTP endpoints to be ready.

### Prefill · p0 on p

NPU 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 · DP start 0 · local DP 1 · HTTP 9081

```bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy VLLM_SSM_CONV_STATE_LAYOUT VLLM_KV_CACHE_LAYOUT UCX_NET_DEVICES VLLM_ENGINE_READY_TIMEOUT_S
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
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export HCCL_IF_IP="${HOST_P}"
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}"/lib:"${PYTHON_LIB_DIR}":"${LD_LIBRARY_PATH:-}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export VLLM_HOST_IP="${HOST_P}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
exec vllm serve "${MODEL_PATH}" \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --trust-remote-code \
  --quantization ascend \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"transfer_backend":"memfabric","memfabric_transfer_protocol":"device_rdma","prefill":{"dp_size":1,"tp_size":1,"pcp_size":16},"decode":{"dp_size":16,"tp_size":1,"pcp_size":1},"use_layerwise":true}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":true,"lookup_rpc_port":37000}}]},"engine_id":"0"}' \
  --port 9081 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --prefill-context-parallel-size 16 \
  --enable-expert-parallel \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --host 0.0.0.0 \
  --data-parallel-address "${HOST_P}" \
  --data-parallel-rpc-port 12325 \
  --max-model-len 1048576 \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --data-parallel-size 1 \
  --enable-eplb \
  --eplb-config '{"window_size":3000,"step_interval":3000,"num_redundant_experts":0,"use_async":true,"policy":"stair","communicator":"hixl"}' \
  --max-num-seqs 64 \
  --max-num-batched-tokens 16384 \
  --prefix-cache-retention-interval None \
  --enforce-eager \
  --additional-config '{"enable_fused_mc2":2}'
```

Wait for the prefill (p0) HTTP endpoints to be ready.

### Ascend Router on p

```bash
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py --host "${HOST_P}" --port 8081 --prefiller-hosts "${HOST_P}" --prefiller-ports 9081 --decoder-hosts "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" "${HOST_D}" --decoder-ports 9900 9901 9902 9903 9904 9905 9906 9907 9908 9909 9910 9911 9912 9913 9914 9915
```

## Verify

```bash
curl --fail-with-body -sS -X POST http://"${HOST_P}":8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-raw '{
  "model": "glm",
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
  --host "${HOST_P}" \
  --port 8081 \
  --backend openai-chat \
  --dataset-name random \
  --endpoint /v1/chat/completions \
  --served-model-name glm
```

Run these clients on the proxy host (p) or bind its address in the interactive page for a remote client.

## Tuned preset: A3 W8A8 · PCP16 Prefill and DP16 Decode with Memcache

Two 16-NPU A3 hosts with one standalone DRAM provider each. Both roles use MTP3 without ReplaySSM and limit input to one image per prompt.

- Key: `ascend_a3_w8a8_memcache_pd` · opt-in
- Qualified on: hardware `ascend_910c` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w8a8`
- Source: [GLM-5.3-Flash §5.4 · A3](https://github.com/vllm-project/vllm-ascend/blob/ce59f5c5777074c25d0ed974e6c08d40a7748f50/docs/source/tutorials/models/GLM5.3-Flash.md#L1563-L1865) (revision `ce59f5c57770`)
- vLLM image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-a3` (the Docker command above uses it)
- Builder choices it implies (already in the command above): `frontend=python`, `pd_router=ascend`, `pd_connector=mooncake_ascend`, `kv_offload=ascend_store_memcache`, `tool_calling` on, `reasoning` on, `spec_decoding` on (`mtp` mode)
- Every point rendered as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3-Flash/presets/ascend_a3_w8a8_memcache_pd.json

### Runbook

In each container set NIC_NAME to the communication interface, MEMCACHE_PACKAGE_DIR to the memcache_hybrid subdirectory under the Location from `pip show memcache_hybrid` and PYTHON_LIB_DIR to the output of `python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'`. Reserve DRAM for vLLM and the OS before sizing the two providers. Keep vLLM client capacity at 0 GB. Start MetaService, both providers, all 16 Decode ranks, then Prefill. Wait for Prefill port 9081 and Decode ports 9900–9915. In a separate shell on the Prefill host, run `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy` before starting the layerwise proxy on port 8081. Set HOST_P to a Prefill IPv4 address reachable from Decode. For a four-worker proxy, allow callbacks from Decode on ports 8082–8085. Mooncake pushes KV cache layer by layer over MemFabric on both roles. Only Prefill uses layerwise Memcache access. Decode keeps Store lookup disabled. Keep chunked prefill, prefix caching and the hybrid KV cache manager enabled for aligned SSM state. Repeat a long prefix through port 8081 and check that `vllm:external_prefix_cache_hits_total` increases at the Prefill `/metrics` endpoint. Check the Prefill log for positive `kvpool hit tokens` and `need to load` values and confirm the request completes.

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
