# zai-org/GLM-5.3 — vLLM serving recipe

> GLM-5.3 — Frontier Coding with Emergent Cyber Capabilities

Configuration: hardware `ascend_910b` (8× Ascend 910B) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8c8` (W8A8C8) · features `tool_calling`, `reasoning`, `spec_decoding` · KV offload `ascend_store_memcache` · PD router `ascend` · preset `ascend_a2_w8a8c8_memcache`

- Interactive page: https://recipes.vllm.ai/zai-org/GLM-5.3?hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_memcache
- This configuration as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3.json?hardware=ascend_910b&variant=ascend_w8a8c8&strategy=pd_cluster&preset=ascend_a2_w8a8c8_memcache

The commands below were rendered for exactly this configuration and take precedence over any example in the guide.

## Other configurations

Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.

- `hardware`: `ascend_910c`, `ascend_910b`
- `variant`: `default`, `nvfp4`, `w4a8`, `bf16`, `ascend_w8a8c8`, `ascend_w8a8c8_mxfp8`, `ascend_w4a4c8_mxfp4`
- `strategy`: `single_node_tp`, `single_node_tep`, `multi_node_tp`, `multi_node_tp_pp`, `multi_node_tep`, `multi_node_dep`, `pd_cluster` (multi-node strategies also need `nodes=<n>`)
- `features`: comma-separated list of `tool_calling`, `reasoning`, `spec_decoding` (default: `tool_calling`, `reasoning`, `spec_decoding`). Use `features=none` to turn them all off.
- This pool preset fixes the physical hosts, devices, role sizes, Ascend proxy, and transfer connector.
- `pool_mode=existing` checks an existing Memcache pool. `pool_mode=new` prepares fresh configurations for the selected deployment.
- `prefill_rank` and `decode_rank` select the displayed role node. `node_commands[]` includes all hosts and their processes.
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

Start the container on each host as shown under Serve, then continue with the pool configuration and service.

[Pool setup guide](<https://github.com/vllm-project/vllm-ascend/blob/cb9e65f90cc68b9d7add9b3d1f16e78e7fb96424/docs/source/tutorials/models/GLM5.2.md#L4119-L4553>)

## Serve

Connect to the existing Memcache pool using its approved LocalService files and running endpoints.

Start one container on each host. The remaining steps run inside those containers, in a separate shell for each process.

### Container on p0 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on p1 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on p2 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on p3 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on d0 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on d1 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on d2 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Container on d3 (on the host)

```bash
# Set MEMCACHE_CONFIG_DIR to a local absolute path. In each worker shell set MMC_LOCAL_CONFIG_PATH to the local file under that directory.
set -eu
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="glm53-pool"
test -d "${MEMCACHE_CONFIG_DIR}"

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=500g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  "$IMAGE" bash
```

### Pool config: $MMC_LOCAL_CONFIG_PATH on p0

Check existing $MMC_LOCAL_CONFIG_PATH in the container on p0 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on p1

Check existing $MMC_LOCAL_CONFIG_PATH in the container on p1 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on p2

Check existing $MMC_LOCAL_CONFIG_PATH in the container on p2 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on p3

Check existing $MMC_LOCAL_CONFIG_PATH in the container on p3 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on d0

Check existing $MMC_LOCAL_CONFIG_PATH in the container on d0 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on d1

Check existing $MMC_LOCAL_CONFIG_PATH in the container on d1 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on d2

Check existing $MMC_LOCAL_CONFIG_PATH in the container on d2 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

### Pool config: $MMC_LOCAL_CONFIG_PATH on d3

Check existing $MMC_LOCAL_CONFIG_PATH in the container on d3 without modifying it.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

Read the MetaService and ConfigStore addresses from each approved LocalService config.

```bash
set -eu
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 0 · local DP 1 · pp node rank 0 · HTTP 8077

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export VLLM_USE_FASTOKENS=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P0}"
export VLLM_HOST_IP="${HOST_P0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"0"}' \
  --port 8077 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 0 \
  --master-addr "${HOST_P0}" \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --distributed-executor-backend mp \
  --master-port 29501 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 12321 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --api-server-count 1 \
  --additional-config '{"enable_fused_mc2":2,"enable_cpu_binding":false}'
```

### Prefill on p1

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 0 · local DP 1 · pp node rank 1 · Headless

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export VLLM_USE_FASTOKENS=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P1}"
export VLLM_HOST_IP="${HOST_P1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"0"}' \
  --port 8077 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 1 \
  --master-addr "${HOST_P0}" \
  --headless \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --distributed-executor-backend mp \
  --master-port 29501 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 12321 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_fused_mc2":2,"enable_cpu_binding":false}'
```

### Prefill on p2

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 0 · local DP 1 · pp node rank 2 · Headless

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export VLLM_USE_FASTOKENS=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P2}"
export VLLM_HOST_IP="${HOST_P2}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"0"}' \
  --port 8077 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 2 \
  --master-addr "${HOST_P0}" \
  --headless \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --distributed-executor-backend mp \
  --master-port 29501 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 12321 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_fused_mc2":2,"enable_cpu_binding":false}'
```

### Prefill on p3

NPU 0, 1, 2, 3, 4, 5, 6, 7 · DP start 0 · local DP 1 · pp node rank 3 · Headless

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PP_LAYER_PARTITION=20,20,20,18
export VLLM_USE_FASTOKENS=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_P3}"
export VLLM_HOST_IP="${HOST_P3}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"0"}' \
  --port 8077 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --prefill-context-parallel-size 8 \
  --nnodes 4 \
  --node-rank 3 \
  --master-addr "${HOST_P0}" \
  --headless \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --distributed-executor-backend mp \
  --master-port 29501 \
  --data-parallel-address "${HOST_P0}" \
  --data-parallel-rpc-port 12321 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --additional-config '{"enable_fused_mc2":2,"enable_cpu_binding":false}'
```

### Decode on d0

NPU 0, 1 · DP start 0 · local DP 1 · HTTP 10010

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10010 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 0 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d1 on d0

NPU 2, 3 · DP start 1 · local DP 1 · HTTP 10011

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10011 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 1 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d2 on d0

NPU 4, 5 · DP start 2 · local DP 1 · HTTP 10012

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=4,5
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10012 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 2 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d3 on d0

NPU 6, 7 · DP start 3 · local DP 1 · HTTP 10013

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D0}"
export VLLM_HOST_IP="${HOST_D0}"
export ASCEND_RT_VISIBLE_DEVICES=6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10013 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 3 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d4 on d1

NPU 0, 1 · DP start 4 · local DP 1 · HTTP 10010

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10010 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 4 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d5 on d1

NPU 2, 3 · DP start 5 · local DP 1 · HTTP 10011

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10011 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 5 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d6 on d1

NPU 4, 5 · DP start 6 · local DP 1 · HTTP 10012

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=4,5
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10012 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 6 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d7 on d1

NPU 6, 7 · DP start 7 · local DP 1 · HTTP 10013

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D1}"
export VLLM_HOST_IP="${HOST_D1}"
export ASCEND_RT_VISIBLE_DEVICES=6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10013 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 7 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d8 on d2

NPU 0, 1 · DP start 8 · local DP 1 · HTTP 10010

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D2}"
export VLLM_HOST_IP="${HOST_D2}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10010 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 8 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d9 on d2

NPU 2, 3 · DP start 9 · local DP 1 · HTTP 10011

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D2}"
export VLLM_HOST_IP="${HOST_D2}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10011 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 9 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d10 on d2

NPU 4, 5 · DP start 10 · local DP 1 · HTTP 10012

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D2}"
export VLLM_HOST_IP="${HOST_D2}"
export ASCEND_RT_VISIBLE_DEVICES=4,5
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10012 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 10 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d11 on d2

NPU 6, 7 · DP start 11 · local DP 1 · HTTP 10013

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D2}"
export VLLM_HOST_IP="${HOST_D2}"
export ASCEND_RT_VISIBLE_DEVICES=6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10013 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 11 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d12 on d3

NPU 0, 1 · DP start 12 · local DP 1 · HTTP 10010

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D3}"
export VLLM_HOST_IP="${HOST_D3}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10010 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 12 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d13 on d3

NPU 2, 3 · DP start 13 · local DP 1 · HTTP 10011

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D3}"
export VLLM_HOST_IP="${HOST_D3}"
export ASCEND_RT_VISIBLE_DEVICES=2,3
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10011 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 13 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d14 on d3

NPU 4, 5 · DP start 14 · local DP 1 · HTTP 10012

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D3}"
export VLLM_HOST_IP="${HOST_D3}"
export ASCEND_RT_VISIBLE_DEVICES=4,5
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10012 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 14 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Decode · d15 on d3

NPU 6, 7 · DP start 15 · local DP 1 · HTTP 10013

```bash
set -eu
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ALL_PROXY all_proxy
python3 - "${MMC_LOCAL_CONFIG_PATH}" <<'PY'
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
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME="${IFACE_NAME}"
export GLOO_SOCKET_IFNAME="${IFACE_NAME}"
export TP_SOCKET_IFNAME="${IFACE_NAME}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export VLLM_RPC_TIMEOUT=360000
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=0
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MEMCACHE_ROOT}"/lib:"${PYTHON_LIB_DIR}""${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_LIB_DIR}""${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_MODELSCOPE=True
export HCCL_IF_IP="${HOST_D3}"
export VLLM_HOST_IP="${HOST_D3}"
export ASCEND_RT_VISIBLE_DEVICES=6,7
exec vllm serve Eco-Tech/GLM-5.3-w8a8c8 \
  --seed 1024 \
  --served-model-name glm \
  --trust-remote-code \
  --quantization ascend \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --tokenizer-mode auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100","kv_connector_extra_config":{"prefill":{"dp_size":1,"pp_size":4,"tp_size":1,"pcp_size":8,"pp_layer_partition":"20,20,20,18"},"decode":{"dp_size":16,"tp_size":2}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]},"engine_id":"1"}' \
  --port 10013 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 16 \
  --data-parallel-address "${HOST_D0}" \
  --data-parallel-size-local 1 \
  --data-parallel-rank 15 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}' \
  --host 0.0.0.0 \
  --max-model-len 200000 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --async-scheduling \
  --safetensors-load-strategy prefetch \
  --data-parallel-rpc-port 12990 \
  --max-num-seqs 48 \
  --max-num-batched-tokens 320 \
  --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true},"enable_fused_mc2":2,"enable_shared_expert_dp":true,"enable_cpu_binding":false}'
```

### Ascend Router on p0

```bash
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port 8000 --prefiller-hosts "${HOST_P0}" --prefiller-ports 8077 --decoder-hosts "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D0}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D1}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D2}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" "${HOST_D3}" --decoder-ports 10010 10011 10012 10013 10010 10011 10012 10013 10010 10011 10012 10013 10010 10011 10012 10013 --workers 8
```

## Verify

```bash
curl --fail-with-body -sS -X POST http://localhost:8000/v1/chat/completions \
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
  --model Eco-Tech/GLM-5.3-w8a8c8 \
  --host localhost \
  --port 8000 \
  --backend openai-chat \
  --dataset-name random \
  --endpoint /v1/chat/completions \
  --served-model-name glm
```

Run these clients on the proxy host (p0) or bind its address in the interactive page for a remote client.

## Tuned preset: A2 W8A8C8 PD with MemCache

- Key: `ascend_a2_w8a8c8_memcache` · opt-in
- Qualified on: hardware `ascend_910b` · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variants `ascend_w8a8c8`
- Source: [https://github.com/vllm-project/vllm-ascend/blob/cb9e65f90cc68b9d7add9b3d1f16e78e7fb96424/docs/source/tutorials/models/GLM5.2.md#L4119-L4553](https://github.com/vllm-project/vllm-ascend/blob/cb9e65f90cc68b9d7add9b3d1f16e78e7fb96424/docs/source/tutorials/models/GLM5.2.md#L4119-L4553)
- Builder choices it implies (already in the command above): `pd_router=ascend`, `pd_connector=mooncake_ascend`, `frontend=python`, `spec_decoding` on (`mtp` mode), `reasoning` on, `tool_calling` on, `kv_offload=ascend_store_memcache`
- Every point rendered as JSON: https://recipes.vllm.ai/zai-org/GLM-5.3/presets/ascend_a2_w8a8c8_memcache.json

### Runbook

Before starting MemCache, verify `sysctl -n vm.nr_hugepages` prints
200000 on all eight hosts. Allow 40 GB of DRAM per device_rdma
LocalService (320 GB per host). Check the installed MemCache and
Python library paths on each host. Set `MEMCACHE_ROOT` to the
memcache_hybrid package directory and `PYTHON_LIB_DIR` to the
directory containing libpython. Set `MMC_LOCAL_CONFIG_PATH` to
the local mmc-local.conf under `MEMCACHE_CONFIG_DIR`.

Install fastokens on all four Prefill hosts and check the
[Mooncake local DP rank fix](https://github.com/vllm-project/vllm-ascend/blob/cb9e65f90cc68b9d7add9b3d1f16e78e7fb96424/docs/source/tutorials/models/GLM5.2.md#L2692-L2730).
Start MetaService on P0. Wait for P0 on port 8077 and each Decode
host on ports 10010–10013 before starting the proxy on P0 at port 8000.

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
