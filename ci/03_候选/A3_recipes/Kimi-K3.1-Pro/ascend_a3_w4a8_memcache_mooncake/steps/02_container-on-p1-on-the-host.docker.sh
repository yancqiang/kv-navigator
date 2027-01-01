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
