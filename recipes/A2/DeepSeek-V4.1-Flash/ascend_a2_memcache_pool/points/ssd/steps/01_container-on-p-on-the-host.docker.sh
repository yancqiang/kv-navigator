# With host IPC, check /dev/shm on each host (512 GiB in the tutorial). Mount the W4A8 checkpoint and the local config directory on both hosts. Install memfabric-hybrid and memcache-hybrid in both containers. Set MEMCACHE_INSTALL_PATH to the Location from pip show memcache_hybrid.
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${SSD_DEVICE_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1
export NAME="deepseek-v41"
test -d "${MODEL_PATH}" || { echo "Missing mounted model directory" >&2; exit 1; }
test -b "${SSD_DEVICE_PATH}" || { echo "SSD_DEVICE_PATH is not a block device" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing existing Memcache configurations" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --ipc=host \
  --device "${SSD_DEVICE_PATH}":"${SSD_DEVICE_PATH}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  -e SSD_DEVICE_PATH \
  "$IMAGE" bash
