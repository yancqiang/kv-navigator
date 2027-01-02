# Set the local W4A8 checkpoint path and writable configuration directory on both hosts. Install memfabric-hybrid and memcache-hybrid from the linked backend guide and fastokens>=0.3.5 in each container. The device_sdma transport requires LingQu Computing Network 1.5 or later.
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${SSD_DEVICE_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing mounted model directory" >&2; exit 1; }
test -b "${SSD_DEVICE_PATH}" || { echo "SSD_DEVICE_PATH is not a block device" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing existing Memcache configurations" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --ipc=host \
  --device /dev/loop0 \
  --device "${SSD_DEVICE_PATH}":"${SSD_DEVICE_PATH}" \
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
  -e SSD_DEVICE_PATH \
  "$IMAGE" bash
