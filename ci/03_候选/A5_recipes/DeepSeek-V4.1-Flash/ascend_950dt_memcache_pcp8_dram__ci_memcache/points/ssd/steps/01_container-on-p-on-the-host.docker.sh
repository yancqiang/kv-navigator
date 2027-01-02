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
