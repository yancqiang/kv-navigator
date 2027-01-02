# Install the Mooncake NPU client with layerwise session and range APIs on both nodes as described in §5.3.4.
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
export NAME="deepseek-v41-950dt"
docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=512g \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e MODEL_PATH \
  "$IMAGE" bash
