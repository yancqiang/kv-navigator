# Prepare the DSpark draft in the ModelScope cache. Check the host UB routes before launch because /lib/route.conf is mounted read-only. Source the MF runtime_env.sh in the MetaService and Prefill shells as in §5.3.1.
set -eu
: "${MODEL_PATH:?Set this value in the Endpoints panel or export it on the host before pasting}"
: "${MEMCACHE_CONFIG_DIR:?Set this value in the Endpoints panel or export it on the host before pasting}"
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
export NAME="vllm-ascend-pool"
test -d "${MODEL_PATH}" || { echo "Missing checkpoint directory" >&2; exit 1; }
test -d "${MEMCACHE_CONFIG_DIR}" || { echo "Missing configuration directory" >&2; exit 1; }

docker run -it --name "$NAME" \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  --privileged --net=host \
  --shm-size=1g \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
  -v /lib/route.conf:/lib/route.conf:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /etc/hixlep:/etc/hixlep:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v "${MODEL_PATH}":"${MODEL_PATH}":ro \
  -v "${MEMCACHE_CONFIG_DIR}":"${MEMCACHE_CONFIG_DIR}" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /var/log/npu:/usr/slog \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e MEMCACHE_CONFIG_DIR \
  -e MODEL_PATH \
  "$IMAGE" bash
