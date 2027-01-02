#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 D0 宿主机 执行：起 MemCache standalone LocalService（本机 640 GiB DRAM，二级缓存）
set -eu

IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3
NAME="${OWNER}-${CASE_ID}-h1"
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8c8_memcache_pd__two_decode__ci_memcache}"
test -r "$POOL_CFG_DIR/mmc-local-standalone.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local-standalone.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

docker run -d --name "$NAME" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=h1 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 --net=host --ipc=host --privileged \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e POOL_CFG_DIR="$POOL_CFG_DIR" \
  -e MMC_LOCAL_CONFIG_PATH="$POOL_CFG_DIR/mmc-local-standalone.conf" \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --entrypoint bash "$IMAGE" \
  -lc 'python3 -u "$POOL_CFG_DIR/memcache_standalone.py"'

sleep 5
if docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -qx true; then
  echo "$NAME 运行中；等待日志出现 Successfully initialized Memcache："
  docker logs --tail 20 "$NAME" || true
else
  echo "$NAME 已退出，日志：" >&2
  docker logs --tail 50 "$NAME" >&2 || true
  echo "若提示导入失败，先 pip install memfabric-hybrid>=1.3.0 memcache-hybrid>=1.3.0" >&2
  exit 1
fi
