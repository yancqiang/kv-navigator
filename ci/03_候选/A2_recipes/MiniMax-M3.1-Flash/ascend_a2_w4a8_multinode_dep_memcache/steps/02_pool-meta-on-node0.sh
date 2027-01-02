#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 node0 宿主机 执行：起 MemCache MetaService（控制面）
set -eu

IMAGE=quay.io/ascend/vllm-ascend:nightly-releases-v0.35.0rc-openeuler
NAME="${OWNER}-${CASE_ID}-m0"
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a2_w4a8_multinode_dep_memcache}"
test -r "$POOL_CFG_DIR/mmc-meta.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-meta.conf（先跑 steps/01_pool-config.sh）" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

docker run -d --name "$NAME" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=m0 --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 --net=host \
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \
  -e MMC_META_CONFIG_PATH="$POOL_CFG_DIR/mmc-meta.conf" \
  --entrypoint bash "$IMAGE" \
  -lc 'python3 -c "from memcache_hybrid import MetaService; MetaService.main()"'

for i in $(seq 1 30); do
  if python3 - "$NAME" <<'PY'
import socket, subprocess, sys
name = sys.argv[1]
out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name],
                     capture_output=True, text=True).stdout.strip()
sys.exit(0 if out == "true" else 1)
PY
  then
    if docker exec "$NAME" python3 -c "import socket;socket.create_connection(('127.0.0.1',5000),timeout=3)" >/dev/null 2>&1; then
      echo "MetaService 已就绪：$NAME（端口 5000/6000）"
      exit 0
    fi
  fi
  sleep 1
done

echo "若容器立刻退出，说明镜像内没有 memcache-hybrid：先在容器里 pip install memcache-hybrid>=1.3.0"
echo "日志: docker logs --tail 50 $NAME"
