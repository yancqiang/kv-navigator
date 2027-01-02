#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 node0 宿主机 执行：起 mooncake master（单 master：元数据 + 计数 + 淘汰 + SSD 调度）
set -eu

IMAGE=quay.io/ascend/vllm-ascend:nightly-releases-v0.35.0rc-openeuler
NAME="${OWNER}-${CASE_ID}-m0"
MASTER_PORT=50099
METRICS_PORT=9003

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

# 说明：standalone 的 promotion-on-hit 在 Ascend 上有已知缺陷（EE1018），默认关闭。
docker run -d --name "$NAME" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=m0 -v /mnt/share_space:/mnt/share_space --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 --net=host \
  --entrypoint mooncake_master \
  "$IMAGE" \
  --port=$MASTER_PORT --metrics_port=$METRICS_PORT \
  --eviction_high_watermark_ratio=0.85 --eviction_ratio=0.1 \
  --default_kv_lease_ttl=5000 --put_start_release_timeout_sec=1800 --client_ttl=300 \
  --enable_metric_reporting=true \
  --enable_offload=true --offload_on_evict=true \
  --promotion_on_hit=false

for i in $(seq 1 30); do
  if docker exec "$NAME" python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:9003/metrics',timeout=2)" >/dev/null 2>&1; then
    echo "master OK（容器 $NAME，metrics 9003）"
    exit 0
  fi
  sleep 1
done

echo "master 启动失败，日志尾部：" >&2
docker logs --tail 30 "$NAME" >&2 || true
exit 1
