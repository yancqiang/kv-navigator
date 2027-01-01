#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 任一能访问 master metrics 的节点 执行：等所有 holder 挂上并核对容量
set -eu

# 用法: bash steps/28_pool-check.sh <MASTER_IP> [holder 台数，默认 12]
MASTER_IP=${1:?用法: bash steps/28_pool-check.sh <MASTER_IP> [台数]}
HOSTS=${2:-12}
CAP_EXPECT=$((687194767360 * HOSTS))
FILE_CAP_EXPECT=$((858993459200 * HOSTS))

get() { curl -sf --noproxy '*' "http://$MASTER_IP:9003/metrics" | awk -v k="^$1 " '$0 ~ k {print $2}' | tail -1; }

for i in $(seq 1 180); do
  CAP=$(get master_total_capacity_bytes)
  FCAP=$(get master_total_file_capacity_bytes)
  KEYS=$(get master_key_count)
  echo "  capacity=${CAP:-?} / ${CAP_EXPECT}   file_capacity=${FCAP:-?} / ${FILE_CAP_EXPECT}   keys=${KEYS:-?}"
  if [ "${CAP:-}" = "$CAP_EXPECT" ]; then
    echo "POOL_READY"
    echo "  DRAM = $CAP B ($HOSTS 台 x 640 GiB)"
    echo "  SSD  = ${FCAP:-?} B (期望 $FILE_CAP_EXPECT = $HOSTS 台 x 800 GiB)"
    exit 0
  fi
  sleep 5
done

echo "POOL_NOT_READY（15 分钟未到容量）" >&2
echo "排查：holder 容器日志 docker logs <recipe>-pool-holder；master 容器日志 docker logs <recipe>-pool-master" >&2
exit 1
