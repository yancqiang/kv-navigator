#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 任一能写共享目录的节点（或用 scp 分发） 执行：生成 mooncake 客户端配置（standalone-store，master=<MASTER_IP>:50099）
set -eu

# 用法: bash steps/01_pool-config.sh <MASTER_IP>
MASTER_IP=${1:?用法: bash steps/01_pool-config.sh <MASTER_IP>}
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8_mxfp8_pd_memcache_dram__ci_mooncake}"
: "${POOL_CLUSTER_ID:=ascend_950dt_w8a8_mxfp8_pd_memcache_dram__ci_mooncake}"
HERE=$(cd "$(dirname "$0")/.." && pwd)      # 配方目录（模板在 $HERE/pool/）
mkdir -p "$POOL_CFG_DIR"

for f in client_P.json client_D.json client_S.json; do
  sed "s/__MASTER_IP__/$MASTER_IP/" "$HERE/pool/${f}.template" > "$POOL_CFG_DIR/$f"
done

echo "已生成:"
ls -l "$POOL_CFG_DIR"/client_*.json
echo
echo "分发的节点: P0 P1 D0 D1 D2 D3"
echo "下一步: 起 master（steps/02_pool-master-on-P0.sh），再在每台起 holder。"
