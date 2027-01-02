#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 任一能写共享目录的节点（或用 scp 分发） 执行：由模板生成 MemCache 配置（meta/local/local-standalone）
set -eu

# 用法: bash steps/01_pool-config.sh <META_IP>
META_IP=${1:?用法: bash steps/01_pool-config.sh <META_IP>}
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8c8_memcache_pd__two_decode__ci_memcache}"
HERE=$(cd "$(dirname "$0")/.." && pwd)      # 配方目录（模板在 $HERE/pool/）
mkdir -p "$POOL_CFG_DIR"

sed -e "s/__META_IP__/$META_IP/g" -e "s/__META_PORT__/5000/g" \
    -e "s/__CFG_PORT__/6000/g" -e "s/__METRICS_PORT__/8000/g" \
    -e "s/__WORLD_SIZE__/256/g" -e "s/__DRAM_PER_DIE__/40/g" \
    "$HERE/pool/mmc-meta.conf.template"              > "$POOL_CFG_DIR/mmc-meta.conf"
sed -e "s/__META_IP__/$META_IP/g" -e "s/__META_PORT__/5000/g" \
    -e "s/__CFG_PORT__/6000/g" -e "s/__WORLD_SIZE__/256/g" \
    -e "s/__DRAM_PER_DIE__/40/g" \
    "$HERE/pool/mmc-local.conf.template"             > "$POOL_CFG_DIR/mmc-local.conf"
sed -e "s/__META_IP__/$META_IP/g" -e "s/__META_PORT__/5000/g" \
    -e "s/__CFG_PORT__/6000/g" -e "s/__WORLD_SIZE__/256/g" \
    -e "s/__DRAM_PER_DIE__/${POOL_DRAM_GB:-640}/g" \
    "$HERE/pool/mmc-local-standalone.conf.template"  > "$POOL_CFG_DIR/mmc-local-standalone.conf"
cp -f "$HERE/pool/memcache_standalone.py" "$POOL_CFG_DIR/memcache_standalone.py"

echo "已生成:"
ls -l "$POOL_CFG_DIR"/mmc-*.conf "$POOL_CFG_DIR"/memcache_standalone.py
echo
echo "容量口径：standalone 每台 ${POOL_DRAM_GB:-640}GB（默认 640GB，可配）；共 2 台"
echo "下一步：起 steps/02_pool-meta-on-P0.sh，再在每台起 steps/*_pool-standalone-*.sh"
