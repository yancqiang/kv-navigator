#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 P0 宿主机 执行：核对 MetaService 端口与池容量
set -eu

# 用法: bash steps/09_pool-check.sh  （在 meta 节点执行）
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_950dt_w8a8_mxfp8_pd_memcache_dram__ci_memcache}"
NAME="${OWNER}-${CASE_ID}-chk"
META_IP=$(grep -oE 'meta_service_url = tcp://[^:]+' "$POOL_CFG_DIR/mmc-meta.conf" | head -1 | cut -d/ -f3)

python3 - "$META_IP" 5000 6000 <<'PY'
import socket, sys
host = sys.argv[1]
for port in sys.argv[2:]:
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
        print(f"OK  {host}:{port}")
    except OSError as e:
        sys.exit(f"FAIL {host}:{port} 不可达：{e}")
PY

echo
echo "期望池容量：6 台 x 640 GiB = $((343597383680 * 6)) B"
echo "在 meta 容器里核对 audit（dram_total）："
docker exec "$NAME" bash -lc 'tail -200 /var/log/memcache_hybrid/logs/mmc-meta-audit.log 2>/dev/null | grep -oE "dram_total[=: ]+[0-9]+" | tail -1' || true
echo "注意：mount 是首笔 put 惰性触发；health 正常但还没发过请求时 mount_req=0 属正常。"
