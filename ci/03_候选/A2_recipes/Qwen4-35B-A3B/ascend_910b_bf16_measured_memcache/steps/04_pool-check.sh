#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 single 宿主机 执行：核对 MetaService 端口与池容量
set -eu

# 用法: bash steps/04_pool-check.sh  （在 meta 节点执行）
: "${POOL_CFG_DIR:=/mnt/share_space/kvpool/ascend_910b_bf16_measured_memcache}"
# 容器名由启动步骤派生（OWNER-CASE_ID-角色），不能自己拼
META_NAME="${OWNER}-${CASE_ID}-m0"
META_IP=$(grep -oE 'meta_service_url = tcp://[^:]+' "$POOL_CFG_DIR/mmc-meta.conf" | head -1 | cut -d/ -f3)

# 先确认 LocalService 都还活着：池没有 DRAM 时端口照样通，但一写 KV 就崩
for i in $(seq 0 $((1 - 1))); do
  h="${OWNER}-${CASE_ID}-h$i"
  docker ps --format '{{.Names}}' | grep -qx "$h" || {
    echo "LocalService 未运行：$h（池无 DRAM，先看 docker logs $h）" >&2; exit 1; }
done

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
echo "期望池容量：1 台 x 320 GiB = $((343597383680 * 1)) B"
echo "在 meta 容器里核对 audit（dram_total）："
docker exec "$META_NAME" bash -lc 'tail -200 /var/log/memcache_hybrid/logs/mmc-meta-audit.log 2>/dev/null | grep -oE "dram_total[=: ]+[0-9]+" | tail -1' || true
echo "注意：mount 是首笔 put 惰性触发；health 正常但还没发过请求时 mount_req=0 属正常。"
