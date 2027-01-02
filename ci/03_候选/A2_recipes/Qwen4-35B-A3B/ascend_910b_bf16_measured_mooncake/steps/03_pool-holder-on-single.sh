#!/bin/bash
source <(sed 's/\r$//' "$(dirname "$0")/../00_env.sh")
# 在 single 宿主机 执行：起 mooncake holder（本机 640 GiB DRAM + 800 GiB 本地 SSD）
set -eu

# 用法: bash steps/03_pool-holder-on-single.sh <本节点IP> <MASTER_IP>
NODE_IP=${1:?用法: bash steps/03_pool-holder-on-single.sh <本节点IP> <MASTER_IP>}
MASTER_IP=${2:?用法: bash steps/03_pool-holder-on-single.sh <本节点IP> <MASTER_IP>}

IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b
NAME="${OWNER}-${CASE_ID}-h0"
DRAM_BYTES=343597383680        # 640 GiB/台
SSD_BYTES=858993459200          # 800 GiB/台
HOLDER_DIR=${HOLDER_DIR:-/data3/kvpool/ascend_910b_bf16_measured_mooncake/holder}
: "${MC_STORE_CLUSTER_ID:=ascend_910b_bf16_measured_mooncake}"

# mooncake_client 依赖镜像内的 ascend_transport.so / libascendcl.so：
# 路径随镜像 python 版本变，不能写死；优先用环境变量，其次问镜像自己。
MOONCAKE_LIB_DIR=${MOONCAKE_LIB_DIR:-$(docker run --rm --entrypoint python3 "$IMAGE" \
  -c 'import mooncake,os;print(os.path.dirname(mooncake.__file__))' 2>/dev/null)}
: "${ASCEND_TOOLKIT_LIB:=/usr/local/Ascend/ascend-toolkit/latest/lib64}"
# 注意：该路径在镜像内，宿主机上 test -d 必然失败，只判非空
test -n "${MOONCAKE_LIB_DIR:-}" || {
  echo "定位不到 mooncake 目录，请 export MOONCAKE_LIB_DIR=<镜像内 site-packages/mooncake>" >&2; exit 1; }
# 镜像自带的 LD_LIBRARY_PATH（含 driver/cann）必须保留，否则 libascend_hal.so 等找不到
IMG_LD=${IMG_LD:-$(docker run --rm --entrypoint bash "$IMAGE" -lc 'printf %s "$LD_LIBRARY_PATH"' 2>/dev/null)}

mkdir -p "$HOLDER_DIR"
test -w "$HOLDER_DIR" || { echo "SSD 目录不可写：$HOLDER_DIR" >&2; exit 1; }
FSTYPE=$(stat -f -c %T "$HOLDER_DIR" 2>/dev/null || echo unknown)
case "$FSTYPE" in nfs|nfs4) echo "SSD 目录不能放在 NFS（$FSTYPE）：$HOLDER_DIR" >&2; exit 1;; esac

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

docker run -d --name "$NAME" --label owner="${OWNER}" --label case="${CASE_ID}" --label role=h0 -v /mnt/share_space:/mnt/share_space --log-opt max-size=100m --log-opt max-file=1 --ulimit memlock=-1 --net=host --ipc=host --privileged \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v "$HOLDER_DIR":"$HOLDER_DIR" \
  -e MC_STORE_CLUSTER_ID="$MC_STORE_CLUSTER_ID" \
  -e LD_LIBRARY_PATH="$MOONCAKE_LIB_DIR:$ASCEND_TOOLKIT_LIB${IMG_LD:+:$IMG_LD}" \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_IF_IP="$NODE_IP" \
  -e HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-${IFACE_NAME}}" \
  -e MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=bucket_storage_backend \
  -e MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru \
  -e MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="$HOLDER_DIR" \
  -e MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE="$SSD_BYTES" \
  -e MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES="$SSD_BYTES" \
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=17179869184 \
  --entrypoint mooncake_client \
  "$IMAGE" \
  --host="$NODE_IP" --port=50052 --master_server_address="$MASTER_IP":50099 \
  --metadata_server=P2PHANDSHAKE --protocol=ascend \
  --global_segment_size="$DRAM_BYTES" --enable_offload=true \
  --start_offload_rpc_server=true --tenant_id=default --threads=8

# 8 die 逐卡建段约 3–4 分钟，端口自检给 5 分钟（原 30s 会误判失败）
for i in $(seq 1 300); do
  if python3 - "$NODE_IP" 50052 <<'PY'
import socket, sys
s = socket.socket(); s.settimeout(0.5)
sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)
PY
  then
    echo "holder 已启动（容器 $NAME，$NODE_IP:50052），容量由 check 步骤等待"
    exit 0
  fi
  sleep 1
done

echo "holder 启动失败，日志尾部：" >&2
docker logs --tail 30 "$NAME" >&2 || true
exit 1
