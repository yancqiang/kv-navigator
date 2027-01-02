#!/usr/bin/env bash
# ===== 唯一机器相关文件：只改 NODE_IPS 和 IFACE_NAME（其余可用同名环境变量覆盖）=====
NODE_IPS=("<NODE0_IP>" "<NODE1_IP>" "<NODE2_IP>" "<NODE3_IP>" "<NODE4_IP>" "<NODE5_IP>" "<NODE6_IP>" "<NODE7_IP>" "<NODE8_IP>" "<NODE9_IP>" "<NODE10_IP>" "<NODE11_IP>")            # 按 P0,D0,... 顺序填本配置用到的节点 IP；单机只填一个
: "${IFACE_NAME:=enp162s0f0}"   # 本机通信网卡
: "${OWNER:=owner}"            # 容器标签 owner（共享机时区分）
: "${CASE_ID:=ascend-a3-w4a8-memcache-memcache}"
: "${MODEL_SHORT:="${MODEL_PATH}"}"
: "${MODEL_PATH:=/mnt/weight2/"${MODEL_PATH}"}"
: "${IMAGE:=quay.io/ascend/vllm-ascend:v0.34.0rc1-a3}"

# ---- 以下由 NODE_IPS 派生，一般不用改 ----
export NODE_IP="${NODE_IP:-$(ip -4 addr show "${IFACE_NAME}" 2>/dev/null | awk '/inet /{print $2}' | cut -d/ -f1 | head -1)}"
export NODE_IP="${NODE_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
export NODE_IP="${NODE_IP:-${NODE_IPS[0]}}"
export PREFILL_NODE_1="${PREFILL_NODE_1:-${NODE_IPS[0]}}"
export DECODE_NODE_1="${DECODE_NODE_1:-${NODE_IPS[1]:-${NODE_IPS[0]}}}"
export PREFILL_NODE_2="${PREFILL_NODE_2:-${NODE_IPS[2]:-${NODE_IPS[0]}}}"
export DECODE_NODE_2="${DECODE_NODE_2:-${NODE_IPS[3]:-${NODE_IPS[0]}}}"
export HEAD_IP="${HEAD_IP:-${NODE_IPS[0]}}"
export HOST_P="${HOST_P:-${NODE_IPS[0]}}"
export HOST_P0="${HOST_P0:-${NODE_IPS[0]}}"
export HOST_D="${HOST_D:-${NODE_IPS[1]:-${NODE_IPS[0]}}}"
export HOST_D0="${HOST_D0:-${HOST_D}}"
export LOCAL_SERVICE_IP="${LOCAL_SERVICE_IP:-${NODE_IP}}"

# ---- 多台同角色节点（按 NODE_IPS 的 P0,D0,P1,D1... 顺序派生）----
export HOST_D1="${HOST_D1:-${NODE_IPS[3]:-${NODE_IPS[0]}}}"
export HOST_D2="${HOST_D2:-${NODE_IPS[5]:-${NODE_IPS[0]}}}"
export HOST_D3="${HOST_D3:-${NODE_IPS[7]:-${NODE_IPS[0]}}}"
export HOST_D4="${HOST_D4:-${NODE_IPS[9]:-${NODE_IPS[0]}}}"
export HOST_D5="${HOST_D5:-${NODE_IPS[11]:-${NODE_IPS[0]}}}"
export HOST_D6="${HOST_D6:-${NODE_IPS[13]:-${NODE_IPS[0]}}}"
export HOST_D7="${HOST_D7:-${NODE_IPS[15]:-${NODE_IPS[0]}}}"
export HOST_P1="${HOST_P1:-${NODE_IPS[2]:-${NODE_IPS[0]}}}"
export HOST_P2="${HOST_P2:-${NODE_IPS[4]:-${NODE_IPS[0]}}}"
export HOST_P3="${HOST_P3:-${NODE_IPS[6]:-${NODE_IPS[0]}}}"
: "${MEMCACHE_CONFIG_DIR:=/mnt/share_space/kvpool/ascend_a3_w4a8_memcache_dram__ci_memcache}"

# ---- MemCache 安装路径（镜像内路径；不同镜像用同名环境变量覆盖）----
: "${MEMCACHE_INSTALL_PATH:=/usr/local/python3.12.13/lib/python3.12/site-packages}"
: "${MEMCACHE_PACKAGE_DIR:=${MEMCACHE_INSTALL_PATH}/memcache_hybrid}"
: "${MEMFABRIC_LIB_DIR:=${MEMCACHE_INSTALL_PATH}/memfabric_hybrid/lib}"
export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}/lib:/usr/local/python3.12.13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
