#!/usr/bin/env bash
# 宿主机预检（KV Navigator 1.0 环境检查生成文件，请勿手改）。
#
# 在每台节点的宿主机上执行：  bash 00_host_precheck.sh
# 约定：先跑本脚本 → 通过后再建 sleep 容器 → 再跑 run_envcheck.sh（容器内检查）。
#
# 可选环境变量：
#   KV_NAVIGATOR_PRECHECK_LOG=<file>     以 "状态<TAB>编号<TAB>消息" 追加写机器可读日志（gate_map 读取）
#   KV_NAVIGATOR_MIN_DISK_GB=<n>         数据盘与 docker 根目录的最小余量（默认 @@MIN_DISK_GB@@ GiB）
#   KV_NAVIGATOR_MIN_MEM_MARGIN_MB=<n>   托管内存之外的宿主机预留余量（默认 @@MIN_MEM_MARGIN_MB@@ MiB）
#   KV_NAVIGATOR_DATA_DIR=<dir>          数据盘挂载点（默认 @@DATA_DIR@@）
#
# 输出：每项一行 [PASS]/[WARN]/[BLOCK] <编号> <消息>；末尾 HOST_PRECHECK_OK 或 HOST_PRECHECK_FAIL。
# 退出码：0 = 无 BLOCK；1 = 存在 BLOCK。

set -u
umask 022

IMAGE=@@IMAGE@@
HARDWARE=@@HARDWARE@@
BACKEND=@@BACKEND@@
NIC_NAME=@@NIC_NAME@@
DEPLOYMENT_MODE=@@DEPLOYMENT_MODE@@
MIN_DISK_GB="${KV_NAVIGATOR_MIN_DISK_GB:-@@MIN_DISK_GB@@}"
MIN_MEM_MARGIN_MB="${KV_NAVIGATOR_MIN_MEM_MARGIN_MB:-@@MIN_MEM_MARGIN_MB@@}"
DATA_DIR="${KV_NAVIGATOR_DATA_DIR:-@@DATA_DIR@@}"
LOG_FILE="${KV_NAVIGATOR_PRECHECK_LOG:-}"
PORTS=(@@PORTS@@)
# 节点表，每行一个节点：名称|角色|容器名|IP|NPU 数|托管内存 MB|镜像
NODES=(
@@NODE_LINES@@
)

BLOCK_COUNT=0
WARN_COUNT=0

emit() {
  local tag="$1"
  local id="$2"
  shift 2
  echo "[${tag}] ${id} $*"
  if [ -n "${LOG_FILE}" ]; then
    printf '%s\t%s\t%s\n' "${tag}" "${id}" "$*" >> "${LOG_FILE}"
  fi
}
ok()    { emit PASS "$@"; }
warn()  { emit WARN "$@"; WARN_COUNT=$((WARN_COUNT + 1)); }
block() { emit BLOCK "$@"; BLOCK_COUNT=$((BLOCK_COUNT + 1)); }

if [ -n "${LOG_FILE}" ]; then
  : > "${LOG_FILE}"
fi
echo "== KV Navigator 宿主机预检：硬件 ${HARDWARE} / 后端 ${BACKEND} / 节点数 ${#NODES[@]} =="

# 本机 IP 列表，用来判断哪些 plan 节点落在当前宿主机上。
LOCAL_IPS=" $(hostname -I 2>/dev/null) $(hostname) "
node_field() {
  local line="$1"
  local index="$2"
  printf '%s' "${line}" | cut -d '|' -f "${index}"
}

# --- Docker 与镜像 ---------------------------------------------------------
DOCKER_OK=0
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    ok DOCKER-001 "docker 可用且守护进程可达"
    DOCKER_OK=1
  else
    block DOCKER-001 "docker 已安装但守护进程不可达（docker info 失败），请确认 docker 服务已启动且当前用户有权限"
  fi
else
  block DOCKER-001 "未找到 docker 命令，请先安装 Docker"
fi

if [ "${DOCKER_OK}" = 1 ]; then
  IMAGE_LIST="${IMAGE}"
  for line in ${NODES[@]+"${NODES[@]}"}; do
    node_image="$(node_field "${line}" 7)"
    case " ${IMAGE_LIST} " in
      *" ${node_image} "*) ;;
      *) IMAGE_LIST="${IMAGE_LIST} ${node_image}" ;;
    esac
  done
  for image in ${IMAGE_LIST}; do
    if docker image inspect "${image}" >/dev/null 2>&1; then
      ok IMAGE-001 "镜像本地存在：${image}"
    else
      block IMAGE-001 "镜像本地不存在：${image}；离线环境请先导入：docker load -i <镜像包>.tar，导入后重跑本脚本"
    fi
  done

  DOCKER_ROOT="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null)"
else
  DOCKER_ROOT=""
fi

# --- NPU -------------------------------------------------------------------
if command -v npu-smi >/dev/null 2>&1; then
  if NPU_INFO="$(npu-smi info 2>/dev/null)"; then
    ok NPU-001 "npu-smi 可用"
    # 只数第一张表（NPU 列表）里的 NPU 行，兼容两种 npu-smi 表格格式（I-005）：
    #   旧格式（<=26.1）：编号、型号、健康状态分列 —— | 0 | 910B3 | OK | ...（Chip 行健康列是数字，不计入）
    #   新格式（26.3）：  编号+型号同列、健康状态在第 3 列 —— | 0     910B3 | OK | ...
    #     （型号必须含字母，纯数字的第 2 列是 Chip 行，不计入；型号可带 -._ 后缀，如 910B4-1）
    NPU_COUNT="$(printf '%s\n' "${NPU_INFO}" | awk -F'|' '/Process id|Process ID/{exit}
      ($2 ~ /^[ ]*[0-9]+[ ]*$/ && $4 ~ /^[ ]*[A-Za-z]/) ||
      ($2 ~ /^[ ]*[0-9]+[[:space:]]+[0-9]*[A-Za-z][A-Za-z0-9._-]*[ ]*$/ && $3 ~ /^[ ]*[A-Za-z]/) {count++}
      END{print count + 0}')"
  else
    block NPU-001 "npu-smi 已安装但 npu-smi info 执行失败，请确认驱动已加载"
    NPU_COUNT=""
  fi
else
  block NPU-001 "未找到 npu-smi，请先安装昇腾驱动"
  NPU_COUNT=""
fi

# --- 业务网卡（P0-4）---------------------------------------------------------
# 启动参数里的 HCCL_SOCKET_IFNAME/GLOO/TP_SOCKET_IFNAME 都取这个网卡名；为空时 HCCL 初始化失败。
if [ -z "${NIC_NAME}" ]; then
  if [ "${DEPLOYMENT_MODE}" = "multi-node" ]; then
    block NET-001 "未填写业务网卡（多机部署必须填 nic）：HCCL_SOCKET_IFNAME 为空会导致 HCCL 初始化失败"
  else
    warn NET-001 "未填写业务网卡：单机可用默认网卡，跨机通信会失败；建议在表单填 nic"
  fi
elif ip -o link show "${NIC_NAME}" >/dev/null 2>&1; then
  ok NET-001 "业务网卡 ${NIC_NAME} 存在"
else
  block NET-001 "业务网卡 ${NIC_NAME} 在本机不存在（ip link 查不到）；请核对网卡名"
fi

# --- 磁盘余量 --------------------------------------------------------------
disk_free_gb() {
  df -Pk "$1" 2>/dev/null | awk 'NR == 2 {printf "%d", $4 / 1024 / 1024}'
}

if [ -n "${DATA_DIR}" ]; then
  if [ -d "${DATA_DIR}" ]; then
    free_gb="$(disk_free_gb "${DATA_DIR}")"
    if [ -n "${free_gb}" ] && [ "${free_gb}" -ge "${MIN_DISK_GB}" ]; then
      ok DISK-001 "数据盘 ${DATA_DIR} 余量 ${free_gb} GiB（要求不低于 ${MIN_DISK_GB} GiB）"
    else
      warn DISK-001 "数据盘 ${DATA_DIR} 余量 ${free_gb:-未知} GiB，低于 ${MIN_DISK_GB} GiB"
    fi
  else
    warn DISK-001 "数据盘挂载点 ${DATA_DIR} 不存在，跳过余量检查"
  fi
fi

if [ -n "${DOCKER_ROOT}" ] && [ -d "${DOCKER_ROOT}" ]; then
  free_gb="$(disk_free_gb "${DOCKER_ROOT}")"
  if [ -n "${free_gb}" ] && [ "${free_gb}" -ge "${MIN_DISK_GB}" ]; then
    ok DISK-002 "docker 根目录 ${DOCKER_ROOT} 余量 ${free_gb} GiB（要求不低于 ${MIN_DISK_GB} GiB）"
  else
    warn DISK-002 "docker 根目录 ${DOCKER_ROOT} 余量 ${free_gb:-未知} GiB，低于 ${MIN_DISK_GB} GiB"
  fi
fi

# --- 端口占用 --------------------------------------------------------------
if command -v ss >/dev/null 2>&1; then
  LISTEN="$(ss -Hltnp 2>/dev/null)"
  OCCUPIED=""
  for port in ${PORTS[@]+"${PORTS[@]}"}; do
    if printf '%s\n' "${LISTEN}" | awk '{print $4}' | grep -qE "[:.]${port}\$"; then
      owner="$(printf '%s\n' "${LISTEN}" | awk -v suffix=":${port}" '$4 ~ suffix {print $NF; exit}')"
      OCCUPIED="${OCCUPIED} ${port}"
      block PORT-001 "端口 ${port} 已被占用 ${owner}；部署前需释放（停止占用进程或修改端口）后重跑"
    fi
  done
  if [ -z "${OCCUPIED}" ]; then
    ok PORT-001 "端口 ${PORTS[*]} 均空闲"
  fi
else
  warn PORT-001 "未找到 ss 命令，宿主机侧未检查端口占用"
fi

# --- 落在本机的节点：容器、内存、NPU 数 -------------------------------------
LOCAL_NODES=()
UNMAPPED=0
for line in ${NODES[@]+"${NODES[@]}"}; do
  host="$(node_field "${line}" 4)"
  if [ -z "${host}" ] || [ "${#NODES[@]}" = 1 ]; then
    LOCAL_NODES=("${LOCAL_NODES[@]+"${LOCAL_NODES[@]}"}" "${line}")
  elif printf '%s' "${LOCAL_IPS}" | grep -qF " ${host} "; then
    LOCAL_NODES=("${LOCAL_NODES[@]+"${LOCAL_NODES[@]}"}" "${line}")
  fi
done
if [ "${#LOCAL_NODES[@]}" = 0 ]; then
  UNMAPPED=1
  for line in ${NODES[@]+"${NODES[@]}"}; do
    LOCAL_NODES=("${LOCAL_NODES[@]+"${LOCAL_NODES[@]}"}" "${line}")
  done
  warn HOST-001 "本机 IP（${LOCAL_IPS}）未匹配到任何 plan 节点，容器、内存、NPU 数检查按全部节点执行"
fi

MEM_NEEDED_MB=0
EXPECTED_NPUS=""
for line in ${LOCAL_NODES[@]+"${LOCAL_NODES[@]}"}; do
  name="$(node_field "${line}" 1)"
  container="$(node_field "${line}" 3)"
  npus="$(node_field "${line}" 5)"
  memory_mb="$(node_field "${line}" 6)"
  MEM_NEEDED_MB=$((MEM_NEEDED_MB + memory_mb))
  case " ${EXPECTED_NPUS} " in
    *" ${npus} "*) ;;
    *) EXPECTED_NPUS="${EXPECTED_NPUS} ${npus}" ;;
  esac

  if [ "${DOCKER_OK}" = 1 ]; then
    state="$(docker inspect -f '{{.State.Running}}' "${container}" 2>/dev/null)"
    if [ "${state}" = "true" ]; then
      ok CONTAINER-001 "节点 ${name} 的容器 ${container} 已在运行"
    elif [ -n "${state}" ]; then
      warn CONTAINER-001 "节点 ${name} 的容器 ${container} 已存在但未运行；run_envcheck.sh 会跳过该节点，请先启动容器"
    else
      warn CONTAINER-001 "节点 ${name} 的容器 ${container} 尚未创建；本脚本通过后请先执行 00_container_${name}.sh，再运行 run_envcheck.sh"
    fi
  fi
done

if [ -n "${NPU_COUNT}" ]; then
  for npus in ${EXPECTED_NPUS}; do
    if [ "${NPU_COUNT}" = "${npus}" ]; then
      ok NPU-002 "本机 NPU 数 ${NPU_COUNT}，与 plan 一致"
    else
      block NPU-002 "本机 NPU 数 ${NPU_COUNT}，与 plan 的 ${npus} 不一致；请核对 plan 的每台 NPU 数"
    fi
  done
fi

mem_available_mb="$(awk '/^MemAvailable:/ {printf "%d", $2 / 1024}' /proc/meminfo 2>/dev/null)"
mem_required_mb=$((MEM_NEEDED_MB + MIN_MEM_MARGIN_MB))
if [ -n "${mem_available_mb}" ]; then
  if [ "${mem_available_mb}" -ge "${mem_required_mb}" ]; then
    ok MEM-001 "宿主机 MemAvailable=${mem_available_mb} MiB，满足托管内存 ${MEM_NEEDED_MB} MiB + 余量 ${MIN_MEM_MARGIN_MB} MiB"
  else
    block MEM-001 "宿主机 MemAvailable=${mem_available_mb} MiB，低于 托管内存 ${MEM_NEEDED_MB} MiB + 余量 ${MIN_MEM_MARGIN_MB} MiB = ${mem_required_mb} MiB"
  fi
else
  block MEM-001 "无法读取 /proc/meminfo 的 MemAvailable"
fi

# --- 结论 ------------------------------------------------------------------
if [ "${BLOCK_COUNT}" -gt 0 ]; then
  echo "HOST_PRECHECK_BLOCK=${BLOCK_COUNT}"
  echo "HOST_PRECHECK_WARN=${WARN_COUNT}"
  echo "HOST_PRECHECK_FAIL"
  exit 1
fi
if [ "${WARN_COUNT}" -gt 0 ]; then
  echo "HOST_PRECHECK_WARN=${WARN_COUNT}"
fi
echo "HOST_PRECHECK_OK"
exit 0
