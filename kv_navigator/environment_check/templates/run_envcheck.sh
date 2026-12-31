#!/usr/bin/env bash
# 容器内环境检查编排（KV Navigator 1.0 环境检查生成文件，请勿手改）。
#
# 在每台节点的宿主机上执行：  bash run_envcheck.sh
# 前置：00_host_precheck.sh 已输出 HOST_PRECHECK_OK，且节点容器已按 sleep 方式启动。
#
# 动作（对每个本机存在的节点容器）：
#   1. 把 vendor/kvpool_envcheck 与自补脚本拷进容器 /tmp/kv_navigator_envcheck；
#   2. 容器内运行上游 kvpool_envcheck.py（参数来自 envcheck_spec.json 对应的生成值）；
#   3. 容器内运行 extra_checks.py（自补 5 项）；
#   4. 把 *.result.json / *.report.txt / extra_checks.json 收回 results/<节点名>/。
#
# 可选环境变量：
#   KV_NAVIGATOR_NODE=<节点名>          只检查这一个节点（默认：本机存在的全部节点容器）
#   KV_NAVIGATOR_RESULTS_DIR=<dir>      结果目录（默认 ./results）
#   KV_NAVIGATOR_SERVE_ENV_FILE=<file>  serve 启动环境变量（KEY=VALUE 每行一条，取自 02_P*.sh 的 export），
#                              供“启动 env 变量存在”检查使用；不提供时该项记为未执行
#   KV_NAVIGATOR_PEER_EID=<eid>         A5 多机 urma_ping 的对端 EID（透传上游 --peer-eid）
#   KV_NAVIGATOR_SERVE_DIR=<dir>         部署脚本目录（默认自动探测 ../03_deploy（界面三件套布局），
#                              其次 ../02_deploy（kv_navigator gen 布局））。脚本会把该节点对应的 serve 脚本
#                              （02_<实例>.sh / 03_<实例>.sh）拷进容器，用于核对实际写入的 kv_transfer_config
#                              与启动环境变量；目录不存在时这两项记为未执行，门禁给 RISK
#   KV_NAVIGATOR_CONTAINER_PYTHON=<py>  容器内 python 解释器（默认自动探测 python / python3）
#   KV_NAVIGATOR_ENVCHECK_HOME=<dir>    容器内暂存目录（默认 /tmp/kv_navigator_envcheck）
#
# 退出码：0 = 至少一个节点完成检查；3 = 没有可检查的节点容器。门禁判定请用本目录的 gate_map.py
#（python3 gate_map.py results --expect <节点名逗号分隔>），不要用本退出码。

set -u
umask 022

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${KV_NAVIGATOR_RESULTS_DIR:-${BUNDLE_DIR}/results}"
VENDOR_SRC="${BUNDLE_DIR}/vendor/kvpool_envcheck"
CONTAINER_HOME="${KV_NAVIGATOR_ENVCHECK_HOME:-/tmp/kv_navigator_envcheck}"
SERVE_ENV_FILE="${KV_NAVIGATOR_SERVE_ENV_FILE:-}"
PEER_EID="${KV_NAVIGATOR_PEER_EID:-}"
ONLY_NODE="${KV_NAVIGATOR_NODE:-}"
# I-004：部署脚本目录默认自动探测——界面三件套布局是 ../03_deploy，kv_navigator gen 布局是 ../02_deploy
SERVE_DIR="${KV_NAVIGATOR_SERVE_DIR:-}"
if [ -z "${SERVE_DIR}" ]; then
  if [ -d "${BUNDLE_DIR}/../03_deploy" ]; then
    SERVE_DIR="${BUNDLE_DIR}/../03_deploy"
  else
    SERVE_DIR="${BUNDLE_DIR}/../02_deploy"
  fi
fi

HARDWARE=@@HARDWARE@@
BACKEND=@@BACKEND@@
DEPLOYMENT_MODE=@@DEPLOYMENT_MODE@@
LINK_TYPE=@@LINK_TYPE@@
SKIP_HEAVY=@@SKIP_HEAVY@@
MAINTENANCE_WINDOW=@@MAINTENANCE_WINDOW@@
# 当前规格下会变重的上游规则（空 = 没有重检查）
HEAVY_RULES=(@@HEAVY_RULES@@)
# SSD 参数（空 = 不启用 SSD Offload 检查）
SSD_ARGS=(@@SSD_ARGS@@)
# 节点表，每行一个节点：名称|角色|容器名|托管内存 MB|该节点上的引擎实例名（逗号分隔）
NODES=(
@@RUN_NODE_LINES@@
)

echo "== KV Navigator 容器内环境检查：硬件 ${HARDWARE} / 后端 ${BACKEND} / ${DEPLOYMENT_MODE} / ${LINK_TYPE} =="

if [ ! -f "${VENDOR_SRC}/kvpool_envcheck.py" ] || [ ! -f "${VENDOR_SRC}/rules.json" ]; then
  echo "[BLOCK] ENVCHECK-000 vendor 副本不完整：需要 vendor/kvpool_envcheck/kvpool_envcheck.py 与 rules.json" >&2
  exit 3
fi
for tool in extra_checks.py param_precheck.py heavy_skip_launcher.py envcheck_spec.json; do
  if [ ! -f "${BUNDLE_DIR}/${tool}" ]; then
    echo "[BLOCK] ENVCHECK-000 脚本包不完整：缺少 ${tool}" >&2
    exit 3
  fi
done

if [ "${SKIP_HEAVY}" = 1 ]; then
  echo ">> 重检查已按 plan 推迟（skip_heavy=true）：${HEAVY_RULES[*]+${HEAVY_RULES[*]}} 记为未执行，门禁将给出 RISK，需在维护窗口内复跑"
elif [ "${MAINTENANCE_WINDOW}" = 1 ]; then
  echo ">> 本次运行处于维护窗口：将执行重检查 ${HEAVY_RULES[*]+${HEAVY_RULES[*]}}（A3 内存扫描单次最长 600 秒，HCCS-002 需要 NPU 空闲）"
fi

if [ "${#NODES[@]}" = 0 ]; then
  echo "[BLOCK] ENVCHECK-000 plan 中没有节点" >&2
  exit 3
fi

mkdir -p "${RESULTS_DIR}"

detect_python() {
  local container="$1"
  local candidate
  candidate="$(docker exec "${container}" sh -c 'command -v python || command -v python3' 2>/dev/null | head -n 1)"
  if [ -z "${candidate}" ]; then
    candidate="$(docker exec "${container}" sh -c 'command -v python3' 2>/dev/null | head -n 1)"
  fi
  printf '%s' "${candidate}"
}

RAN=0
for line in ${NODES[@]+"${NODES[@]}"}; do
  name="$(printf '%s' "${line}" | cut -d '|' -f 1)"
  role="$(printf '%s' "${line}" | cut -d '|' -f 2)"
  container="$(printf '%s' "${line}" | cut -d '|' -f 3)"
  memory_mb="$(printf '%s' "${line}" | cut -d '|' -f 4)"
  instance_list="$(printf '%s' "${line}" | cut -d '|' -f 5)"

  if [ -n "${ONLY_NODE}" ] && [ "${name}" != "${ONLY_NODE}" ]; then
    continue
  fi
  if ! docker inspect "${container}" >/dev/null 2>&1; then
    echo ">> 节点 ${name}：容器 ${container} 不在本机或尚未创建，跳过"
    continue
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "${container}" 2>/dev/null)" != "true" ]; then
    echo ">> 节点 ${name}：容器 ${container} 未运行，跳过"
    continue
  fi
  echo ">> 节点 ${name}（角色 ${role}，容器 ${container}，托管内存 ${memory_mb} MB）"

  node_out="${RESULTS_DIR}/${name}"
  mkdir -p "${node_out}"
  python="$(detect_python "${container}")"
  if [ -z "${python}" ]; then
    echo "none" > "${node_out}/exit_code"
    echo "[BLOCK] ENVCHECK-001 容器 ${container} 内未找到 python 解释器"
    RAN=$((RAN + 1))
    continue
  fi

  docker exec "${container}" mkdir -p "${CONTAINER_HOME}" >/dev/null 2>&1
  docker cp "${VENDOR_SRC}/." "${container}:${CONTAINER_HOME}/kvpool_envcheck" >/dev/null 2>&1
  docker cp "${BUNDLE_DIR}/extra_checks.py" "${container}:${CONTAINER_HOME}/extra_checks.py" >/dev/null 2>&1
  docker cp "${BUNDLE_DIR}/heavy_skip_launcher.py" "${container}:${CONTAINER_HOME}/heavy_skip_launcher.py" >/dev/null 2>&1
  docker cp "${BUNDLE_DIR}/envcheck_spec.json" "${container}:${CONTAINER_HOME}/envcheck_spec.json" >/dev/null 2>&1

  # 该节点的 serve 脚本：按实例名与节点名两种命名各找一遍，只取内容含 kv-transfer-config 的。
  serve_args=()
  copied=" "
  if [ -d "${SERVE_DIR}" ]; then
    for candidate in ${instance_list//,/ } ${name}; do
      for path in "${SERVE_DIR}/02_${candidate}.sh" "${SERVE_DIR}/03_${candidate}.sh" "${SERVE_DIR}"/0[23]_*_"${candidate}".sh; do
        base="$(basename "${path}")"
        if [ -f "${path}" ] && grep -q "kv-transfer-config" "${path}" && ! printf '%s' "${copied}" | grep -qF " ${base} "; then
          docker cp "${path}" "${container}:${CONTAINER_HOME}/serve_${base}" >/dev/null 2>&1
          serve_args+=(--serve-script "${CONTAINER_HOME}/serve_${base}")
          copied="${copied}${base} "
        fi
      done
    done
  else
    echo "   未找到 02_deploy 目录（${SERVE_DIR}），kv_transfer_config 与启动环境变量两项记为未执行"
  fi
  if [ -n "${SERVE_ENV_FILE}" ]; then
    [ -f "${SERVE_ENV_FILE}" ] || { echo "[BLOCK] ENVCHECK-002 KV_NAVIGATOR_SERVE_ENV_FILE=${SERVE_ENV_FILE} 不存在"; exit 3; }
    docker cp "${SERVE_ENV_FILE}" "${container}:${CONTAINER_HOME}/serve_env.txt" >/dev/null 2>&1
  fi

  # 每次运行用独立输出目录，避免与上次结果混在一起（上游要求输出文件不存在）。
  run_id="$(date +%Y%m%dT%H%M%S)_$$"
  container_out="${CONTAINER_HOME}/out/${name}/${run_id}"
  vendor_args=(
    --hardware "${HARDWARE}"
    --backend "${BACKEND}"
    --managed-memory-mb "${memory_mb}"
    --deployment-mode "${DEPLOYMENT_MODE}"
    --link-type "${LINK_TYPE}"
    --output-dir "${container_out}"
    --progress never
  )
  if [ "${#SSD_ARGS[@]}" -gt 0 ]; then
    vendor_args=("${vendor_args[@]}" ${SSD_ARGS[@]+"${SSD_ARGS[@]}"})
  fi
  if [ -n "${PEER_EID}" ]; then
    vendor_args=("${vendor_args[@]}" --peer-eid "${PEER_EID}")
  fi

  echo "   运行上游 kvpool_envcheck（24 条规则）..."
  if [ "${SKIP_HEAVY}" = 1 ] && [ "${#HEAVY_RULES[@]}" -gt 0 ]; then
    skip_list="$(IFS=,; printf '%s' "${HEAVY_RULES[*]}")"
    docker exec "${container}" "${python}" "${CONTAINER_HOME}/heavy_skip_launcher.py" \
      --vendor "${CONTAINER_HOME}/kvpool_envcheck" --skip "${skip_list}" -- ${vendor_args[@]+"${vendor_args[@]}"}
  else
    docker exec "${container}" "${python}" "${CONTAINER_HOME}/kvpool_envcheck/kvpool_envcheck.py" \
      ${vendor_args[@]+"${vendor_args[@]}"}
  fi
  vendor_rc=$?
  echo "${vendor_rc}" > "${node_out}/exit_code"
  echo "   上游退出码：${vendor_rc}"

  docker cp "${container}:${container_out}/." "${node_out}/" >/dev/null 2>&1
  # 先放一条 BLOCK 占位，自补脚本异常退出时门禁不会读到上一次的旧结果；正常结束会被覆盖。
  printf '%s\n' '{"node": "'"${name}"'", "items": [{"id": "EXTRA-000", "status": "BLOCK", "msg": "自补检查未产生结果（脚本异常退出）"}], "overall": "BLOCK"}' > "${node_out}/extra_checks.json"

  echo "   运行自补检查（启动 env / kv_transfer_config / MongoDB / plan 一致性 / 端口与 NPU 空闲）..."
  extra_args=(--spec "${CONTAINER_HOME}/envcheck_spec.json" --node "${name}" --output "${CONTAINER_HOME}/extra_checks.json")
  if [ -n "${SERVE_ENV_FILE}" ]; then
    extra_args+=(--env-file "${CONTAINER_HOME}/serve_env.txt")
  fi
  if [ "${#serve_args[@]}" -gt 0 ]; then
    extra_args+=(${serve_args[@]+"${serve_args[@]}"})
  fi
  docker exec "${container}" "${python}" "${CONTAINER_HOME}/extra_checks.py" ${extra_args[@]+"${extra_args[@]}"}
  docker cp "${container}:${CONTAINER_HOME}/extra_checks.json" "${node_out}/extra_checks.json" >/dev/null 2>&1
  RAN=$((RAN + 1))
done

if [ "${RAN}" = 0 ]; then
  echo ">> 没有可检查的节点容器（本机不存在 plan 中的容器，或均未运行）。结果目录：${RESULTS_DIR}"
  exit 3
fi
echo ">> 完成 ${RAN} 个节点。结果目录：${RESULTS_DIR}"

# 门禁判定 + Markdown 报告（现场直接可读；宿主机没有 python 时跳过，可回 PC 跑 gate_map.py）
GATE_PY=""
if command -v python3 >/dev/null 2>&1; then
  GATE_PY=python3
elif command -v python >/dev/null 2>&1; then
  GATE_PY=python
fi
if [ -n "${GATE_PY}" ]; then
  echo ">> 生成门禁判定与 Markdown 报告 ..."
  "${GATE_PY}" "${BUNDLE_DIR}/gate_map.py" "${RESULTS_DIR}" \
      --spec "${BUNDLE_DIR}/envcheck_spec.json" \
      --rules "${VENDOR_SRC}/rules.json" \
      --output "${RESULTS_DIR}/envcheck_gate.json" \
      --md "${RESULTS_DIR}/envcheck_report.md" || true
  echo ">> 报告：${RESULTS_DIR}/envcheck_report.md"
else
  echo ">> 未找到宿主 python，跳过门禁与 Markdown 报告；可回 PC 执行：python3 gate_map.py ${RESULTS_DIR} --md envcheck_report.md"
fi
exit 0
