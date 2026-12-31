#!/usr/bin/env bash
# serve 参数预检编排（KV Navigator 1.0 环境检查生成文件，请勿手改）。
#
# 在节点宿主机上执行：  bash param_precheck.sh
# 动作：把 param_precheck.py 与 envcheck_spec.json 拷进每个本机运行的节点容器，
#       在容器内用 `vllm serve --help=all` 的选项清单核对 serve 参数，收回 param_precheck.json。
#
# 可选环境变量：
#   KV_NAVIGATOR_NODE=<节点名>             只检查这一个节点（默认：本机运行的全部节点容器）
#   KV_NAVIGATOR_RESULTS_DIR=<dir>         结果目录（默认 ./results），结果写入 <dir>/<节点名>/param_precheck.json
#   KV_NAVIGATOR_SERVE_ARGV=<文本>         serve 命令行（vllm serve ... 及其参数）
#   KV_NAVIGATOR_SERVE_ARGV_FILE=<file>    serve 命令行所在文件（如 02_P0.sh）；与 KV_NAVIGATOR_SERVE_ARGV 二选一或同时给出
#   KV_NAVIGATOR_SERVE_ENV_FILE=<file>     serve 启动环境变量（KEY=VALUE 每行一条），用于核对 kind=env 的期望参数
#   KV_NAVIGATOR_CONTAINER_PYTHON=<py>     容器内 python 解释器（默认自动探测）
#   KV_NAVIGATOR_ENVCHECK_HOME=<dir>       容器内暂存目录（默认 /tmp/kv_navigator_envcheck）
#
# 退出码：0 = 至少一个节点完成；3 = 没有可检查的节点容器。门禁判定请用 gate_map.py。

set -u
umask 022

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${KV_NAVIGATOR_RESULTS_DIR:-${BUNDLE_DIR}/results}"
CONTAINER_HOME="${KV_NAVIGATOR_ENVCHECK_HOME:-/tmp/kv_navigator_envcheck}"
SERVE_ARGV="${KV_NAVIGATOR_SERVE_ARGV:-}"
SERVE_ARGV_FILE="${KV_NAVIGATOR_SERVE_ARGV_FILE:-}"
SERVE_ENV_FILE="${KV_NAVIGATOR_SERVE_ENV_FILE:-}"
ONLY_NODE="${KV_NAVIGATOR_NODE:-}"

# 节点表，每行一个节点：名称|角色|容器名
NODES=(
@@PARAM_NODE_LINES@@
)

for tool in param_precheck.py envcheck_spec.json; do
  if [ ! -f "${BUNDLE_DIR}/${tool}" ]; then
    echo "[BLOCK] PARAM-000 脚本包不完整：缺少 ${tool}" >&2
    exit 3
  fi
done
if [ -n "${SERVE_ARGV_FILE}" ] && [ ! -f "${SERVE_ARGV_FILE}" ]; then
  echo "[BLOCK] PARAM-000 KV_NAVIGATOR_SERVE_ARGV_FILE=${SERVE_ARGV_FILE} 不存在" >&2
  exit 3
fi
if [ -n "${SERVE_ENV_FILE}" ] && [ ! -f "${SERVE_ENV_FILE}" ]; then
  echo "[BLOCK] PARAM-000 KV_NAVIGATOR_SERVE_ENV_FILE=${SERVE_ENV_FILE} 不存在" >&2
  exit 3
fi
if [ -z "${SERVE_ARGV}" ] && [ -z "${SERVE_ARGV_FILE}" ]; then
  echo "[WARN] PARAM-000 未提供 serve 命令行（KV_NAVIGATOR_SERVE_ARGV 或 KV_NAVIGATOR_SERVE_ARGV_FILE），仅核对 plan 期望参数"
fi

mkdir -p "${RESULTS_DIR}"

RAN=0
for line in ${NODES[@]+"${NODES[@]}"}; do
  name="$(printf '%s' "${line}" | cut -d '|' -f 1)"
  container="$(printf '%s' "${line}" | cut -d '|' -f 3)"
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
  echo ">> 节点 ${name}（容器 ${container}）：核对 serve 参数"

  node_out="${RESULTS_DIR}/${name}"
  mkdir -p "${node_out}"
  python="$(docker exec "${container}" sh -c 'command -v python || command -v python3' 2>/dev/null | head -n 1)"
  if [ -z "${python}" ]; then
    # 先放一条 BLOCK 占位，脚本异常退出时门禁不会读到旧结果。
    printf '%s\n' '{"node": "'"${name}"'", "items": [{"name": "python", "kind": "meta", "status": "BLOCK", "msg": "容器内未找到 python 解释器"}], "overall": "BLOCK"}' > "${node_out}/param_precheck.json"
    echo "[BLOCK] PARAM-000 容器 ${container} 内未找到 python 解释器"
    RAN=$((RAN + 1))
    continue
  fi

  docker exec "${container}" mkdir -p "${CONTAINER_HOME}" >/dev/null 2>&1
  docker cp "${BUNDLE_DIR}/param_precheck.py" "${container}:${CONTAINER_HOME}/param_precheck.py" >/dev/null 2>&1
  docker cp "${BUNDLE_DIR}/envcheck_spec.json" "${container}:${CONTAINER_HOME}/envcheck_spec.json" >/dev/null 2>&1
  args=(--spec "${CONTAINER_HOME}/envcheck_spec.json" --node "${name}" --output "${CONTAINER_HOME}/param_precheck.json")
  if [ -n "${SERVE_ARGV_FILE}" ]; then
    docker cp "${SERVE_ARGV_FILE}" "${container}:${CONTAINER_HOME}/serve_argv.txt" >/dev/null 2>&1
    args+=(--argv-file "${CONTAINER_HOME}/serve_argv.txt")
  fi
  if [ -n "${SERVE_ARGV}" ]; then
    args+=(--argv "${SERVE_ARGV}")
  fi
  if [ -n "${SERVE_ENV_FILE}" ]; then
    docker cp "${SERVE_ENV_FILE}" "${container}:${CONTAINER_HOME}/serve_env.txt" >/dev/null 2>&1
    args+=(--env-file "${CONTAINER_HOME}/serve_env.txt")
  fi
  printf '%s\n' '{"node": "'"${name}"'", "items": [{"name": "param_precheck.py", "kind": "meta", "status": "BLOCK", "msg": "参数预检未产生结果（脚本异常退出）"}], "overall": "BLOCK"}' > "${node_out}/param_precheck.json"
  docker exec "${container}" "${python}" "${CONTAINER_HOME}/param_precheck.py" ${args[@]+"${args[@]}"}
  docker cp "${container}:${CONTAINER_HOME}/param_precheck.json" "${node_out}/param_precheck.json" >/dev/null 2>&1
  RAN=$((RAN + 1))
done

if [ "${RAN}" = 0 ]; then
  echo ">> 没有可检查的节点容器。结果目录：${RESULTS_DIR}"
  exit 3
fi
echo ">> 完成 ${RAN} 个节点。结果目录：${RESULTS_DIR}"
exit 0
