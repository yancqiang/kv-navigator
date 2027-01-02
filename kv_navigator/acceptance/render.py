# -*- coding: utf-8 -*-
"""验收脚本包渲染（kv_navigator.acceptance.render）。

``render_accept_bundle(ctx, out_dir)`` 生成 ``03_acceptance/``：

=====================  ==========================================================
文件                   作用
=====================  ==========================================================
``00_accept_env.sh``   由 ctx 生成的变量（容量/并发/端点/期望值）+ 各脚本共用的函数
``run_warmup_gate.sh`` W0 静态自检 → 挂载触发 + warmup → W1 挂载门禁（FAIL 即停）→ W2 写入
``run_bench.sh``       nopool / pool **同参**双跑；bench 引擎双保险（aiperf → vllm bench serve）
``run_staged.sh``      W3 分级加压（25% → 50% → 100% 目标并发），每级查守门量，异常即停不升级
``run_stability.sh``   W4 稳定性（默认 500 请求，Failed 必须 = 0）
``99_collect.sh``      打包 results/ 成 tar.gz + manifest.json + sha256
``judge_offline.py``   PC 侧：解包 → sanity → judge → report.json + report.md
``_acceptance_kernel/``       parsers / sanity / judge 的**原样拷贝**（单一实现，PC 侧不需要装 kv_navigator）
``expect.json``        期望值（由 ctx 推导，脚本里不写死任何拓扑常量）
``README.md``          执行顺序与口径
=====================  ==========================================================

约束：所有 ``.sh`` 过 ``bash -n``；文件 UTF-8 无 BOM、LF；缺的 ctx 字段直接报错，不猜默认拓扑。
ctx 字段见 :func:`normalise_ctx`。
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

from .parsers import NA

ACCEPT_DIR = Path(__file__).resolve().parent
BUNDLE_DIRNAME = "03_acceptance"
KERNEL_FILES = ("parsers.py", "sanity.py", "judge.py")

TIERS = ("quick", "standard", "full")
# W3 每级的请求数 = ceil(NUM_PROMPTS × 档位系数 × 级别%)，下限 MIN_LEVEL_PROMPTS
TIER_PROMPT_FACTOR = {"quick": 0.2, "standard": 0.4, "full": 1.0}
MIN_LEVEL_PROMPTS = 20
STAGE_LEVELS = (25, 50, 100)
# 脚本退出码：10 W0 不过 / 11 W1 门禁 FAIL / 12 W2 没有写入 / 13 W3 守门量异常 / 14 W4 有失败请求


# ---------------------------------------------------------------------------
# ctx 规范化
# ---------------------------------------------------------------------------
def _role(raw) -> str:
    r = str(raw or "").strip().lower()
    if r in ("p", "prefill", "prefiller"):
        return "P"
    if r in ("d", "decode", "decoder"):
        return "D"
    if r in ("single", "merged", "combined", "", "node"):
        return "single"
    raise ValueError("nodes[].role 无法识别：%r（只认 P / D / single）" % (raw,))


def _npus(node: dict):
    for key in ("npus", "npu_count", "cards", "npu"):
        if node.get(key) is not None:
            return int(node[key])
    return None


def _sh(value) -> str:
    """生成 bash 单引号字面量。"""
    return "'" + str(value).replace("'", "'\\''") + "'"


def normalise_ctx(ctx: dict) -> dict:
    """校验并补齐 ctx；返回渲染用的扁平结构。缺关键字段抛 ``ValueError``。"""
    if not isinstance(ctx, dict):
        raise ValueError("ctx 必须是 dict")
    backend = str(ctx.get("backend") or "").lower()
    if backend not in ("memcache", "mooncake"):
        raise ValueError("ctx.backend 只能是 memcache 或 mooncake，收到 %r" % (ctx.get("backend"),))
    tier = str(ctx.get("tier") or "standard").lower()
    if tier not in TIERS:
        raise ValueError("ctx.tier 只能是 %s，收到 %r" % ("/".join(TIERS), ctx.get("tier")))
    nodes = ctx.get("nodes") or []
    if not nodes:
        raise ValueError("ctx.nodes 为空：至少要有一个节点")
    norm_nodes = []
    for n in nodes:
        host, port = str(n.get("host") or "").strip(), n.get("port")
        if not host:
            raise ValueError("nodes[] 缺 host：%r" % (n,))
        if port is None:
            raise ValueError("节点 %s 缺 port（vLLM 服务端口）" % host)
        ports = n.get("ports")
        ports = [int(p) for p in ports] if isinstance(ports, (list, tuple)) and ports else [int(port)]
        norm_nodes.append({"name": str(n.get("name") or host), "role": _role(n.get("role")),
                           "host": host, "port": int(port), "ports": ports, "npus": _npus(n)})
    pool = ctx.get("pool") or {}
    total_gib = pool.get("total_gib")
    if total_gib is None and pool.get("per_node_dram_gib") is not None:
        total_gib = float(pool["per_node_dram_gib"]) * len(norm_nodes)
    if total_gib is None or float(total_gib) <= 0:
        raise ValueError("ctx.pool.total_gib（或 per_node_dram_gib × 节点数）必须 > 0")
    workload = dict(ctx.get("workload") or {})

    def need(key):
        if workload.get(key) in (None, ""):
            raise ValueError("ctx.workload.%s 缺失" % key)
        return workload[key]

    p_nodes = [n for n in norm_nodes if n["role"] == "P"]
    d_nodes = [n for n in norm_nodes if n["role"] == "D"]
    single = [n for n in norm_nodes if n["role"] == "single"]
    engines_p = p_nodes or single
    npu_sum = sum(n["npus"] for n in engines_p + d_nodes) if all(
        n["npus"] is not None for n in engines_p + d_nodes) else None
    segments = int(ctx.get("expected_segments") or len(norm_nodes))
    mode = str(ctx.get("mode") or "standalone")
    # master_active_clients 只统计“挂了 segment 的客户端”（holder），vLLM 的 global_segment_size=0
    # 纯请求者不计入（A3 1P1D 实测：holder=2、32 个 vLLM rank 在跑时仍为 2）。
    if backend == "mooncake" and mode == "standalone":
        active_clients = segments
    elif mode == "standalone" and npu_sum is not None:
        active_clients = npu_sum + segments
    else:
        active_clients = npu_sum
    bench_host = str(workload.get("host") or (engines_p[0]["host"] if engines_p else "")).strip()
    bench_port = int(workload.get("port") or (engines_p[0]["port"] if engines_p else 0))
    # PD 分离：压测入口必须是 router，不能直连 D 节点（D 直连 /v1/models 会 403）
    router = ctx.get("router") or {}
    if p_nodes and d_nodes and router.get("host") and router.get("port"):
        bench_host = str(router["host"])
        bench_port = int(router["port"])
    sla = dict(ctx.get("sla") or {})
    p_endpoints = ["%s:%d" % (n["host"], p) for n in engines_p for p in n["ports"]]
    d_endpoints = ["%s:%d" % (n["host"], p) for n in d_nodes for p in n["ports"]]
    # 并发必须覆盖 P/D 的全部对外端点，否则多端口 DP 有 rank 永远不会被调度（W0 资源门禁）
    max_concurrency = max(int(need("max_concurrency")), len(p_endpoints), len(d_endpoints))
    return {
        "cluster": str(ctx.get("cluster") or "default-cluster"),
        "backend": backend,
        "mode": str(ctx.get("mode") or "standalone"),
        "level": int(ctx.get("level") or 2),
        "tier": tier,
        "nodes": norm_nodes,
        "pool_total_gib": float(total_gib),
        "pool_total_bytes": int(round(float(total_gib) * (1 << 30))),
        "master_hosts": [str(h) for h in ((pool.get("master") or {}).get("hosts") or [])],
        "master_metrics_port": (pool.get("master") or {}).get("metrics_port"),
        "meta_host": (pool.get("meta") or {}).get("host"),
        "meta_metrics_port": (pool.get("meta") or {}).get("metrics_port"),
        "bench_host": bench_host,
        "bench_port": bench_port,
        "endpoint": str(workload.get("endpoint") or "/v1/chat/completions"),
        "model_name": str(workload.get("model") or workload.get("served_model_name") or ""),
        "tokenizer": str(workload.get("tokenizer") or ""),
        "container": str(workload.get("container") or ctx.get("container") or ""),
        "prefix_len": int(need("prefix_len")),
        "suffix_len": int(workload.get("suffix_len") or 0),
        "output_len": int(need("output_len")),
        "num_prompts": int(workload.get("num_prompts") or 500),
        "num_prefixes": int(workload.get("num_prefixes") or 100),
        "max_concurrency": max_concurrency,
        "seed_warmup": int(workload.get("seed_warmup") or 136001),
        "seed_bench": int(workload.get("seed_bench") or 136010),
        "sla": sla,
        "expected_active_clients": active_clients,
        # standalone：每台一个 holder / Provider；只贡献容量的节点不在 nodes[] 里，由调用方用 expected_segments 告知总数
        "expected_segments": segments,
        "expected_mounts": len(engines_p) + len(d_nodes),
        "pd": bool(p_nodes and d_nodes),
        "p_endpoints": p_endpoints,
        "d_endpoints": d_endpoints,
        "servers": sorted({n["host"] for n in norm_nodes}
                          | set(str(h) for h in ((pool.get("master") or {}).get("hosts") or []))
                          | ({str(pool["meta"]["host"])} if (pool.get("meta") or {}).get("host") else set())),
        "levels": list(STAGE_LEVELS),
        "level_prompts": {lv: max(MIN_LEVEL_PROMPTS, math.ceil(
            int(workload.get("num_prompts") or 500) * TIER_PROMPT_FACTOR[tier] * lv / 100.0))
            for lv in STAGE_LEVELS},
    }


# ---------------------------------------------------------------------------
# 文本片段
# ---------------------------------------------------------------------------
def _var_lines(c: dict) -> list:
    def line(name, value):
        return "export %s=%s" % (name, _sh(value))

    out = [
        "# ---- 集群与池（来自 plan / ctx；可用环境变量覆盖）",
        line("ACCEPT_CLUSTER", c["cluster"]),
        line("ACCEPT_BACKEND", c["backend"]),
        line("ACCEPT_MODE", c["mode"]),
        "export ACCEPT_LEVEL=%d" % c["level"],
        'export ACCEPT_TIER="${ACCEPT_TIER:-%s}"' % c["tier"],
        "",
        "# ---- 压测入口（默认 PD 代理）",
        ('export BENCH_HOST="${BENCH_HOST:-${P0_IP:-%s}}"' if c["pd"] else 'export BENCH_HOST="${BENCH_HOST:-%s}"')
        % c["bench_host"],
        ('export BENCH_PORT="${BENCH_PORT:-${ROUTER_PORT:-%d}}"' if c["pd"] else 'export BENCH_PORT="${BENCH_PORT:-%d}"')
        % c["bench_port"],
        'export BENCH_ENDPOINT="${BENCH_ENDPOINT:-%s}"' % c["endpoint"],
        # PD 路由（load_balance_proxy_server_example.py）只暴露 /healthcheck，不是 /health
        'export BENCH_HEALTH_PATH="${BENCH_HEALTH_PATH:-%s}"' % ("/healthcheck" if c["pd"] else "/health"),
        'export MODEL_NAME="${MODEL_NAME:-%s}"' % c["model_name"],
        'export TOKENIZER="${TOKENIZER:-%s}"' % c["tokenizer"],
        'export BENCH_CONTAINER="${BENCH_CONTAINER:-%s}"' % c["container"],
        "",
        "# ---- 负载（nopool / pool 两次跑必须完全同参）",
        "export PREFIX_LEN=%d" % c["prefix_len"],
        "export SUFFIX_LEN=%d" % c["suffix_len"],
        "export OUTPUT_LEN=%d" % c["output_len"],
        "export NUM_PROMPTS=%d" % c["num_prompts"],
        "export NUM_PREFIXES=%d" % c["num_prefixes"],
        'export MAX_CONCURRENCY="${MAX_CONCURRENCY:-%d}"' % c["max_concurrency"],
        "export SEED_WARMUP=%d" % c["seed_warmup"],
        "export SEED_BENCH=%d" % c["seed_bench"],
        "export WARMUP_PROMPTS=%d" % max(10, c["expected_mounts"] * 2),
        "export W2_PROMPTS=%d" % max(MIN_LEVEL_PROMPTS, min(40, c["num_prompts"])),
        # 必须加引号：不带引号的 "export X=25 50 100" 会被 bash 当成导出变量名 50、100 而报错，X 里只剩 25
        "export STAGE_LEVELS=%s" % _sh(" ".join(str(x) for x in c["levels"])),
        "export STAGE_PROMPTS=%s" % _sh(" ".join(str(c["level_prompts"][lv]) for lv in c["levels"])),
        "",
        "# ---- 门禁期望值（由 ctx 推导；脚本里不写死任何拓扑常量）",
        "export EXPECT_TOTAL_BYTES=%d" % c["pool_total_bytes"],
        "export EXPECT_SEGMENTS=%d" % c["expected_segments"],
        "export EXPECT_MOUNTS=%d" % c["expected_mounts"],
        "export EXPECT_ACTIVE_CLIENTS=%s" % ("" if c["expected_active_clients"] is None
                                              else str(c["expected_active_clients"])),
        "",
        "# ---- 端点清单（metrics 文件名带角色，judge 据此只聚合 P 侧命中率）",
        "export P_ENDPOINTS=%s" % _sh(" ".join(c["p_endpoints"])),
        "export D_ENDPOINTS=%s" % _sh(" ".join(c["d_endpoints"])),
        "export SERVERS=%s" % _sh(" ".join(c["servers"])),
        "export MASTER_METRICS=%s" % _sh(" ".join(
            "%s:%s" % (h, c["master_metrics_port"]) for h in c["master_hosts"])),
        'export META_HOST="${META_HOST:-${P0_IP:-%s}}"' % (c["meta_host"] or ""),
        "export META_METRICS_PORT=%s" % _sh(c["meta_metrics_port"] or ""),
        'export META_CONTAINER="${META_CONTAINER:-$BENCH_CONTAINER}"',
        "export AUDIT_LOG_PATH=/var/log/memcache_hybrid/logs/mmc-meta-audit.log",
    ]
    if c["sla"]:
        out += ["", "# ---- SLA（仅随报告带出，不参与 PASS/RISK/BLOCK 矩阵）",
                "export SLA_JSON=%s" % _sh(json.dumps(c["sla"], ensure_ascii=False, sort_keys=True))]
    out += ["", 'export RESULT_DIR="${RESULT_DIR:-$ACCEPT_HERE/results}"']
    return out


ENV_FUNCS = r'''
# ---------- 运行选项（全部可用环境变量覆盖） ----------
export BENCH_ENGINE="${BENCH_ENGINE:-auto}"                       # auto | aiperf | vllm_bench
export HOST_CMD="${HOST_CMD:-ssh -o BatchMode=yes -o ConnectTimeout=5}"
export SSH_USER="${SSH_USER:-}"
export NPU_SMI_CMD="${NPU_SMI_CMD:-npu-smi info}"
export VLLM_BENCH_EXTRA_ARGS="${VLLM_BENCH_EXTRA_ARGS:-}"
export AIPERF_EXTRA_ARGS="${AIPERF_EXTRA_ARGS:-}"
export BENCH_RESULT_DIR="${BENCH_RESULT_DIR:-$RESULT_DIR}"   # 容器内可见的结果目录（bundle 目录已挂进容器）
export GUARD_SWAP_OUT_MAX="${GUARD_SWAP_OUT_MAX:-0.05}"
export GUARD_LOAD_BACK_MAX="${GUARD_LOAD_BACK_MAX:-0.10}"
export GUARD_KV_USAGE_MAX="${GUARD_KV_USAGE_MAX:-0.95}"

# ---------- 公共函数 ----------
# 日志一律走 stderr：很多函数的 stdout 会被 "$(...)" 捕获当返回值，混进日志就会破坏判定
accept_log() { printf '[accept %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
accept_die() { accept_log "FAIL: $*"; exit "$1"; }
accept_need() { local n=$1 v=$2; [ -n "$v" ] || accept_die 10 "缺少 $n（在 00_accept_env.sh 或环境变量里设置）"; }

# 内网 endpoint 不能走 http_proxy；统一无代理
accept_curl() { curl --noproxy '*' -s -m 15 "$@"; }

# 在压测环境里执行：设了 BENCH_CONTAINER 就 docker exec，否则原地执行
in_bench_env() {
  if [ -n "${BENCH_CONTAINER:-}" ]; then
    docker exec -i "$BENCH_CONTAINER" bash -c "$(printf '%q ' "$@")"
  else
    "$@"
  fi
}

# 在指定服务器上执行：本机直接跑，其余走 HOST_CMD（默认 ssh）
on_host() {
  local host=$1 target; shift
  target="${SSH_USER:+$SSH_USER@}$host"
  case "$host" in ""|localhost|127.0.0.1) "$@"; return ;; esac
  case " $(hostname 2>/dev/null) $(hostname -I 2>/dev/null) " in
    *" $host "*) "$@" ;;
    *) $HOST_CMD "$target" "$(printf '%q ' "$@")" ;;
  esac
}

# 从 host:port 里取 host / port
ep_host() { local e=$1; echo "${e%:*}"; }
ep_port() { local e=$1; echo "${e##*:}"; }

# 抓 Prometheus 文本到文件。失败时写 not_available 说明行——不写空文件冒充 0
fetch_metrics() {
  local host=$1 port=$2 out=$3 code
  code=$(accept_curl -o "$out" -w '%{http_code}' "http://$host:$port/metrics" 2>/dev/null) || code="curl_error"
  if [ "$code" != "200" ] || [ ! -s "$out" ]; then
    printf 'not_available: GET http://%s:%s/metrics http_code=%s\n' "$host" "$port" "$code" > "$out"
    accept_log "metrics 不可达 ${host}:${port} (http_code=$code) → not_available"
    return 1
  fi
  return 0
}

# 取 MemCache MetaService audit 片段：优先 docker exec 进 meta 容器，否则在 meta 主机上直接 tail
fetch_audit() {
  local out=$1
  local meta_host="${META_HOST:-127.0.0.1}"
  if [ -n "$META_CONTAINER" ]; then
    on_host "$meta_host" docker exec "$META_CONTAINER" tail -n 4000 "$AUDIT_LOG_PATH" > "$out" 2>/dev/null || true
  else
    on_host "$meta_host" tail -n 4000 "$AUDIT_LOG_PATH" > "$out" 2>/dev/null || true
  fi
  grep -q 'Metrics summary' "$out" 2>/dev/null || printf 'not_available: audit log unreadable on %s\n' "$meta_host" > "$out"
}

# 采集所有引擎端点的 metrics：metrics_<phase>_P_<host>_<port>.log / _D_
capture_engine_metrics() {
  local phase=$1 dir=$2 e
  for e in $P_ENDPOINTS; do fetch_metrics "$(ep_host "$e")" "$(ep_port "$e")" "$dir/metrics_${phase}_P_$(ep_host "$e")_$(ep_port "$e").log" || true; done
  for e in $D_ENDPOINTS; do fetch_metrics "$(ep_host "$e")" "$(ep_port "$e")" "$dir/metrics_${phase}_D_$(ep_host "$e")_$(ep_port "$e").log" || true; done
}

# 采集池侧快照：Mooncake master 的 metrics 与 MemCache MetaService 的 metrics / audit
capture_pool_metrics() {
  local phase=$1 dir=$2 e
  for e in $MASTER_METRICS; do fetch_metrics "$(ep_host "$e")" "$(ep_port "$e")" "$dir/metrics_${phase}_master_$(ep_host "$e").log" || true; done
  if [ -n "$META_METRICS_PORT" ]; then fetch_metrics "$META_HOST" "$META_METRICS_PORT" "$dir/metrics_${phase}_master_${META_HOST}.log" || true; fi
  if [ "$ACCEPT_BACKEND" = memcache ]; then fetch_audit "$dir/audit_${phase}_pool.log"; fi
}

# 每台服务器的 MemAvailable（守门量）与 npu-smi
capture_host() {
  local phase=$1 dir=$2 h
  for h in $SERVERS; do
    if on_host "$h" grep -E '^(MemAvailable|MemTotal):' /proc/meminfo > "$dir/meminfo_${phase}_${h}.txt" 2>/dev/null && [ -s "$dir/meminfo_${phase}_${h}.txt" ]; then :
    else printf 'not_available: cannot read /proc/meminfo on %s\n' "$h" > "$dir/meminfo_${phase}_${h}.txt"; fi
    on_host "$h" $NPU_SMI_CMD > "$dir/npusmi_${phase}_${h}.txt" 2>/dev/null || printf 'not_available: npu-smi failed on %s\n' "$h" > "$dir/npusmi_${phase}_${h}.txt"
  done
}

# 按名字对 Prometheus 文本求和 / 取最大（忽略标签）；没有该指标 → not_available
metric_sum() {
  local f=$1; shift
  [ -s "$f" ] || { echo not_available; return 1; }
  awk -v names="$*" 'BEGIN { n = split(names, a, " "); for (i = 1; i <= n; i++) want[a[i]] = 1 }
    { line = $0; sub(/\{[^}]*\}/, "", line); if (split(line, f, /[ \t]+/) < 2) next
      if (f[1] in want && f[2] ~ /^-?[0-9]/) { s += f[2]; found = 1 } }
    # 整数按整数输出（否则 awk 会打印 8.58e+11 这类科学计数法，与期望字节做相等比较必然不等）
    END { if (!found) print "not_available"; else if (s == int(s)) printf "%.0f\n", s; else printf "%.10g\n", s }' "$f"
}
metric_max() {
  local f=$1 name=$2
  [ -s "$f" ] || { echo not_available; return 1; }
  awk -v name="$name" '{ line = $0; sub(/\{[^}]*\}/, "", line); if (split(line, f, /[ \t]+/) < 2) next
    if (f[1] == name && f[2] ~ /^-?[0-9]/) { if (!found || f[2] + 0 > m) m = f[2] + 0; found = 1 } }
    END { if (!found) print "not_available"; else if (m == int(m)) printf "%.0f\n", m; else printf "%.10g\n", m }' "$f"
}
metric_count() {
  local f=$1 name=$2 n
  [ -s "$f" ] || { echo not_available; return 1; }
  n=$(grep -c "^$name{" "$f" 2>/dev/null)
  echo "${n:-0}"
}
# audit 一行里 "mount_success=16 ... unmount_success=0"：必须限定前面不是字母/下划线，否则会命中 unmount_success
audit_field() { grep -oE "(^|[^A-Za-z_])$2=[0-9]+" "$1" 2>/dev/null | tail -1 | grep -oE "$2=[0-9]+" | cut -d= -f2; }
# MemCache 3.x 的 audit 是 "dram_used=0B/320GiB"（带单位），旧版是 "dram_used=0/343597383680"；
# 两种都要转成字节再和 EXPECT_TOTAL_BYTES 比较（2026-12-27 .130 实测）。
audit_size_to_bytes() {
  awk -v s="$1" 'BEGIN{
    if (s ~ /KiB$/) {m=1024; x=substr(s,1,length(s)-3)}
    else if (s ~ /MiB$/) {m=1048576; x=substr(s,1,length(s)-3)}
    else if (s ~ /GiB$/) {m=1073741824; x=substr(s,1,length(s)-3)}
    else if (s ~ /TiB$/) {m=1099511627776; x=substr(s,1,length(s)-3)}
    else if (s ~ /B$/) {m=1; x=substr(s,1,length(s)-1)}
    else {m=1; x=s}
    if (x == "" || x+0 != x) {print "not_available"; exit}
    printf "%.0f\n", x*m
  }'
}
audit_pair() { grep -oE "(^|[^A-Za-z_])$2=[0-9.]+[A-Za-z]*/[0-9.]+[A-Za-z]*" "$1" 2>/dev/null | tail -1 | sed 's/.*=//'; }
audit_used() { local p; p=$(audit_pair "$1" "$2"); [ -n "$p" ] || { echo not_available; return 1; }; audit_size_to_bytes "${p%%/*}"; }
audit_total() { local p; p=$(audit_pair "$1" "$2"); [ -n "$p" ] || { echo not_available; return 1; }; audit_size_to_bytes "${p##*/}"; }

# 错误码哨兵 -800 / -707 / -12 / -3004：关键字在前（ret=-800、code: -12、register failed -3004）
# 或码在后接 fail/error/timeout（-800 TRANSFER_FAIL）都算；-12 只认"关键字在前"，避免把普通的 -12 当哨兵。
sentinel_code_count() {   # <文件> <错误码>  → 命中行数（一行只计一次，与 Python 侧 scan_sentinels 一致）
  local f=$1 code=$2 before after
  before="(^|[^0-9.])(ret|rc|errno|err(or)?[ _]?code|code|result|error|err|fail(ed|ure)?)[^0-9]{0,16}-$code([^0-9.]|$)"
  after="(^|[^0-9.])-$code([^0-9.]|$)[^0-9]{0,24}(fail|error|timeout)"
  if [ "$code" = "12" ]; then
    grep -iEc "$before" "$f" 2>/dev/null || true
  else
    grep -iEc "$before|$after" "$f" 2>/dev/null || true
  fi
}
scan_sentinels() {        # <文件>... → 四个错误码的命中行数合计
  local f total=0 n code
  for f in "$@"; do
    [ -s "$f" ] || continue
    n=0
    for code in 800 707 12 3004; do n=$(( n + $(sentinel_code_count "$f" "$code") )); done
    if [ "$n" -gt 0 ]; then accept_log "错误码哨兵命中 $n 行: $f"; grep -iE -- '-(800|707|12|3004)([^0-9.]|$)' "$f" | head -3 >&2; fi
    total=$(( total + n ))
  done
  echo "$total"
}

# bench 引擎双保险：有 aiperf 且所需参数都认识 → aiperf；否则 vllm bench serve prefix_repetition
AIPERF_FLAGS="--model --url --endpoint-type --concurrency --num-requests --prompt-input-tokens-mean --output-tokens-mean --prompt-prefix-pool-size --prompt-prefix-length --random-seed --stream --tokenizer --artifact-dir"
aiperf_flags_ok() {
  local help f
  help=$(in_bench_env aiperf profile --help 2>&1) || return 1
  for f in $AIPERF_FLAGS; do printf '%s\n' "$help" | grep -q -- "$f" || return 1; done
}
bench_engine() {
  case "$BENCH_ENGINE" in
    aiperf)
      in_bench_env command -v aiperf >/dev/null 2>&1 || accept_die 10 "BENCH_ENGINE=aiperf，但压测环境里找不到 aiperf"
      echo aiperf ;;
    vllm_bench) echo vllm_bench ;;
    auto)
      if in_bench_env command -v aiperf >/dev/null 2>&1 && aiperf_flags_ok; then echo aiperf; else echo vllm_bench; fi ;;
    *) accept_die 10 "BENCH_ENGINE 只能是 auto / aiperf / vllm_bench" ;;
  esac
}

# 跑一次压测：run_bench_once <日志> <请求数> <并发> <种子> <结果目录>
run_bench_once() {
  local log=$1 n=$2 cc=$3 seed=$4 outdir=${5:-$(dirname "$log")} engine rc in_outdir pp
  # --result-dir / --artifact-dir 是给压测进程看的：在容器里跑时必须是容器内路径
  in_outdir="${BENCH_RESULT_DIR:-$outdir}"
  # prefix_repetition 要求 num-prompts >= num-prefixes（否则数据集为空、bench rc=1）。
  # 同时保证每个前缀至少复用 2 次，命中率才有意义；warmup/W2 的 10/40 请求不会撞 100 前缀。
  pp=$(( n / 2 ))
  [ "$pp" -gt "$NUM_PREFIXES" ] && pp="$NUM_PREFIXES"
  [ "$pp" -lt 1 ] && pp=1
  engine=$(bench_engine)
  accept_log "bench engine=$engine prompts=$n concurrency=$cc seed=$seed"
  if [ "$engine" = aiperf ]; then
    in_bench_env aiperf profile --model "$MODEL_NAME" --url "http://$BENCH_HOST:$BENCH_PORT" --endpoint-type chat \
      --concurrency "$cc" --num-requests "$n" \
      --prompt-input-tokens-mean "$(( PREFIX_LEN + SUFFIX_LEN ))" --output-tokens-mean "$OUTPUT_LEN" \
      --prompt-prefix-pool-size "$pp" --prompt-prefix-length "$PREFIX_LEN" \
      --random-seed "$seed" --stream --tokenizer "$TOKENIZER" \
      --artifact-dir "$in_outdir/aiperf" $AIPERF_EXTRA_ARGS > "$log" 2>&1
    rc=$?
    # 把汇总 JSON 带出来，judge_offline 用 parsers.parse_aiperf_summary 解析
    find "$outdir/aiperf" -maxdepth 2 -name 'profile_export_aiperf*.json' \
      -exec cp {} "${log%.log}_aiperf.json" \; 2>/dev/null || true
  else
    in_bench_env vllm bench serve --backend openai-chat --host "$BENCH_HOST" --port "$BENCH_PORT" \
      --endpoint "$BENCH_ENDPOINT" --model "$MODEL_NAME" --served-model-name "$MODEL_NAME" --tokenizer "$TOKENIZER" \
      --dataset-name prefix_repetition --seed "$seed" --num-prompts "$n" \
      --prefix-repetition-num-prefixes "$pp" --prefix-repetition-prefix-len "$PREFIX_LEN" \
      --prefix-repetition-suffix-len "$SUFFIX_LEN" --prefix-repetition-output-len "$OUTPUT_LEN" \
      --max-concurrency "$cc" --ignore-eos --temperature 0.01 \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 90,99 \
      --save-result --result-dir "$in_outdir" --result-filename "${log##*/}" \
      $VLLM_BENCH_EXTRA_ARGS > "$log" 2>&1
    rc=$?
  fi
  accept_log "bench 结束 rc=$rc（$(basename "$log")）"
  return $rc
}

# 从 bench 日志取一个数值字段
bench_field() { grep -E "^$2:" "$1" 2>/dev/null | tail -1 | awk '{ print $NF }'; }
'''

ENV_HEAD = """#!/usr/bin/env bash
# 00_accept_env.sh — 由 kv_navigator.acceptance.render 生成（集群：{{CLUSTER}}）。
# 变量可用环境变量覆盖；函数供 run_*.sh / 99_collect.sh 共用。不要手工改写业务判断。
set -o pipefail
export ACCEPT_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 与部署包同目录时跟随 00_vars.sh：现场只改 NODE_IPS，验收的 P0_IP / ROUTER_PORT 一起生效
if [ -f "$ACCEPT_HERE/../02_deploy/00_vars.sh" ]; then
  . "$ACCEPT_HERE/../02_deploy/00_vars.sh"
fi
"""

RUN_WARMUP_GATE = r'''#!/usr/bin/env bash
# run_warmup_gate.sh — W0 静态自检 → 挂载触发 + warmup → W1 挂载门禁（FAIL 即停）→ W2 写入与命中
# 规则：本脚本返回 0 才允许跑 run_staged.sh / run_stability.sh；非 0 一律停。
# 退出码：10 W0 不过 / 11 W1 门禁 FAIL / 12 W2 没有写入
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=00_accept_env.sh
. "$HERE/00_accept_env.sh"
OUT="$RESULT_DIR/pool"
mkdir -p "$OUT"

# ---------------- W0 静态自检 ----------------
W0_FAIL=()
accept_need MODEL_NAME "$MODEL_NAME"
accept_need TOKENIZER "$TOKENIZER"
if [ -n "$BENCH_CONTAINER" ] && [ -z "$BENCH_RESULT_DIR" ]; then
  W0_FAIL+=("设了 BENCH_CONTAINER 就必须设 BENCH_RESULT_DIR（容器内可见的结果目录，与宿主机 RESULT_DIR 是同一挂载）")
fi
if [ "$ACCEPT_BACKEND" = memcache ] && [ -z "$META_METRICS_PORT" ] && [ -z "$META_CONTAINER" ] && [ -z "$META_HOST" ]; then
  W0_FAIL+=("MemCache 需要 pool.meta（host / metrics_port）或 META_CONTAINER，否则读不到 audit")
fi
[ "$MAX_CONCURRENCY" -ge 1 ] 2>/dev/null || W0_FAIL+=("MAX_CONCURRENCY 必须是正整数")
[ "$EXPECT_TOTAL_BYTES" -gt 0 ] 2>/dev/null || W0_FAIL+=("EXPECT_TOTAL_BYTES 必须是正整数")
[ "$PREFIX_LEN" -ge 1 ] 2>/dev/null || W0_FAIL+=("PREFIX_LEN 必须是正整数")
# 资源利用前置门：并发必须覆盖所有 P、D 实例，否则多出的实例永远不会被调度
N_P=$(echo $P_ENDPOINTS | wc -w); N_D=$(echo $D_ENDPOINTS | wc -w)
if [ "$MAX_CONCURRENCY" -lt "$N_P" ] || [ "$MAX_CONCURRENCY" -lt "$N_D" ]; then
  W0_FAIL+=("MAX_CONCURRENCY=$MAX_CONCURRENCY 小于 P=$N_P 或 D=$N_D 实例数")
fi
ENGINE=$(bench_engine)
if [ "$ENGINE" = vllm_bench ]; then
  in_bench_env vllm bench serve --help >/dev/null 2>&1 || W0_FAIL+=("压测环境里没有 vllm bench serve")
else
  accept_log "aiperf 可用，使用 aiperf（回退开关：BENCH_ENGINE=vllm_bench）"
fi
code=""
for i in 1 2 3 4 5; do
  code=$(accept_curl -o /dev/null -w '%{http_code}' "http://$BENCH_HOST:$BENCH_PORT$BENCH_HEALTH_PATH" 2>/dev/null) || code=""
  [ "$code" = "200" ] && break
  sleep 2
done
[ "$code" = "200" ] || W0_FAIL+=("压测入口 http://$BENCH_HOST:$BENCH_PORT$BENCH_HEALTH_PATH 不可用 (http_code=${code:-none})")
if [ "${#W0_FAIL[@]}" -gt 0 ]; then
  printf '{"stage":"W0","pass":false,"engine":"%s","checks":[%s]}\n' "$ENGINE" \
    "$(printf '"%s",' "${W0_FAIL[@]}" | sed 's/,$//')" > "$RESULT_DIR/W0_static.json"
  accept_die 10 "W0 静态自检不过：${W0_FAIL[*]}"
fi
printf '{"stage":"W0","pass":true,"engine":"%s","checks":["vars","health","cc_covers_instances"]}\n' "$ENGINE" > "$RESULT_DIR/W0_static.json"
accept_log "W0 PASS (engine=$ENGINE P=$N_P D=$N_D)"

# ---------------- 挂载触发 + warmup ----------------
# 池是懒初始化的：health=200、mount=0 是正常冷态。先用短前缀 fan-out 让每个引擎都碰到池，再 warmup。
FANOUT_CC=$(( 2 * (N_P + N_D) ))
[ "$FANOUT_CC" -lt 1 ] && FANOUT_CC=1
if [ "$ENGINE" = vllm_bench ]; then
  in_bench_env vllm bench serve --backend openai-chat --host "$BENCH_HOST" --port "$BENCH_PORT" \
    --endpoint "$BENCH_ENDPOINT" --model "$MODEL_NAME" --served-model-name "$MODEL_NAME" --tokenizer "$TOKENIZER" \
    --dataset-name prefix_repetition --seed 136030 --num-prompts "$FANOUT_CC" \
    --prefix-repetition-num-prefixes "$FANOUT_CC" --prefix-repetition-prefix-len 8192 \
    --prefix-repetition-suffix-len 128 --prefix-repetition-output-len 64 \
    --max-concurrency "$FANOUT_CC" --ignore-eos --temperature 0.01 --percentile-metrics ttft \
    > "$OUT/fanout_pool.log" 2>&1 || true
fi
run_bench_once "$OUT/warmup_pool.log" "$WARMUP_PROMPTS" "$FANOUT_CC" "$SEED_WARMUP" "$OUT"
if [ "$ENGINE" = vllm_bench ]; then
  W_OK=$(bench_field "$OUT/warmup_pool.log" 'Successful requests')
  W_FAIL=$(bench_field "$OUT/warmup_pool.log" 'Failed requests')
  [ "${W_FAIL:-x}" = "0" ] && [ "${W_OK:-0}" -ge 1 ] || accept_die 11 "warmup 失败：Successful=${W_OK:-?} Failed=${W_FAIL:-?}"
else
  # aiperf：有成功请求即视为 warmup 通过（失败数在离线判定里由汇总 JSON 给出）
  grep -qiE 'error|traceback' "$OUT/warmup_pool.log" && accept_die 11 "warmup (aiperf) 日志里有 error"
fi

# ---------------- W1 挂载门禁（口径同 warmup_gate.sh） ----------------
capture_pool_metrics post "$OUT"
GATE_FAIL=()
for e in $MASTER_METRICS; do
  f="$OUT/metrics_post_master_$(ep_host "$e").log"
  if [ "$ACCEPT_BACKEND" = mooncake ]; then
    TOTAL=$(metric_sum "$f" master_total_capacity_bytes)
    SEGS=$(metric_count "$f" segment_total_capacity_bytes)
    CLIENTS=$(metric_sum "$f" master_active_clients)
    [ "$TOTAL" = "$EXPECT_TOTAL_BYTES" ] || GATE_FAIL+=("master $(ep_host "$e") total_capacity=$TOTAL，期望 $EXPECT_TOTAL_BYTES")
    [ "$SEGS" = "$EXPECT_SEGMENTS" ] || GATE_FAIL+=("master $(ep_host "$e") segments=$SEGS，期望 $EXPECT_SEGMENTS")
  else
    TOTAL=$(metric_sum "$f" memcache_dram_total_bytes dram_total_bytes)
    CLIENTS=$(metric_sum "$f" memcache_active_clients)
  fi
  if [ -n "$EXPECT_ACTIVE_CLIENTS" ]; then
    [ "$CLIENTS" = "$EXPECT_ACTIVE_CLIENTS" ] || GATE_FAIL+=("master $(ep_host "$e") active_clients=$CLIENTS，期望 $EXPECT_ACTIVE_CLIENTS（mooncake=holder 段数；memcache=P/D 卡+Provider）")
  fi
done
if [ "$ACCEPT_BACKEND" = memcache ]; then
  f="$OUT/audit_post_pool.log"
  MS=$(audit_field "$f" mount_success)
  DT=$(audit_total "$f" dram_used)
  [ "${MS:-0}" -ge "$EXPECT_MOUNTS" ] || GATE_FAIL+=("MetaService mount_success=${MS:-not_available}，期望 >= $EXPECT_MOUNTS")
  [ "$DT" = "$EXPECT_TOTAL_BYTES" ] || GATE_FAIL+=("MetaService dram_total=${DT:-not_available}，期望 $EXPECT_TOTAL_BYTES")
fi
if [ "${#GATE_FAIL[@]}" -gt 0 ]; then
  printf '{"stage":"W1","gate_pass":false,"detail":"%s"}\n' "${GATE_FAIL[*]}" > "$RESULT_DIR/W1_gate.json"
  accept_die 11 "W1 挂载门禁 FAIL：${GATE_FAIL[*]}"
fi
printf '{"stage":"W1","gate_pass":true,"detail":"total_capacity=%s"}\n' "$EXPECT_TOTAL_BYTES" > "$RESULT_DIR/W1_gate.json"
accept_log "W1 GATE_PASS (total_capacity=$EXPECT_TOTAL_BYTES)"

# ---------------- W2 写入与命中 ----------------
W2="$OUT/W2"; mkdir -p "$W2"
capture_pool_metrics pre "$W2"
capture_engine_metrics pre "$W2"
run_bench_once "$W2/bench_w2.log" "$W2_PROMPTS" "$MAX_CONCURRENCY" "$SEED_BENCH" "$W2"
capture_engine_metrics post "$W2"
capture_pool_metrics post "$W2"
W2_OK=$(bench_field "$W2/bench_w2.log" 'Successful requests')
W2_FAIL=$(bench_field "$W2/bench_w2.log" 'Failed requests')
if [ "$ENGINE" = vllm_bench ]; then
  [ "${W2_FAIL:-x}" = "0" ] && [ "${W2_OK:-0}" -ge 1 ] || accept_die 12 "W2 bench 失败：Successful=${W2_OK:-?} Failed=${W2_FAIL:-?}"
fi
# 写入证明：Mooncake 看 master allocated；MemCache 看 audit 的 dram_used（配置值不算）
ALLOC_NOW=not_available
for f in "$W2"/metrics_post_master_*.log; do
  [ -e "$f" ] || continue
  v=$(metric_sum "$f" master_allocated_bytes memcache_allocated_bytes)
  [ "$v" = not_available ] || ALLOC_NOW=$(awk -v a="$ALLOC_NOW" -v v="$v" 'BEGIN { print (a == "not_available" ? v : a + v) }')
done
DRAM_NOW=$(audit_used "$W2/audit_post_pool.log" dram_used)
[ -n "$DRAM_NOW" ] && ALLOC_NOW="$DRAM_NOW"
if [ "$ALLOC_NOW" != not_available ] && [ "$ALLOC_NOW" -le 0 ] 2>/dev/null; then
  accept_die 12 "W2 没有写入：池已分配 $ALLOC_NOW 字节"
fi
accept_log "W2 完成：Successful=${W2_OK:-not_available}，池已分配=${ALLOC_NOW} 字节（命中率由 judge_offline 用 P 侧 total 增量法计算）"
accept_log "WARMUP_GATE_DONE"
exit 0
'''

RUN_BENCH = r'''#!/usr/bin/env bash
# run_bench.sh — nopool / pool 同参双跑（W4 稳定性 / W5 nopool 对比共用）
# 用法：TAG=pool   bash run_bench.sh     # 池已挂载、W1 门禁已过
#       TAG=nopool bash run_bench.sh     # 停池并重启 nopool vLLM 之后，参数完全一致再跑一次
# 可选覆盖：CC=... NUM_PROMPTS_OVERRIDE=... SEED=...（nopool / pool 两次都要用同一组值）
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=00_accept_env.sh
. "$HERE/00_accept_env.sh"
TAG="${TAG:-pool}"
case "$TAG" in pool|nopool) ;; *) accept_die 10 "TAG 只能是 pool 或 nopool" ;; esac
OUT="$RESULT_DIR/$TAG"; mkdir -p "$OUT"
CC="${CC:-$MAX_CONCURRENCY}"
N="${NUM_PROMPTS_OVERRIDE:-$NUM_PROMPTS}"
SEED="${SEED:-$SEED_BENCH}"

capture_host pre "$OUT"
capture_engine_metrics pre "$OUT"
capture_pool_metrics pre "$OUT"
run_bench_once "$OUT/bench_${TAG}.log" "$N" "$CC" "$SEED" "$OUT"
rc=$?
capture_engine_metrics post "$OUT"
capture_pool_metrics post "$OUT"
capture_host post "$OUT"
printf '{"P":[%s],"D":[%s],"tag":"%s","cc":%s,"num_prompts":%s,"seed":%s}\n' \
  "$(for e in $P_ENDPOINTS; do printf '"%s",' "$e"; done | sed 's/,$//')" \
  "$(for e in $D_ENDPOINTS; do printf '"%s",' "$e"; done | sed 's/,$//')" \
  "$TAG" "$CC" "$N" "$SEED" > "$RESULT_DIR/endpoints.json"
echo "$rc" > "$OUT/stage.exit"
SENT=$(scan_sentinels "$OUT/bench_${TAG}.log")
[ "$SENT" -eq 0 ] || accept_die 13 "bench 日志出现错误码哨兵（$SENT 行）"
accept_log "BENCH_DONE tag=$TAG rc=$rc"
exit $rc
'''

RUN_STAGED = r'''#!/usr/bin/env bash
# run_staged.sh — W3 分级加压：目标并发的 25% → 50% → 100%，每级之后查守门量，异常即停、不升级。
# 退出码：13 守门量异常（已停）；0 全部级别通过。换出比 / 回捞比由 judge_offline 用各级 pre/post 快照计算。
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=00_accept_env.sh
. "$HERE/00_accept_env.sh"
[ -f "$RESULT_DIR/W1_gate.json" ] && grep -q '"gate_pass":true' "$RESULT_DIR/W1_gate.json" \
  || accept_die 11 "W1 挂载门禁没有通过记录：先跑 run_warmup_gate.sh"
OUT="$RESULT_DIR/pool/W3"; mkdir -p "$OUT"
rm -f "$OUT/STOPPED"
i=0
for pct in $STAGE_LEVELS; do
  i=$(( i + 1 ))
  prompts=$(echo "$STAGE_PROMPTS" | awk -v i="$i" '{ print $i }')
  cc=$(( (MAX_CONCURRENCY * pct + 99) / 100 ))
  [ "$cc" -ge 1 ] || cc=1
  L="$OUT/level_$pct"; mkdir -p "$L"
  accept_log "W3 level $pct%: concurrency=$cc prompts=$prompts"
  capture_engine_metrics pre "$L"
  capture_pool_metrics pre "$L"
  capture_host pre "$L"
  run_bench_once "$L/bench_level_$pct.log" "$prompts" "$cc" "$(( SEED_BENCH + pct ))" "$L" || true
  capture_engine_metrics post "$L"
  capture_pool_metrics post "$L"
  capture_host post "$L"

  FAILED=$(bench_field "$L/bench_level_$pct.log" 'Failed requests')
  PRE_P=0; PRE_D=0; PREEMPT=not_available
  for f in "$L"/metrics_pre_P_*.log "$L"/metrics_pre_D_*.log; do
    [ -e "$f" ] || continue
    post_f="${f/\/metrics_pre_/\/metrics_post_}"
    a=$(metric_sum "$f" vllm:num_preemptions_total); b=$(metric_sum "$post_f" vllm:num_preemptions_total)
    if [ "$a" != not_available ] && [ "$b" != not_available ]; then
      d=$(awk -v a="$a" -v b="$b" 'BEGIN { print b - a }')
      PREEMPT=$(awk -v p="$PREEMPT" -v d="$d" 'BEGIN { print (p == "not_available" ? d : p + d) }')
    fi
  done
  KV_P=not_available
  for f in "$L"/metrics_post_P_*.log; do
    [ -e "$f" ] || continue
    v=$(metric_max "$f" vllm:kv_cache_usage_perc)
    KV_P=$(awk -v k="$KV_P" -v v="$v" 'BEGIN { if (v == "not_available") print k; else if (k == "not_available" || v + 0 > k + 0) print v; else print k }')
  done
  MEM_LINES=""; MEM_BAD=0
  for f in "$L"/meminfo_post_*.txt; do
    [ -e "$f" ] || continue
    srv=${f##*/meminfo_post_}; srv=${srv%.txt}
    avail=$(awk '/^MemAvailable:/ { print $2 * 1024 }' "$f")
    if [ -n "$avail" ] && [ "$avail" -gt 0 ]; then
      MEM_LINES="$MEM_LINES
mem_available $srv $avail"
    else
      MEM_BAD=$(( MEM_BAD + 1 ))
      MEM_LINES="$MEM_LINES
mem_available $srv not_available"
    fi
  done
  CLIENTS=not_available
  for f in "$L"/metrics_post_master_*.log; do
    [ -e "$f" ] || continue
    c=$(metric_sum "$f" master_active_clients memcache_active_clients)
    [ "$c" = not_available ] || CLIENTS=$(awk -v c="$CLIENTS" -v n="$c" 'BEGIN { print (c == "not_available" ? n : c + n) }')
  done
  if [ "$CLIENTS" = not_available ]; then CLIENTS=$(audit_field "$L/audit_post_pool.log" mount_success); fi
  CLIENTS=${CLIENTS:-not_available}
  SENT=$(scan_sentinels "$L/bench_level_$pct.log")
  SENT_LINES=""
  for code in 800 707 12 3004; do
    SENT_LINES="$SENT_LINES
sentinel_count $code $(sentinel_code_count "$L/bench_level_$pct.log" "$code")"
  done

  {
    echo "label level_$pct"
    echo "failed ${FAILED:-not_available}"
    echo "num_preemptions $PREEMPT"
    echo "kv_cache_usage_perc $KV_P"
    echo "$MEM_LINES"
    echo "active_clients $CLIENTS"
    echo "expected_clients ${EXPECT_ACTIVE_CLIENTS:-not_available}"
    echo "$SENT_LINES"
  } > "$L/guard_metrics.txt"

  BAD=()
  [ "${FAILED:-not_available}" = "0" ] || BAD+=("Failed=${FAILED:-not_available}")
  [ "$PREEMPT" = "0" ] || BAD+=("num_preemptions=$PREEMPT")
  if [ "$KV_P" != not_available ]; then
    awk -v v="$KV_P" -v m="$GUARD_KV_USAGE_MAX" 'BEGIN { exit !(v < m) }' || BAD+=("P 侧 kv_cache_usage_perc=$KV_P")
  fi
  [ "$MEM_BAD" -eq 0 ] || BAD+=("$MEM_BAD 台服务器 MemAvailable 不可用或为 0")
  if [ -n "$EXPECT_ACTIVE_CLIENTS" ] && [ "$CLIENTS" != not_available ] && [ "$CLIENTS" != "$EXPECT_ACTIVE_CLIENTS" ]; then
    BAD+=("active_clients=$CLIENTS，期望 $EXPECT_ACTIVE_CLIENTS")
  fi
  [ "$SENT" -eq 0 ] || BAD+=("错误码哨兵 $SENT 行")
  if [ "${#BAD[@]}" -gt 0 ]; then
    printf 'level_%s: %s\n' "$pct" "${BAD[*]}" > "$OUT/STOPPED"
    accept_die 13 "W3 level $pct% 守门量异常，停止升级：${BAD[*]}"
  fi
  accept_log "W3 level $pct% 守门量通过"
done
accept_log "STAGED_DONE"
exit 0
'''

RUN_STABILITY = r'''#!/usr/bin/env bash
# run_stability.sh — W4 稳定性：NUM_PROMPTS 条（默认 500）请求，Failed 必须为 0。
# 本质是 run_bench.sh 的 TAG=pool 运行 + 离线 Failed=0 检查；退出码 14 = 有失败请求。
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=00_accept_env.sh
. "$HERE/00_accept_env.sh"
TAG=pool bash "$HERE/run_bench.sh" || accept_die 14 "run_bench.sh (TAG=pool) 返回非 0"
LOG="$RESULT_DIR/pool/bench_pool.log"
FAILED=$(bench_field "$LOG" 'Failed requests')
OK=$(bench_field "$LOG" 'Successful requests')
if [ "$FAILED" = "0" ] && [ "${OK:-0}" -ge 1 ]; then
  accept_log "W4 PASS：Successful=$OK Failed=0"
  exit 0
fi
if [ -f "${LOG%.log}_aiperf.json" ] && [ "$FAILED" = not_available ]; then
  accept_log "W4 使用 aiperf 汇总，Failed 由 judge_offline 判定"
  exit 0
fi
accept_die 14 "W4 FAIL：Successful=${OK:-not_available} Failed=${FAILED:-not_available}"
'''

COLLECT = r'''#!/usr/bin/env bash
# 99_collect.sh — 把 results/ 打成 tar.gz，附 manifest.json（文件清单 + 每个文件的 sha256）与总包 sha256。
# 回传这个 tar.gz 到 PC，运行：python judge_offline.py <tar.gz>
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=00_accept_env.sh
. "$HERE/00_accept_env.sh"
[ -d "$RESULT_DIR" ] || accept_die 10 "没有 $RESULT_DIR：先跑 run_warmup_gate.sh"
TS="$(date +%Y%m%d_%H%M%S)"
NAME="accept_${ACCEPT_CLUSTER}_${TS}"
WORK="$(mktemp -d)"
# 人工同参表（可选）：放在 03_acceptance/ 或 results/ 都收进包，judge_offline 用 results/ 同级查找
[ -f "$HERE/nopool_equiv.json" ] && cp "$HERE/nopool_equiv.json" "$RESULT_DIR/nopool_equiv.json"
cp -r "$RESULT_DIR" "$WORK/results"
cp "$HERE/expect.json" "$WORK/expect.json" 2>/dev/null || true
{
  echo '{'
  echo '  "cluster": "'"$ACCEPT_CLUSTER"'",'
  echo '  "backend": "'"$ACCEPT_BACKEND"'",'
  echo '  "created_at": "'"$(date +%Y-%m-%dT%H:%M:%S)"'",'
  echo '  "files": ['
  ( cd "$WORK" && find results -type f | LC_ALL=C sort | while read -r f; do
      printf '    {"path": "%s", "size": %s, "sha256": "%s"},\n' "$f" "$(wc -c < "$f" | tr -d ' ')" "$(sha256sum "$f" | cut -d' ' -f1)"
    done ) | sed '$ s/,$//'
  echo '  ]'
echo '}'
} > "$WORK/manifest.json"
( cd "$WORK" && tar czf "$HERE/$NAME.tar.gz" results manifest.json $( [ -f expect.json ] && echo expect.json ) )
sha256sum "$HERE/$NAME.tar.gz" | cut -d' ' -f1 > "$HERE/$NAME.tar.gz.sha256"
rm -rf "$WORK"
accept_log "已生成 $HERE/$NAME.tar.gz（sha256 见同名 .sha256）"
'''

JUDGE_OFFLINE = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""judge_offline.py — PC 侧离线判定：解包 → sanity → judge → report.json + report.md。

用法：
    python judge_offline.py <accept_*.tar.gz | results目录> [--out 输出目录]

只用 Python 标准库。判定内核是 ``_acceptance_kernel/``（parsers / sanity / judge 的原样拷贝）。
退出码：0 = PASS；1 = RISK 或 BLOCK；2 = 没有可判定的结果。
"""
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _acceptance_kernel import judge as judge_mod  # noqa: E402
from _acceptance_kernel import parsers as P  # noqa: E402
from _acceptance_kernel import sanity  # noqa: E402

EXIT = {"PASS": 0, "RISK": 1, "BLOCK": 1}


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def safe_extract(tar_path: Path, dest: Path) -> None:
    """只解普通文件，拒绝绝对路径与 ../（回传包可能经过不可信中转）。"""
    with tarfile.open(str(tar_path), "r:*") as tf:
        for member in tf.getmembers():
            name = member.name.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/"):
                continue
            if not (member.isfile() or member.isdir()):
                continue
            try:
                tf.extract(member, str(dest), filter="data")   # Python ≥ 3.12：只还原普通文件的安全权限
            except TypeError:                                   # 老版本没有 filter 参数，上面已逐个校验过路径
                tf.extract(member, str(dest))


def verify_manifest(root: Path) -> dict:
    """按 manifest.json 复核每个文件的 sha256；返回 {"checked", "mismatch": [...], "manifest": bool}。"""
    manifest = read_json(root / "manifest.json")
    out = {"checked": 0, "mismatch": [], "manifest": manifest is not None}
    if not manifest:
        return out
    for entry in manifest.get("files") or []:
        f = root / entry.get("path", "")
        if not f.is_file():
            out["mismatch"].append({"path": entry.get("path"), "why": "missing"})
            continue
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        out["checked"] += 1
        if h != entry.get("sha256"):
            out["mismatch"].append({"path": entry.get("path"), "why": "sha256"})
    return out


def load_guard_metrics(path: Path) -> dict:
    """run_staged.sh 落的 ``key value`` 文本 → guard 的 metrics dict。"""
    out = {}
    rd = P.read_text(path)
    if not rd["ok"]:
        return {}
    for line in rd["text"].splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, arg = parts[0], parts[1].strip()
        if key == "label":
            out[key] = arg
        elif key == "mem_available":            # mem_available <host> <bytes|not_available>
            host, _, val = arg.partition(" ")
            out.setdefault("mem_available_bytes", {})[host] = P._num(val) if val != P.NA else P.NA
        elif key == "sentinel_count":           # sentinel_count <code> <n>
            code, _, val = arg.partition(" ")
            if P._num(val) is not None:
                out.setdefault("sentinels", {})["-" + code] = int(float(val))
        else:
            # 数值才进 metrics；not_available 等不写 0，直接不放（guard 记为未评估）
            num = P._num(arg)
            if num is not None:
                out[key] = int(num) if float(num).is_integer() else num
    return out


def collect_stages(results: Path, pool_dir: Path) -> dict:
    stages = {}
    w0 = read_json(results / "W0_static.json")
    if w0 is not None:
        stages["W0"] = {"pass": bool(w0.get("pass")), "engine": w0.get("engine")}
    w1 = read_json(results / "W1_gate.json")
    if w1 is not None:
        stages["W1"] = {"gate_pass": bool(w1.get("gate_pass")), "detail": w1.get("detail")}
    levels = []
    for lvl in sorted(pool_dir.glob("W3/level_*")):
        gm_path = lvl / "guard_metrics.txt"
        if not gm_path.is_file():
            continue
        gm = load_guard_metrics(gm_path)
        # 换出比 / 回捞比：用该级 pre/post 的池快照推导
        pre = P.load_pool_snapshot(lvl, "pre")
        post = P.load_pool_snapshot(lvl, "post")
        ratios = P.derive_ratios(pre, post, P._detect_tier(post))
        gm.setdefault("swap_out_ratio", ratios["swap_out_ratio"])
        gm.setdefault("load_back_ratio", ratios["load_back_ratio"])
        levels.append({"label": gm.pop("label", lvl.name), "level": lvl.name, "guard_metrics": gm})
    if levels:
        stages["W3"] = {"levels": levels}
    stopped = pool_dir / "W3" / "STOPPED"
    if stopped.is_file():
        stages["W3"]["stopped"] = P.read_text(stopped)["text"].strip()
    return stages


def render_md(verdict: dict, meta: dict) -> str:
    lv = {"PASS": "PASS", "RISK": "RISK", "BLOCK": "BLOCK", "not_available": "未采集",
          "not_applicable": "不适用"}
    s = verdict.get("summary") or {}
    lines = ["# KV Pool 验收判定报告", "",
             "- 集群：**%s**　后端：**%s**　模式：%s　分层：%s　档位：%s" % (
                 meta.get("cluster"), meta.get("backend"), meta.get("mode"), meta.get("level"),
                 meta.get("tier")),
             "- 数据包：%s" % meta.get("source"),
             "- 总体结论：**%s**（%s）　即停阶段：%s" % (
                 verdict.get("overall"), verdict.get("overall_reason"), verdict.get("stopped_at") or "无"),
             "- 完整性：%s" % meta.get("integrity"),
             "- 命中率：total=%s　conditional=%s（头条只认 total；conditional 单列封顶 RISK）" % (
                 _cell(s.get("hit_rate_total")), _cell(s.get("hit_rate_conditional"))),
             "", "## 判定项", "",
             "| 阶段 | 判定项 | 等级 | 实际 | 期望 | 说明 |", "|---|---|---|---|---|---|"]
    for it in verdict.get("items") or []:
        ev = it.get("evidence") or {}
        note = ev.get("reason") or ""
        if not note and isinstance(ev.get("checks"), list):
            note = "; ".join("%s: %s" % (c.get("check"), c.get("detail")) for c in ev["checks"])
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            it.get("stage"), it.get("id"), lv.get(it.get("level"), it.get("level")),
            _cell(it.get("actual")), _cell(it.get("expected")), _cell(note)))
    missing = verdict.get("missing") or []
    lines += ["", "## 未采集项（not_available）", ""]
    lines.extend(["无。"] if not missing else ["- `%s`：%s" % (m.get("id"), m.get("reason")) for m in missing])
    return "\n".join(lines) + "\n"


def _cell(value) -> str:
    if isinstance(value, float):
        return "%.4g" % value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "-" if value is None else str(value).replace("|", "\\|").replace("\n", " ")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    src = Path(argv[0])
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else None
    work = None
    if src.is_file() and (src.suffix == ".gz" or src.name.endswith(".tar")):
        import tempfile
        work = Path(tempfile.mkdtemp(prefix="kv_navigator_accept_judge_"))
        safe_extract(src, work)
        results = _find_results(work)
        meta_source = str(src)
    else:
        results = _find_results(src)
        meta_source = str(src)
    if results is None:
        print("没有找到 results/（需要 pool/ 与 nopool/ 目录）", file=sys.stderr)
        return 2
    pool_dir = results / "pool"
    # expect.json：回传包根目录（99_collect.sh 打进去）> 本脚本旁边 > 没有期望值（只判不依赖期望的项）
    expect = (read_json(results.parent / "expect.json") or read_json(results / "expect.json")
              or read_json(HERE / "expect.json") or {})
    pool = P.load_case(pool_dir, nopool_dir=results / "nopool", expect=expect)
    stages = collect_stages(results, pool_dir)
    run = {"schema": P.SCHEMA, "case": {"name": "pool", "dir": str(pool_dir)},
           "pool": pool["pool"], "nopool": pool["nopool"], "endpoints": pool["endpoints"],
           "expect": pool["expect"], "stages": stages,
           # nopool_equiv.json（人工同参表）：存在才启用 W5 闸门，旧包没有则走 legacy
           "nopool_equiv": pool.get("nopool_equiv")}
    integrity = verify_manifest(results.parent)
    verdict = judge_mod.judge(run)
    verdict["meta"] = {
        "cluster": expect.get("cluster"), "backend": expect.get("backend"), "mode": expect.get("mode"),
        "level": expect.get("level"), "tier": expect.get("tier"), "source": meta_source,
        "integrity": ("manifest 校验 %d 个文件，不符 %d 个" % (integrity["checked"], len(integrity["mismatch"]))
                      if integrity["manifest"] else "无 manifest.json，未做完整性校验"),
    }
    verdict["sanity_full"] = sanity.check_run(run)
    text_json = json.dumps(verdict, ensure_ascii=False, indent=2, default=str)
    text_md = render_md(verdict, verdict["meta"])
    target = out or (Path.cwd() / "accept_report")
    target.mkdir(parents=True, exist_ok=True)
    for name, text in (("report.json", text_json), ("report.md", text_md)):
        with open(target / name, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print("写出 %s" % (target / name))
    print("overall=%s  stopped_at=%s" % (verdict["overall"], verdict.get("stopped_at")))
    for it in verdict["items"]:
        print("  %-26s %s" % (it["id"], it["level"]))
    return EXIT.get(verdict["overall"], 1)


def _find_results(root: Path):
    for cand in [root] + sorted(root.rglob("results")):
        if (cand / "pool").is_dir():
            return cand
    if (root / "pool").is_dir():
        return root
    return None


if __name__ == "__main__":
    sys.exit(main())
'''


def _write(path: Path, text: str) -> None:
    """UTF-8 无 BOM、LF。脚本要拷到 Linux 跑，CRLF 会让 bash 报 `\\r: command not found`。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _substitute(text: str, mapping: dict) -> str:
    for key, value in mapping.items():
        text = text.replace("{{%s}}" % key, str(value))
    return text


README_TMPL = """# 03 部署后验收（集群：{{CLUSTER}}）

> 本目录由 KV Navigator 生成。判定口径：W0 静态自检 → W1 挂载门禁 → W2 写入与命中 →
> W3 分级加压 → W4 稳定性 → W5 nopool 同参对比；结论 PASS / RISK / BLOCK。
> 缺的数据一律记"未采集"（`not_available`），不会用 0 或均值顶替。

## 一、这个集群的参数（已按 plan 填好，可用环境变量覆盖）

| 项 | 值 |
|---|---|
| 后端 / 模式 / 分层 | {{BACKEND}} / {{MODE}} / {{LEVEL}} 级 |
| 压测入口 | `{{BENCH_HOST}}:{{BENCH_PORT}}{{ENDPOINT}}` |
| 负载 | 前缀 {{PREFIX_LEN}} + 后缀 {{SUFFIX_LEN}}，输出 {{OUTPUT_LEN}}，{{NUM_PREFIXES}} 个前缀 |
| 并发 / 请求数 | 目标并发 {{MAX_CONCURRENCY}}；W4 稳定性 {{NUM_PROMPTS}} 条 |
| 池总容量（门禁期望） | {{TOTAL_GIB}} GiB = {{TOTAL_BYTES}} 字节 |
| 门禁期望 | 段/Provider 数 = {{SEGMENTS}}；挂载数 ≥ {{MOUNTS}}；活动客户端数 = {{CLIENTS}} |
| 分级加压 | 目标并发的 {{LEVELS}}%，每级请求数 {{LEVEL_PROMPTS}} |
| 档位 | {{TIER}}（quick / standard / full 只影响每级请求数，级别都是 25%→50%→100%） |
| 预计耗时 | quick ≈ 1–1.2 h；standard ≈ 1.2–1.6 h；full ≈ 2–2.5 h（含 nopool 对比，随负载长度浮动） |

## 二、执行顺序

```bash
# 0) 可选覆盖：压测在容器里 / tokenizer 路径 / ssh 用户
export BENCH_CONTAINER=<容器名>        # 留空 = 在当前环境直接跑
export BENCH_RESULT_DIR=<容器内结果目录>  # 用了 BENCH_CONTAINER 就必须给：与宿主机 results/ 是同一挂载
export TOKENIZER=/path/to/tokenizer
export SSH_USER=root

# 1) W0 → W2（池已按部署包启动后执行；返回非 0 即停，不要继续）
bash run_warmup_gate.sh

# 2) W3 分级加压（每级后查守门量，异常即停、不升级）
bash run_staged.sh

# 3) W4 稳定性（默认 500 条，Failed 必须 = 0）
bash run_stability.sh

# 4) 停池、按 nopool 配置重启 vLLM，再用完全相同的参数跑基线（W5）
TAG=nopool bash run_bench.sh

# 5) 打包回传
bash 99_collect.sh          # 生成 accept_<集群>_<时间>.tar.gz + .sha256
```

PC 侧判定（只需 Python 3 标准库）：

```bash
python judge_offline.py accept_<集群>_<时间>.tar.gz        # 生成 report.json + report.md
```

## 三、bench 引擎双保险

- 压测环境里有 `aiperf`，且 `aiperf profile --help` 认识本包用到的全部参数 → 用 **aiperf**；
- 否则自动回退 `vllm bench serve --dataset-name prefix_repetition`（池化典配使用的口径）。
- 强制指定：`BENCH_ENGINE=aiperf` 或 `BENCH_ENGINE=vllm_bench`。
- nopool 与 pool 两次跑走同一个函数、同一组参数，只换结果目录。

## 四、判定矩阵

| 指标 | PASS | RISK | BLOCK |
|---|---|---|---|
| TTFT 比值（pool / nopool） | ≤ 0.5 | 0.5 – 0.8 | > 0.8，或没有 nopool 基线 |
| 命中率（P 侧 total 增量法） | ≥ 50% | 10 – 50% | < 10% |
| 容量 util（allocated / total） | > 10% | 1 – 10% | = 0 |
| 稳定性 | 失败 = 0 | 成功率 95 – 99% | < 95% |
| 资源利用 | 并发 ≥ P 实例数 且 ≥ D 实例数 | — | 否则 |

每级加压后的守门量：Failed = 0、抢占数 = 0、换出比 < 5%、回捞比 < 10%、P 侧 `kv_cache_usage_perc` < 0.95、
每台服务器 MemAvailable > 0、活动客户端数按后端口径（mooncake=holder 段数；memcache=P/D 卡+Provider）、日志里没有错误码 -800 / -707 / -12 / -3004。

`run_staged.sh` 在每级结束后**当场**检查其中能在线算的六项（失败数、抢占数、`kv_cache_usage_perc`、
MemAvailable、活动客户端数、错误码），任一不过立即停止、不再升级。换出比和回捞比需要前后两份池快照做差，
由 `judge_offline.py` 用每级的 pre/post 快照计算并计入判定。

口径提醒：

- 命中率头条只算 **P 侧 total**（`Δexternal_hits / Δprefix_cache_queries`），必须用轮次前后 counter 的差值；
  conditional（`Δexternal_hits / Δexternal_queries`，HBM miss 子集）只作辅助，单列封顶 RISK。
  D 侧 ≈100% 是 P→D 传输回显，不是池命中。
- W0 分两行：`W0a` shell 自检（`W0_static.json`）与 `W0b` 输入健全性；缺 W0a 记未采集，不回写成 W0 不过。
- W5 若有 `nopool_equiv.json`：白名单外差异 BLOCK、敏感项不同 RISK、未填写 not_available；无该文件走旧包行为。
- warmup 的数据不进统计。
- 数据可信性三查：指标真采到、有效样本数够、实际平均并发 ≥ 目标并发的 90%；任一不满足，该项记"未采集"。
- 换出比 / 回捞比的取值来源：MemCache 取 MetaService audit 的 `evict`/`flush_blobs` 与 `get_hit_ssd`/`rewarm`；
  Mooncake 取 master 的 `master_evicted_size_bytes` 与 `master_promotion_completed_total`。
  **带 SSD 分层（{{LEVEL}} 级为 3 时）的池，DRAM→SSD 是按设计行为，换出比不评估。**
  这两条口径是工程假设，首次真机验证时请确认。

## 五、文件

| 文件 | 作用 |
|---|---|
| `00_accept_env.sh` | 参数与公共函数（由 plan 生成） |
| `run_warmup_gate.sh` | W0–W2：自检、挂载触发 + warmup、门禁、写入 |
| `run_staged.sh` | W3 分级加压 + 守门量 |
| `run_stability.sh` | W4 稳定性 |
| `run_bench.sh` | nopool / pool 同参双跑 |
| `99_collect.sh` | 打包 + manifest + sha256 |
| `judge_offline.py` | PC 侧判定 |
| `_acceptance_kernel/` | 判定内核（parsers / sanity / judge 的原样拷贝） |
| `expect.json` | 期望值（容量、实例数、并发） |
| `results/` | 运行后生成：bench 日志、metrics、主机快照、阶段回执 |
"""


def render_accept_bundle(ctx: dict, out_dir) -> list:
    """按 ctx 生成验收脚本包；返回生成的文件路径列表（按文件名排序）。"""
    c = normalise_ctx(ctx)
    out = Path(out_dir) / BUNDLE_DIRNAME
    out.mkdir(parents=True, exist_ok=True)

    env = ENV_HEAD.replace("{{CLUSTER}}", c["cluster"]) + "\n".join(_var_lines(c)) + "\n" + ENV_FUNCS
    _write(out / "00_accept_env.sh", env)
    _write(out / "run_warmup_gate.sh", RUN_WARMUP_GATE)
    _write(out / "run_bench.sh", RUN_BENCH)
    _write(out / "run_staged.sh", RUN_STAGED)
    _write(out / "run_stability.sh", RUN_STABILITY)
    _write(out / "99_collect.sh", COLLECT)
    _write(out / "judge_offline.py", JUDGE_OFFLINE)
    kernel = out / "_acceptance_kernel"
    kernel.mkdir(exist_ok=True)
    _write(kernel / "__init__.py",
           "# -*- coding: utf-8 -*-\n\"\"\"判定内核原样拷贝（kv_navigator.acceptance.parsers / sanity / judge），由 render 写入。\"\"\"\n")
    for name in KERNEL_FILES:
        shutil.copyfile(ACCEPT_DIR / name, kernel / name)
    expect = {
        "cluster": c["cluster"], "backend": c["backend"], "mode": c["mode"], "level": c["level"],
        "tier": c["tier"],
        "pool_total_bytes": c["pool_total_bytes"],
        "expected_segments": c["expected_segments"] if c["backend"] == "mooncake" else None,
        "expected_mounts": c["expected_mounts"] if c["backend"] == "memcache" else None,
        "expected_active_clients": c["expected_active_clients"],
        "p_instances": len(c["p_endpoints"]), "d_instances": len(c["d_endpoints"]),
        "target_concurrency": c["max_concurrency"],
        "stability_requests": c["num_prompts"],
    }
    expect = {k: v for k, v in expect.items() if v is not None}
    _write(out / "expect.json", json.dumps(expect, ensure_ascii=False, indent=2) + "\n")
    readme = _substitute(README_TMPL, {
        "CLUSTER": c["cluster"], "BACKEND": c["backend"], "MODE": c["mode"], "LEVEL": c["level"],
        "TIER": c["tier"], "BENCH_HOST": c["bench_host"], "BENCH_PORT": c["bench_port"],
        "ENDPOINT": c["endpoint"], "PREFIX_LEN": c["prefix_len"], "SUFFIX_LEN": c["suffix_len"],
        "OUTPUT_LEN": c["output_len"], "NUM_PREFIXES": c["num_prefixes"],
        "MAX_CONCURRENCY": c["max_concurrency"], "NUM_PROMPTS": c["num_prompts"],
        "TOTAL_GIB": ("%g" % c["pool_total_gib"]), "TOTAL_BYTES": c["pool_total_bytes"],
        "SEGMENTS": c["expected_segments"], "MOUNTS": c["expected_mounts"],
        "CLIENTS": c["expected_active_clients"] if c["expected_active_clients"] is not None else "未提供（ctx.nodes[].npus）",
        "LEVELS": " → ".join(str(x) for x in c["levels"]),
        "LEVEL_PROMPTS": "/".join(str(c["level_prompts"][lv]) for lv in c["levels"]),
    })
    _write(out / "README.md", readme)
    files = sorted(str(p) for p in out.rglob("*") if p.is_file())
    # 生成即自检：所有 .sh 必须过 bash -n（在文件所在目录用相对路径，Windows Git Bash 对绝对路径的 -n 不可靠）
    bad = sh_syntax_check(out)
    if bad:
        raise RuntimeError("生成的 .sh 未通过 bash -n：%s" % bad)
    return files


def sh_syntax_check(directory) -> list:
    """对目录下所有 .sh 跑 ``bash -n``（cwd=目录、相对路径）；返回不通过的文件名列表。"""
    import subprocess
    from ..render.static_gate import _find_bash
    # K2：--noconsole GUI 进程里 subprocess 默认给每个子进程开新 cmd 窗口（狂闪根因之一）
    no_window = 0x08000000 if sys.platform == "win32" else 0
    bash = _find_bash() or "bash"
    directory = Path(directory)
    bad = []
    for sh in sorted(directory.glob("*.sh")):
        proc = subprocess.run([bash, "-n", sh.name], cwd=str(directory),
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              creationflags=no_window)
        if proc.returncode != 0:
            bad.append("%s: %s" % (sh.name, (proc.stderr or "").strip()))
    return bad


def bundle_manifest(files: list) -> dict:
    """文件名 → sha256（给上层 manifest 用）。"""
    return {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
