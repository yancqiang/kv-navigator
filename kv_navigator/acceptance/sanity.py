# -*- coding: utf-8 -*-
"""输入健全性检查与数据可信性三查（kv_navigator.acceptance.sanity）。

* :func:`check_run` — 解析前/解析后的健全性：可读、编码、字段存在、TTFT>0、requests>0、
  hits≤queries、allocated≤total、时间戳递增、样本数下限。不过的项**不写 0、不写均值**，
  由 judge 把受影响的指标记 ``not_available``。
* :func:`credibility` — 数据可信性三查：①指标真采到 ②有效样本数 ≥ 最小值 ③并发打满
  （实际平均并发 ≥ 目标 90%）。任一不满足 → ``ok=False``，该项记 ``not_available``。

每个问题带 ``field``，judge 用 :func:`field_ok` 判断某个字段还能不能用。
"""
from __future__ import annotations

import re

from .parsers import NA

DEFAULT_MIN_SAMPLES = 30
DEFAULT_CC_SATURATION = 0.90


def _issue(level, check, subject, detail, field=None):
    return {"level": level, "check": check, "subject": subject, "detail": detail, "field": field}


def _is_num(v):
    return v is not None and v is not NA and isinstance(v, (int, float))


def _ts_key(ts):
    """``MM-DD HH:MM:SS`` 或 ``YYYY-MM-DD HH:MM:SS`` → 可比较的元组；判不出 → None。"""
    if not isinstance(ts, str):
        return None
    m = re.match(r"(?:(\d{4})-)?(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2}):(\d{2})", ts)
    if not m:
        return None
    return tuple(int(x) for x in m.groups() if x is not None)


# ---------------------------------------------------------------------------
# 单项检查
# ---------------------------------------------------------------------------
def check_bench(bench: dict, label: str = "bench") -> list:
    """bench 结果字段检查，返回问题列表（每条带 ``field``）。"""
    issues = []
    if not bench or bench.get("status") != "ok":
        return [_issue("BLOCK", "bench_available", label,
                       "bench 结果不可用：%s" % ((bench or {}).get("reason") or "not parsed"), "bench")]
    ok = bench["successful_requests"]
    if not _is_num(ok) or ok <= 0:
        issues.append(_issue("BLOCK", "requests_positive", label,
                             "Successful requests=%s，必须 >0" % ok, "successful_requests"))
    failed = bench.get("failed_requests")
    if not _is_num(failed):
        issues.append(_issue("BLOCK", "failed_requests_present", label,
                             "缺少 Failed requests 行，不能当作 0", "failed_requests"))
    ttft = bench.get("mean_ttft_ms")
    if not _is_num(ttft) or ttft <= 0:
        issues.append(_issue("BLOCK", "ttft_positive", label, "Mean TTFT=%s，必须 >0" % ttft, "mean_ttft_ms"))
    dur = bench.get("duration_s")
    if not _is_num(dur) or dur <= 0:
        issues.append(_issue("RISK", "duration_positive", label, "Benchmark duration=%s" % dur, "duration_s"))
    k0, k1 = _ts_key(bench.get("first_log_ts")), _ts_key(bench.get("last_log_ts"))
    if k0 and k1 and k1 < k0:
        issues.append(_issue("BLOCK", "timestamps_increasing", label,
                             "bench 日志时间倒序：%s → %s" % (bench.get("first_log_ts"), bench.get("last_log_ts")),
                             "first_log_ts"))
    return issues


def check_engine_pair(pre: dict, post: dict) -> list:
    """引擎 metrics pre/post：hits≤queries、counter 单调（post≥pre）、端点成对、时间戳递增。"""
    issues = []
    for phase, snap in (("pre", pre), ("post", post)):
        if not snap or snap.get("status") != "ok":
            issues.append(_issue("BLOCK", "engine_metrics_available", "engine_metrics.%s" % phase,
                                 "引擎 metrics 不可用：%s" % ((snap or {}).get("reason") or "missing"),
                                 "external_%s" % phase))
            continue
        for role in ("P", "D", "?"):
            grp = snap.get(role) or {}
            h, q = grp.get("external_hits"), grp.get("external_queries")
            if _is_num(h) and _is_num(q) and h > q:
                issues.append(_issue("BLOCK", "hits_le_queries", "engine_metrics.%s.%s" % (phase, role),
                                     "external hits %s > queries %s" % (h, q), "external_%s" % phase))
    if pre and post and pre.get("status") == "ok" and post.get("status") == "ok":
        for role in ("P", "D"):
            a, b = (pre.get(role) or {}), (post.get(role) or {})
            for key in ("external_hits", "external_queries"):
                if _is_num(a.get(key)) and _is_num(b.get(key)) and b[key] < a[key]:
                    issues.append(_issue("BLOCK", "counter_monotonic", "engine_metrics.%s" % role,
                                         "%s post %s < pre %s（counter 中途重置？）" % (key, b[key], a[key]),
                                         "external_pre_post"))
        for role in ("P", "D", "?"):
            if set(pre.get("endpoints", {}).get(role, [])) != set(post.get("endpoints", {}).get(role, [])):
                issues.append(_issue("RISK", "endpoint_pairs", "engine_metrics.%s" % role,
                                     "pre/post 端点文件不成对：pre=%s post=%s" % (
                                         pre.get("endpoints", {}).get(role), post.get("endpoints", {}).get(role)),
                                     None))
        t0, t1 = pre.get("P", {}).get("last_ts"), post.get("P", {}).get("last_ts")
        if _is_num(t0) and _is_num(t1) and t1 < t0:
            issues.append(_issue("BLOCK", "timestamps_increasing", "engine_metrics",
                                 "pre 时间戳 %s 晚于 post %s" % (t0, t1), "external_pre_post"))
    return issues


def check_pool_pair(pre: dict, post: dict) -> list:
    """池快照：allocated≤total、total>0、时间戳递增。"""
    issues = []
    for phase, snap in (("pre", pre), ("post", post)):
        if not snap:
            continue
        a, t = snap.get("allocated_bytes"), snap.get("total_bytes")
        if _is_num(a) and _is_num(t):
            if t <= 0:
                issues.append(_issue("BLOCK", "pool_total_positive", "pool_metrics.%s" % phase,
                                     "池总容量 %s 必须 >0" % t, "total_bytes"))
            elif a > t:
                issues.append(_issue("BLOCK", "allocated_le_total", "pool_metrics.%s" % phase,
                                     "allocated %s > total %s" % (a, t), "allocated_bytes"))
    if pre and post:
        k0, k1 = _ts_key(pre.get("ts")), _ts_key(post.get("ts"))
        if k0 and k1 and k1 < k0:
            issues.append(_issue("BLOCK", "timestamps_increasing", "pool_metrics",
                                 "audit pre %s 晚于 post %s" % (pre.get("ts"), post.get("ts")), "pool_pre_post"))
    return issues


def check_encoding(run: dict) -> list:
    """编码纪律：回传文件必须是 UTF-8 系（UTF-16/GB18030 能读，但标 RISK 提醒统一）。"""
    issues = []
    pool = run.get("pool") or {}
    for key in ("bench", "warmup"):
        enc = (pool.get(key) or {}).get("encoding")
        if enc and enc not in ("utf-8", "utf-8-sig"):
            issues.append(_issue("RISK", "encoding", "pool.%s" % key, "编码为 %s（建议统一 UTF-8 无 BOM）" % enc, None))
    return issues


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def check_run(run: dict) -> dict:
    """对一个 ``run``（见 ``parsers.load_case``）做全部健全性检查。

    返回 ``{"ok", "errors", "warnings", "checks"}``；``ok`` 表示没有 BLOCK 级问题。
    """
    pool = run.get("pool") or {}
    nopool = run.get("nopool") or {}
    em = pool.get("engine_metrics") or {}
    pm = pool.get("pool_metrics") or {}
    checks = []
    checks += check_bench(pool.get("bench"), "pool.bench")
    warm = pool.get("warmup")
    if warm and warm.get("status") == "ok":
        checks += check_bench(warm, "pool.warmup")
    elif warm:
        checks.append(_issue("RISK", "warmup_available", "pool.warmup",
                             "warmup 日志不可用：%s" % (warm.get("reason") or "missing"), None))
    checks += check_engine_pair(em.get("pre"), em.get("post"))
    checks += check_pool_pair(pm.get("pre"), pm.get("post"))
    nb = nopool.get("bench")
    if nopool.get("dir") and nb:
        checks += check_bench(nb, "nopool.bench")
    checks += check_encoding(run)
    errors = [c for c in checks if c["level"] == "BLOCK"]
    warnings = [c for c in checks if c["level"] == "RISK"]
    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}


def field_ok(issues: list, field: str) -> bool:
    """给定字段是否没有 BLOCK 级问题（``field=None`` 的问题不绑定字段，不在此拦）。"""
    return not any(i.get("field") == field for i in issues)


def block_fields(issues: list) -> set:
    return {i.get("field") for i in issues if i.get("field")}


# ---------------------------------------------------------------------------
# 数据可信性三查
# ---------------------------------------------------------------------------
def avg_concurrency(bench: dict):
    """实际平均并发。AISBench 直接给 ``cc``；vllm bench 用 Little 定律估算：
    ``successful × mean_e2el / duration``。缺字段 → ``not_available``。
    """
    if not bench:
        return NA
    cc = bench.get("avg_concurrency")
    if _is_num(cc):
        return cc
    n, e2el, dur = bench.get("successful_requests"), bench.get("mean_e2el_ms"), bench.get("duration_s")
    if _is_num(n) and _is_num(e2el) and _is_num(dur) and dur > 0:
        return n * (e2el / 1000.0) / dur
    return NA


def credibility(bench: dict, target_cc=None, min_samples: int = DEFAULT_MIN_SAMPLES) -> dict:
    """数据可信性三查。返回 ``{"ok", "checks": [{id, ok, actual, expected}], "reasons"}``。"""
    checks = []
    # ① 指标真采到
    collected = bool(bench) and bench.get("status") == "ok" and _is_num(bench.get("mean_ttft_ms"))
    checks.append({"id": "collected", "ok": collected,
                   "actual": (bench or {}).get("mean_ttft_ms", NA) if bench else NA,
                   "expected": "mean_ttft_ms 采到且为数值"})
    # ② 有效样本数
    n = (bench or {}).get("successful_requests")
    n_ok = _is_num(n) and n >= min_samples
    checks.append({"id": "min_samples", "ok": n_ok, "actual": n if n is not None else NA,
                   "expected": ">= %d" % min_samples})
    # ③ 并发打满（目标并发 ≤1 或未给目标时不适用）
    target = target_cc if target_cc is not None else (bench or {}).get("max_concurrency")
    if _is_num(target) and target > 1:
        actual = avg_concurrency(bench)
        sat_ok = _is_num(actual) and actual >= DEFAULT_CC_SATURATION * target
        checks.append({"id": "concurrency_saturated", "ok": sat_ok, "actual": actual,
                       "expected": ">= %s × %s" % (DEFAULT_CC_SATURATION, target)})
    else:
        checks.append({"id": "concurrency_saturated", "ok": True, "actual": NA,
                       "expected": "not_applicable (target concurrency <= 1 or unknown)"})
    reasons = ["%s: actual=%s expected=%s" % (c["id"], c["actual"], c["expected"])
               for c in checks if not c["ok"]]
    return {"ok": not reasons, "checks": checks, "reasons": reasons}
