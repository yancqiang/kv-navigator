# -*- coding: utf-8 -*-
"""判定器与守门量（kv_navigator.acceptance.judge）。

判定矩阵（PASS / RISK / BLOCK），任一缺失数据记 ``not_available``，不写 0、不写均值：

===============  =====================  =====================  =========================
指标            PASS                   RISK                   BLOCK
===============  =====================  =====================  =========================
TTFT 比值       pool/nopool ≤ 0.5      0.5 – 0.8              > 0.8 或无基线
命中率          ≥ 50%                  10 – 50%               < 10%
容量 util       > 10%                  1 – 10%                = 0
稳定性          失败 = 0               成功率 95 – 99%        < 95%
资源利用        CC ≥ P 实例数 且 ≥ D 实例数                   否则
===============  =====================  =====================  =========================

* 命中率头条只认 **total**：P 侧 ``Δexternal_hits / Δprefix_cache_queries``，必须用轮次前后差值；
  ``Δexternal_hits / Δexternal_queries``（HBM miss 子集）只作 conditional 辅助，单列封顶 RISK。
  D 侧 ≈100% 是 P→D 传输回显，不计入。
* W0 拆两项：``W0a_static_selfcheck``（run_warmup_gate.sh 落盘）与 ``W0b_input_sanity``（输入健全性）。
* W5 若存在 ``nopool_equiv.json``：白名单外差异 → BLOCK；敏感项不同 → RISK；未填 → not_available；无文件走 legacy。
* ``guard(metrics)`` 是纯函数：输入一个阶段的守门量快照，输出 ``{ok, violations, evaluated, skipped}``。
* ``judge(run)`` 输出 ``{overall, items, stopped_at, missing}``；``stopped_at`` 是最早触发
  "即停"的阶段（W0 自检不过 / W1 门禁 FAIL / W3 守门量异常），全程走完为 ``None``。
"""
from __future__ import annotations

from . import sanity
from .parsers import NA

PASS, RISK, BLOCK = "PASS", "RISK", "BLOCK"
NA_LEVEL = "not_available"
NOT_APPLICABLE = "not_applicable"
STAGES = ("W0", "W1", "W2", "W3", "W4", "W5")

THRESHOLDS = {
    "ttft_pass": 0.5, "ttft_risk": 0.8,
    "hit_pass": 0.5, "hit_risk": 0.1,
    "capacity_pass": 0.10, "capacity_risk": 0.01,
    "stability_risk": 0.95,
    "cc_saturation": sanity.DEFAULT_CC_SATURATION,
}

GUARD_RULES = ("failed", "num_preemptions", "swap_out_ratio", "load_back_ratio",
               "kv_cache_usage_perc", "mem_available_bytes", "active_clients", "error_sentinels")

GUARD_LIMITS = {
    "swap_out_max": 0.05,
    "load_back_max": 0.10,
    "kv_usage_max": 0.95,
}

_ORDER = {PASS: 0, NA_LEVEL: 1, RISK: 2, BLOCK: 3}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v is not NA


def _r(v, nd=4):
    """数值留 nd 位；非数值原样。"""
    return round(v, nd) if _num(v) else v


def worst(levels) -> str:
    """取最严等级；空 → ``not_available``。``not_applicable`` 不参与。"""
    vals = [lv for lv in levels if lv != NOT_APPLICABLE]
    if not vals:
        return NA_LEVEL
    return max(vals, key=lambda lv: _ORDER.get(lv, 0))


# ---------------------------------------------------------------------------
# 守门量（每级加压后调用）
# ---------------------------------------------------------------------------
def _ratio_value(v):
    """守门量里的比值既可以是数字，也可以是 ``{"value","reason"}``（parsers.derive_ratios 的输出）。"""
    if isinstance(v, dict):
        v = v.get("value")
    if isinstance(v, str):
        return v, None
    return (v if _num(v) else None), None


def guard(metrics: dict, limits: dict = None) -> dict:
    """对一个阶段的守门量做检查。

    ``metrics`` 约定（缺的键记"未评估"，不当作通过）::

        failed                 bench Failed requests
        num_preemptions        本阶段 vllm:num_preemptions 增量（P+D 合计）
        swap_out_ratio         换出比（数字或 derive_ratios 的 dict）
        load_back_ratio        回捞比
        kv_cache_usage_perc    P 侧 kv_cache_usage_perc（取本阶段最大值）
        mem_available_bytes    {"host": bytes} 或单个 bytes
        active_clients         master / MetaService 活动客户端数
        expected_clients       期望值（P 卡数 + D 卡数，由调用方算，不写死）
        sentinels              {"-800": n, ...}；None 表示未扫描

    返回 ``{"ok", "violations", "evaluated", "skipped"}``。``ok`` 只看已评估项。
    """
    lim = dict(GUARD_LIMITS)
    lim.update(limits or {})
    m = metrics or {}
    violations, evaluated, skipped = [], [], []

    def ok(rule, actual):
        evaluated.append({"id": rule, "actual": _r(actual) if isinstance(actual, float) else actual})

    def bad(rule, actual, expected, evidence=None):
        violations.append({"id": rule, "actual": _r(actual) if isinstance(actual, float) else actual,
                           "expected": expected, "evidence": evidence or {}})

    def skip(rule, reason):
        skipped.append({"id": rule, "reason": reason})

    def get(key):
        v = m.get(key)
        return v if _num(v) else None

    # Failed = 0
    v = get("failed")
    if v is None:
        skip("failed", "not_available")
    elif v == 0:
        ok("failed", v)
    else:
        bad("failed", v, "== 0")

    # 抢占数 = 0
    v = get("num_preemptions")
    if v is None:
        skip("num_preemptions", "not_available")
    elif v == 0:
        ok("num_preemptions", v)
    else:
        bad("num_preemptions", v, "== 0")

    # 换出比 < 5%
    v, _ = _ratio_value(m.get("swap_out_ratio"))
    if isinstance(v, str):
        skip("swap_out_ratio", NOT_APPLICABLE if v == NOT_APPLICABLE else v)
    elif v is None:
        skip("swap_out_ratio", "not_available")
    elif v < lim["swap_out_max"]:
        ok("swap_out_ratio", v)
    else:
        src = m.get("swap_out_ratio") if isinstance(m.get("swap_out_ratio"), dict) else {}
        bad("swap_out_ratio", v, "< %s" % lim["swap_out_max"],
            {"formula": src.get("formula"), "source": src.get("source")})

    # 回捞比 < 10%
    v, _ = _ratio_value(m.get("load_back_ratio"))
    if isinstance(v, str):
        skip("load_back_ratio", v)
    elif v is None:
        skip("load_back_ratio", "not_available")
    elif v < lim["load_back_max"]:
        ok("load_back_ratio", v)
    else:
        bad("load_back_ratio", v, "< %s" % lim["load_back_max"])

    # P 侧 kv_cache_usage_perc 不打满
    v = get("kv_cache_usage_perc")
    if v is None:
        skip("kv_cache_usage_perc", "not_available")
    elif v < lim["kv_usage_max"]:
        ok("kv_cache_usage_perc", v)
    else:
        bad("kv_cache_usage_perc", v, "< %s" % lim["kv_usage_max"])

    # per-server MemAvailable 余量 > 0
    ma = m.get("mem_available_bytes")
    if isinstance(ma, dict):
        # 采到但 ≤ 0 才是违规；没采到（not_available / None）只记"未评估"，不算违规也不算通过
        bad_hosts = {h: val for h, val in ma.items() if _num(val) and val <= 0}
        unknown = [h for h, val in ma.items() if not _num(val)]
        good = [val for val in ma.values() if _num(val) and val > 0]
        if not ma:
            skip("mem_available_bytes", "not_available (no server sampled)")
        else:
            for h in unknown:
                skip("mem_available_bytes", "server %s: not_available" % h)
            if bad_hosts:
                bad("mem_available_bytes", bad_hosts, "> 0 per server")
            if good:
                ok("mem_available_bytes", min(good))
    elif ma is None:
        skip("mem_available_bytes", "not_available")
    elif ma <= 0:
        bad("mem_available_bytes", ma, "> 0")
    else:
        ok("mem_available_bytes", ma)

    # 活动客户端数 == 期望
    ac, ex = get("active_clients"), get("expected_clients")
    if ac is None:
        skip("active_clients", "not_available")
    elif ex is None:
        skip("active_clients", "expected_clients unknown (not hard-coded)")
    elif ac == ex:
        ok("active_clients", ac)
    else:
        bad("active_clients", ac, "== %s" % ex)

    # 错误码哨兵
    sent = m.get("sentinels")
    if sent is None:
        skip("error_sentinels", "not_available")
    else:
        hits = {k: v for k, v in sent.items() if _num(v) and v > 0}
        if hits:
            bad("error_sentinels", hits, "none of -800/-707/-12/-3004")
        else:
            ok("error_sentinels", 0)

    return {"ok": not violations, "violations": violations,
            "evaluated": evaluated, "skipped": skipped,
            "evaluated_count": len(evaluated), "skipped_count": len(skipped)}


# ---------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------
def _brief(checks):
    return [{"check": c["check"], "subject": c["subject"], "detail": c["detail"]} for c in checks]


def _level_by_bands(value, pass_min, risk_min, na_actual=NA):
    if not _num(value):
        return NA_LEVEL, na_actual
    if value >= pass_min:
        return PASS, value
    if value >= risk_min:
        return RISK, value
    return BLOCK, value


def whole_run_guard_metrics(run: dict) -> dict:
    """没有分级记录（历史日志 / 未跑 W3）时，用 pre→post 全程差值拼一份守门量。"""
    pool = run.get("pool") or {}
    exp = run.get("expect") or {}
    em = pool.get("engine_metrics") or {}
    pre, post = em.get("pre") or {}, em.get("post") or {}
    bench = pool.get("bench") or {}
    ratios = pool.get("ratios") or {}

    def delta(key):
        a = sum((pre.get(r) or {}).get(key, NA) for r in ("P", "D", "?") if _num((pre.get(r) or {}).get(key)))
        b = sum((post.get(r) or {}).get(key, NA) for r in ("P", "D", "?") if _num((post.get(r) or {}).get(key)))
        if _num(a) and _num(b):
            return b - a
        return NA

    preem = delta("num_preemptions")
    preem_note = "pre→post 增量（P+D 合计）"
    if preem is NA:
        vals = [post[r]["num_preemptions"] for r in ("P", "D", "?") if _num(post.get(r, {}).get("num_preemptions"))]
        if vals:
            preem, preem_note = sum(vals), "无 pre 基线，用 post 累计值（上界）"
    usage = [snap[r]["kv_cache_usage_perc"] for snap in (pre, post) for r in ("P",)
             if _num(snap.get(r, {}).get("kv_cache_usage_perc"))]
    host = (pool.get("host") or {}).get("post") or {}
    mem = {h: (v or {}).get("mem_available_bytes", NA) for h, v in host.items()}
    sent = pool.get("sentinels") or {}
    return {
        "label": "whole_run(pre→post)",
        "failed": bench.get("failed_requests", NA),
        "num_preemptions": preem, "num_preemptions_note": preem_note,
        "swap_out_ratio": ratios.get("swap_out_ratio", NA),
        "load_back_ratio": ratios.get("load_back_ratio", NA),
        "kv_cache_usage_perc": max(usage) if usage else NA,
        "mem_available_bytes": mem,
        "active_clients": ((pool.get("pool_metrics") or {}).get("post") or {}).get("active_clients", NA),
        "expected_clients": exp.get("expected_active_clients", NA),
        # None = 没有扫过任何日志（未采到）；{} = 扫过且零命中
        "sentinels": sent["counts"] if sent.get("scanned") else None,
    }


def _cred(bench, exp, th):
    target = exp.get("target_concurrency")
    if target is None and isinstance(bench, dict):
        target = bench.get("max_concurrency")
    return sanity.credibility(bench, target, int(exp.get("min_samples", sanity.DEFAULT_MIN_SAMPLES)))


def judge(run: dict) -> dict:
    """对一次验收（``parsers.load_case`` 的 run dict）给出判定。"""
    exp = run.get("expect") or {}
    th = dict(THRESHOLDS)
    th.update(exp.get("thresholds") or {})
    limits = exp.get("guard_limits") or {}
    stages = run.get("stages") or {}
    pool = run.get("pool") or {}
    nopool = run.get("nopool") or {}
    bench = pool.get("bench") or {}
    em = pool.get("engine_metrics") or {}
    pre, post = em.get("pre") or {}, em.get("post") or {}
    pm = pool.get("pool_metrics") or {}
    san = sanity.check_run(run)
    blocked = sanity.block_fields(san["errors"])

    items, missing = [], []

    def add(item_id, stage, level, actual, expected, evidence=None, stop=False, reason=None, **extra):
        ev = dict(evidence or {})
        if reason:
            ev["reason"] = reason
        item = {"id": item_id, "stage": stage, "level": level, "actual": actual, "expected": expected,
                "evidence": ev, "stop": bool(stop) and level == BLOCK}
        item.update(extra)
        items.append(item)
        if level == NA_LEVEL:
            missing.append({"id": item_id, "reason": reason or ev.get("reason") or "not_available"})
        return item

    # ---- W0a 静态自检（run_warmup_gate.sh 落 W0_static.json）
    # 与 W0b 输入健全性分开报：缺 W0a 记录不能说成"W0 不过"，也不能用同一 id 掩盖真实阶段。
    w0 = stages.get("W0") or {}
    if w0.get("pass") is False:
        add("W0a_static_selfcheck", "W0", BLOCK, w0.get("checks", NA), "W0 静态自检通过",
            {"stage_checks": w0.get("checks")}, stop=True, reason="run_warmup_gate.sh 的 W0 自检未通过")
    elif w0.get("pass") is True:
        add("W0a_static_selfcheck", "W0", PASS, w0.get("checks", NA), "W0 静态自检通过",
            {"stage_checks": w0.get("checks"), "engine": w0.get("engine")})
    else:
        add("W0a_static_selfcheck", "W0", NA_LEVEL, NA, "W0 静态自检通过",
            reason="未提供 W0_static.json（run_warmup_gate.sh 未跑或结果未回传）")

    # ---- W0b 输入健全性（可读/编码/字段/值域；依赖 bench+engine metrics）
    if san["errors"]:
        add("W0b_input_sanity", "W0", BLOCK, len(san["errors"]), "0 个 BLOCK 级输入问题",
            {"errors": _brief(san["errors"]), "warnings": _brief(san["warnings"])}, stop=True,
            reason="输入健全性检查不通过")
    else:
        add("W0b_input_sanity", "W0", PASS, 0, "0 个 BLOCK 级输入问题",
            {"warnings": _brief(san["warnings"]), "checks": len(san["checks"])})

    # ---- W1 挂载门禁（warmup 后：total 容量 == 期望；FAIL 即停）
    w1 = stages.get("W1") or {}
    sub, subs_evidence = [], []
    if w1.get("gate_pass") is not None:
        sub.append(PASS if w1["gate_pass"] else BLOCK)
        subs_evidence.append({"check": "stage_gate", "detail": w1.get("detail")})
    else:
        warm = pool.get("warmup")
        if not warm or warm.get("status") != "ok":
            sub.append(NA_LEVEL)
            subs_evidence.append({"check": "warmup", "detail": "warmup 日志不可用"})
        elif warm.get("failed_requests") == 0:
            sub.append(PASS)
            subs_evidence.append({"check": "warmup", "detail": "Successful=%s Failed=0" % warm.get("successful_requests")})
        else:
            sub.append(BLOCK)
            subs_evidence.append({"check": "warmup", "detail": "warmup Failed=%s" % warm.get("failed_requests")})
        snap = pm.get("post") or {}
        exp_total = exp.get("pool_total_bytes")
        if exp_total is None and exp.get("pool_total_gib") is not None:
            exp_total = float(exp["pool_total_gib"]) * (1 << 30)
        tol = exp.get("gate_tolerance_bytes", 0)
        measured = snap.get("total_bytes", NA)
        if not _num(measured):
            sub.append(NA_LEVEL)
            subs_evidence.append({"check": "total_capacity", "detail": "实测池总容量 not_available"})
        elif exp_total is None:
            sub.append(NA_LEVEL)
            subs_evidence.append({"check": "total_capacity", "detail": "期望容量未提供（expect.pool_total_bytes）"})
        elif abs(measured - exp_total) <= tol:
            sub.append(PASS)
            subs_evidence.append({"check": "total_capacity", "detail": "%d == 期望 %d" % (measured, exp_total)})
        else:
            sub.append(BLOCK)
            subs_evidence.append({"check": "total_capacity",
                                  "detail": "实测 %d != 期望 %d" % (measured, exp_total)})
        exp_mounts = exp.get("expected_mounts")
        implicit_mounts = False
        if exp_mounts is None and run.get("endpoints") and run["endpoints"].get("source") == "endpoints.json":
            exp_mounts = len(run["endpoints"].get("P") or []) + len(run["endpoints"].get("D") or [])
            implicit_mounts = True   # 由端点数推出来的：快照里没有挂载计数器（如 Mooncake）就不参与判定
        mounts = snap.get("mount_success", NA)
        if _num(exp_mounts):
            if _num(mounts):
                sub.append(PASS if mounts >= exp_mounts else BLOCK)
                subs_evidence.append({"check": "mounts", "detail": "mount_success=%s，期望 ≥ %s" % (mounts, exp_mounts)})
            elif not implicit_mounts:
                sub.append(NA_LEVEL)
                subs_evidence.append({"check": "mounts", "detail": "mount_success not_available"})
        exp_seg = exp.get("expected_segments")
        segs = snap.get("segment_count", NA)
        if _num(exp_seg):
            if _num(segs):
                sub.append(PASS if segs == exp_seg else BLOCK)
                subs_evidence.append({"check": "segments", "detail": "segments=%s，期望 == %s" % (segs, exp_seg)})
            else:
                sub.append(NA_LEVEL)
                subs_evidence.append({"check": "segments", "detail": "segment 数 not_available"})
    w1_level = worst(sub)
    if w1_level == NA_LEVEL:
        add("W1_mount_gate", "W1", NA_LEVEL, NA, "warmup Failed=0；池总容量 == 期望；段/挂载数 == 期望",
            {"checks": subs_evidence}, reason="门禁证据不全（见 checks）")
    else:
        add("W1_mount_gate", "W1", w1_level,
            {"total_bytes": (pm.get("post") or {}).get("total_bytes", NA),
             "segments": (pm.get("post") or {}).get("segment_count", NA),
             "mount_success": (pm.get("post") or {}).get("mount_success", NA)},
            "warmup Failed=0；池总容量 == 期望；段/挂载数 == 期望",
            {"checks": subs_evidence}, stop=True)

    # ---- W2 命中率（P 侧增量法；total 口径优先，conditional 只作辅助）
    hit_total, hit_cond = NA, NA
    if blocked & {"external_pre", "external_post", "external_pre_post"}:
        add("W2_hit_rate", "W2", NA_LEVEL, NA, "Σhits/Σprefix_cache_queries ≥ %s" % th["hit_pass"],
            reason="引擎 counter 健全性检查不通过")
    elif not (pre.get("P") or {}).get("count") or not (post.get("P") or {}).get("count"):
        add("W2_hit_rate", "W2", NA_LEVEL, NA, "Σhits/Σprefix_cache_queries ≥ %s" % th["hit_pass"],
            reason="P 侧 external_prefix_cache metrics 缺失")
    else:
        p0, p1 = pre.get("P") or {}, post.get("P") or {}
        q0, q1 = p0.get("external_queries"), p1.get("external_queries")
        h0, h1 = p0.get("external_hits"), p1.get("external_hits")
        l0, l1 = p0.get("local_queries", NA), p1.get("local_queries", NA)
        dh = (h1 - h0) if _num(h0) and _num(h1) else NA
        dq = (q1 - q0) if _num(q0) and _num(q1) else NA
        dl = (l1 - l0) if _num(l0) and _num(l1) else NA
        hit_cond = (dh / dq) if _num(dh) and _num(dq) and dq > 0 else NA
        hit_total = (dh / dl) if _num(dh) and _num(dl) and dl > 0 else NA
        if not _num(hit_total) and not _num(hit_cond):
            add("W2_hit_rate", "W2", NA_LEVEL, NA, "Σhits/Σprefix_cache_queries ≥ %s" % th["hit_pass"],
                {"delta_hits": dh, "delta_queries_external": dq, "delta_queries_total": dl},
                reason="增量 queries/local_queries ≤ 0 或 counter 缺失")
        else:
            if _num(hit_total):
                rate, caliber = hit_total, "total"
                level, _ = _level_by_bands(rate, th["hit_pass"], th["hit_risk"])
            else:
                # 只有 conditional（HBM miss 子集）分母时，不能对外称命中率/池覆盖 → 封顶 RISK
                rate, caliber = hit_cond, "conditional_only"
                level, _ = _level_by_bands(rate, th["hit_pass"], th["hit_risk"])
                if level == PASS:
                    level = RISK
            add("W2_hit_rate", "W2", level, _r(rate),
                "P 侧 Σhits/Σprefix_cache_queries ≥ %s（total 口径优先）" % th["hit_pass"],
                {"delta_hits": dh, "delta_queries_external": dq, "delta_queries_total": dl,
                 "hit_rate_total": _r(hit_total), "hit_rate_conditional": _r(hit_cond),
                 "caliber": caliber, "p_endpoints": p1.get("count"),
                 "conditional_cap": ("conditional-only 封顶 RISK" if caliber == "conditional_only" else None),
                 "d_external_note": "D 侧 external≈100% 为 P→D 传输回显，不计入"})

    # ---- W2 容量 util（allocated/total）
    snap = pm.get("post") or {}
    alloc, total = snap.get("allocated_bytes", NA), snap.get("total_bytes", NA)
    if blocked & {"allocated_bytes", "total_bytes"}:
        add("W2_capacity_util", "W2", NA_LEVEL, NA, "allocated/total > %s" % th["capacity_pass"],
            reason="池容量健全性检查不通过")
    elif not (_num(alloc) and _num(total)) or total <= 0:
        add("W2_capacity_util", "W2", NA_LEVEL, NA, "allocated/total > %s" % th["capacity_pass"],
            {"allocated_bytes": alloc, "total_bytes": total},
            reason="池 allocated/total 未采到（%s）" % (snap.get("reason") or "no pool snapshot"))
    else:
        util = alloc / total
        if util > th["capacity_pass"]:
            level = PASS
        elif util >= th["capacity_risk"]:
            level = RISK
        else:
            level = BLOCK  # (0, 1%) 与 =0 同按 BLOCK：池基本没被用起来
        add("W2_capacity_util", "W2", level, _r(util), "allocated/total > %s" % th["capacity_pass"],
            {"allocated_bytes": alloc, "total_bytes": total, "source": snap.get("source")})

    # ---- W3 资源利用（CC ≥ P 实例数 且 ≥ D 实例数）
    cc = bench.get("max_concurrency", NA)
    p_count, d_count, count_src = exp.get("p_instances"), exp.get("d_instances"), "expect"
    ep = run.get("endpoints") or {}
    if ep.get("P") is not None and ep.get("D") is not None:
        p_count, d_count, count_src = len(ep["P"]), len(ep["D"]), ep.get("source")
    if not (_num(cc) and _num(p_count) and _num(d_count)):
        add("W3_resource_util", "W3", NA_LEVEL, {"cc": cc, "p_instances": p_count, "d_instances": d_count},
            "CC ≥ P 实例数 且 CC ≥ D 实例数", reason="CC 或 P/D 实例数未知")
    else:
        ok_cc = cc >= p_count and cc >= d_count
        add("W3_resource_util", "W3", PASS if ok_cc else BLOCK,
            {"cc": cc, "p_instances": p_count, "d_instances": d_count},
            "CC ≥ P 实例数 且 CC ≥ D 实例数",
            {"instances_source": count_src,
             "note": None if ok_cc else "SharedProxyScheduler 按最小堆+序号选实例，CC 不足时多出的实例永远闲置"})

    # ---- W3 守门量
    level_records = (stages.get("W3") or {}).get("levels") or []
    if level_records:
        for lv in level_records:
            g = guard(lv.get("guard_metrics") or {}, limits)
            label = lv.get("label") or lv.get("level") or "level"
            if g["evaluated_count"] == 0:
                add("W3_guard_%s" % label, "W3", NA_LEVEL, NA, "守门量全部通过",
                    {"skipped": g["skipped"]}, reason="该级没有可评估的守门量")
            else:
                add("W3_guard_%s" % label, "W3", PASS if g["ok"] else BLOCK,
                   [v["id"] for v in g["violations"]], "守门量全部通过（异常即停，不升级）",
                   {"violations": g["violations"], "skipped": g["skipped"]}, stop=True)
    else:
        g = guard(whole_run_guard_metrics(run), limits)
        for rule in GUARD_RULES:
            v = next((x for x in g["violations"] if x["id"] == rule), None)
            s = next((x for x in g["skipped"] if x["id"] == rule), None)
            if v:
                add("W3_guard_%s" % rule, "W3", BLOCK, v["actual"], v["expected"],
                    dict(v["evidence"], basis="pre→post 全程差值"), stop=True)
            elif s:
                # 三级池的换出是按设计行为 → not_applicable（不参与总体判定，也不算缺证据）
                lvl = NOT_APPLICABLE if s["reason"] == NOT_APPLICABLE else NA_LEVEL
                add("W3_guard_%s" % rule, "W3", lvl, NA,
                    "见 judge.guard 约定", reason=s["reason"])
            elif rule in [e["id"] for e in g["evaluated"]]:
                add("W3_guard_%s" % rule, "W3", PASS,
                    next(e["actual"] for e in g["evaluated"] if e["id"] == rule),
                    {"failed": "== 0", "num_preemptions": "== 0", "swap_out_ratio": "< %s" % limits.get("swap_out_max", GUARD_LIMITS["swap_out_max"]),
                     "load_back_ratio": "< %s" % limits.get("load_back_max", GUARD_LIMITS["load_back_max"]),
                     "kv_cache_usage_perc": "< %s (P 侧)" % limits.get("kv_usage_max", GUARD_LIMITS["kv_usage_max"]),
                     "mem_available_bytes": "> 0 per server", "active_clients": "== P 卡数 + D 卡数",
                     "error_sentinels": "无 -800/-707/-12/-3004"}[rule],
                    {"basis": "pre→post 全程差值（无分级记录）"})
            else:
                # mem_available_bytes 可能既评估了部分服务器、又有服务器缺数据
                add("W3_guard_%s" % rule, "W3", NA_LEVEL, NA, "见 judge.guard 约定",
                    reason="未评估")

    # ---- W4 稳定性
    bench_issues = [i for i in san["errors"] if i["subject"] == "pool.bench"]
    cred = _cred(bench, exp, th)
    s_ok, s_fail = bench.get("successful_requests", NA), bench.get("failed_requests", NA)
    if bench_issues or not cred["ok"]:
        add("W4_stability", "W4", NA_LEVEL, {"successful": s_ok, "failed": s_fail}, "失败 = 0",
            {"credibility": cred["checks"], "issues": _brief(bench_issues)},
            reason="bench 不可信：" + "; ".join([i["check"] for i in bench_issues] + cred["reasons"]))
    elif s_fail == 0:
        add("W4_stability", "W4", PASS, {"successful": s_ok, "failed": 0, "success_rate": 1.0}, "失败 = 0",
            {"credibility": cred["checks"], "requests_vs_500": "%s 条（W4 目标 500）" % s_ok})
    else:
        rate = s_ok / (s_ok + s_fail)
        level = RISK if rate >= th["stability_risk"] else BLOCK
        add("W4_stability", "W4", level, {"successful": s_ok, "failed": s_fail, "success_rate": _r(rate)},
            "失败 = 0", {"credibility": cred["checks"]})

    # ---- W5 nopool 同参对比
    nb = nopool.get("bench") or {}
    nb_issues = [i for i in san["errors"] if i["subject"] == "nopool.bench"]
    pool_ttft, nopool_ttft = bench.get("mean_ttft_ms", NA), nb.get("mean_ttft_ms", NA)
    ncred = _cred(nb, exp, th)
    eq_gate = _nopool_equiv_gate(run.get("nopool_equiv"))
    eq_level, eq_ev = eq_gate["level"], dict(eq_gate["evidence"])
    if nopool.get("dir") is None or nb.get("status") != "ok":
        add("W5_ttft_ratio", "W5", BLOCK, NA, "pool/nopool Mean TTFT ≤ %s" % th["ttft_pass"],
            {"nopool_dir": nopool.get("dir"), "nopool_reason": nb.get("reason"), "nopool_equiv": eq_ev},
            reason="无 nopool 基线（同参对比必须带基线）")
    elif eq_level == BLOCK:
        add("W5_ttft_ratio", "W5", BLOCK, NA, "pool/nopool Mean TTFT ≤ %s" % th["ttft_pass"],
            {"nopool_equiv": eq_ev}, reason=eq_gate["reason"])
    elif eq_level == NA_LEVEL:
        add("W5_ttft_ratio", "W5", NA_LEVEL, NA, "pool/nopool Mean TTFT ≤ %s" % th["ttft_pass"],
            {"nopool_equiv": eq_ev}, reason=eq_gate["reason"])
    elif bench_issues or nb_issues or not cred["ok"] or not ncred["ok"]:
        add("W5_ttft_ratio", "W5", NA_LEVEL, {"pool_ttft_ms": pool_ttft, "nopool_ttft_ms": nopool_ttft},
            "pool/nopool Mean TTFT ≤ %s" % th["ttft_pass"],
            {"credibility_pool": cred["checks"], "credibility_nopool": ncred["checks"],
             "nopool_equiv": eq_ev, "same_params": _same_params(bench, nb)},
            reason="pool 或 nopool bench 不可信：" + "; ".join(cred["reasons"] + ncred["reasons"]))
    else:
        ratio = pool_ttft / nopool_ttft
        if ratio <= th["ttft_pass"]:
            level = PASS
        elif ratio <= th["ttft_risk"]:
            level = RISK
        else:
            level = BLOCK
        if eq_level == RISK and level == PASS:
            level = RISK          # 敏感项（device/HCCL/端口）不同 → 比值只作 RISK
        add("W5_ttft_ratio", "W5", level, _r(ratio),
            "pool/nopool Mean TTFT ≤ %s" % th["ttft_pass"],
            {"pool_ttft_ms": pool_ttft, "nopool_ttft_ms": nopool_ttft, "speedup": _r(nopool_ttft / pool_ttft),
             "same_params": _same_params(bench, nb), "nopool_equiv": eq_ev})

    # ---- 汇总
    core = [i for i in items if i["level"] != NOT_APPLICABLE]
    judged = [i["level"] for i in core]
    # W0 恒有一项（PASS 或 BLOCK），所以 judged 不会为空
    if BLOCK in judged:
        overall, reason = BLOCK, "block_item"
    elif RISK in judged:
        overall, reason = RISK, "risk_item"
    elif NA_LEVEL in judged:
        overall, reason = RISK, "not_available_evidence"
    else:
        overall, reason = PASS, "all_pass"
    stop_stages = [i["stage"] for i in items if i["stop"] and i["level"] == BLOCK]
    stopped_at = next((s for s in STAGES if s in stop_stages), None)
    if stopped_at:
        reason = "stopped_at_%s" % stopped_at
    summary = {
        "ttft_ratio": next((i["actual"] for i in items if i["id"] == "W5_ttft_ratio" and _num(i["actual"])), NA),
        # 头条命中率只认 total 口径；conditional 仅辅助，单列不得对外称命中率/池覆盖
        "hit_rate": hit_total if _num(hit_total) else hit_cond,
        "hit_rate_total": hit_total,
        "hit_rate_conditional": hit_cond,
        "capacity_util": next((i["actual"] for i in items if i["id"] == "W2_capacity_util" and _num(i["actual"])), NA),
        "success_rate": (s_ok / (s_ok + s_fail)) if _num(s_ok) and _num(s_fail) and (s_ok + s_fail) > 0 else NA,
    }
    return {"overall": overall, "overall_reason": reason, "items": items, "stopped_at": stopped_at,
            "missing": missing, "summary": summary, "thresholds": th, "sanity": {
                "ok": san["ok"], "errors": _brief(san["errors"]), "warnings": _brief(san["warnings"])}}


def _nopool_equiv_gate(eq) -> dict:
    """人工同参表 ``nopool_equiv.json`` → ``{level, reason, evidence}``。

    文件不存在（旧包）→ ``level=None``，保持"只报不判"的旧行为，不追溯判 BLOCK。
    文件存在但 ``same`` 为 null → ``not_available``：人工表未填完，W5 不得出 PASS。
    白名单外有差异 → BLOCK；敏感项（device/HCCL/端口）不同 → RISK。
    """
    if eq is None:
        return {"level": None, "reason": "no nopool_equiv.json（legacy：只报不判）",
                "evidence": {"status": "absent"}}
    if not isinstance(eq, dict):
        return {"level": RISK, "reason": "nopool_equiv.json 不是对象",
                "evidence": {"status": "invalid"}}
    same, diffs = eq.get("same"), eq.get("diffs") or []
    sensitive = eq.get("sensitive_diffs") or []
    ev = {"status": "checked", "schema": eq.get("schema"), "same": same,
          "diffs": diffs, "sensitive_diffs": sensitive, "checked": eq.get("checked")}
    if same is True and not diffs:
        if sensitive:
            return {"level": RISK, "reason": "nopool_equiv 敏感项不同：%s" % sensitive, "evidence": ev}
        return {"level": None, "reason": "nopool_equiv 同参通过", "evidence": ev}
    if same is False or diffs:
        return {"level": BLOCK, "reason": "nopool_equiv 不同参：%s" % (diffs or "same=false"),
                "evidence": ev}
    return {"level": NA_LEVEL, "reason": "nopool_equiv 未填写 same（人工同参表未完成）",
            "evidence": ev}


def _same_params(a: dict, b: dict) -> object:
    """nopool 是否与 pool 同参：比较 bench 参数（有则比，没有记 not_available）。"""
    keys = ("num_prompts", "max_concurrency")
    out = {}
    for k in keys:
        va, vb = a.get(k, NA), b.get(k, NA)
        out[k] = (va == vb) if _num(va) and _num(vb) else NA
    aa, ba = a.get("args") or {}, b.get("args") or {}
    for k in ("prefix_repetition_prefix_len", "prefix_repetition_suffix_len", "prefix_repetition_output_len",
              "prefix_repetition_num_prefixes", "dataset_name"):
        if k in aa or k in ba:
            out[k] = (aa.get(k) == ba.get(k)) if aa.get(k) is not None and ba.get(k) is not None else NA
    return out
