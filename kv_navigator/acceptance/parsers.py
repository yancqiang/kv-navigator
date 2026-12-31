# -*- coding: utf-8 -*-
"""验收输入解析（kv_navigator.acceptance.parsers）。

统一输出 dict；任何解析不成功都写 ``not_available`` + ``reason``，不写 0、不写均值冒充。

覆盖的输入
----------
* ``vllm bench serve`` 日志（文本）
* AISBench ``aisbench_result.csv`` + ``gsm8k.json``
* Prometheus 文本 metrics：vLLM 引擎侧（external_prefix_cache / kv_cache_usage_perc /
  num_preemptions）、Mooncake master、MemCache MetaService
* MemCache MetaService audit 时间序列（``Metrics summary: keys=... dram_used=a/b ...``）
* ``npu-smi`` 表格文本、``/proc/meminfo``（MemAvailable）
* 错误码哨兵（-800 / -707 / -12 / -3004）

读文件一律走 :func:`read_text`：显式探测 UTF-16/UTF-8 BOM，再按 UTF-8 → GB18030 解码。
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os
import re
from pathlib import Path
from typing import Optional

NA = "not_available"
GIB = 1 << 30

SCHEMA = "kv_navigator.acceptance.run/1"


# ---------------------------------------------------------------------------
# 编码探测与读文件
# ---------------------------------------------------------------------------
def read_text(path) -> dict:
    """读文本并探测编码。

    返回 ``{"path","ok","text","encoding","error"}``。空文件 ``ok=False``、
    ``error="empty_file"``——空文件是"没采到"，不是"采到 0"。
    """
    p = Path(path)
    out = {"path": str(p), "ok": False, "text": None, "encoding": None, "error": None}
    try:
        raw = p.read_bytes()
    except OSError as exc:
        out["error"] = "unreadable: %s" % exc.__class__.__name__
        return out
    if not raw:
        out["error"] = "empty_file"
        return out
    if raw.startswith(b"\xff\xfe\x00\x00"):
        enc = "utf-32-le"
        raw = raw[4:]
    elif raw.startswith(b"\x00\x00\xfe\xff"):
        enc = "utf-32-be"
        raw = raw[4:]
    elif raw.startswith(b"\xff\xfe"):
        enc, raw = "utf-16-le", raw[2:]
    elif raw.startswith(b"\xfe\xff"):
        enc, raw = "utf-16-be", raw[2:]
    elif raw.startswith(b"\xef\xbb\xbf"):
        enc, raw = "utf-8-sig", raw[3:]
    else:
        enc = None
    if enc:
        try:
            out["text"] = raw.decode(enc)
            out["encoding"] = enc
            out["ok"] = True
        except UnicodeDecodeError as exc:
            out["error"] = "decode_error(%s)" % enc
            return out
    else:
        try:
            out["text"] = raw.decode("utf-8")
            out["encoding"] = "utf-8"
            out["ok"] = True
        except UnicodeDecodeError:
            try:
                out["text"] = raw.decode("gb18030")
                out["encoding"] = "gb18030"
                out["ok"] = True
            except UnicodeDecodeError:
                out["error"] = "decode_error(utf-8,gb18030)"
                return out
    out["text"] = out["text"].replace("\r\n", "\n").replace("\r", "\n")
    return out


def _num(value):
    """float 化；NaN/Inf/不可解析一律 None（不让 NaN 混进判定）。"""
    if value is None:
        return None
    try:
        f = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


_SIZE_UNITS = {"": 1, "B": 1, "KIB": 1 << 10, "MIB": 1 << 20, "GIB": 1 << 30,
               "TIB": 1 << 40, "KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30, "TB": 1 << 40}
_SIZE_RE = re.compile(r"^\s*([0-9.]+)\s*([A-Za-z]+)?\s*$")


def _size_to_bytes(value) -> Optional[int]:
    """``0B`` / ``1.5GiB`` / ``320GiB`` / ``343597383680`` → 字节。

    MemCache 3.x 的 audit 用人类可读单位（``dram_used=0B/320GiB``），旧版用纯字节；
    两个口径都必须能解析，否则 W1/W2 会把"已采到"误判为 not_available。
    """
    if value is None:
        return None
    s = str(value).strip()
    m = _SIZE_RE.match(s)
    if not m:
        return None
    mult = _SIZE_UNITS.get((m.group(2) or "").upper())
    if mult is None:
        return None
    try:
        return int(round(float(m.group(1)) * mult))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Prometheus 文本
# ---------------------------------------------------------------------------
_SAMPLE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)\s*(?:\{(?P<labels>.*)\})?\s*(?:=\s*)?"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:NaN|Inf))?"
    r"(?:\s+(?P<ts>[+-]?\d+(?:\.\d+)?))?\s*$"
)
_LABEL = re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"\s*(?:,|$)')


def _parse_labels(raw: str) -> dict:
    labels, pos = {}, 0
    while pos < len(raw) and raw[pos:].strip():
        m = _LABEL.match(raw, pos)
        if not m:
            return {}
        labels[m.group(1)] = m.group(2)
        pos = m.end()
    return labels


def parse_prometheus(text: str) -> dict:
    """解析 Prometheus exposition 文本 → ``{"samples": {name: [{labels,value,ts}]}, "errors": [lineno]}``。

    名字按**精确**键存放：``vllm:external_prefix_cache_hits_total`` 与
    ``vllm:external_prefix_cache_hits_created`` 是两个键，不会串。
    """
    samples, errors = {}, []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _SAMPLE.match(s)
        if not m or m.group("value") is None:
            errors.append(i)
            continue
        val = _num(m.group("value"))
        if val is None:
            errors.append(i)
            continue
        samples.setdefault(m.group("name"), []).append(
            {"labels": _parse_labels(m.group("labels") or ""), "value": val,
             "ts": _num(m.group("ts"))}
        )
    return {"samples": samples, "errors": errors}


def metric_values(parsed: dict, name: str, **labels) -> list:
    """按名字与标签过滤取值列表。"""
    vals = []
    for s in parsed.get("samples", {}).get(name, []):
        if all(str(s["labels"].get(k)) == str(v) for k, v in labels.items()):
            vals.append(s["value"])
    return vals


def metric_sum(parsed: dict, name: str, **labels):
    vals = metric_values(parsed, name, **labels)
    return sum(vals) if vals else None


def metric_max(parsed: dict, name: str, **labels):
    vals = metric_values(parsed, name, **labels)
    return max(vals) if vals else None


def pick(parsed: dict, *names, **labels):
    """依次尝试多个名字，返回 ``(value, name_used)``；都没有 → ``(None, None)``。"""
    for name in names:
        v = metric_sum(parsed, name, **labels)
        if v is not None:
            return v, name
    return None, None


def parse_prometheus_text(text: str) -> dict:
    """文本 → Prometheus dict；同时给出最后一条样本的时间戳（有则用于先后校验）。"""
    parsed = parse_prometheus(text)
    ts = [s["ts"] for ss in parsed["samples"].values() for s in ss if s["ts"] is not None]
    parsed["last_ts"] = max(ts) if ts else None
    return parsed


# ---------------------------------------------------------------------------
# vLLM 引擎侧 metrics（P / D 各端点一份）
# ---------------------------------------------------------------------------
_EXT_HITS = ("vllm:external_prefix_cache_hits_total", "external_prefix_cache_hits_total")
_EXT_QUERIES = ("vllm:external_prefix_cache_queries_total", "external_prefix_cache_queries_total")
_LOC_HITS = ("vllm:prefix_cache_hits_total", "prefix_cache_hits_total")
_LOC_QUERIES = ("vllm:prefix_cache_queries_total", "prefix_cache_queries_total")
_PREEMPT = ("vllm:num_preemptions_total", "vllm:num_preemptions", "num_preemptions_total")
_KV_USAGE = ("vllm:kv_cache_usage_perc", "kv_cache_usage_perc")


def parse_engine_metrics(text: str) -> dict:
    """单个 vLLM 引擎端点的 metrics 文本 → dict（缺失项为 ``not_available``）。"""
    parsed = parse_prometheus_text(text)
    hits, _ = pick(parsed, *_EXT_HITS)
    queries, _ = pick(parsed, *_EXT_QUERIES)
    lhits, _ = pick(parsed, *_LOC_HITS)
    lqueries, _ = pick(parsed, *_LOC_QUERIES)
    preempt, _ = pick(parsed, *_PREEMPT)
    engines = {s["labels"].get("engine") for s in parsed["samples"].get(_EXT_QUERIES[0], [])}
    out = {
        "status": "ok", "reason": None,
        "external_hits": hits if hits is not None else NA,
        "external_queries": queries if queries is not None else NA,
        "local_hits": lhits if lhits is not None else NA,
        "local_queries": lqueries if lqueries is not None else NA,
        "num_preemptions": preempt if preempt is not None else NA,
        "kv_cache_usage_perc": (metric_max(parsed, _KV_USAGE[0])
                                if metric_values(parsed, _KV_USAGE[0]) else NA),
        "engine_count": len(engines) if engines else 0,
        "sample_count": sum(len(v) for v in parsed["samples"].values()),
        "last_ts": parsed["last_ts"],
    }
    if out["external_queries"] is NA and out["external_hits"] is NA:
        out["status"] = NA
        out["reason"] = "external_prefix_cache counters not found"
    return out


# ---------------------------------------------------------------------------
# vllm bench serve
# ---------------------------------------------------------------------------
_BENCH_HEADER = "Serving Benchmark Result"
_RE_INT = lambda key: re.compile(r"^%s:\s*(\d[\d,]*)\s*$" % re.escape(key), re.M)  # noqa: E731
_RE_FLOAT = lambda key: re.compile(r"^%s:\s*([\d.]+)\s*$" % re.escape(key), re.M)  # noqa: E731
_TS = re.compile(r"INFO\s+(\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_ARG = re.compile(r"\b(\w+)=('[^']*'|\"[^\"]*\"|[^,)]+)")


def _last_block(text: str) -> str:
    idx = text.rfind(_BENCH_HEADER)
    return text[idx:] if idx >= 0 else text


def _grab(pattern, block):
    matches = pattern.findall(block)
    return matches[-1] if matches else None


def parse_vllm_bench(text: str) -> dict:
    """解析 vllm bench serve 日志（取最后一个结果块）。

    ``failed_requests`` 解析不到时写 ``not_available``——"bench 必须 Failed requests=0"，
    没有这一行就不能当作 0。
    """
    block = _last_block(text)
    out = {"engine": "vllm_bench_serve", "status": "ok", "reason": None}
    ints = {
        "successful_requests": "Successful requests", "failed_requests": "Failed requests",
        "max_concurrency": "Maximum request concurrency",
        "total_input_tokens": "Total input tokens", "total_generated_tokens": "Total generated tokens",
    }
    floats = {
        "duration_s": "Benchmark duration (s)", "output_throughput": "Output token throughput (tok/s)",
        "peak_output_throughput": "Peak output token throughput (tok/s)",
        "peak_concurrent_requests": "Peak concurrent requests",
        "request_throughput": "Request throughput (req/s)",
        "total_token_throughput": "Total token throughput (tok/s)",
        "mean_ttft_ms": "Mean TTFT (ms)", "median_ttft_ms": "Median TTFT (ms)", "p99_ttft_ms": "P99 TTFT (ms)",
        "mean_tpot_ms": "Mean TPOT (ms)", "median_tpot_ms": "Median TPOT (ms)", "p99_tpot_ms": "P99 TPOT (ms)",
        "mean_itl_ms": "Mean ITL (ms)", "p99_itl_ms": "P99 ITL (ms)",
        "mean_e2el_ms": "Mean E2EL (ms)", "median_e2el_ms": "Median E2EL (ms)", "p99_e2el_ms": "P99 E2EL (ms)",
    }
    for key, label in ints.items():
        m = _grab(_RE_INT(label), block)
        out[key] = int(m.replace(",", "")) if m else NA
    for key, label in floats.items():
        v = _num(_grab(_RE_FLOAT(label), block))
        out[key] = v if v is not None else NA
    out["args"] = {}
    ns = re.search(r"Namespace\((.*)\)\s*$", text, re.M)
    if ns:
        for k, v in _ARG.findall(ns.group(1)):
            out["args"][k] = v.strip("'\"")
    if out["max_concurrency"] is NA:
        cc = _num(out["args"].get("max_concurrency"))
        out["max_concurrency"] = int(cc) if cc is not None else NA
    np_ = _num(out["args"].get("num_prompts"))
    out["num_prompts"] = int(np_) if np_ is not None else NA
    stamps = _TS.findall(text)
    # 结果块本身不带时间戳，这里只是日志里第一条 / 最后一条 INFO 的时间（MM-DD HH:MM:SS）
    out["first_log_ts"] = stamps[0] if stamps else NA
    out["last_log_ts"] = stamps[-1] if stamps else NA
    if out["successful_requests"] is NA:
        out["status"] = NA
        out["reason"] = "Successful requests line not found"
    return out


def parse_bench_text(text: str) -> dict:
    """自动识别 bench 日志类型。"""
    if "Serving Benchmark Result" in text or "Successful requests:" in text:
        return parse_vllm_bench(text)
    return {"engine": NA, "status": NA, "reason": "unrecognized bench log"}


# ---------------------------------------------------------------------------
# AISBench
# ---------------------------------------------------------------------------
_AIS_CSV = {
    "num_prompts": "total_req", "max_concurrency": "max_cc", "avg_concurrency": "cc",
    "mean_ttft_ms": "TTFT avg", "p90_ttft_ms": "TTFT P90", "mean_tpot_ms": "TPOT avg",
    "duration_s": "E2E_time", "output_throughput": "output_throughput",
    "request_throughput": "qps", "input_token_throughput": "input_token_throughput",
    "mean_e2el_ms": "E2EL avg", "p90_e2el_ms": "E2EL P90", "input_len": "input_len",
    "output_len": "output_len", "repeat_rate": "repeat_rate",
}


def parse_aisbench_csv(text: str) -> dict:
    """AISBench ``aisbench_result.csv``（取最后一条非空数据行）。

    CSV 里没有失败数，``failed_requests`` 留 ``not_available``，由 ``gsm8k.json`` 补。
    """
    out = {"engine": "aisbench", "source_file": "aisbench_result.csv", "status": "ok", "reason": None}
    for key in ("successful_requests", "failed_requests", "num_prompts", "max_concurrency",
                "duration_s", "mean_ttft_ms", "mean_e2el_ms", "avg_concurrency", "output_throughput",
                "request_throughput", "mean_tpot_ms"):
        out.setdefault(key, NA)
    rows = [r for r in csv.DictReader(io.StringIO(text)) if any((v or "").strip() for v in r.values())]
    if not rows:
        out["status"], out["reason"] = NA, "aisbench_result.csv has no data row"
        return out
    row = rows[-1]
    for key, col in _AIS_CSV.items():
        out[key] = _num(row.get(col))
        if out[key] is None:
            out[key] = NA
    for key in ("num_prompts", "max_concurrency"):
        if out[key] is not NA:
            out[key] = int(out[key])
    out["current_time"] = (row.get("current_time") or "").strip() or NA
    return out


def _ais_total(doc, key):
    try:
        v = doc[key]["total"]
    except (KeyError, TypeError):
        return NA
    return v


def parse_aisbench_json(text: str) -> dict:
    """AISBench ``gsm8k.json``：失败/成功数、并发、时长。"""
    out = {"status": "ok", "reason": None}
    for key in ("successful_requests", "failed_requests", "total_requests", "max_concurrency",
                "avg_concurrency", "duration_s"):
        out[key] = NA
    try:
        doc = json.loads(text)
    except ValueError as exc:
        out["status"], out["reason"] = NA, "invalid json: %s" % exc.__class__.__name__
        return out
    out["total_requests"] = _num(_ais_total(doc, "Total Requests"))
    out["successful_requests"] = _num(_ais_total(doc, "Success Requests"))
    out["failed_requests"] = _num(_ais_total(doc, "Failed Requests"))
    out["max_concurrency"] = _num(_ais_total(doc, "Max Concurrency"))
    out["avg_concurrency"] = _num(_ais_total(doc, "Concurrency"))
    dur = str(_ais_total(doc, "Benchmark Duration"))
    m = re.match(r"([\d.]+)\s*(ms|s)", dur)
    out["duration_s"] = _num(m.group(1)) / (1000.0 if m.group(2) == "ms" else 1.0) if m else NA
    for key in ("successful_requests", "failed_requests", "total_requests", "max_concurrency"):
        if out[key] is not NA:
            out[key] = int(out[key])
    if out["successful_requests"] is NA and out["failed_requests"] is NA:
        out["status"], out["reason"] = NA, "Success/Failed Requests not found"
    return out


def parse_aisbench(case_dir) -> dict:
    """目录内 ``aisbench_result.csv`` + 任意 ``*/gsm8k.json`` 合成一份 bench dict。"""
    d = Path(case_dir)
    merged = {"engine": "aisbench", "engine_source": [], "status": NA, "reason": []}
    csvs = sorted(d.glob("aisbench_result*.csv"))
    if csvs:
        rd = read_text(csvs[0])
        if rd["ok"]:
            parsed_csv = parse_aisbench_csv(rd["text"])
            parsed_csv.pop("reason", None)
            merged.update(parsed_csv)
            merged["engine_source"].append(csvs[0].name)
        else:
            merged["reason"].append("%s: %s" % (csvs[0].name, rd["error"]))
    jsons = sorted(d.glob("**/gsm8k.json"))
    if jsons:
        rd = read_text(jsons[0])
        if rd["ok"]:
            js = parse_aisbench_json(rd["text"])
            for k, v in js.items():
                if v is not NA and (merged.get(k) is NA or k not in merged):
                    merged[k] = v
            merged["engine_source"].append(str(jsons[0].relative_to(d)).replace("\\", "/"))
        else:
            merged["reason"].append("%s: %s" % (jsons[0].name, rd["error"]))
    if merged.get("mean_ttft_ms", NA) is not NA:
        merged["status"] = "ok"
    if merged["status"] is NA:
        merged["reason"] = "; ".join(merged["reason"]) or "no aisbench_result.csv / gsm8k.json"
    else:
        merged["reason"] = None
    return merged


def parse_vllm_bench_result_json(text: str) -> dict:
    """``vllm bench serve --save-result`` 落的 JSON：取每请求 ``e2els`` / ``ttfts`` 算**精确**平均并发。

    Little 定律的估算值（successful × mean_e2el / duration）在这里换成实测：
    ``avg_concurrency = Σe2el / duration``。缺数组 → ``not_available``。
    """
    out = {"status": NA, "reason": None, "avg_concurrency": NA, "sample_count": NA}
    try:
        doc = json.loads(text)
    except ValueError as exc:
        out["reason"] = "invalid json: %s" % exc.__class__.__name__
        return out
    e2els, dur = doc.get("e2els"), _num(doc.get("duration"))
    if not isinstance(e2els, list) or not e2els or dur is None or dur <= 0:
        out["reason"] = "no per-request e2els / duration"
        return out
    total = sum(x for x in (_num(v) for v in e2els) if x is not None)
    out.update({"status": "ok", "avg_concurrency": total / dur, "sample_count": len(e2els)})
    return out


# ---------------------------------------------------------------------------
# AIPerf（静态实现：本机未安装 aiperf，只有合成样例覆盖）
# ---------------------------------------------------------------------------
def parse_aiperf_summary(doc) -> dict:
    """AIPerf ``profile_export_aiperf_aggregate.json`` → bench dict（容忍多种形状）。

    接受三种形状：``[{"Name":..,"Unit":..,"Average":..}, ...]``、
    ``{"<metric name>": {"unit":..,"avg":..}}``、``{"input_config":..,"records":[...]}``。
    指标名按关键词归一（Time To First Token / Request Latency / Num Requests ...）。
    """
    out = {"engine": "aiperf", "status": NA, "reason": None}
    for key in ("successful_requests", "failed_requests", "mean_ttft_ms", "mean_e2el_ms",
                "duration_s", "max_concurrency", "avg_concurrency", "output_throughput"):
        out[key] = NA
    if isinstance(doc, str):
        try:
            doc = json.loads(doc)
        except ValueError as exc:
            out["reason"] = "invalid json: %s" % exc.__class__.__name__
            return out
    if isinstance(doc, dict):
        doc = doc.get("records") or doc.get("aggregate") or doc
    if not isinstance(doc, (list, dict)):
        out["reason"] = "unrecognized aiperf summary shape"
        return out
    flat = {}
    if isinstance(doc, list):
        for rec in doc:
            if isinstance(rec, dict) and "Name" in rec:
                stats = {k.lower(): _num(v) for k, v in rec.items() if k != "Name"}
                flat[str(rec["Name"]).lower()] = stats
    else:
        for name, stats in doc.items():
            if isinstance(stats, dict):
                flat[str(name).lower()] = {k.lower(): _num(v) for k, v in stats.items()}
    want = {
        "successful_requests": ("num requests successful", "requests successful"),
        "failed_requests": ("num requests failed", "requests failed"),
        "mean_ttft_ms": ("time to first token",),
        "mean_e2el_ms": ("request latency",),
        "output_throughput": ("output token throughput",),
        "request_throughput": ("request throughput",),
    }
    for key, prefixes in want.items():
        for name, stats in flat.items():
            if any(name.startswith(p) for p in prefixes):
                v = stats.get("avg", stats.get("average", stats.get("mean", stats.get("value"))))
                if v is not None:
                    out[key] = v
                break
    for key in ("successful_requests", "failed_requests"):
        if out[key] is not NA:
            out[key] = int(out[key])
    for key in ("mean_ttft_ms", "mean_e2el_ms"):
        if out[key] is not NA and out[key] < 1000:
            out[key] *= 1000.0  # 秒 → 毫秒
    if out["mean_ttft_ms"] is not NA or out["successful_requests"] is not NA:
        out["status"] = "ok"
    else:
        out["reason"] = "no TTFT / request-count records found"
    return out


# ---------------------------------------------------------------------------
# Mooncake master / MemCache MetaService → 统一的"池快照"
# ---------------------------------------------------------------------------
_Mooncake = {
    "allocated_bytes": ("master_allocated_bytes", "memcache_allocated_bytes"),
    "total_bytes": ("master_total_capacity_bytes", "memcache_dram_total_bytes", "dram_total_bytes"),
    "file_allocated_bytes": ("master_allocated_file_size_bytes", "memcache_ssd_allocated_bytes"),
    "active_clients": ("master_active_clients", "memcache_active_clients"),
    "evicted_bytes": ("master_evicted_size_bytes",),
    "evictions": ("master_successful_evictions_total",),
    "promotion_completed": ("master_promotion_completed_total",),
    "gets": ("total_get_nums_",),
    "mount_requests": ("master_mount_segment_requests_total",),
    "mount_failures": ("master_mount_segment_failures_total",),
    "key_count": ("master_key_count",),
}


def parse_pool_metrics(text: str) -> dict:
    """master / meta 的 Prometheus 文本 → 池快照 dict。"""
    parsed = parse_prometheus_text(text)
    out = {"backend": None, "source": "prometheus", "source_names": {}, "status": NA, "reason": None}
    for key, names in _Mooncake.items():
        v, used = pick(parsed, *names)
        out[key] = v if v is not None else NA
        if used:
            out["source_names"][key] = used
    segs = metric_values(parsed, "segment_total_capacity_bytes")
    out["segment_count"] = len(segs) if segs else NA
    out["segment_capacity_sum"] = sum(segs) if segs else NA
    if any(v is not NA for v in (out["allocated_bytes"], out["total_bytes"], out["active_clients"])):
        out["status"] = "ok"
    else:
        out["reason"] = "no master_* / memcache_* pool metrics"
    if out["total_bytes"] is not NA:
        out["backend"] = "mooncake" if out["source_names"].get("total_bytes", "").startswith("master_") else "memcache"
    return out


_AUDIT_KV = re.compile(r"\b(keys|evict|rewarm|rewarm_fail|rewarm_bytes_total|flush_blobs|flush_bytes|"
                       r"get_hit_dram|get_hit_ssd|alloc_req|alloc_success|alloc_fail|get_req|get_success|"
                       r"mount_req|mount_success|mount_fail|unmount_req|unmount_success)=(\d+)")
_AUDIT_PAIR = re.compile(
    r"\b(hbm_used|dram_used|ssd_used)=([0-9.]+[A-Za-z]*)/([0-9.]+[A-Za-z]*)")
_AUDIT_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def parse_memcache_audit(text: str) -> list:
    """MemCache MetaService audit 时间序列 → ``[{ts, fields..., dram_used, dram_total, ...}]``。"""
    series = []
    for line in text.splitlines():
        if "Metrics summary" not in line:
            continue
        rec = {}
        for k, v in _AUDIT_KV.findall(line):
            rec.setdefault(k, int(v))  # 同一行重复出现取第一组
        for key, used, total in _AUDIT_PAIR.findall(line):
            # dram_used=A/B → dram_used=A、dram_total=B；A/B 可能是 0B/320GiB 或纯字节
            base = key[:-len("_used")]
            used_b, total_b = _size_to_bytes(used), _size_to_bytes(total)
            if used_b is not None:
                rec.setdefault(key, used_b)
            if total_b is not None:
                rec.setdefault(base + "_total", total_b)
        m = _AUDIT_TS.match(line.strip())
        rec["ts"] = m.group(1) if m else NA
        series.append(rec)
    return series


def audit_snapshot(rec: dict) -> dict:
    """audit 单条记录 → 池快照（与 master 快照同键，便于 judge 统一处理）。"""
    out = {"backend": "memcache", "source": "meta_audit", "source_names": {}, "status": NA,
           "reason": None, "ts": rec.get("ts", NA)}
    g = lambda k: rec.get(k, NA)  # noqa: E731
    out.update({
        "allocated_bytes": g("dram_used"), "total_bytes": g("dram_total"),
        "file_allocated_bytes": g("ssd_used"), "ssd_total_bytes": g("ssd_total"),
        "active_clients": g("mount_success"), "mount_requests": g("mount_req"),
        "mount_success": g("mount_success"), "mount_failures": g("mount_fail"),
        "key_count": g("keys"), "evict_count": g("evict"), "flush_count": g("flush_blobs"),
        "rewarm_count": g("rewarm"), "get_hit_dram": g("get_hit_dram"), "get_hit_ssd": g("get_hit_ssd"),
        "alloc_count": g("alloc_req"), "alloc_success": g("alloc_success"), "alloc_fail": g("alloc_fail"),
    })
    if out["allocated_bytes"] is not NA or out["mount_success"] is not NA:
        out["status"] = "ok"
    else:
        out["reason"] = "audit record has neither dram_used nor mount counters"
    return out


def parse_capacity_txt(text: str) -> dict:
    """MemCache ``capacity.txt``（``dram_pool_gib = 320`` 形式）。

    ``dram_pool_gib`` 是**配置值**，只放进 ``configured_total_bytes``，不冒充实测总量。
    """
    out = {"backend": "memcache", "source": "capacity_txt", "source_names": {}, "status": NA,
           "reason": None}
    vals = {}
    for key, val in re.findall(r"^\s*([a-z_]+)\s*[:=]\s*([\d.]+)\s*$", text, re.M):
        vals.setdefault(key, _num(val))
    out["configured_total_bytes"] = (vals["dram_pool_gib"] * GIB
                                     if "dram_pool_gib" in vals else NA)
    out["mount_requests"] = vals.get("mount_req", NA)
    out["mount_success"] = vals.get("mount_success", NA)
    out["active_clients"] = out["mount_success"]
    for key in ("allocated_bytes", "total_bytes", "file_allocated_bytes"):
        out[key] = NA
    if out["mount_success"] is not NA:
        out["status"] = "partial"
        out["reason"] = "capacity.txt carries mount counters only; no measured dram usage"
    else:
        out["reason"] = "no dram_pool_gib / mount_* keys"
    return out


def parse_counter_snapshot(text: str) -> dict:
    """AISBench 流程落盘的 ``before.json`` / ``after.json``（``cal_prefix_hit_rate.py`` 的快照）。

    形状：``[{"host:port": {"<engine>": n}}, ...]`` 四项依次是
    ``(普通 queries, external queries, 普通 hits, external hits)``。
    返回 ``{"status", "endpoints": {"host:port": {"<engine>": {四个计数}}}, "reason"}``。
    """
    out = {"status": NA, "reason": None, "endpoints": {}}
    try:
        doc = json.loads(text)
    except ValueError as exc:
        out["reason"] = "invalid json: %s" % exc.__class__.__name__
        return out
    if not isinstance(doc, list) or len(doc) < 4:
        out["reason"] = "expected list of 4 counter dicts"
        return out
    keys = ("local_queries", "external_queries", "local_hits", "external_hits")
    for idx, part in enumerate(doc[:4]):
        if not isinstance(part, dict):
            continue
        for endpoint, engines in part.items():
            if not isinstance(engines, dict):
                continue
            for engine, value in engines.items():
                rec = out["endpoints"].setdefault(endpoint, {}).setdefault(str(engine), {})
                v = _num(value)
                rec[keys[idx]] = v if v is not None else NA
    if not out["endpoints"]:
        out["reason"] = "no endpoint counters"
        return out
    out["status"] = "ok"
    return out


def snapshot_to_engine(snap: dict, role: str = "P") -> dict:
    """把计数快照聚合成与 :func:`aggregate_engine` 同形的结构（只有 external/本地 counter）。"""
    recs = [e for engines in snap.get("endpoints", {}).values() for e in engines.values()]
    agg = {"status": snap.get("status", NA), "reason": snap.get("reason"),
           "source": "aisbench_counter_snapshot", "role_assumed": role,
           "endpoints": {"P": [], "D": [], "?": []}, "per_file": []}
    agg["endpoints"][role] = list(snap.get("endpoints", {}).keys())
    for r in ("P", "D", "?"):
        agg[r] = {"count": len(recs) if r == role else 0}
        for key in ("external_hits", "external_queries", "local_hits", "local_queries"):
            agg[r][key] = _sum_or_na([e.get(key) for e in recs]) if r == role else NA
        agg[r].update({"num_preemptions": NA, "kv_cache_usage_perc": NA, "last_ts": NA})
    return agg


# ---------------------------------------------------------------------------
# 主机侧：npu-smi 与 /proc/meminfo
# ---------------------------------------------------------------------------
_SMI_NPU = re.compile(
    r"^\|\s*(\d+)\s+(\S+)\s*\|\s*(\w+)\s*\|\s*([\d.]+|-)\s+(-?[\d.]+)\s+(\d+)\s*/\s*(\d+)\s*\|")
_SMI_CHIP = re.compile(
    r"^\|\s*(\d+)\s+(\d+)\s*\|\s*([0-9A-Fa-f:.]+)\s*\|\s*([\d.]+|-)\s+([\d.]+|-)\s*/\s*([\d.]+|-)\s+"
    r"([\d.]+|-)\s*/\s*([\d.]+|-)\s*\|")
_SMI_KV_LINE = re.compile(r"^(AICore\(%\)|HBM-Usage\(MB\)|Power\(W\)|Temp\(C\))\s*:\s*(.+)$")


def _f(v):
    return None if v in ("-", "[N/A]", "") else _num(v)


def parse_npu_smi(text: str) -> dict:
    """解析 ``npu-smi info`` 表格或 usage 列表 → ``{"devices": [...], "status", "reason"}``。"""
    devices = []
    npu_rows = {}  # index → row
    for line in text.splitlines():
        m = _SMI_NPU.match(line)
        if m:
            npu_rows[m.group(1)] = {
                "npu": int(m.group(1)), "name": m.group(2), "health": m.group(3),
                "power_w": _f(m.group(4)), "temp_c": _f(m.group(5)),
                "hugepages_used": int(m.group(6)), "hugepages_total": int(m.group(7)), "chips": []}
            continue
        m = _SMI_CHIP.match(line)
        if m and m.group(1) in npu_rows:
            npu_rows[m.group(1)]["chips"].append({
                "device": int(m.group(2)), "bus_id": m.group(3), "aicore_pct": _f(m.group(4)),
                "hbm_used_mb": _f(m.group(5)), "hbm_total_mb": _f(m.group(6)),
                "hbm_pct": _f(m.group(7)), "hbm_pct_total": _f(m.group(8))})
    if npu_rows:
        devices = [npu_rows[k] for k in sorted(npu_rows, key=int)]
    else:
        # 列表形式：每块卡一段 "AICore(%) : 12   HBM-Usage(MB) : 16384 / 65536"，遇到 HBM-Usage 即结束一块
        kv = {}
        for line in text.splitlines():
            m = _SMI_KV_LINE.match(line.strip())
            if not m:
                continue
            kv[m.group(1)] = m.group(2).strip()
            hbm = re.search(r"([\d.]+)\s*/\s*([\d.]+)", kv.get("HBM-Usage(MB)", ""))
            if m.group(1) != "HBM-Usage(MB)" or not hbm:
                continue

            def first(key):
                val = kv.get(key, "")
                return _f(val.split()[0]) if val.split() else None

            devices.append({
                "npu": len(devices), "name": NA, "health": NA,
                "power_w": first("Power(W)"), "temp_c": first("Temp(C)"),
                "hbm_used_mb": _f(hbm.group(1)), "hbm_total_mb": _f(hbm.group(2)),
                "aicore_pct": first("AICore(%)")})
            kv = {}
    if not devices:
        return {"devices": [], "status": NA, "reason": "no npu-smi rows recognized"}
    return {"devices": devices, "status": "ok", "reason": None}


def parse_meminfo(text: str) -> dict:
    """``/proc/meminfo`` → ``{"mem_available_bytes","mem_total_bytes","status","reason"}``（kB→bytes）。"""
    out = {"mem_available_bytes": NA, "mem_total_bytes": NA, "status": NA, "reason": None}
    for key, label in (("mem_available_bytes", "MemAvailable"), ("mem_total_bytes", "MemTotal")):
        m = re.search(r"^%s:\s+(\d+)\s*kB" % label, text, re.M)
        if m:
            out[key] = int(m.group(1)) * 1024
    if out["mem_available_bytes"] is NA:
        out["reason"] = "MemAvailable not found"
    else:
        out["status"] = "ok"
    return out


# ---------------------------------------------------------------------------
# 错误码哨兵
# ---------------------------------------------------------------------------
SENTINEL_CODES = ("-800", "-707", "-12", "-3004")
_SENT_BEFORE = re.compile(  # 关键字在前：ret=-800 / error code: -12 / register failed -3004
    r"(?<![\w.])(?:ret|rc|errno|err(?:or)?[_ ]?code|code|result|error|err|fail(?:ed|ure)?)\D{0,16}?"
    r"-(800|707|12|3004)(?![\d.])", re.I)
_SENT_AFTER = re.compile(  # 码在前：-800 TRANSFER_FAIL / -3004 register fail
    r"(?<![\d.])-(800|707|3004)(?![\d.])\D{0,24}(?:fail|error|timeout)", re.I)


def scan_sentinels(text: str) -> dict:
    """扫描错误码哨兵，返回 ``{"-800": n, ...}``（只列出命中的码）。

    ``-12`` 只认"关键字在前"的写法（``ret=-12`` / ``code: -12``），避免把普通的 -12 当哨兵。
    """
    counts = {}
    for line in text.splitlines():
        codes = set(m.group(1) for m in _SENT_BEFORE.finditer(line))
        codes |= set(m.group(1) for m in _SENT_AFTER.finditer(line))
        for code in codes:
            key = "-" + code
            counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# 角色判定与整目录装载
# ---------------------------------------------------------------------------
def role_of(basename: str) -> str:
    """metrics 文件名 → ``P`` / ``D`` / ``?``。

    规则（与 analyze.py 一致）：``P_NODE_IP`` / ``_P_<port>`` → P；``D_NODE_IP`` / ``_D_<port>`` → D；
    ``rank<port>`` 或结尾端口：8199–8210、6700–6710 → P，6800–6810 → D；其余 ``?``。
    """
    b = os.path.basename(basename)
    # 角色标记后是"主机_端口"：主机可以是带点的 IP 或主机名（metrics_post_P_10.0.0.1_8100.log）
    if "P_NODE_IP" in b or re.search(r"_P_[A-Za-z0-9_.\-]+_\d+(\.log|\.txt)$", b):
        return "P"
    if "D_NODE_IP" in b or re.search(r"_D_[A-Za-z0-9_.\-]+_\d+(\.log|\.txt)$", b):
        return "D"
    m = re.search(r"rank(\d+)", b)
    if m:
        port = int(m.group(1))
        if 8199 <= port <= 8210 or 6700 <= port <= 6710:
            return "P"
        if 6800 <= port <= 6810:
            return "D"
    m = re.search(r"_(\d+)\.log$", b)
    if m:
        port = int(m.group(1))
        if 8199 <= port <= 8210 or 6700 <= port <= 6710:
            return "P"
        if 6800 <= port <= 6810:
            return "D"
    return "?"


def _glob(d: Path, *patterns):
    files = []
    for pat in patterns:
        for f in sorted(glob.glob(str(d / pat))):
            if f not in files:
                files.append(f)
    return files


_PHASE = re.compile(r"_(pre|post)_", re.I)


def _phase_of(path: str) -> str:
    m = _PHASE.search(os.path.basename(path))
    return m.group(1).lower() if m else "?"


def _load(path, fn):
    rd = read_text(path)
    if not rd["ok"]:
        return {"status": NA, "reason": rd["error"], "file": os.path.basename(str(path))}
    out = fn(rd["text"])
    out["file"] = os.path.basename(str(path))
    out["encoding"] = rd["encoding"]
    return out


def _sum_or_na(values):
    vals = [v for v in values if v is not NA and v is not None]
    return sum(vals) if vals else NA


def _max_or_na(values):
    vals = [v for v in values if v is not NA and v is not None]
    return max(vals) if vals else NA


def aggregate_engine(snapshots: list) -> dict:
    """把同相位的多个引擎快照按角色聚合；P / D 分开，``?`` 角色不进 P。"""
    out = {"status": "ok" if snapshots else NA, "reason": None if snapshots else "no engine metrics files",
           "endpoints": {r: [] for r in ("P", "D", "?")}, "per_file": []}
    if snapshots and all(s.get("status") == NA for s in snapshots):
        out["status"], out["reason"] = NA, "all engine metrics files unreadable"
    for role in ("P", "D", "?"):
        group = [s for s in snapshots if s.get("role") == role]
        out["endpoints"][role] = [s.get("file") for s in group]
        out[role] = {
            "count": len(group),
            "external_hits": _sum_or_na([s.get("external_hits") for s in group]),
            "external_queries": _sum_or_na([s.get("external_queries") for s in group]),
            "local_hits": _sum_or_na([s.get("local_hits") for s in group]),
            "local_queries": _sum_or_na([s.get("local_queries") for s in group]),
            "num_preemptions": _sum_or_na([s.get("num_preemptions") for s in group]),
            "kv_cache_usage_perc": _max_or_na([s.get("kv_cache_usage_perc") for s in group]),
            "last_ts": _max_or_na([s.get("last_ts") for s in group]),
        }
    out["per_file"] = [{k: s.get(k) for k in ("file", "role", "external_hits", "external_queries",
                                                "num_preemptions", "kv_cache_usage_perc", "status")}
                       for s in snapshots]
    return out


def _bench_start_key(bench: dict):
    ts = bench.get("first_log_ts")
    if ts is NA or not ts:
        return None
    try:
        mo, d, h, mi, s = re.match(r"(\d+)-(\d+)\s+(\d+):(\d+):(\d+)", ts).groups()
        return tuple(int(x) for x in (mo, d, h, mi, s))
    except (AttributeError, ValueError):
        return None


def _audit_ts_key(ts):
    try:
        y, mo, d, h, mi, s = re.match(r"(\d+)-(\d+)-(\d+)\s+(\d+):(\d+):(\d+)", ts).groups()
        return tuple(int(x) for x in (mo, d, h, mi, s))
    except (AttributeError, ValueError, TypeError):
        return None


def _audit_pre_post(series: list, bench: dict):
    """audit 时间序列 → (pre, post)。pre = bench 开始前最后一条；判不出时间则取第一条。"""
    if not series:
        return None, None
    post = series[-1]
    start = _bench_start_key(bench or {})
    pre = series[0]
    if start:
        earlier = [r for r in series if (_audit_ts_key(r.get("ts")) or (99,)) <= start]
        pre = earlier[-1] if earlier else series[0]
    return pre, post


def derive_ratios(pre: dict, post: dict, tier: str = None) -> dict:
    """由池快照 pre/post 推导守门量里的换出比与回捞比。

    口径（工程假设，设计只钉了阈值未钉来源，见 REPORT.md）：
    * 换出比 = 被挤出 DRAM 层的量 / 写入总量。MemCache audit：``Δ(evict+flush_blobs)/Δ(alloc_req+evict+flush_blobs)``；
      Mooncake：``Δevicted_bytes/(Δallocated_bytes+Δevicted_bytes)``。
    * 回捞比 = 从慢层（SSD）读回的比例。MemCache audit：``Δ(get_hit_ssd+rewarm)/Δ(get_hit_dram+get_hit_ssd+rewarm)``；
      Mooncake：``Δpromotion_completed/Δtotal_get_nums_``。
    分母 ≤ 0 或来源缺失 → ``not_available``。带 SSD 层（三级池）时换出是按设计行为，
    ``swap_out_ratio`` 标 ``not_applicable``，只算回捞比。
    """

    def na(reason):
        return {"value": NA, "reason": reason, "source": None}

    def ratio(num_parts, den_parts, source, formula):
        nums, dens = [], []
        for part in num_parts:
            a, b = part.get("pre", NA), part.get("post", NA)
            if a is NA or b is NA:
                return na("missing counter %s" % part["name"])
            nums.append(b - a)
        for part in den_parts:
            a, b = part.get("pre", NA), part.get("post", NA)
            if a is NA or b is NA:
                return na("missing counter %s" % part["name"])
            dens.append(b - a)
        den = sum(dens)
        if den <= 0:
            return na("non-positive denominator (%s)" % formula)
        return {"value": sum(nums) / den, "reason": None, "source": source,
                "formula": formula, "numerator": sum(nums), "denominator": den}

    def g(snap, key):
        return snap.get(key, NA) if snap else NA

    out = {"swap_out_ratio": na("no pool snapshot"), "load_back_ratio": na("no pool snapshot"),
           "tier": tier}
    if not pre or not post:
        return out
    is_memcache = post.get("source") == "meta_audit" or pre.get("source") == "meta_audit"
    if is_memcache:
        if tier == "ssd":
            out["swap_out_ratio"] = {"value": "not_applicable", "reason": "ssd tier: offload is by design",
                                     "source": "meta_audit"}
        else:
            out["swap_out_ratio"] = ratio(
                [{"name": "evict", "pre": g(pre, "evict_count"), "post": g(post, "evict_count")},
                 {"name": "flush_blobs", "pre": g(pre, "flush_count"), "post": g(post, "flush_count")}],
                [{"name": "alloc_req", "pre": g(pre, "alloc_count"), "post": g(post, "alloc_count")},
                 {"name": "evict", "pre": g(pre, "evict_count"), "post": g(post, "evict_count")},
                 {"name": "flush_blobs", "pre": g(pre, "flush_count"), "post": g(post, "flush_count")}],
                "meta_audit", "d(evict+flush_blobs)/d(alloc_req+evict+flush_blobs)")
        out["load_back_ratio"] = ratio(
            [{"name": "get_hit_ssd", "pre": g(pre, "get_hit_ssd"), "post": g(post, "get_hit_ssd")},
             {"name": "rewarm", "pre": g(pre, "rewarm_count"), "post": g(post, "rewarm_count")}],
            [{"name": "get_hit_dram", "pre": g(pre, "get_hit_dram"), "post": g(post, "get_hit_dram")},
             {"name": "get_hit_ssd", "pre": g(pre, "get_hit_ssd"), "post": g(post, "get_hit_ssd")},
             {"name": "rewarm", "pre": g(pre, "rewarm_count"), "post": g(post, "rewarm_count")}],
            "meta_audit", "d(get_hit_ssd+rewarm)/d(get_hit_dram+get_hit_ssd+rewarm)")
        return out
    # Mooncake master
    if tier == "ssd":
        out["swap_out_ratio"] = {"value": "not_applicable", "reason": "ssd tier: offload is by design",
                                 "source": "master_metrics"}
    else:
        out["swap_out_ratio"] = ratio(
            [{"name": "master_evicted_size_bytes", "pre": g(pre, "evicted_bytes"), "post": g(post, "evicted_bytes")}],
            [{"name": "master_allocated_bytes", "pre": g(pre, "allocated_bytes"), "post": g(post, "allocated_bytes")},
             {"name": "master_evicted_size_bytes", "pre": g(pre, "evicted_bytes"), "post": g(post, "evicted_bytes")}],
            "master_metrics", "d(master_evicted_size_bytes)/d(master_allocated_bytes+master_evicted_size_bytes)")
    out["load_back_ratio"] = ratio(
        [{"name": "master_promotion_completed_total", "pre": g(pre, "promotion_completed"),
          "post": g(post, "promotion_completed")}],
        [{"name": "total_get_nums_", "pre": g(pre, "gets"), "post": g(post, "gets")}],
        "master_metrics", "d(master_promotion_completed_total)/d(total_get_nums_)")
    return out


def _detect_tier(post: dict) -> str:
    if not post:
        return None
    fa = post.get("file_allocated_bytes")
    if fa is not NA and fa and fa > 0:
        return "ssd"
    return "dram"


def load_case(case_dir, nopool_dir=None, expect=None) -> dict:
    """把一个结果目录装成 judge 需要的 ``run`` dict（只读，不改任何输入文件）。

    目录布局兼容三套样例：128K（``bench_<case>.log`` + ``metrics_*_pre|post_rank*.log`` +
    ``metrics_*_pre|post_master.log``）、1M（``metrics_pre|post_master.log``）、
    MemCache（``*_P_NODE_IP_8199.log`` / ``*_D_NODE_IP_6800.log`` + ``audit_*.log`` + ``capacity.txt``），
    以及本包 ``99_collect.sh`` 回传的布局（``endpoints.json`` + 同名规则）。
    """
    d = Path(case_dir)
    exp = dict(expect or {})
    run = {"schema": SCHEMA, "case": {"name": d.name, "dir": str(d)},
           "pool": {}, "nopool": {}, "expect": exp}

    # ---- bench / warmup（先给"未采到"的占位，任何分支都不会让这个键缺席）
    run["pool"]["bench"] = {"engine": NA, "status": NA, "reason": "no bench log / aisbench_result.csv"}
    bench_files = [f for f in _glob(d, "bench_*.log") if not re.search(r"bench_(stdout|summary)", os.path.basename(f))]
    if bench_files:
        run["pool"]["bench"] = _load(bench_files[0], parse_bench_text)
        # 同目录的 vllm bench 结果 JSON：只用来取精确平均并发（见 parse_vllm_bench_result_json）
        tag = re.sub(r"^bench_", "", os.path.basename(bench_files[0])).rsplit(".", 1)[0]
        for cand in _glob(d, "bench_%s*.json" % re.escape(tag.split("_CC")[0])):
            rd = read_text(cand)
            if not rd["ok"]:
                continue
            extra = parse_vllm_bench_result_json(rd["text"])
            if extra["status"] == "ok":
                run["pool"]["bench"]["avg_concurrency"] = extra["avg_concurrency"]
                run["pool"]["bench"]["avg_concurrency_source"] = os.path.basename(cand)
                run["pool"]["bench"]["exact_sample_count"] = extra["sample_count"]
                break
    elif _glob(d, "aisbench_result*.csv"):
        run["pool"]["bench"] = parse_aisbench(d)
    else:
        # AIPerf：run_bench.sh 把 profile_export_aiperf*.json 存成 bench_<tag>_aiperf.json
        aiperf_files = _glob(d, "bench_*aiperf*.json")
        if aiperf_files:
            run["pool"]["bench"] = _load(aiperf_files[0], parse_aiperf_summary)
        else:
            run["pool"]["bench"]["reason"] += "; no bench_*aiperf*.json"
    warm_files = _glob(d, "warmup_*.log")
    # bench 日志是 aiperf 的 stdout（没有结果块）时，用旁边的结果 JSON 顶上
    if bench_files and run["pool"]["bench"].get("status") == NA and _glob(d, "bench_*aiperf*.json"):
        run["pool"]["bench"] = _load(_glob(d, "bench_*aiperf*.json")[0], parse_aiperf_summary)
    run["pool"]["warmup"] = _load(warm_files[0], parse_bench_text) if warm_files else {
        "status": NA, "reason": "no warmup log"}

    # ---- 引擎 metrics（按相位、按角色）
    # 文件名兼容三种样例：metrics_<case>_pre_rank6700.log / metrics_pre_rank6700.log /
    # metrics_<case>_post_P_NODE_IP_8199.log —— 按相位正则筛，master 另算
    eng = [f for f in _glob(d, "metrics_*.log", "metrics_*.txt")
           if _phase_of(f) in ("pre", "post") and "master" not in os.path.basename(f).lower()]
    phases = {"pre": [], "post": []}
    for f in eng:
        snap = _load(f, parse_engine_metrics)
        snap["role"] = exp.get("roles", {}).get(os.path.basename(f), role_of(f))
        phases.setdefault(_phase_of(f), []).append(snap)
    run["pool"]["engine_metrics"] = {p: aggregate_engine(phases.get(p, [])) for p in ("pre", "post")}
    if not eng:
        # AISBench 流程没有 metrics 文本，只有 before/after.json 计数快照
        snaps = {}
        for phase, name in (("pre", "before.json"), ("post", "after.json")):
            f = d / name
            if f.is_file():
                rd = read_text(f)
                snaps[phase] = (parse_counter_snapshot(rd["text"]) if rd["ok"]
                                else {"status": NA, "reason": rd["error"], "endpoints": {}})
        if snaps:
            run["pool"]["engine_metrics"] = {p: snapshot_to_engine(snaps.get(p, {"status": NA, "endpoints": {}}))
                                             for p in ("pre", "post")}
            run["pool"]["engine_metrics_source"] = "aisbench_counter_snapshot"
    run["endpoints"] = _load_endpoints(d, exp)

    # ---- 池快照（master / audit / capacity）
    master = [f for f in _glob(d, "metrics_*.log", "metrics_*.txt")
              if "master" in os.path.basename(f).lower() and _phase_of(f) in ("pre", "post")]
    pool_pre, pool_post = None, None
    if master:
        by_phase = {"pre": [], "post": []}
        for f in master:
            by_phase[_phase_of(f)].append(_load(f, parse_pool_metrics))
        pool_pre = by_phase["pre"][-1] if by_phase["pre"] else None
        pool_post = by_phase["post"][-1] if by_phase["post"] else None
    audits = [f for f in _glob(d, "audit_*.log") if "samples" not in os.path.basename(f).lower()]
    if audits:
        # 两种落盘形态：(a) 历史样例——一份时间序列文件；(b) 本包脚本——audit_pre_*.log / audit_post_*.log 两份快照
        by_phase = {p: [f for f in audits if _phase_of(f) == p] for p in ("pre", "post")}
        series_files = [f for f in audits if _phase_of(f) not in ("pre", "post")]
        if by_phase["post"]:
            snaps = {}
            for phase, files in by_phase.items():
                if files:
                    snaps[phase] = _audit_file_snapshot(files[-1])
            if snaps.get("post"):
                if pool_post is None:
                    pool_post = snaps["post"]
                elif pool_post.get("status") == NA:
                    merged = dict(pool_post)
                    merged.update({k: v for k, v in snaps["post"].items() if k != "file"})
                    pool_post = merged
            if snaps.get("pre") and pool_pre is None:
                pool_pre = snaps["pre"]
        elif series_files:
            rd = read_text(series_files[0])
            if rd["ok"]:
                series = parse_memcache_audit(rd["text"])
                a_pre, a_post = _audit_pre_post(series, run["pool"]["bench"])
                if a_post:
                    snap_post = audit_snapshot(a_post)
                    if pool_post is None:
                        pool_post = snap_post
                    elif pool_post.get("status") == NA:
                        # master 文件空/不可读（如 UCM 无 master）→ 用 audit 顶上
                        merged = dict(pool_post)
                        merged.update({k: v for k, v in snap_post.items() if k != "file"})
                        pool_post = merged
                if a_pre:
                    snap_pre = audit_snapshot(a_pre)
                    if pool_pre is None:
                        pool_pre = snap_pre
                run["pool"]["meta_audit_series_len"] = len(series)
            else:
                run["pool"]["meta_audit_error"] = rd["error"]
    if pool_pre is None and pool_post is None:
        caps = _glob(d, "capacity.txt")
        if caps:
            rd = read_text(caps[0])
            if rd["ok"]:
                pool_post = parse_capacity_txt(rd["text"])
                pool_post["file"] = os.path.basename(caps[0])
                pool_post["encoding"] = rd["encoding"]

    tier = _detect_tier(pool_post) if pool_post else None
    if exp.get("level") == 3 and tier is None:
        tier = "ssd"
    run["pool"]["tier"] = tier or NA
    run["pool"]["pool_metrics"] = {"pre": pool_pre, "post": pool_post}
    run["pool"]["ratios"] = derive_ratios(pool_pre, pool_post, tier)
    run["pool"]["backend"] = (pool_post or {}).get("backend") if pool_post else None
    run["pool"]["backend"] = run["pool"]["backend"] or _guess_backend(d)

    # ---- 主机侧快照
    run["pool"]["host"] = _load_host(d)

    # ---- 错误码哨兵（bench + P/D 服务日志 + master metrics）
    # scanned=0 表示一份日志都没扫到：counts 必须是 None（未采到），不能是 {} 冒充"零命中"
    sent, sent_files, examples, scanned = {}, [], [], 0
    logs = bench_files + warm_files + _glob(d, "p_*.log", "d_*.log", "proxy_*.log") + master
    for f in logs:
        try:
            if os.path.getsize(f) > 80 * 1024 * 1024:
                continue
        except OSError:
            continue
        rd = read_text(f)
        if not rd["ok"]:
            continue
        scanned += 1
        c = scan_sentinels(rd["text"])
        if c:
            sent_files.append(os.path.basename(f))
            for k, v in c.items():
                sent[k] = sent.get(k, 0) + v
            for line in rd["text"].splitlines():
                if len(examples) < 5 and scan_sentinels(line):
                    examples.append({"file": os.path.basename(f), "line": line.strip()[:300]})
    run["pool"]["sentinels"] = {"counts": sent if scanned else None, "files": sent_files,
                                "scanned": scanned, "examples": examples}
    run["pool"]["backend"] = run["pool"]["backend"] or None
    run["pool"].setdefault("engine", run["pool"]["bench"].get("engine"))

    # ---- nopool 基线
    nd = nopool_dir or _find_nopool_dir(d)
    if nd and Path(nd).is_dir():
        nb = [f for f in _glob(Path(nd), "bench_*.log") if not re.search(r"bench_(stdout|summary)", os.path.basename(f))]
        run["nopool"] = {"dir": str(Path(nd)), "bench": _load(nb[0], parse_bench_text) if nb else
                         {"status": NA, "reason": "no bench log in nopool dir"}}
    else:
        run["nopool"] = {"dir": None, "bench": {"status": NA, "reason": "no nopool baseline dir"}}

    # ---- 人工同参表（nopool_equiv.json，可选）：存在才启用 W5 闸门，旧包没有则走 legacy
    cands = [d / "nopool_equiv.json", d.parent / "nopool_equiv.json"]
    if nd:
        cands.append(Path(nd) / "nopool_equiv.json")
    for cand in cands:
        if not cand.is_file():
            continue
        rd = read_text(cand)
        if not rd["ok"]:
            run["nopool_equiv"] = {"status": NA, "reason": rd["error"]}
        else:
            try:
                run["nopool_equiv"] = json.loads(rd["text"])
            except ValueError as exc:
                run["nopool_equiv"] = {"status": NA, "reason": "invalid json: %s" % exc}
        break
    return run


def _load_endpoints(d: Path, exp: dict):
    """端点清单：优先 ``endpoints.json``（run_bench.sh 回传），其次 expect.p_instances/d_instances。"""
    out = {"P": None, "D": None, "source": None}
    ep = d / "endpoints.json"
    if ep.is_file():
        rd = read_text(ep)
        if rd["ok"]:
            try:
                doc = json.loads(rd["text"])
                out["P"] = list(doc.get("P") or [])
                out["D"] = list(doc.get("D") or [])
                out["source"] = "endpoints.json"
            except ValueError:
                pass
    if out["source"] is None:
        p, dd = exp.get("p_instances"), exp.get("d_instances")
        if p is not None and dd is not None:
            out["P"] = [None] * int(p)
            out["D"] = [None] * int(dd)
            out["source"] = "expect.p_instances/d_instances"
    return out


def _audit_file_snapshot(path) -> dict:
    """``audit_<phase>_*.log``（run_bench.sh 落的 audit 片段）→ 取最后一条 Metrics summary 的池快照。"""
    rd = read_text(path)
    if not rd["ok"]:
        return {"status": NA, "reason": rd["error"], "file": os.path.basename(str(path))}
    series = parse_memcache_audit(rd["text"])
    if not series:
        return {"status": NA, "reason": "no Metrics summary line", "file": os.path.basename(str(path))}
    snap = audit_snapshot(series[-1])
    snap["file"] = os.path.basename(str(path))
    return snap


def load_pool_snapshot(directory, phase: str):
    """从结果目录取某一相位的池快照：优先 master metrics 文本，其次 audit 片段；都没有 → None。

    文件名约定与 ``render`` 生成的脚本一致：``metrics_<phase>_master_<host>.log``、
    ``audit_<phase>_pool.log``。
    """
    d = Path(directory)
    master = sorted(f for f in _glob(d, "metrics_*.log", "metrics_*.txt")
                    if "master" in os.path.basename(f).lower() and _phase_of(f) == phase)
    if master:
        return _load(master[-1], parse_pool_metrics)
    audits = sorted(f for f in _glob(d, "audit_*.log") if _phase_of(f) == phase)
    if audits:
        return _audit_file_snapshot(audits[-1])
    return None


def _guess_backend(d: Path) -> str:
    n = d.name.lower()
    if "mooncake" in n:
        return "mooncake"
    if "memcache" in n or re.match(r"^s\d", n) or re.match(r"^r\d", n):
        return "memcache"
    if "ucm" in n:
        return "ucm"
    return None


def _find_nopool_dir(d: Path):
    for cand in (d / "nopool", d.parent / "nopool", d.parent.parent / "nopool"):
        if cand.is_dir():
            return str(cand)
    return None


def _load_host(d: Path) -> dict:
    out = {"pre": {}, "post": {}}
    files = _glob(d, "meminfo_*", "*meminfo*.txt", "npu-smi_*", "npusmi_*", "npu_smi_*")
    for f in files:
        base = os.path.basename(f)
        phase = _phase_of(base)
        if phase not in ("pre", "post"):
            continue
        host = re.sub(r"^(meminfo|npu-smi|npusmi|npu_smi)[_-]", "", re.sub(r"\.(txt|log)$", "", base))
        host = re.sub(r"_(pre|post)$", "", host, flags=re.I)
        rd = read_text(f)
        if not rd["ok"]:
            out[phase][host] = {"status": NA, "reason": rd["error"]}
            continue
        if base.lower().startswith("meminfo"):
            out[phase][host] = parse_meminfo(rd["text"])
        else:
            out[phase][host] = parse_npu_smi(rd["text"])
    return out
