# -*- coding: utf-8 -*-
"""kv_navigator.acceptance 单元测试：parsers / sanity / judge + guard / golden / render。

运行（在 仓库根目录）::

    python -m unittest discover -s kv_navigator/acceptance -t .
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

import kv_navigator.acceptance.golden as G
import kv_navigator.acceptance.judge as J
import kv_navigator.acceptance.parsers as P
import kv_navigator.acceptance.render as R
import kv_navigator.acceptance.sanity as S
from kv_navigator.acceptance.parsers import NA

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLES = REPO_ROOT / "samples"
SAMPLES_PRESENT = (SAMPLES / "04_样例日志_128K_5case").is_dir()


def tmpdir(case):
    d = Path(tempfile.mkdtemp(prefix="kv_navigator_ut_"))
    case.addCleanup(shutil.rmtree, d, ignore_errors=True)
    return d


def write(path: Path, data, enc="utf-8", bom=None, nl="\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data.replace("\n", nl).encode(enc)
    if bom:
        raw = bom + raw
    path.write_bytes(raw)
    return path


# ---------------------------------------------------------------------------
# 合成 run
# ---------------------------------------------------------------------------
def _eng(hits, queries, preem=0, usage=0.1, n=1, local_queries=None):
    # local_queries 缺省与 external_queries 相同：fixture 走 total 口径时两种分母等价。
    lq = queries if local_queries is None else local_queries
    return {"count": n, "external_hits": hits, "external_queries": queries, "external_hits_x": None,
            "local_hits": NA, "local_queries": lq, "num_preemptions": preem,
            "kv_cache_usage_perc": usage, "last_ts": NA}


def _eng_agg(p, d):
    return {"status": "ok", "reason": None, "P": p, "D": d, "?": _eng(NA, NA, NA, NA, 0),
            "endpoints": {"P": ["p.log"], "D": ["d.log"], "?": []}}


def _bench(ttft=7200.0, ok=500, failed=0, cc=3, e2el=14400.0, dur=2400.0, status="ok"):
    return {"engine": "vllm_bench_serve", "status": status, "reason": None, "successful_requests": ok,
            "failed_requests": failed, "max_concurrency": cc, "mean_ttft_ms": ttft,
            "mean_e2el_ms": e2el, "duration_s": dur, "num_prompts": ok + failed, "args": {}}


def _pool(alloc=800, total=1000, clients=32, evicted=0, gets=0, promo=0):
    return {"status": "ok", "reason": None, "source": "master_metrics", "backend": "mooncake",
            "allocated_bytes": alloc, "total_bytes": total, "active_clients": clients,
            "evicted_bytes": evicted, "gets": gets, "promotion_completed": promo,
            "segment_count": 16, "mount_success": NA, "file_allocated_bytes": 0}


def mk_run():
    """一份全部通过的最小 run（平均并发 3.0 = 目标并发 3，可信性三查全过）。"""
    pre_p = _eng(0, 1000, preem=0, usage=0.1)
    post_p = _eng(700, 2000, preem=0, usage=0.4)
    return {
        "pool": {
            "bench": _bench(), "warmup": _bench(ttft=9000.0, ok=10, failed=0, e2el=9000.0, dur=60.0),
            "engine_metrics": {"pre": _eng_agg(pre_p, _eng(50, 50)), "post": _eng_agg(post_p, _eng(100, 100))},
            "pool_metrics": {"pre": _pool(alloc=10), "post": _pool()},
            "ratios": {"swap_out_ratio": {"value": 0.0}, "load_back_ratio": {"value": 0.0}},
            "host": {"post": {"n1": {"mem_available_bytes": 10 ** 12}, "n2": {"mem_available_bytes": 2 * 10 ** 12}}},
            "sentinels": {"counts": {}, "scanned": 3}, "tier": "dram", "backend": "mooncake",
        },
        "nopool": {"dir": "nopool", "bench": _bench(ttft=22000.0, e2el=29794.95, dur=4975.74)},
        "endpoints": {"P": ["p"], "D": ["d"], "source": "endpoints.json"},
        "expect": {"pool_total_bytes": 1000, "expected_active_clients": 32},
        # W0a 需要 run_warmup_gate.sh 落盘的 W0_static.json；缺记录记 not_available，不冒充 PASS
        "stages": {"W0": {"pass": True, "checks": ["vars", "health", "cc_covers_instances"]}},
    }


def set_path(obj, dotted, value):
    parts = dotted.split(".")
    for key in parts[:-1]:
        obj = obj[key]
    obj[parts[-1]] = value
    return obj


def levels(run):
    return {i["id"]: i["level"] for i in run["items"]}


# ===========================================================================
# parsers
# ===========================================================================
class ParsersTest(unittest.TestCase):
    def test_read_text_encodings(self):
        d = tmpdir(self)
        text = "Successful requests: 500\n中文\n"
        f = write(d / "u8.log", text)
        self.assertEqual((P.read_text(f)["ok"], P.read_text(f)["encoding"]), (True, "utf-8"))
        f = write(d / "u8bom.log", text, bom=b"\xef\xbb\xbf")
        self.assertEqual(P.read_text(f)["text"], text)
        f = write(d / "u16le.log", text, enc="utf-16-le", bom=b"\xff\xfe")
        self.assertEqual(P.read_text(f)["text"], text)
        f = write(d / "u16be.log", text, enc="utf-16-be", bom=b"\xfe\xff")
        self.assertEqual(P.read_text(f)["text"], text)
        f = write(d / "gb.log", "中文 abc\n", enc="gb18030")
        self.assertEqual(P.read_text(f)["encoding"], "gb18030")
        self.assertEqual(P.read_text(d / "gb.log")["text"], "中文 abc\n")

    def test_read_text_empty_and_missing_are_not_ok(self):
        d = tmpdir(self)
        write(d / "empty.log", "")
        self.assertEqual(P.read_text(d / "empty.log")["error"], "empty_file")
        self.assertFalse(P.read_text(d / "missing.log")["ok"])

    def test_read_text_normalizes_crlf(self):
        d = tmpdir(self)
        f = write(d / "crlf.log", "a: 1\r\nb: 2\r\n", nl="")
        self.assertEqual(P.read_text(f)["text"], "a: 1\nb: 2\n")

    def test_prometheus_exact_names_and_labels(self):
        text = ('# HELP x doc\n# TYPE vllm:external_prefix_cache_hits_total counter\n'
                'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 4.46976e+07\n'
                'vllm:external_prefix_cache_hits_created{engine="0",model_name="m"} 1.79e+09\n'
                'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 63912395\n'
                'vllm:external_prefix_cache_queries_total{engine="1",model_name="m"} 100\n'
                'master_active_clients 16\nvllm:kv_cache_usage_perc{engine="0"} 0.5\n')
        p = P.parse_prometheus(text)
        self.assertEqual(p["errors"], [])
        self.assertEqual(P.metric_sum(p, "vllm:external_prefix_cache_hits_total"), 44697600.0)
        self.assertEqual(P.metric_sum(p, "vllm:external_prefix_cache_queries_total"), 63912495.0)  # 63912395 + 100
        self.assertEqual(P.metric_sum(p, "vllm:external_prefix_cache_queries_total", engine="1"), 100.0)
        self.assertIsNone(P.metric_sum(p, "vllm:external_prefix_cache_queries"))
        self.assertEqual(P.metric_max(p, "vllm:kv_cache_usage_perc"), 0.5)
        self.assertEqual(P.metric_sum(p, "master_active_clients"), 16.0)

    def test_prometheus_equals_form_and_bad_lines(self):
        p = P.parse_prometheus("vllm:external_prefix_cache_hits_total = 20505600.0\nthis is not a metric\n")
        self.assertEqual(P.metric_sum(p, "vllm:external_prefix_cache_hits_total"), 20505600.0)
        self.assertEqual(p["errors"], [2])

    def test_engine_metrics(self):
        text = ('vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 10\n'
                'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 20\n'
                'vllm:num_preemptions_total{engine="0",model_name="m"} 3\n'
                'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25\n')
        m = P.parse_engine_metrics(text)
        self.assertEqual((m["external_hits"], m["external_queries"], m["num_preemptions"]), (10.0, 20.0, 3.0))
        self.assertEqual(m["kv_cache_usage_perc"], 0.25)
        self.assertEqual(P.parse_engine_metrics("unrelated 1\n")["status"], NA)

    def test_parse_vllm_bench(self):
        text = ("INFO 11-14 14:18:50 [x] start\nNamespace(subparser='bench', num_prompts=500, max_concurrency=3, "
                "prefix_repetition_prefix_len=115200)\n  0%|          | 0/500 [00:00<?, 4.82s/it]\n"
                "============ Serving Benchmark Result ============\nSuccessful requests:                     500       \n"
                "Failed requests:                         0         \nMaximum request concurrency:             3         \n"
                "Benchmark duration (s):                  2407.69   \nRequest throughput (req/s):              0.21      \n"
                "Mean TTFT (ms):                          7213.32   \nMean E2EL (ms):                          14423.54  \n")
        b = P.parse_vllm_bench(text)
        self.assertEqual((b["successful_requests"], b["failed_requests"], b["max_concurrency"]), (500, 0, 3))
        self.assertEqual(b["mean_ttft_ms"], 7213.32)
        self.assertEqual((b["num_prompts"], b["args"]["prefix_repetition_prefix_len"]), (500, "115200"))
        self.assertEqual((b["first_log_ts"], b["last_log_ts"]), ("11-14 14:18:50", "11-14 14:18:50"))

    def test_parse_vllm_bench_missing_failed_is_not_zero(self):
        b = P.parse_vllm_bench("Serving Benchmark Result\nSuccessful requests: 10\nMean TTFT (ms): 12.0\n")
        self.assertIs(b["failed_requests"], NA)

    def test_parse_aisbench(self):
        d = tmpdir(self)
        write(d / "aisbench_result.csv",
              "model_name,total_req,max_cc,cc,TTFT avg,TTFT P90,E2E_time,E2EL avg\nm,160.0,40,33.1996,7686.9,15961.6,114.73,23807.1\n")
        write(d / "outputs" / "x" / "gsm8k.json", json.dumps({
            "Benchmark Duration": {"total": "111472.4681 ms"}, "Total Requests": {"total": 160},
            "Failed Requests": {"total": 0}, "Success Requests": {"total": 160},
            "Concurrency": {"total": 36.27}, "Max Concurrency": {"total": 40}}))
        b = P.parse_aisbench(d)
        self.assertEqual(b["engine"], "aisbench")
        self.assertEqual((b["successful_requests"], b["failed_requests"]), (160, 0))
        self.assertEqual(b["mean_ttft_ms"], 7686.9)
        self.assertEqual(b["max_concurrency"], 40)
        self.assertEqual(b["duration_s"], 114.73)          # CSV 的 E2E_time 优先；失败/成功数只来自 gsm8k.json
        self.assertEqual(sorted(b["engine_source"]), ["aisbench_result.csv", "outputs/x/gsm8k.json"])

    def test_parse_aisbench_csv_without_failed(self):
        b = P.parse_aisbench_csv("total_req,cc,TTFT avg\n160.0,33.2,7686.9\n")
        self.assertIs(b["failed_requests"], NA)
        self.assertEqual(P.parse_aisbench_csv("total_req,cc\n")["status"], NA)

    def test_parse_aiperf_summary_shapes(self):
        a = P.parse_aiperf_summary([{"Name": "Time To First Token", "Unit": "ms", "Average": 7686.9},
                                    {"Name": "Num Requests Successful", "Unit": "count", "Average": 160},
                                    {"Name": "Num Requests Failed", "Unit": "count", "Average": 0}])
        self.assertEqual((a["status"], a["mean_ttft_ms"], a["successful_requests"], a["failed_requests"]),
                         ("ok", 7686.9, 160, 0))
        b = P.parse_aiperf_summary('{"records": [{"Name": "Time to First Token", "avg": 2.5}, '
                                  '{"Name": "Request Latency", "avg": 9.0}]}')
        self.assertEqual((b["mean_ttft_ms"], b["mean_e2el_ms"]), (2500.0, 9000.0))  # 秒 → 毫秒
        self.assertEqual(P.parse_aiperf_summary("not json")["status"], NA)
        self.assertEqual(P.parse_aiperf_summary([{"Name": "Other", "avg": 1}])["status"], NA)

    def test_parse_vllm_bench_result_json(self):
        r = P.parse_vllm_bench_result_json(json.dumps({"e2els": [1.0, 2.0, 3.0], "duration": 2.0}))
        self.assertEqual((r["avg_concurrency"], r["sample_count"]), (3.0, 3))
        self.assertIs(P.parse_vllm_bench_result_json('{"duration": 1}')["avg_concurrency"], NA)

    def test_parse_pool_metrics_mooncake_and_memcache(self):
        m = P.parse_pool_metrics("master_allocated_bytes 718885487744\nmaster_total_capacity_bytes 858993459200\n"
                                 "master_active_clients 16\nmaster_evicted_size_bytes 181920912256\n"
                                 "segment_total_capacity_bytes{segment=\"a\"} 53687091200\n"
                                 "segment_total_capacity_bytes{segment=\"b\"} 53687091200\n")
        self.assertEqual((m["backend"], m["allocated_bytes"], m["total_bytes"], m["segment_count"]),
                         ("mooncake", 718885487744.0, 858993459200.0, 2))
        c = P.parse_pool_metrics("memcache_allocated_bytes 5\nmemcache_dram_total_bytes 100\n")
        self.assertEqual((c["backend"], c["allocated_bytes"], c["total_bytes"]), ("memcache", 5.0, 100.0))
        self.assertEqual(P.parse_pool_metrics("python_gc_objects 1\n")["status"], NA)

    def test_memcache_audit_series_and_snapshot(self):
        line = ("2026-11-20 19:13:35.797781 87 warning [MMC x] Metrics summary: keys=452016 evict=343095 rewarm=2 "
                "flush_blobs=0 get_hit_dram=36440 get_hit_ssd=20 dram_used=226340683776/858993459200 ssd_used=0/0 "
                "alloc_req=1840995 mount_req=16 mount_success=16 unmount_req=0 unmount_success=0\n")
        series = P.parse_memcache_audit(line + "noise\n")
        self.assertEqual(len(series), 1)
        snap = P.audit_snapshot(series[0])
        self.assertEqual(snap["allocated_bytes"], 226340683776)   # 不再是 dram_used_used
        self.assertEqual(snap["total_bytes"], 858993459200)
        self.assertEqual((snap["active_clients"], snap["evict_count"], snap["alloc_count"]), (16, 343095, 1840995))
        self.assertEqual((snap["get_hit_dram"], snap["get_hit_ssd"], snap["rewarm_count"]), (36440, 20, 2))

    def test_memcache_audit_human_units(self):
        # MemCache 3.x 的真实 audit 形如 dram_used=0B/320GiB（2026-12-27 .130 实测）。
        # 旧解析只认纯字节，导致 W1/W2 把“已采到”误判为 not_available。
        line = ("2026-12-27 14:00:01.221657 600 warning [MMC x] Metrics summary: keys=646 "
                "get_hit_dram=464 dram_used=0B/320GiB ssd_used=0B/0B "
                "mount_req=2 mount_success=2\n")
        snap = P.audit_snapshot(P.parse_memcache_audit(line)[0])
        self.assertEqual(snap["allocated_bytes"], 0)
        self.assertEqual(snap["total_bytes"], 320 * (1 << 30))
        self.assertEqual(snap["active_clients"], 2)
        line2 = ("2026-12-27 14:00:01.221657 [MMC x] Metrics summary: "
                 "dram_used=1.5GiB/320GiB mount_success=2\n")
        snap2 = P.audit_snapshot(P.parse_memcache_audit(line2)[0])
        self.assertEqual(snap2["allocated_bytes"], int(1.5 * (1 << 30)))
        self.assertEqual(snap2["total_bytes"], 320 * (1 << 30))

    def test_capacity_txt_is_config_not_measurement(self):
        c = P.parse_capacity_txt("dram_pool_gib = 320\nmount_req = 16\nmount_success = 16\n")
        self.assertEqual(c["configured_total_bytes"], 320 * (1 << 30))
        self.assertIs(c["total_bytes"], NA)
        self.assertEqual(c["active_clients"], 16)

    def test_npu_smi_and_meminfo(self):
        table = ("| NPU     Name              | Health        | Power(W)     Temp(C)           Hugepages-Usage(page) |\n"
                 "| 0       910B              | OK            | 107.6        46                0     / 0             |\n"
                 "| 0       0                 | 0000:C1:00.0  | 0            0    / 65536       0     / 0           |\n")
        npu = P.parse_npu_smi(table)["devices"][0]
        self.assertEqual((npu["health"], npu["power_w"], npu["hugepages_used"], npu["hugepages_total"]),
                         ("OK", 107.6, 0, 0))
        d = npu["chips"][0]                                                # HBM 在芯片行
        self.assertEqual((d["hbm_used_mb"], d["hbm_total_mb"], d["aicore_pct"]), (0.0, 65536.0, 0.0))
        lst = P.parse_npu_smi("NPU 0\nAICore(%) : 12\nHBM-Usage(MB) : 16384 / 65536\n")["devices"][0]
        self.assertEqual((lst["aicore_pct"], lst["hbm_used_mb"]), (12.0, 16384.0))
        self.assertEqual(P.parse_npu_smi("nothing")["status"], NA)
        m = P.parse_meminfo("MemTotal:       3000000000 kB\nMemAvailable:    2300000000 kB\n")
        self.assertEqual(m["mem_available_bytes"], 2300000000 * 1024)
        self.assertIs(P.parse_meminfo("MemTotal: 1 kB")["mem_available_bytes"], NA)

    def test_scan_sentinels(self):
        bad = ("INFO ret=-800 TRANSFER_FAIL\nfoo code: -12 bar\nbm register failed -3004\nerror -707 bad\n"
               "-800 TRANSFER_FAIL again\n")
        self.assertEqual(P.scan_sentinels(bad), {"-800": 2, "-12": 1, "-3004": 1, "-707": 1})
        # 普通数字不能误报：裸 -12、-9001、-7073、-800ms
        self.assertEqual(P.scan_sentinels("plain -12 tokens\nret=-9001\nxx -7073\nlatency -800 ms\n"), {})

    def test_role_of(self):
        self.assertEqual(P.role_of("metrics_s1_post_P_NODE_IP_8199.log"), "P")
        self.assertEqual(P.role_of("metrics_s1_post_D_NODE_IP_6800.log"), "D")
        self.assertEqual(P.role_of("metrics_post_P_10.0.0.1_8100.log"), "P")
        self.assertEqual(P.role_of("metrics_pre_rank6700.log"), "P")
        self.assertEqual(P.role_of("metrics_ucm_CC3_pre_rank6700.log"), "P")
        self.assertEqual(P.role_of("metrics_x_post_10_1_2_3_6801.log"), "D")
        self.assertEqual(P.role_of("metrics_other.log"), "?")

    def test_counter_snapshot(self):
        before = json.dumps([{"h:8000": {"0": 4719040}}, {"h:8000": {"0": 4719040}}, {"h:8000": {"0": 0}}, {"h:8000": {"0": 0}}])
        after = json.dumps([{"h:8000": {"0": 25690560}}, {"h:8000": {"0": 25690560}}, {"h:8000": {"0": 0}}, {"h:8000": {"0": 18862080}}])
        a, b = P.snapshot_to_engine(P.parse_counter_snapshot(before)), P.snapshot_to_engine(P.parse_counter_snapshot(after))
        rate = (b["P"]["external_hits"] - a["P"]["external_hits"]) / (b["P"]["external_queries"] - a["P"]["external_queries"])
        self.assertAlmostEqual(rate, 0.8994, places=3)     # 实测报告里的 89.94%
        self.assertIs(a["D"]["external_hits"], NA)
        self.assertEqual(P.parse_counter_snapshot("[]")["status"], NA)

    def test_derive_ratios(self):
        pre, post = _pool(alloc=600), _pool(alloc=718, evicted=181)
        r = P.derive_ratios(pre, post, "dram")
        self.assertAlmostEqual(r["swap_out_ratio"]["value"], 181 / (118 + 181))
        self.assertIs(r["load_back_ratio"]["value"], NA)          # gets 没有增量 → 分母 0
        r = P.derive_ratios(pre, post, "ssd")
        self.assertEqual(r["swap_out_ratio"]["value"], "not_applicable")
        self.assertIs(P.derive_ratios(None, None, None)["swap_out_ratio"]["value"], NA)

    def test_derive_ratios_memcache(self):
        def snap(keys, evict, alloc, dram, ssd, rewarm):
            return {"source": "meta_audit", "key_count": keys, "evict_count": evict, "flush_count": 0,
                    "alloc_count": alloc, "get_hit_dram": dram, "get_hit_ssd": ssd, "rewarm_count": rewarm,
                    "allocated_bytes": 1, "total_bytes": 2}
        r = P.derive_ratios(snap(0, 0, 0, 0, 0, 0), snap(749, 343, 1092, 2800, 300, 100), "dram")
        self.assertAlmostEqual(r["swap_out_ratio"]["value"], 343 / (1092 + 343))   # Δ(evict+flush)/Δ(alloc_req+evict+flush)
        self.assertAlmostEqual(r["load_back_ratio"]["value"], 400 / 3200)

    @unittest.skipUnless(SAMPLES_PRESENT, "样例日志目录不存在")
    def test_load_case_layouts(self):
        mc = P.load_case(SAMPLES / "04_样例日志_128K_5case" / "mooncake_50G",
                         expect={"p_instances": 1, "d_instances": 1, "expected_active_clients": 16})
        self.assertTrue(mc["nopool"]["dir"].endswith("nopool"))        # 兄弟目录 nopool/ 自动找到
        self.assertEqual(mc["pool"]["backend"], "mooncake")
        self.assertEqual(mc["pool"]["tier"], "ssd")
        self.assertEqual(mc["pool"]["sentinels"]["counts"], {})       # 扫过、零命中
        self.assertGreater(mc["pool"]["sentinels"]["scanned"], 0)
        one = P.load_case(SAMPLES / "05_样例日志_1M_mooncake100G")    # metrics_pre_rank6700.log 无 case 名
        self.assertEqual(one["pool"]["engine_metrics"]["pre"]["P"]["external_queries"], 1.024029e+07)
        self.assertEqual(one["pool"]["pool_metrics"]["post"]["allocated_bytes"], 1063979027712.0)
        ucm = P.load_case(SAMPLES / "04_样例日志_128K_5case" / "UCM_64G")  # master 0 字节
        self.assertEqual(ucm["pool"]["pool_metrics"]["post"]["status"], NA)
        s1 = P.load_case(SAMPLES / "07_样例日志_memcache_11.19" / "s1_320G")  # 只有 capacity.txt
        self.assertEqual(s1["pool"]["pool_metrics"]["post"]["source"], "capacity_txt")
        self.assertIs(s1["pool"]["pool_metrics"]["post"]["total_bytes"], NA)
        self.assertEqual(s1["pool"]["sentinels"]["counts"], {})       # 扫过、零命中

    def test_load_case_empty_dir_is_all_not_available(self):
        run = P.load_case(tmpdir(self))
        self.assertIs(run["pool"]["bench"]["status"], NA)
        self.assertIsNone(run["pool"]["sentinels"]["counts"])        # 一份日志都没扫到 ≠ 零命中
        self.assertIsNone(run["nopool"]["dir"])

    def test_load_case_reads_nopool_equiv(self):
        d = tmpdir(self)
        pool = d / "results" / "pool"
        pool.mkdir(parents=True)
        (d / "results" / "nopool_equiv.json").write_text(
            '{"schema": "kv_navigator-nopool-equiv/1", "same": true}', encoding="utf-8")
        run = P.load_case(pool)
        self.assertEqual(run["nopool_equiv"], {"schema": "kv_navigator-nopool-equiv/1", "same": True})
        # 非对象 / 坏 JSON → 记 not_available，不冒充同参通过
        (d / "results" / "nopool_equiv.json").write_text("[1, 2]", encoding="utf-8")
        self.assertEqual(P.load_case(pool)["nopool_equiv"], [1, 2])


# ===========================================================================
# sanity
# ===========================================================================
class SanityTest(unittest.TestCase):
    def test_check_bench_branches(self):
        good = _bench()
        self.assertEqual(S.check_bench(good), [])
        self.assertEqual([i["check"] for i in S.check_bench(_bench(ok=0))], ["requests_positive"])
        self.assertEqual([i["check"] for i in S.check_bench(_bench(ttft=0.0))], ["ttft_positive"])
        b = _bench(); b["failed_requests"] = NA
        self.assertEqual([i["field"] for i in S.check_bench(b)], ["failed_requests"])
        b = _bench(); b["first_log_ts"], b["last_log_ts"] = "11-14 15:00:00", "11-14 14:00:00"
        self.assertEqual([i["check"] for i in S.check_bench(b)], ["timestamps_increasing"])
        self.assertEqual(S.check_bench({"status": NA, "reason": "x"})[0]["level"], "BLOCK")

    def test_engine_pair(self):
        pre, post = mk_run()["pool"]["engine_metrics"]["pre"], mk_run()["pool"]["engine_metrics"]["post"]
        self.assertEqual(S.check_engine_pair(pre, post), [])
        bad = copy.deepcopy(post); bad["P"]["external_hits"] = 5000
        self.assertEqual([i["check"] for i in S.check_engine_pair(pre, bad)], ["hits_le_queries"])
        bad = copy.deepcopy(post); bad["P"].update(external_queries=500, external_hits=400)  # 仍满足 hits ≤ queries
        self.assertEqual([i["check"] for i in S.check_engine_pair(pre, bad)], ["counter_monotonic"])
        bad = copy.deepcopy(post); bad["endpoints"]["P"] = ["p.log", "p2.log"]
        self.assertEqual([i["level"] for i in S.check_engine_pair(pre, bad)], ["RISK"])
        self.assertEqual(S.check_engine_pair(None, post)[0]["level"], "BLOCK")

    def test_pool_pair(self):
        self.assertEqual(S.check_pool_pair(_pool(), _pool()), [])
        bad = _pool(alloc=2000)
        self.assertEqual([i["check"] for i in S.check_pool_pair(None, bad)], ["allocated_le_total"])
        bad = _pool(total=0)
        self.assertEqual([i["check"] for i in S.check_pool_pair(None, bad)], ["pool_total_positive"])

    def test_check_run_and_field_ok(self):
        rep = S.check_run(mk_run())
        self.assertTrue(rep["ok"])
        run = mk_run(); set_path(run, "pool.bench.mean_ttft_ms", 0)
        rep = S.check_run(run)
        self.assertFalse(rep["ok"])
        self.assertIn("mean_ttft_ms", S.block_fields(rep["errors"]))
        self.assertFalse(S.field_ok(rep["errors"], "mean_ttft_ms"))
        self.assertTrue(S.field_ok(rep["errors"], "failed_requests"))

    def test_credibility_three_checks(self):
        c = S.credibility(_bench(), 3)
        self.assertTrue(c["ok"])
        self.assertEqual([x["id"] for x in c["checks"]], ["collected", "min_samples", "concurrency_saturated"])
        self.assertAlmostEqual(S.avg_concurrency(_bench()), 3.0)
        self.assertFalse(S.credibility(_bench(cc=40), 40)["ok"])              # 3.0 / 40 未打满
        self.assertFalse(S.credibility(_bench(ok=10), 3, min_samples=30)["ok"])  # 样本不够
        self.assertFalse(S.credibility({"status": NA}, 3)["ok"])              # 没采到
        self.assertTrue(S.credibility(_bench(cc=1), 1)["ok"])                 # 目标并发 1：打满检查不适用
        b = _bench(); b["avg_concurrency"] = 39.5
        self.assertTrue(S.credibility(b, 40)["ok"])                          # 实测平均并发优先
        self.assertIs(S.avg_concurrency({"status": NA}), NA)


# ===========================================================================
# guard
# ===========================================================================
class GuardTest(unittest.TestCase):
    def base(self):
        return {"failed": 0, "num_preemptions": 0, "swap_out_ratio": 0.01, "load_back_ratio": 0.02,
                "kv_cache_usage_perc": 0.5, "mem_available_bytes": {"a": 10, "b": 20},
                "active_clients": 32, "expected_clients": 32, "sentinels": {}}

    def ids(self, result, key):
        return [v["id"] for v in result[key]]

    def test_all_pass(self):
        g = J.guard(self.base())
        self.assertTrue(g["ok"])
        self.assertEqual(g["evaluated_count"], len(J.GUARD_RULES))
        self.assertEqual(g["skipped"], [])

    def test_each_rule_violation(self):
        cases = {"failed": 2, "num_preemptions": 1, "swap_out_ratio": 0.05, "load_back_ratio": 0.10,
                 "kv_cache_usage_perc": 0.95, "active_clients": 16, "sentinels": {"-3004": 1}}
        rule_ids = {"sentinels": "error_sentinels"}        # 输入键 → 规则 id
        for key, value in cases.items():
            rule = rule_ids.get(key, key)
            m = self.base(); m[key] = value
            g = J.guard(m)
            self.assertFalse(g["ok"], rule)
            self.assertEqual(self.ids(g, "violations"), [rule], rule)
            self.assertTrue(all(v["expected"] for v in g["violations"]))

    def test_boundary_values_pass(self):
        for rule, value in (("swap_out_ratio", 0.049), ("load_back_ratio", 0.099), ("kv_cache_usage_perc", 0.949)):
            m = self.base(); m[rule] = value
            self.assertTrue(J.guard(m)["ok"], rule)

    def test_mem_available(self):
        m = self.base(); m["mem_available_bytes"] = {"a": 10, "b": 0}
        self.assertEqual(self.ids(J.guard(m), "violations"), ["mem_available_bytes"])
        m["mem_available_bytes"] = {"a": 0, "b": -5}
        self.assertEqual(J.guard(m)["violations"][0]["actual"], {"a": 0, "b": -5})
        m["mem_available_bytes"] = {"a": NA, "b": NA}
        self.assertEqual(J.guard(m)["ok"], True)
        self.assertEqual(len(J.guard(m)["skipped"]), 2)
        m["mem_available_bytes"] = {}
        self.assertIn("mem_available_bytes", self.ids(J.guard(m), "skipped"))
        m["mem_available_bytes"] = 100
        self.assertTrue(J.guard(m)["ok"])
        m["mem_available_bytes"] = 0
        self.assertFalse(J.guard(m)["ok"])

    def test_missing_values_are_skipped_not_passed(self):
        g = J.guard({})
        self.assertTrue(g["ok"])                          # ok 只看已评估项
        self.assertEqual(g["evaluated_count"], 0)
        self.assertEqual(sorted(self.ids(g, "skipped")), sorted(J.GUARD_RULES))
        m = self.base(); m["expected_clients"] = None      # 期望不写死：不知道就不评估
        self.assertIn("active_clients", self.ids(J.guard(m), "skipped"))

    def test_ratio_dict_and_not_applicable(self):
        m = self.base(); m["swap_out_ratio"] = {"value": 0.2, "formula": "x/y", "source": "s"}
        v = J.guard(m)["violations"][0]
        self.assertEqual((v["id"], v["evidence"]["formula"]), ("swap_out_ratio", "x/y"))
        m["swap_out_ratio"] = {"value": "not_applicable"}
        g = J.guard(m)
        self.assertTrue(g["ok"])
        self.assertEqual(g["skipped"][0]["reason"], "not_applicable")
        m["swap_out_ratio"] = {"value": NA, "reason": "no snapshot"}
        self.assertIn("swap_out_ratio", self.ids(J.guard(m), "skipped"))

    def test_sentinels_none_vs_empty(self):
        m = self.base(); m["sentinels"] = None             # 没扫过 ≠ 零命中
        self.assertIn("error_sentinels", self.ids(J.guard(m), "skipped"))
        m["sentinels"] = {"-800": 0}
        self.assertTrue(J.guard(m)["ok"])

    def test_custom_limits(self):
        m = self.base(); m["swap_out_ratio"] = 0.2
        self.assertFalse(J.guard(m)["ok"])
        self.assertTrue(J.guard(m, {"swap_out_max": 0.3})["ok"])


# ===========================================================================
# judge
# ===========================================================================
class JudgeTest(unittest.TestCase):
    def test_all_pass_run(self):
        r = J.judge(mk_run())
        self.assertEqual(r["overall"], "PASS")
        self.assertIsNone(r["stopped_at"])
        self.assertEqual(r["missing"], [])
        self.assertFalse(any(i["level"] != "PASS" for i in r["items"]))
        self.assertAlmostEqual(r["summary"]["hit_rate"], 0.7)
        self.assertAlmostEqual(r["summary"]["ttft_ratio"], 7200 / 22000, places=4)   # summary 保留 4 位小数
        self.assertEqual(r["summary"]["capacity_util"], 0.8)

    def test_output_contract(self):
        r = J.judge(mk_run())
        self.assertEqual(set(r), {"overall", "overall_reason", "items", "stopped_at", "missing", "summary",
                                  "thresholds", "sanity"})
        for item in r["items"]:
            self.assertTrue({"id", "level", "actual", "expected", "evidence"} <= set(item), item)
        self.assertEqual(J.STAGES, ("W0", "W1", "W2", "W3", "W4", "W5"))

    def test_hit_rate_bands_and_scope(self):
        for hits, level in ((1000, "PASS"), (500, "PASS"), (499, "RISK"), (100, "RISK"), (99, "BLOCK")):  # Δq=1000
            run = mk_run(); set_path(run, "pool.engine_metrics.post.P.external_hits", hits)
            self.assertEqual(levels(J.judge(run))["W2_hit_rate"], level, hits)
        run = mk_run(); set_path(run, "pool.engine_metrics.pre.P.external_hits", 1000)    # 累积口径会误判为 90%
        set_path(run, "pool.engine_metrics.post.P.external_hits", 1800)
        self.assertAlmostEqual(J.judge(run)["summary"]["hit_rate"], (1800 - 1000) / (2000 - 1000))
        run = mk_run(); set_path(run, "pool.engine_metrics.post.D.external_hits", 99)      # D 侧回显不进分子
        self.assertAlmostEqual(J.judge(run)["summary"]["hit_rate"], 0.7)

    def test_hit_rate_requires_pre_delta(self):
        run = mk_run(); set_path(run, "pool.engine_metrics.pre.P.count", 0)
        r = J.judge(run)
        self.assertIs(r["summary"]["hit_rate"], NA)
        self.assertIn("W2_hit_rate", [m["id"] for m in r["missing"]])
        run = mk_run(); set_path(run, "pool.engine_metrics.pre.P.external_queries", 2000)  # 增量 = 0
        set_path(run, "pool.engine_metrics.pre.P.local_queries", 2000)                    # total 分母增量也为 0
        self.assertIs(J.judge(run)["summary"]["hit_rate"], NA)

    def test_hit_rate_conditional_only_caps_risk(self):
        # 只有 external 子集分母时，不得对外称命中率/池覆盖 → 封顶 RISK
        run = mk_run()
        set_path(run, "pool.engine_metrics.pre.P.local_queries", NA)
        set_path(run, "pool.engine_metrics.post.P.local_queries", NA)
        r = J.judge(run)
        self.assertEqual(levels(r)["W2_hit_rate"], "RISK")
        item = next(i for i in r["items"] if i["id"] == "W2_hit_rate")
        self.assertEqual(item["evidence"]["caliber"], "conditional_only")
        self.assertIs(item["evidence"]["hit_rate_total"], NA)
        self.assertAlmostEqual(item["evidence"]["hit_rate_conditional"], 0.7)
        self.assertAlmostEqual(r["summary"]["hit_rate"], 0.7)
        self.assertIs(r["summary"]["hit_rate_total"], NA)

    def test_hit_rate_prefers_total_caliber(self):
        # total 分母（prefix_cache_queries）与 conditional 分母不同时，头条取 total
        run = mk_run()
        set_path(run, "pool.engine_metrics.pre.P.local_queries", 500)
        set_path(run, "pool.engine_metrics.post.P.local_queries", 1900)   # Δ=1400
        set_path(run, "pool.engine_metrics.pre.P.external_queries", 1000)
        set_path(run, "pool.engine_metrics.post.P.external_queries", 2000)  # Δ=1000
        r = J.judge(run)
        item = next(i for i in r["items"] if i["id"] == "W2_hit_rate")
        self.assertAlmostEqual(r["summary"]["hit_rate_total"], 0.5)
        self.assertAlmostEqual(r["summary"]["hit_rate_conditional"], 0.7)
        self.assertAlmostEqual(r["summary"]["hit_rate"], 0.5)                 # 头条用 total
        self.assertEqual(item["evidence"]["caliber"], "total")

    def test_capacity_bands(self):
        for alloc, level in ((800, "PASS"), (101, "PASS"), (100, "RISK"), (50, "RISK"), (10, "RISK"),
                             (5, "BLOCK"), (0, "BLOCK")):   # (0, 1%) 按 BLOCK：池基本没被用起来
            run = mk_run(); set_path(run, "pool.pool_metrics.post.allocated_bytes", alloc)
            self.assertEqual(levels(J.judge(run))["W2_capacity_util"], level, alloc)
        run = mk_run(); set_path(run, "pool.pool_metrics.post.allocated_bytes", NA)
        self.assertEqual(levels(J.judge(run))["W2_capacity_util"], NA)

    def test_ttft_ratio_bands(self):
        for ttft, level in ((11000.0, "PASS"), (11001.0, "RISK"), (17600.0, "RISK"), (17601.0, "BLOCK")):
            run = mk_run(); set_path(run, "pool.bench.mean_ttft_ms", ttft)
            self.assertEqual(levels(J.judge(run))["W5_ttft_ratio"], level, ttft)

    def test_ttft_no_baseline_is_block(self):
        run = mk_run(); run["nopool"] = {"dir": None, "bench": {"status": NA, "reason": "no nopool baseline dir"}}
        r = J.judge(run)
        self.assertEqual((r["overall"], levels(r)["W5_ttft_ratio"]), ("BLOCK", "BLOCK"))
        item = next(i for i in r["items"] if i["id"] == "W5_ttft_ratio")
        self.assertIn("无 nopool 基线", item["evidence"]["reason"])
        self.assertNotIn("W5_ttft_ratio", [m["id"] for m in r["missing"]])  # 无基线是 BLOCK，不是"未采集"

    def test_w5_nopool_equiv_gate(self):
        # 无文件：legacy 只报不判（旧包行为不变）
        self.assertEqual(levels(J.judge(mk_run()))["W5_ttft_ratio"], "PASS")
        # 不同参：比值无效，直接 BLOCK
        run = mk_run(); run["nopool_equiv"] = {"same": False, "diffs": ["tp"]}
        r = J.judge(run)
        self.assertEqual(levels(r)["W5_ttft_ratio"], "BLOCK")
        self.assertIn("不同参", next(i for i in r["items"] if i["id"] == "W5_ttft_ratio")["evidence"]["reason"])
        # 未填写：不得出 PASS
        run = mk_run(); run["nopool_equiv"] = {"same": None}
        self.assertEqual(levels(J.judge(run))["W5_ttft_ratio"], NA)
        # 敏感项（device/HCCL/端口）不同：比值只作 RISK
        run = mk_run(); run["nopool_equiv"] = {"same": True, "sensitive_diffs": ["ASCEND_RT_VISIBLE_DEVICES"]}
        self.assertEqual(levels(J.judge(run))["W5_ttft_ratio"], "RISK")
        # 同参通过：保持比值判定
        run = mk_run(); run["nopool_equiv"] = {"same": True, "checked": {"tp": {"pool": 1, "nopool": 1}}}
        self.assertEqual(levels(J.judge(run))["W5_ttft_ratio"], "PASS")

    def test_stability_bands(self):
        for ok, failed, level in ((500, 0, "PASS"), (495, 5, "RISK"), (470, 30, "BLOCK")):
            run = mk_run(); set_path(run, "pool.bench.failed_requests", failed); set_path(run, "pool.bench.successful_requests", ok)
            self.assertEqual(levels(J.judge(run))["W4_stability"], level, failed)

    def test_stability_not_credible_is_not_available(self):
        run = mk_run(); set_path(run, "pool.bench.duration_s", 100000.0)      # 平均并发 0.07 ≪ 目标 3
        r = J.judge(run)
        self.assertEqual(levels(r)["W4_stability"], NA)
        self.assertEqual(levels(r)["W5_ttft_ratio"], NA)                        # 三查对 TTFT 同样生效
        run = mk_run(); set_path(run, "pool.bench.failed_requests", NA)        # 没有 Failed 行不能当 0
        self.assertEqual(levels(J.judge(run))["W4_stability"], NA)

    def test_resource_utilization(self):
        run = mk_run(); set_path(run, "pool.bench.max_concurrency", 1); set_path(run, "endpoints.D", ["d", "d2"])
        r = J.judge(run)
        self.assertEqual((levels(r)["W3_resource_util"], r["overall"]), ("BLOCK", "BLOCK"))
        run = mk_run(); run["endpoints"] = {"P": None, "D": None, "source": None}   # 实例数无从得知
        self.assertEqual(levels(J.judge(run))["W3_resource_util"], NA)

    def test_mount_gate(self):
        run = mk_run(); set_path(run, "pool.pool_metrics.post.total_bytes", 999)
        r = J.judge(run)
        self.assertEqual((levels(r)["W1_mount_gate"], r["stopped_at"], r["overall"]), ("BLOCK", "W1", "BLOCK"))
        run = mk_run(); set_path(run, "pool.warmup.failed_requests", 1)
        self.assertEqual(J.judge(run)["stopped_at"], "W1")
        run = mk_run(); del run["expect"]["pool_total_bytes"]                 # 没有期望值 → 不判
        self.assertEqual(levels(J.judge(run))["W1_mount_gate"], NA)
        run = mk_run(); run["stages"] = {"W1": {"gate_pass": False, "detail": "x"}}
        self.assertEqual(levels(J.judge(run))["W1_mount_gate"], "BLOCK")

    def test_w0_split_stage_receipt_and_sanity(self):
        # W0a = shell 自检；W0b = 输入健全性；两者分开报，不能用同一 id 掩盖真实阶段
        run = mk_run()
        lv = levels(J.judge(run))
        self.assertEqual((lv["W0a_static_selfcheck"], lv["W0b_input_sanity"]), ("PASS", "PASS"))
        run = mk_run(); run["stages"] = {"W0": {"pass": False, "checks": ["TOKENIZER missing"]}}
        r = J.judge(run)
        self.assertEqual((levels(r)["W0a_static_selfcheck"], levels(r)["W0b_input_sanity"],
                          r["stopped_at"]), ("BLOCK", "PASS", "W0"))
        run = mk_run(); del run["stages"]                                    # 缺 W0_static.json → 只记未采集
        r = J.judge(run)
        self.assertEqual(levels(r)["W0a_static_selfcheck"], NA)
        self.assertEqual(r["overall"], "RISK")
        self.assertIn("W0a_static_selfcheck", [m["id"] for m in r["missing"]])
        run = mk_run(); set_path(run, "pool.engine_metrics.post.P.external_hits", 99999)   # hits > queries
        r = J.judge(run)
        self.assertEqual((levels(r)["W0b_input_sanity"], r["stopped_at"]), ("BLOCK", "W0"))

    def test_whole_run_guard_violations_stop_at_w3(self):
        for path, value, item in (("pool.sentinels.counts", {"-800": 3}, "W3_guard_error_sentinels"),
                                  ("pool.host.post.n1.mem_available_bytes", 0, "W3_guard_mem_available_bytes"),
                                  ("pool.pool_metrics.post.active_clients", 16, "W3_guard_active_clients"),
                                  ("pool.bench.failed_requests", 1, "W3_guard_failed")):
            run = mk_run(); set_path(run, path, value)
            r = J.judge(run)
            self.assertEqual((levels(r)[item], r["stopped_at"], r["overall"]), ("BLOCK", "W3", "BLOCK"), path)

    def test_staged_levels(self):
        run = mk_run()
        good = J.whole_run_guard_metrics(run)
        run["stages"] = {"W3": {"levels": [{"label": "level_25", "guard_metrics": good},
                                           {"label": "level_50", "guard_metrics": dict(good, num_preemptions=4)}]}}
        lv = levels(J.judge(run))
        self.assertEqual((lv["W3_guard_level_25"], lv["W3_guard_level_50"]), ("PASS", "BLOCK"))
        self.assertEqual(J.judge(run)["stopped_at"], "W3")
        run["stages"]["W3"]["levels"] = [{"label": "level_25", "guard_metrics": {}}]
        self.assertEqual(levels(J.judge(run))["W3_guard_level_25"], NA)      # 没有可评估的守门量

    def test_guard_skipped_is_not_available_and_risk(self):
        run = mk_run(); run["expect"] = {"pool_total_bytes": 1000}
        r = J.judge(run)                                                      # 期望活动客户端数未知
        self.assertEqual(levels(r)["W3_guard_active_clients"], NA)
        self.assertEqual(r["overall"], "RISK")
        self.assertIn("W3_guard_active_clients", [m["id"] for m in r["missing"]])

    def test_ssd_tier_swap_out_not_applicable(self):
        run = mk_run(); set_path(run, "pool.ratios.swap_out_ratio", {"value": "not_applicable"})
        r = J.judge(run)
        self.assertEqual(levels(r)["W3_guard_swap_out_ratio"], "not_applicable")
        self.assertEqual(r["overall"], "PASS")                               # 不适用 ≠ 缺证据

    def test_overall_order(self):
        run = mk_run(); set_path(run, "pool.bench.mean_ttft_ms", 15000.0)   # RISK
        self.assertEqual(J.judge(run)["overall"], "RISK")
        run = mk_run(); run["pool"] = {}
        r = J.judge(run)
        self.assertEqual((r["overall"], r["overall_reason"], r["stopped_at"]),
                         ("BLOCK", "stopped_at_W0", "W0"))          # 没有输入 → W0 自检即停
        self.assertEqual(J.worst(["PASS", NA, "not_applicable"]), NA)
        self.assertEqual(J.worst(["PASS", "RISK", NA]), "RISK")
        self.assertEqual(J.worst(["not_applicable"]), NA)

    def test_threshold_override(self):
        run = mk_run(); set_path(run, "pool.engine_metrics.post.P.external_hits", 400)
        run["expect"]["thresholds"] = {"hit_pass": 0.3}
        self.assertEqual(levels(J.judge(run))["W2_hit_rate"], "PASS")


# ===========================================================================
# golden
# ===========================================================================
class GoldenTest(unittest.TestCase):
    @unittest.skipUnless(SAMPLES_PRESENT, "samples/ 不存在；golden 自测需要外部样例")
    def test_selftest(self):
        ok, report = G.run_selftest(write_files=False)
        self.assertTrue(ok, "\n".join("%s %s" % (c["id"], [x["name"] for x in c["checks"] if not x["ok"]])
                                      for c in report["cases"] if not c["ok"]))
        self.assertGreaterEqual(report["cases_total"], 12)
        self.assertGreaterEqual(report["checks_total"], 200)
        self.assertGreaterEqual({c["set"] for c in report["cases"]}, {"128K_5case", "1M_mooncake100G", "memcache_11.19"})

    def test_golden_expectations_cite_readme(self):
        spec = G.load_cases()
        for case in spec["cases"]:
            self.assertTrue(case.get("basis"), case["id"])
            self.assertTrue(any("README" in b or "/" in b for b in case["basis"]), case["id"])
            self.assertIn("overall", case)

    @unittest.skipUnless(SAMPLES_PRESENT, "samples/ 不存在；golden 自测需要外部样例")
    def test_report_and_exit_code(self):
        # 越界目录会被 run_selftest 拒绝，所以产物目录放在 REPO_ROOT 的自测目录下，测完删除
        ut = REPO_ROOT / "runs" / "kv_navigator-build-20261224" / "accept_selftest" / ("ut_golden_%d" % os.getpid())
        self.addCleanup(shutil.rmtree, ut, ignore_errors=True)
        ok, report = G.run_selftest(out_dir=ut / "golden")
        self.assertTrue(ok)
        md = (ut / "golden" / "golden_report.md").read_text(encoding="utf-8")
        self.assertIn("golden 自测报告", md)
        self.assertNotIn(b"\r", (ut / "golden" / "golden_report.md").read_bytes())
        self.assertNotEqual((ut / "golden" / "golden_report.md").read_bytes()[:3], b"\xef\xbb\xbf")
        proc = subprocess.run([os.environ.get("PYTHON", "python"), "-m", "kv_navigator.acceptance.golden"],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONUTF8": "1"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("RuntimeWarning", proc.stderr)

    def test_out_dir_guard(self):
        with self.assertRaises(RuntimeError):
            G.run_selftest(out_dir=REPO_ROOT.parent / "runs" / "should_not_exist_kv_navigator")


# ===========================================================================
# render
# ===========================================================================
def ctx(backend="mooncake", **over):
    c = {"cluster": "ut-a3", "backend": backend, "mode": "standalone", "level": 2, "tier": "standard",
         "nodes": [{"name": "p0", "role": "P", "host": "10.0.0.1", "port": 8100, "npus": 16},
                   {"name": "d0", "role": "D", "host": "10.0.0.2", "port": 8200, "npus": 16},
                   {"name": "d1", "role": "D", "host": "10.0.0.3", "port": 8200, "npus": 16}],
         "pool": {"per_node_dram_gib": 640,
                  "master": {"hosts": ["10.0.0.1"], "rpc_port": 50099, "metrics_port": 9003},
                  "meta": {"host": "10.0.0.1", "port": 5000, "metrics_port": 8000}},
         "workload": {"prefix_len": 115200, "suffix_len": 12800, "output_len": 380, "num_prompts": 500,
                      "num_prefixes": 100, "max_concurrency": 8, "model": "glm", "tokenizer": "/mnt/weight/tok",
                      "host": "10.0.0.1", "port": 8099},
         "sla": {"ttft_p90": 2000, "tpot_p90": 30}}
    c.update(over)
    return c


class RenderTest(unittest.TestCase):
    def bundle(self, **over):
        d = tmpdir(self)
        files = R.render_accept_bundle(ctx(**over), d)
        return d / "03_acceptance", files

    def test_files_and_syntax(self):
        b, files = self.bundle()
        names = {Path(f).name for f in files}
        self.assertTrue({"00_accept_env.sh", "run_warmup_gate.sh", "run_bench.sh", "run_staged.sh",
                         "run_stability.sh", "99_collect.sh", "judge_offline.py", "README.md", "expect.json",
                         "parsers.py", "sanity.py", "judge.py"} <= names)
        self.assertEqual(R.sh_syntax_check(b), [])

    def test_prefix_repetition_count_is_capped_by_prompts(self):
        # prefix_repetition 要求 num-prompts >= num-prefixes；否则数据集为空、bench rc=1。
        # 2026-12-27 J59 warmup 的真实根因。生成物必须用 pp=n/2 且 pp<=NUM_PREFIXES。
        b, _ = self.bundle()
        env = (b / "00_accept_env.sh").read_text(encoding="utf-8")
        self.assertIn("pp=$(( n / 2 ))", env)
        self.assertIn('--prefix-repetition-num-prefixes "$pp"', env)
        self.assertIn('--prompt-prefix-pool-size "$pp"', env)
        self.assertNotIn('--prefix-repetition-num-prefixes "$NUM_PREFIXES"', env)

    def test_prefix_repetition_count_boundaries(self):
        # 边界：n=1→1；n=10→5；n=500 封顶 100；NUM_PREFIXES=60 时封顶 60
        b, _ = self.bundle()
        # Windows 上 subprocess 的 "bash" 可能解析到 WSL；显式找 Git Bash。
        git = shutil.which("git")
        bash = None
        if git:
            root = Path(git).resolve().parent.parent.parent
            for cand in (root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"):
                if cand.is_file():
                    bash = str(cand)
                    break
        bash = bash or shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        # Git Bash 不认 C:/...；与 sh_syntax_check 一样用 cwd + 相对路径
        log = b / "pp_bench.log"

        def pp(n, cap):
            script = (
                "set -e\n"
                'source "00_accept_env.sh"\n'
                "NUM_PREFIXES=%d\n"
                "bench_engine(){ echo vllm_bench; }\n"
                'in_bench_env(){ "$@"; }\n'
                'vllm(){ echo "VLLM_ARGS $*"; }\n'
                "accept_log(){ :; }\n"
                'run_bench_once "pp_bench.log" %d 4 1 "."\n' % (cap, n)
            )
            r = subprocess.run([bash, "-c", script], cwd=str(b),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertEqual(r.returncode, 0, r.stderr)
            m = re.search(r"--prefix-repetition-num-prefixes (\d+)", log.read_text(encoding="utf-8"))
            self.assertIsNotNone(m, log.read_text(encoding="utf-8"))
            return int(m.group(1))

        self.assertEqual(pp(1, 100), 1)
        self.assertEqual(pp(10, 100), 5)
        self.assertEqual(pp(500, 100), 100)
        self.assertEqual(pp(500, 60), 60)

    def test_tokenizer_falls_back_to_serve_argv(self):
        from kv_navigator.cli import _accept_workload
        plan = {"model": {"name": "m", "weight_path": ""},
                "instances": [{"argv": ["vllm", "serve", "/models/x", "--served-model-name", "s"]}],
                "workload": {}, "acceptance": {}}
        self.assertEqual(_accept_workload(plan)["tokenizer"], "/models/x")
        plan["model"]["weight_path"] = "/models/y"
        self.assertEqual(_accept_workload(plan)["tokenizer"], "/models/y")

    def test_encoding_utf8_no_bom_lf(self):
        b, files = self.bundle()
        for f in files:
            raw = Path(f).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f)
            self.assertNotIn(b"\r", raw, f)
            raw.decode("utf-8")

    def test_kernel_is_verbatim_copy(self):
        b, _ = self.bundle()
        for name in R.KERNEL_FILES:
            self.assertEqual(hashlib.sha256((b / "_acceptance_kernel" / name).read_bytes()).hexdigest(),
                             hashlib.sha256((R.ACCEPT_DIR / name).read_bytes()).hexdigest(), name)

    def test_expect_values_derived_from_ctx(self):
        c = R.normalise_ctx(ctx())
        self.assertEqual(c["pool_total_bytes"], 1920 * (1 << 30))
        self.assertEqual((c["expected_segments"], c["expected_mounts"]), (3, 3))
        # Mooncake standalone 的 master_active_clients 只统计挂 segment 的 holder（=3），
        # 纯请求者 vLLM rank 不计入（A3 1P1D 实测：holder=2、32 rank 在跑时仍为 2）
        self.assertEqual(c["expected_active_clients"], 3)
        c = R.normalise_ctx(ctx(nodes=[{"role": "P", "host": "h", "port": 1}]))
        self.assertEqual(c["expected_active_clients"], 1)                      # mooncake standalone 只按 holder 数写死
        env = (self.bundle()[0] / "00_accept_env.sh").read_text(encoding="utf-8")
        self.assertIn("export EXPECT_ACTIVE_CLIENTS=3\n", env)
        self.assertIn("export STAGE_LEVELS='25 50 100'\n", env)               # 必须带引号
        self.assertIn("export EXPECT_TOTAL_BYTES=2061584302080\n", env)

    def test_levels_and_tier(self):
        self.assertEqual(R.normalise_ctx(ctx())["level_prompts"], {25: 50, 50: 100, 100: 200})
        self.assertEqual(R.normalise_ctx(ctx(tier="quick"))["level_prompts"][100], 100)
        self.assertEqual(R.normalise_ctx(ctx(tier="full"))["level_prompts"][100], 500)

    def test_ctx_validation(self):
        for bad in ({"backend": "ucm"}, {"tier": "huge"}, {"nodes": []}, {"pool": {}},
                    {"workload": {"output_len": 1, "max_concurrency": 1}}):
            c = ctx(); c.update(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                R.normalise_ctx(c)
        with self.assertRaises(ValueError):
            R.normalise_ctx(ctx(nodes=[{"role": "gpu", "host": "h", "port": 1}], pool={"total_gib": 1}))

    @unittest.skipUnless(SAMPLES_PRESENT, "samples/ 不存在；该用例对照真实样例日志")
    def test_shell_helpers_on_real_metrics(self):
        """bash -n 只验语法；这里真正执行生成的函数，对照真实样例文件与 Python 侧结果。"""
        b, _ = self.bundle(backend="memcache")
        mc = SAMPLES / "04_样例日志_128K_5case" / "mooncake_50G"
        # 样例路径含中文：Git Bash 在子进程的 C locale 下打不开，所以先拷到包目录下的 ASCII 相对路径再喂给函数
        inputs = b / "_in"
        inputs.mkdir(parents=True, exist_ok=True)
        eng, master, audit = inputs / "eng.log", inputs / "master.log", inputs / "audit.log"
        shutil.copyfile(mc / "metrics_mooncake_50G_CC3_post_rank6700.log", eng)
        shutil.copyfile(mc / "metrics_mooncake_50G_CC3_post_master.log", master)
        shutil.copyfile(SAMPLES / "07_样例日志_memcache_11.19" / "s2_800G" / "audit_s2.log", audit)
        write(b / "_probe.log", "INFO ret=-800 TRANSFER_FAIL\nfoo code: -12 bar\nbm register failed -3004\nplain -12 tokens\n")
        script = (
            '. ./00_accept_env.sh\n'
            'echo "levels=[$STAGE_LEVELS]"\n'
            'echo "total=$(metric_sum _in/master.log master_total_capacity_bytes)"\n'
            'echo "alloc=$(metric_sum _in/master.log master_allocated_bytes)"\n'
            'echo "clients=$(metric_sum _in/master.log master_active_clients)"\n'
            'echo "segs=$(metric_count _in/master.log segment_total_capacity_bytes)"\n'
            'echo "hits=$(metric_sum _in/eng.log vllm:external_prefix_cache_hits_total)"\n'
            'echo "usage=$(metric_max _in/eng.log vllm:kv_cache_usage_perc)"\n'
            'echo "missing=$(metric_sum _in/eng.log nope)"\n'
            'echo "mount_success=$(audit_field _in/audit.log mount_success)"\n'
            'echo "dram_total=$(audit_total _in/audit.log dram_used)"\n'
            'echo "sent=$(scan_sentinels ./_probe.log 2>/dev/null)"\n'
            'echo "clean=$(scan_sentinels _in/eng.log 2>/dev/null)"\n')
        # 探测脚本写成文件、在工作目录下用裸文件名执行：从原生 Windows 进程启动 Git Bash 时，
        # 用 -c 传脚本会被重新解析（$VAR 被提前展开成空），bash -n 也是用文件方式才可靠。
        write(b / "_probe.sh", script)
        proc = subprocess.run(["bash", "_probe.sh"], cwd=str(b), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        out = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(out["levels"], "[25 50 100]")
        self.assertEqual(out["total"], "858993459200")                       # 整数，不能是 8.58e+11
        self.assertEqual(out["alloc"], "718885487744")
        self.assertEqual(out["clients"], "16")
        self.assertEqual(out["segs"], "16")
        self.assertEqual(out["hits"], "44697600")
        self.assertEqual(out["missing"], "not_available")
        self.assertEqual(out["mount_success"], "16")                          # 不能被 unmount_success=0 盖掉
        self.assertEqual(out["dram_total"], "858993459200")
        self.assertEqual(out["sent"], "3")                                    # -800、-12、-3004；裸 -12 不算
        self.assertEqual(out["clean"], "0")

    def _pack(self, b, sentinel=0, clients=48, tamper=False):
        res = b / "results"
        mc = SAMPLES / "04_样例日志_128K_5case" / "mooncake_50G"
        np_ = SAMPLES / "04_样例日志_128K_5case" / "nopool"

        def cp(src, dst):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

        cp(mc / "bench_mooncake_50G_CC3.log", res / "pool" / "bench_pool.log")
        cp(mc / "warmup_mooncake_50G_CC3.log", res / "pool" / "warmup_pool.log")
        for ph in ("pre", "post"):
            cp(mc / ("metrics_mooncake_50G_CC3_%s_rank6700.log" % ph), res / "pool" / ("metrics_%s_P_p_6700.log" % ph))
            cp(mc / ("metrics_mooncake_50G_CC3_%s_master.log" % ph), res / "pool" / ("metrics_%s_master_p.log" % ph))
            cp(np_ / ("metrics_nopool_CC3_%s_rank6700.log" % ph), res / "nopool" / ("metrics_%s_P_p_6700.log" % ph))
        cp(np_ / "bench_nopool_CC3.log", res / "nopool" / "bench_nopool.log")
        write(res / "W0_static.json", '{"stage":"W0","pass":true,"engine":"vllm_bench"}\n')
        write(res / "W1_gate.json", '{"stage":"W1","gate_pass":true}\n')
        write(res / "pool" / "meminfo_post_p.txt", "MemAvailable: 2300000000 kB\n")
        write(res / "pool" / "meminfo_post_d.txt", "MemAvailable: 1300000000 kB\n")
        lvl = res / "pool" / "W3" / "level_25"
        for ph in ("pre", "post"):
            cp(mc / ("metrics_mooncake_50G_CC3_%s_master.log" % ph), lvl / ("metrics_%s_master_p.log" % ph))
        write(lvl / "guard_metrics.txt",
              "label level_25\nfailed 0\nnum_preemptions 0\nkv_cache_usage_perc 0.12\n"
              "mem_available p 2300000000\nmem_available d 1300000000\nactive_clients 48\n"
              "expected_clients %d\nsentinel_count 800 0\nsentinel_count 707 0\nsentinel_count 12 0\n"
              "sentinel_count 3004 %d\n" % (clients, sentinel))
        manifest = {"files": [{"path": str(f.relative_to(res.parent)).replace("\\", "/"),
                               "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                              for f in sorted(p for p in res.rglob("*") if p.is_file())]}
        if tamper:   # 模拟"打包后文件被改、manifest 没更新"：manifest 里的 sha 与包内文件不一致
            manifest["files"][0]["sha256"] = "0" * 64
        write(res.parent / "manifest.json", json.dumps(manifest))
        tar = b.parent / "accept_ut.tar.gz"
        with tarfile.open(tar, "w:gz") as tf:
            tf.add(res, arcname="results")
            tf.add(res.parent / "manifest.json", arcname="manifest.json")
            tf.add(res.parent / "expect.json", arcname="expect.json")
        return tar

    def _judge(self, b, tar, name):
        out = b.parent / name
        proc = subprocess.run([os.environ.get("PYTHON", "python"), str(b / "judge_offline.py"), str(tar),
                               "--out", str(out)], cwd=str(b.parent), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
        return proc, out

    @unittest.skipUnless(SAMPLES_PRESENT, "样例日志目录不存在")
    def test_judge_offline_end_to_end(self):
        # 目标并发写 3：与样例 bench 的 CC3 一致。若写成更大的值，可信性三查会判"并发没打满"→ W4/W5 未采集
        b, _ = self.bundle(workload={"prefix_len": 115200, "output_len": 380, "max_concurrency": 3,
                                     "model": "dsv41", "tokenizer": "/mnt/weight/tok"})
        tar = self._pack(b, sentinel=0, clients=48)
        proc, out = self._judge(b, tar, "ok")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)     # 各项 PASS → 退出码 0
        doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
        lv = {i["id"]: i["level"] for i in doc["items"]}
        self.assertEqual((doc["overall"], doc["stopped_at"]), ("PASS", None))
        self.assertEqual(doc["missing"], [])
        for item in ("W1_mount_gate", "W2_hit_rate", "W2_capacity_util", "W3_resource_util", "W4_stability",
                     "W5_ttft_ratio", "W3_guard_level_25"):          # 有分级记录时，守门量按级出一项
            self.assertEqual(lv[item], "PASS", item)
        self.assertIn("不符 0 个", doc["meta"]["integrity"])
        self.assertIn("验收判定报告", (out / "report.md").read_text(encoding="utf-8"))

    @unittest.skipUnless(SAMPLES_PRESENT, "样例日志目录不存在")
    def test_judge_offline_guard_stop_and_tamper(self):
        b, _ = self.bundle()
        tar = self._pack(b, sentinel=1, clients=48)
        proc, out = self._judge(b, tar, "stop")
        doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((doc["overall"], doc["stopped_at"]), ("BLOCK", "W3"))
        self.assertEqual(doc["items"][[i["id"] for i in doc["items"]].index("W3_guard_level_25")]["actual"],
                         ["error_sentinels"])
        # manifest 与包内文件不一致：完整性复核必须报出来（判定本身仍按包内内容给出）
        tar = self._pack(b, sentinel=1, clients=48, tamper=True)
        proc, out = self._judge(b, tar, "tamper")
        doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((doc["overall"], doc["stopped_at"]), ("BLOCK", "W3"))
        self.assertIn("不符 1 个", doc["meta"]["integrity"])

    def test_judge_offline_refuses_without_results(self):
        b, _ = self.bundle()
        proc = subprocess.run([os.environ.get("PYTHON", "python"), str(b / "judge_offline.py"), str(b)],
                              cwd=str(b.parent), capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.strip())


if __name__ == "__main__":
    unittest.main()
