# -*- coding: utf-8 -*-
"""golden case 自测（kv_navigator.acceptance.golden）。

用三套样例日志（128K 五 case / 1M Mooncake 100G / MemCache 11.19）加两组 AISBench 实测，
走一遍"解析 → 健全性检查 → 判定"，与 ``golden_cases.yaml`` 里的预期逐项断言。
预期来自 ``外部验收样例 README`` 的实测基准（每条都写了依据行），不从判定器输出反推。

用法::

    python -m kv_navigator.acceptance.golden            # 退出码 0 = 全部相符，1 = 有不符
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

from .judge import judge
from .parsers import NA, load_case

ACCEPT_DIR = Path(__file__).resolve().parent
# kv_navigator/acceptance -> kv_navigator -> repository root
REPO_ROOT = ACCEPT_DIR.parents[1]
DEFAULT_OUT = REPO_ROOT / "runs" / "kv_navigator-build-20261224" / "accept_selftest"


def _write(path: Path, text: str) -> None:
    """UTF-8 无 BOM、LF。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def dump_json(doc) -> str:
    return json.dumps(doc, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(value):
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def find_sample_root(start: Path = None):
    """找到含 ``samples/`` 的目录；找不到 -> ``not_available``。

    样例日志体积大且可能含现场信息，默认不入库。把外部样例放到仓库根的
    ``samples/`` 下即可运行 golden 自测；目录结构见 ``samples/README.md``。
    """
    cur = (start or REPO_ROOT).resolve()
    known = ("04_样例日志_128K_5case", "05_样例日志_1M_mooncake100G",
             "07_样例日志_memcache_11.19", "aisbench")
    for cand in [cur] + list(cur.parents):
        sample = cand / "samples"
        if sample.is_dir() and any((sample / name).is_dir() for name in known):
            return cand
    return NA


def load_cases(path=None) -> dict:
    p = Path(path) if path else ACCEPT_DIR / "golden_cases.yaml"
    with p.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    doc["_path"] = str(p)
    return doc


def resolve_dir(spec: str, root, aisbench_root, sample_root: str = "samples") -> Path:
    """``aisbench:<path>`` 相对 AISBench 测试结果根目录；其余相对 ``<root>/<sample_root>``。"""
    if spec.startswith("aisbench:"):
        return Path(aisbench_root) / spec[len("aisbench:"):]
    return Path(root) / sample_root / spec


def _close(actual, expected, tol) -> bool:
    if not isinstance(actual, (int, float)) or actual is NA:
        return False
    return abs(actual - expected) <= tol


def _check(checks, name, ok, expected, actual, note=None):
    checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual, "note": note})


def _item(result: dict, item_id: str):
    return next((i for i in result["items"] if i["id"] == item_id), None)


def _round(got, nd=4):
    return round(got, nd) if isinstance(got, float) else got


def run_case(case: dict, root, aisbench_root, spec_sample_root: str = "samples") -> dict:
    """跑一套样例并断言；返回 ``{"id","set","ok","checks","result","inputs", ...}``。"""
    cid = case.get("id", "?")
    checks, inputs = [], {}
    case_dir = resolve_dir(case["dir"], root, aisbench_root, spec_sample_root)
    nopool_dir = (resolve_dir(case["nopool_dir"], root, aisbench_root, spec_sample_root)
                  if case.get("nopool_dir") else None)
    inputs["case_dir"] = {"path": str(case_dir), "exists": case_dir.is_dir()}
    if nopool_dir is not None:
        inputs["nopool_dir"] = {"path": str(nopool_dir), "exists": nopool_dir.is_dir()}
    if not case_dir.is_dir():
        _check(checks, "inputs_exist", False, "样例目录存在", str(case_dir))
        return {"id": cid, "set": case.get("set"), "ok": False, "checks": checks, "inputs": inputs,
                "result": None}
    _check(checks, "inputs_exist", True, "样例目录存在", case_dir.name)

    run = load_case(case_dir, nopool_dir=nopool_dir, expect=dict(case.get("expect") or {}))
    result = judge(run)
    bench = (run.get("pool") or {}).get("bench") or {}

    for label, target, exp in (("bench", bench, case.get("bench")),
                               ("nopool_bench", (run.get("nopool") or {}).get("bench") or {},
                                case.get("nopool_bench"))):
        for field, want in (exp or {}).items():
            got = target.get(field, NA)
            if field == "mean_ttft_ms":
                # 按预期值的小数位比较：README 取整到 ms，AISBench CSV 保留一位小数
                nd = len(str(want).split(".")[1]) if "." in str(want) else 0
                ok = isinstance(got, (int, float)) and round(got, nd) == round(float(want), nd)
                _check(checks, "%s.%s" % (label, field), ok, want, _round(got, 2))
            else:
                _check(checks, "%s.%s" % (label, field), got == want, want, got)

    summary = result.get("summary") or {}
    for key, want in (case.get("values") or {}).items():
        got = summary.get(key, NA)
        ok = _close(got, float(want["about"]), float(want["abs_tol"]))
        _check(checks, "value.%s" % key, ok, "%s ± %s" % (want["about"], want["abs_tol"]), _round(got))

    for item_id, level in (case.get("items") or {}).items():
        item = _item(result, item_id)
        got = item["level"] if item else "MISSING"
        _check(checks, "item.%s" % item_id, got == level, level, got,
               (item or {}).get("evidence", {}).get("reason"))

    _check(checks, "overall", result["overall"] == case.get("overall"), case.get("overall"),
           "%s (%s)" % (result["overall"], result.get("overall_reason")))
    _check(checks, "stopped_at", result.get("stopped_at") == case.get("stopped_at"),
           case.get("stopped_at"), result.get("stopped_at"))

    ratio_vs = case.get("ttft_ratio_vs")
    if ratio_vs:
        base = resolve_dir(ratio_vs["nopool_dir"], root, aisbench_root, spec_sample_root)
        alt = load_case(case_dir, nopool_dir=base, expect=dict(case.get("expect") or {}))
        alt_res = judge(alt)
        got = alt_res["summary"].get("ttft_ratio", NA)
        ok = _close(got, float(ratio_vs["about"]), float(ratio_vs["abs_tol"]))
        _check(checks, "ttft_ratio_vs.value", ok, "%s ± %s" % (ratio_vs["about"], ratio_vs["abs_tol"]),
               _round(got))
        item = _item(alt_res, "W5_ttft_ratio") or {}
        _check(checks, "ttft_ratio_vs.level", item.get("level") == ratio_vs.get("level"),
               ratio_vs.get("level"), item.get("level"))

    return {"id": cid, "set": case.get("set"), "ok": all(c["ok"] for c in checks), "checks": checks,
            "inputs": inputs, "result": result,
            "bench": {k: bench.get(k) for k in ("engine", "successful_requests", "failed_requests",
                                                 "mean_ttft_ms", "max_concurrency")},
            "backend": (run.get("pool") or {}).get("backend"),
            "tier": (run.get("pool") or {}).get("tier")}


def _fmt(value):
    if isinstance(value, float):
        return "%.4g" % value
    return "-" if value is None else str(value)


def render_report_md(report: dict) -> str:
    lines = ["# 验收判定器 golden 自测报告", "",
             "- 生成时间：%s" % report["generated_at"],
             "- 预期来源：`%s`（依据样例目录的 README 实测基准，逐条带依据行）" % report["cases_file"],
             "- 样例根目录：`%s`" % report["sample_root"],
             "- 结果：**%s**（%d 套用例，%d 套相符 / %d 套不符；共 %d 项断言，%d 项不符）" % (
                 "PASS" if report["ok"] else "FAIL", report["cases_total"], report["cases_passed"],
                 report["cases_failed"], report["checks_total"], report["checks_failed"]),
             "", "## 逐套结果", "",
             "| 用例 | 样例集 | 后端 | 分层 | bench 成功/失败 | 命中率 | TTFT 比值 | 容量 util | 总体（预期 → 实际） | 即停 | 断言 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in report["cases"]:
        res = c.get("result") or {}
        s = res.get("summary") or {}
        b = c.get("bench") or {}
        n_fail = sum(1 for x in c["checks"] if not x["ok"])
        exp_overall = next((x["expected"] for x in c["checks"] if x["name"] == "overall"), None)
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s → **%s** | %s | %s |" % (
            c["id"], c.get("set") or "-", c.get("backend") or "-", _fmt(c.get("tier")),
            "%s/%s" % (_fmt(b.get("successful_requests")), _fmt(b.get("failed_requests"))),
            _fmt(s.get("hit_rate")), _fmt(s.get("ttft_ratio")), _fmt(s.get("capacity_util")),
            exp_overall, res.get("overall"), _fmt(res.get("stopped_at")),
            "PASS" if c["ok"] else "FAIL(%d)" % n_fail))
    lines += ["", "## 不符项", ""]
    fails = [(c["id"], x) for c in report["cases"] for x in c["checks"] if not x["ok"]]
    lines.extend(["无。"] if not fails else [
        "- **%s** / `%s`：预期 `%s`，实际 `%s`%s" % (
            cid, x["name"], x["expected"], x["actual"], ("（%s）" % x["note"]) if x.get("note") else "")
        for cid, x in fails])
    lines += ["", "## 口径说明", ""]
    lines.extend("- %s" % note for note in report.get("notes") or [])
    samples = report.get("render_samples")
    if samples:
        lines += ["", "## 渲染样例", "", "| 样例 | 文件数 | bash -n | 目录 |", "|---|---|---|---|"]
        lines.extend("| %s | %d | %s | `%s` |" % (
            name, s["files"], "通过" if not s["bash_n_errors"] else "不过：" + "; ".join(s["bash_n_errors"]),
            s["dir"]) for name, s in samples.items())
    lines.append("")
    return "\n".join(lines)


NOTES = [
    "命中率只聚合 P 侧 external counter，用轮次前后差值；D 侧 ≈100% 是 P→D 传输回显，不计入。",
    "命中率头条只认 total 口径（Δext_hits/Δprefix_cache_queries）；conditional（Δext_hits/Δext_queries，"
    "HBM miss 子集）只作辅助，单列封顶 RISK。2026-12-28 起 summary 同时给 hit_rate_total / hit_rate_conditional。",
    "历史样例没有采集 per-server MemAvailable，1.0 判定对 128K Mooncake 样例给出 overall=RISK"
    "（矩阵各项均 PASS，缺证据不判 PASS）；README 的六层证据链没有这一守门量，所以其结论是 PASS。",
    "换出比 / 回捞比的指标来源在设计里只钉了阈值（<5% / <10%），未钉来源。本实现按池分层语义取值"
    "（MemCache audit 的 evict/flush_blobs、get_hit_ssd/rewarm；Mooncake master 的 evicted_size_bytes、"
    "promotion_completed_total），带 SSD 分层时换出按设计行为不评估。这是工程假设，首次真机验证需确认。",
    "带 nopool 基线的样例，TTFT 比值 = pool Mean TTFT / nopool Mean TTFT。",
]


SAMPLE_CLUSTERS = {
    # 两套渲染样例：MemCache 二级池（默认）、Mooncake 三级池（带 SSD 分层）
    "memcache_l2": {
        "cluster": "sample-a3-memcache", "backend": "memcache", "mode": "standalone", "level": 2, "tier": "standard",
        "nodes": [{"name": "p0", "role": "P", "host": "192.0.2.11", "port": 8100, "npus": 16},
                  {"name": "d0", "role": "D", "host": "192.0.2.12", "port": 8200, "npus": 16},
                  {"name": "d1", "role": "D", "host": "192.0.2.13", "port": 8200, "npus": 16}],
        "pool": {"per_node_dram_gib": 640, "meta": {"host": "192.0.2.11", "port": 5000, "metrics_port": 8000}},
        "workload": {"prefix_len": 115200, "suffix_len": 12800, "output_len": 380, "num_prompts": 500,
                     "num_prefixes": 100, "max_concurrency": 8, "model": "served-model",
                     "tokenizer": "/mnt/weight/tokenizer", "host": "192.0.2.11", "port": 8099},
        "sla": {"ttft_p90": 2000, "tpot_p90": 30},
    },
    "mooncake_l3": {
        "cluster": "sample-a3-mooncake", "backend": "mooncake", "mode": "standalone", "level": 3, "tier": "full",
        "nodes": [{"name": "p0", "role": "P", "host": "192.0.2.21", "port": 8100, "npus": 16},
                  {"name": "d0", "role": "D", "host": "192.0.2.22", "port": 8200, "npus": 16}],
        "pool": {"per_node_dram_gib": 640,
                 "master": {"hosts": ["192.0.2.21", "192.0.2.22"], "rpc_port": 50099, "metrics_port": 9003},
                 "meta": {"host": "192.0.2.21", "port": 5000, "metrics_port": 8000}},
        "workload": {"prefix_len": 1011200, "suffix_len": 12800, "output_len": 380, "num_prompts": 200,
                     "num_prefixes": 100, "max_concurrency": 4, "model": "served-model",
                     "tokenizer": "/mnt/weight/tokenizer", "host": "192.0.2.21", "port": 8099},
        "sla": {"ttft_p90": 60000, "tpot_p90": 40},
    },
}


def render_samples(out_dir) -> dict:
    """渲染两套样例集群的验收脚本包；返回 {样例名: {"files": n, "bash_n": [...]}}。"""
    from . import render

    out = {}
    for name, ctx in SAMPLE_CLUSTERS.items():
        target = Path(out_dir) / "render_samples" / name
        files = render.render_accept_bundle(ctx, target)
        out[name] = {"dir": str(target / render.BUNDLE_DIRNAME), "files": len(files),
                     "bash_n_errors": render.sh_syntax_check(target / render.BUNDLE_DIRNAME)}
    return out


def run_selftest(out_dir=None, write_files: bool = True) -> tuple:
    """跑全部 golden case。返回 ``(ok, report)``；``write_files`` 时落 golden_report.md / .json 与渲染样例。"""
    root = find_sample_root()
    spec = load_cases()
    aisbench_root = (root / spec.get("aisbench_root", "")) if root is not NA else NA
    cases = [run_case(c, root, aisbench_root, spec.get("sample_root") or "samples")
             for c in spec.get("cases") or []]
    checks = [x for c in cases for x in c["checks"]]
    report = {
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ok": bool(cases) and all(c["ok"] for c in cases),
        "cases_file": spec["_path"],
        "sample_root": root if root is NA else str(root),
        "aisbench_root": aisbench_root if aisbench_root is NA else str(aisbench_root),
        "cases_total": len(cases), "cases_passed": sum(1 for c in cases if c["ok"]),
        "cases_failed": sum(1 for c in cases if not c["ok"]),
        "checks_total": len(checks), "checks_failed": sum(1 for x in checks if not x["ok"]),
        "cases": cases, "notes": NOTES,
    }
    if write_files:
        target = Path(out_dir) if out_dir else Path(os.environ.get("KV_NAVIGATOR_SELFTEST_OUT") or DEFAULT_OUT)
        # 先验后建：产物只能落在 仓库根目录之内，越界直接拒绝，不创建任何目录
        if not target.resolve().is_relative_to(REPO_ROOT.resolve()):
            raise RuntimeError("自测产物目录必须位于 %s 之内：%s" % (REPO_ROOT, target))
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            target = Path(tempfile.mkdtemp(prefix="kv_navigator_accept_selftest_", dir=str(REPO_ROOT)))
        report["out_dir"] = str(target)
        report["render_samples"] = render_samples(target)
        report["ok"] = report["ok"] and all(not s["bash_n_errors"] for s in report["render_samples"].values())
        _write(target / "golden_report.json", dump_json(report) + "\n")
        _write(target / "golden_report.md", render_report_md(report))
    return report["ok"], report


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    out = None
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    ok, report = run_selftest(out_dir=out)
    print("golden: %s  cases %d/%d  checks %d/%d" % (
        "PASS" if ok else "FAIL", report["cases_passed"], report["cases_total"],
        report["checks_total"] - report["checks_failed"], report["checks_total"]))
    for c in report["cases"]:
        bad = [x for x in c["checks"] if not x["ok"]]
        print("  [%s] %s%s" % ("ok" if c["ok"] else "XX", c["id"],
                               "" if not bad else "  <- " + "; ".join(
                                   "%s: want %s got %s" % (x["name"], x["expected"], x["actual"])
                                   for x in bad)))
    if report.get("out_dir"):
        print("report: %s" % (Path(report["out_dir"]) / "golden_report.md"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
