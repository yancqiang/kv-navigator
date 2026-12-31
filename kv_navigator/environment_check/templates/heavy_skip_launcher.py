#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重检查跳过启动器（在容器内运行，由 run_envcheck.sh 调用）。

上游 kvpool_envcheck.py 没有“跳过某条规则”的参数。本启动器以 import 方式加载
vendor 副本，只在当前进程内：

1. 把重检查用到的探测函数换成“不执行”的占位实现（内存扫描、HCCL all-to-all 不再运行）；
2. 在规则求值之后，把被跳过的规则记录改写为 NOT_EXECUTED，并写明原因。

vendor 目录中的文件不会被修改。被跳过的规则仍是 blocking，因此上游的退出码为 20、
summary.blocking_not_executed_count > 0；gate_map.py 据此给出 RISK（需在维护窗口内复跑），
而不是 PASS。

用法：
    python heavy_skip_launcher.py --vendor <目录>/kvpool_envcheck --skip MEM-001,HCCS-002 -- <上游参数...>
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

# 可跳过的重检查（与 kv_navigator.environment_check.spec.HEAVY_RULES 一致）。
SKIPPABLE_RULES = ("MEM-001", "HCCS-002")
REASON = "skipped_by_plan"


def load_vendor(vendor_dir: Path):
    """按文件路径加载 vendor 的 kvpool_envcheck.py，返回模块对象。"""
    entry = vendor_dir / "kvpool_envcheck.py"
    if not entry.is_file():
        raise FileNotFoundError(f"vendor entry not found: {entry}")
    name = "kv_navigator_vendor_kvpool_envcheck"
    spec = importlib.util.spec_from_file_location(name, entry)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load vendor module from {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def skipped_evidence(probe: str, managed_memory_mb: int | None) -> dict:
    return {
        "method": f"{probe}_skipped",
        "ok": False,
        "executed": False,
        "managed_memory_mb": managed_memory_mb,
        "failure_kind": REASON,
        "error": "Heavy check skipped by plan (skip_heavy=true); rerun during a maintenance window",
    }


def install_skip(module, skip: set[str]) -> None:
    """在已加载的 vendor 模块对象上拦截重检查。要求 vendor 内部接口与 d7413452 一致。"""
    for attr in ("PROBES", "collect_check_results"):
        if not hasattr(module, attr):
            raise AttributeError(f"vendor layout changed: missing {attr}; cannot skip heavy checks safely")
    probes = module.PROBES
    if "MEM-001" in skip:
        if "memory_scan" not in probes:
            raise AttributeError("vendor layout changed: PROBES has no memory_scan")
        probes["memory_scan"] = lambda context, rules: skipped_evidence("memory_scan", context.managed_memory_mb)

    if "HCCS-002" in skip:
        if "hccs_diagnostics" not in probes:
            raise AttributeError("vendor layout changed: PROBES has no hccs_diagnostics")
        original_hccs = probes["hccs_diagnostics"]

        def hccs_diagnostics_without_collective(context, rules):
            # 静态部分（HCCS-001）照常执行；动态 HCCL all-to-all 不运行。
            result = original_hccs(context, rules)
            result["dynamic"] = skipped_evidence("hccs_dynamic", None)
            return result

        probes["hccs_diagnostics"] = hccs_diagnostics_without_collective

    original_collect = module.collect_check_results

    def collect_check_results(catalog, context):
        records = original_collect(catalog, context)
        for record in records:
            if record["id"] in skip:
                record["status"] = "NOT_EXECUTED"
                record["detail"] = (
                    "Deferred to maintenance window: this heavy check was skipped by the plan "
                    "(skip_heavy=true) and was not executed in this run"
                )
                evidence = dict(record.get("evidence") or {})
                evidence["failure_kind"] = REASON
                evidence["skipped_by_plan"] = True
                record["evidence"] = evidence
                if isinstance(record.get("remediation"), dict):
                    record["remediation"]["description"] = (
                        "Rerun run_envcheck.sh with skip_heavy=false (or maintenance_window=true) "
                        "during a maintenance window to execute this check"
                    )
        return records

    module.collect_check_results = collect_check_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run vendor kvpool_envcheck with heavy checks deferred")
    parser.add_argument("--vendor", required=True, help="vendor kvpool_envcheck directory")
    parser.add_argument("--skip", default="", help="comma-separated rule IDs to defer")
    parser.add_argument("rest", nargs=argparse.REMAINDER, help="arguments passed to kvpool_envcheck.py")
    args = parser.parse_args(argv)
    rest = list(args.rest)
    if rest and rest[0] == "--":
        rest = rest[1:]

    skip = {item.strip() for item in args.skip.split(",") if item.strip()}
    unknown = sorted(skip - set(SKIPPABLE_RULES))
    if unknown:
        print(f"Error: rules that cannot be skipped: {', '.join(unknown)}", file=sys.stderr)
        return 2
    try:
        module = load_vendor(Path(args.vendor))
        if skip:
            install_skip(module, skip)
    except (OSError, ImportError, AttributeError, SyntaxError) as exc:
        print(f"Error: cannot load vendor kvpool_envcheck: {exc}", file=sys.stderr)
        return 2

    print(
        f"heavy_skip_launcher: deferring {', '.join(sorted(skip)) or 'nothing'}; "
        "deferred rules are reported as NOT_EXECUTED",
        file=sys.stderr,
    )
    return int(module.main(rest))


if __name__ == "__main__":
    raise SystemExit(main())
