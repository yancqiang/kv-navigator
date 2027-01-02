# -*- coding: utf-8 -*-
"""端到端回归：输入 → plan → 三件套 → 静态门禁 → golden 自检 → 内核全量自检。

用法（在仓库根目录）：python tools/e2e_regression.py [--quick]
输出：runs/e2e_<时间戳>/{report.json, report.md, bundles/...}
退出码：0 全过 / 1 有失败。每个检查项三态：PASS / FAIL / NOT_VERIFIED（需真机）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

CASES = [
    ("glm53_a3_4node_memcache", {"server_type": "A3", "nodes": ["192.0.2.10", "192.0.2.11", "192.0.2.12", "192.0.2.13"],
                                 "model": "GLM-5.3", "weight_path": "/models/GLM-5.3", "deploy_mode": "colocated",
                                 "scene": "coding", "backend": "memcache", "nic": "enp162s0f0"}),
    ("glm53_a3_4node_mooncake_l3", {"server_type": "A3", "nodes": ["192.0.2.10", "192.0.2.11", "192.0.2.12", "192.0.2.13"],
                                    "model": "GLM-5.3", "weight_path": "/models/GLM-5.3", "deploy_mode": "colocated",
                                    "scene": "coding", "backend": "mooncake", "level": 3,
                                    "ssd": {"disks_per_server": 2, "capacity_tb_each": 3.84, "path_p": "/data3/kv_navigator_pool_p", "path_d": "/data3/kv_navigator_pool_d"}, "nic": "enp162s0f0"}),
    ("qwen27b_a3_1node", {"server_type": "A3", "nodes": ["192.0.2.1"], "model": "Qwen3.8-27B",
                          "weight_path": "/models/Qwen3.8-27B", "deploy_mode": "colocated", "scene": "chat"}),
    ("deepseek_a2_2node_roce", {"server_type": "A2", "nodes": ["192.0.2.1", "192.0.2.2"], "model": "DeepSeek-V4.1-Flash",
                                "weight_path": "/models/DeepSeek-V4.1-Flash", "deploy_mode": "colocated",
                                "scene": "rag", "nic": "eth1", "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1"}),
    ("unknown_model_a3_1node", {"server_type": "A3", "nodes": ["192.0.2.1"], "model": "My-Finetune-Model",
                                "weight_path": "/models/My-Finetune-Model", "deploy_mode": "colocated", "scene": "agent"}),
    # PD 分离：router 必须按实例端口生成，验收入口必须走 router（不是 D 直连）
    ("a3_2node_pd_memcache", {"server_type": "A3", "nodes": ["192.0.2.20", "192.0.2.21"],
                              "model": "DeepSeek-V4.1-Flash", "weight_path": "/models/DeepSeek-V4.1-Flash",
                              "deploy_mode": "pd", "scene": "coding", "backend": "memcache",
                              "nic": "enp162s0f0", "image": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a3",
                              "bench_host": "192.0.2.21"}),
    # A5 单机（FP8/MXFP 只允许 A5；e2e 只做静态生成与门禁）
    ("a5_1node_qwen27b", {"server_type": "A5", "nodes": ["192.0.2.30"], "model": "Qwen3.8-27B",
                          "weight_path": "/models/Qwen3.8-27B", "deploy_mode": "colocated", "scene": "chat",
                          "backend": "memcache", "image": "quay.io/ascend/vllm-ascend:nightly-main-a5"}),
]


def _run(cmd, cwd=REPO_ROOT, timeout=1800):
    t = time.time()
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or ""), round(time.time() - t, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="跳过 88 recipe 全量自检")
    a = ap.parse_args(argv)
    run_dir = REPO_ROOT / "runs" / f"e2e_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    items = []
    ok_all = True

    def record(name, ok, detail, status=None):
        nonlocal ok_all
        st = status or ("PASS" if ok else "FAIL")
        if st == "FAIL":
            ok_all = False
        items.append({"check": name, "status": st, "detail": detail})
        print(f"[{st}] {name}: {str(detail)[:160]}")

    # 1) plan + gen 每个用例
    for name, raw in CASES:
        inp = run_dir / f"{name}.input.json"
        inp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        plan_path = run_dir / f"{name}.plan.yaml"
        rc, out, dt = _run([sys.executable, "-m", "kv_navigator", "plan", "--input", str(inp), "--out", str(plan_path)])
        record(f"plan:{name}", rc in (0, 20), out.strip().splitlines()[0] if out.strip() else "no output", "PASS" if rc in (0, 20) else "FAIL")
        if rc not in (0, 20):
            continue
        bundle = run_dir / "bundles" / name
        rc, out, dt = _run([sys.executable, "-m", "kv_navigator", "gen", "--plan", str(plan_path), "--out", str(bundle)], timeout=1200)
        static_ok = "GEN_OK" in out
        record(f"gen+static_gate:{name}", static_ok, out.strip()[:400], "PASS" if static_ok else "FAIL")
    # 1.5) 模板注册表与合成模板 CI（静态 + 形态类，不占卡）
    rc, out, dt = _run([sys.executable, "tools/build_template_registry.py", "--check"], timeout=300)
    record("template:registry", rc == 0, out.strip()[:400], "PASS" if rc == 0 else "FAIL")
    rc, out, dt = _run([sys.executable, "tools/template_ci.py", "--check"], timeout=300)
    record("template:ci", rc == 0, out.strip()[:400], "PASS" if rc == 0 else "FAIL")
    rc, out, dt = _run([sys.executable, "tools/import_legacy_rules.py", "--check"], timeout=300)
    record("rules:legacy_registry", rc == 0, out.strip()[:400], "PASS" if rc == 0 else "FAIL")
    rc, out, dt = _run([sys.executable, "tools/check_rule_coverage.py"], timeout=300)
    record("rules:coverage", rc == 0, out.strip()[:400], "PASS" if rc == 0 else "FAIL")
    # 2) golden 自检（需要外部样例；样例不随仓库分发）
    sample = REPO_ROOT / "samples"
    sample_dirs = ("04_样例日志_128K_5case", "05_样例日志_1M_mooncake100G",
                   "07_样例日志_memcache_11.19", "aisbench")
    if sample.is_dir() and any((sample / d).is_dir() for d in sample_dirs):
        rc, out, dt = _run([sys.executable, "-m", "kv_navigator.acceptance.golden"], timeout=900)
        record("accept:golden_selftest", rc == 0, out.strip()[-500:], "PASS" if rc == 0 else "FAIL")
    else:
        record("accept:golden_selftest", False,
               "samples/ 不存在或为空；golden 需要外部样例日志，见 samples/README.md", "NOT_VERIFIED")
    # 3) 单元测试
    rc, out, dt = _run([sys.executable, "-m", "unittest", "discover", "-s", "kv_navigator", "-t", ".", "-p", "test_*.py"], timeout=1200)
    tail = out.strip().splitlines()[-3:] if out.strip() else []
    record("unittest:all", rc == 0, " | ".join(tail), "PASS" if rc == 0 else "FAIL")
    # 4) 内核全量
    if not a.quick:
        rc, out, dt = _run([sys.executable, "-m", "kv_navigator.selfcheck", "--out", str(run_dir / "selfcheck.json")], timeout=1800)
        record("selfcheck:recipes", rc == 0 and "SELFCHECK_OK" in out, out.strip().splitlines()[0][:300] if out.strip() else "no output",
               "PASS" if rc == 0 else "FAIL")
    # 5) 真机项：三态之 NOT_VERIFIED
    record("real_machine:W0-W5", False, "环境非独占，无人值守期间未触碰任何远端机器；需在授权的真机上执行", "NOT_VERIFIED")

    summary = {"pass": sum(1 for x in items if x["status"] == "PASS"), "fail": sum(1 for x in items if x["status"] == "FAIL"),
               "not_verified": sum(1 for x in items if x["status"] == "NOT_VERIFIED"), "run_dir": str(run_dir)}
    (run_dir / "report.json").write_text(json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    lines = ["# KV Navigator 1.0 端到端回归报告", "", f"- 通过 {summary['pass']} / 失败 {summary['fail']} / 未验证 {summary['not_verified']}", "",
             "| 检查项 | 结论 | 说明 |", "|---|---|---|"]
    lines += [f"| {x['check']} | {x['status']} | {str(x['detail']).replace('|', '/').replace(chr(10), ' ')[:200]} |" for x in items]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    print("E2E_OK" if summary["fail"] == 0 else "E2E_FAIL")
    return 0 if summary["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
