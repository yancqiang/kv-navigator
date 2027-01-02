# -*- coding: utf-8 -*-
"""环境检查模块单元测试：门禁映射、plan → spec、渲染产物静态门禁、容器内脚本的纯函数。

运行（在 仓库根目录）：
    python -m unittest discover -s kv_navigator/environment_check -t .
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[2]) not in sys.path:  # 仓库根目录/
    sys.path.insert(0, str(HERE.parents[2]))

from kv_navigator.environment_check import (  # noqa: E402
    BLOCK,
    DEFAULT_PORTS,
    PASS,
    RISK,
    EnvCheckSpec,
    SpecError,
    from_plan,
    heavy_rules_for,
    load_results_dir,
    managed_memory_mb_for,
    map_results,
    parse_precheck_log,
    render_envcheck_bundle,
)

MODULE_DIR = HERE.parent
VENDOR_DIR = MODULE_DIR / "vendor" / "kvpool_envcheck"


# ---------------------------------------------------------------------------
# 合成的上游 result.json
# ---------------------------------------------------------------------------
def record(rule_id: str, status: str, blocking: bool = True, failure_kind: str | None = None) -> dict:
    evidence = {"failure_kind": failure_kind} if failure_kind else {}
    return {
        "id": rule_id,
        "status": status,
        "problem": f"{rule_id} problem",
        "detail": f"{rule_id} {status}",
        "blocking": blocking,
        "evidence": evidence,
        "remediation": {"type": "manual", "description": "fix it"},
    }


def vendor_result(records: list[dict], exit_code: int | None = None) -> dict:
    """按上游 build_summary / result_exit_code 的口径由记录推出 summary 与退出码。"""
    blockers = [item for item in records if item["blocking"] and item["status"] in ("BLOCK", "MANUAL_REQUIRED", "NOT_EXECUTED")]
    if exit_code is None:
        if blockers:
            exit_code = 20
        elif any(item["status"] in ("WARN", "UNKNOWN") for item in records):
            exit_code = 10
        else:
            exit_code = 0
    summary = {
        "overall_status": "BLOCK" if exit_code == 20 else ("WARN" if exit_code == 10 else "PASS"),
        "blocking_count": len(blockers),
        "automatic_block_count": sum(1 for item in blockers if item["status"] == "BLOCK"),
        "blocking_not_executed_count": sum(1 for item in blockers if item["status"] == "NOT_EXECUTED"),
        "warning_count": sum(1 for item in records if item["status"] == "WARN"),
        "manual_required_count": sum(1 for item in records if item["status"] == "MANUAL_REQUIRED"),
    }
    return {"run_id": "20261224T000000Z_test", "exit_code": exit_code, "summary": summary, "check_results": records}


def node(result: dict | None, **extra) -> dict:
    data = {"exit_code": result["exit_code"] if result else None, "result": result}
    data.update(extra)
    return data


ALL_PASS = [record("DOCKER-001", "PASS"), record("CANN-001", "PASS"), record("MEM-001", "PASS"), record("KERNEL-001", "NOT_APPLICABLE")]


class GateMapTest(unittest.TestCase):
    def assertOverall(self, expected: str, results: dict, msg: str | None = None) -> dict:
        gate = map_results(results)
        self.assertEqual(gate["overall"], expected, msg or json.dumps(gate["reasons"], ensure_ascii=False))
        for entry in gate["items"]:
            self.assertIn(entry["level"], (BLOCK, RISK))
            self.assertIn(entry["kind"], ("vendor", "extra", "param", "host"))
        return gate

    def test_all_pass(self):
        gate = self.assertOverall(PASS, {"p0": node(vendor_result(ALL_PASS))})
        self.assertEqual(gate["items"], [])
        self.assertEqual(gate["not_executed"], [])

    def test_exit20_with_real_block_is_block(self):
        results = {"p0": node(vendor_result([record("DOCKER-001", "BLOCK"), record("CANN-001", "PASS")]))}
        gate = self.assertOverall(BLOCK, results)
        self.assertEqual([item["id"] for item in gate["items"]], ["DOCKER-001"])
        self.assertEqual(gate["items"][0]["remediation"], "fix it")

    def test_exit10_warn_is_risk(self):
        gate = self.assertOverall(RISK, {"p0": node(vendor_result([record("YUANRONG-MEM-001", "WARN", blocking=False)]))})
        self.assertEqual(gate["items"][0]["status"], "WARN")

    def test_manual_required_is_risk_not_block(self):
        # LINGQU-001：blocking + MANUAL_REQUIRED，上游退出码 20，但复跑无法消除，需人工确认。
        results = {"p0": node(vendor_result([record("LINGQU-001", "MANUAL_REQUIRED"), record("HCCS-001", "PASS")]))}
        self.assertEqual(results["p0"]["exit_code"], 20)
        gate = self.assertOverall(RISK, results)
        self.assertEqual(gate["nodes"]["p0"]["level"], RISK)

    def test_blocking_not_executed_needs_rerun(self):
        # HCCS-002 因 NPU 不空闲未执行：blocking_not_executed_count > 0 → RISK，进入 not_executed。
        results = {"p0": node(vendor_result([record("HCCS-002", "NOT_EXECUTED", failure_kind="devices_busy")]))}
        gate = self.assertOverall(RISK, results)
        self.assertEqual(
            gate["not_executed"],
            [{"source": "p0", "id": "HCCS-002", "blocking": True, "reason": "devices_busy", "detail": "HCCS-002 NOT_EXECUTED"}],
        )

    def test_skipped_heavy_check_is_risk_and_listed_for_rerun(self):
        results = {"p0": node(vendor_result([record("MEM-001", "NOT_EXECUTED", failure_kind="skipped_by_plan"), record("CANN-001", "PASS")]))}
        gate = self.assertOverall(RISK, results)
        self.assertEqual([item["id"] for item in gate["not_executed"]], ["MEM-001"])

    def test_real_block_wins_over_deferred(self):
        records = [record("MEM-001", "NOT_EXECUTED", failure_kind="skipped_by_plan"), record("HDK-001", "BLOCK")]
        self.assertOverall(BLOCK, {"p0": node(vendor_result(records))})

    def test_exit2_is_block(self):
        gate = self.assertOverall(BLOCK, {"p0": node(vendor_result(ALL_PASS, exit_code=2))})
        self.assertTrue(any("退出码 2" in reason for reason in gate["reasons"]))

    def test_missing_result_is_block(self):
        for bad in ({"exit_code": None, "result": None}, {"not_run": True}, {"exit_code": 20, "result": None, "error": "docker exec failed"}):
            self.assertOverall(BLOCK, {"p0": bad})

    def test_empty_results_is_block(self):
        self.assertOverall(BLOCK, {})

    def test_extra_and_param_items(self):
        base = node(vendor_result(ALL_PASS))
        extra_block = dict(base, extra={"items": [{"id": "KVCFG-001", "status": "BLOCK", "msg": "bad json"}]})
        self.assertOverall(BLOCK, {"p0": extra_block})
        extra_warn = dict(base, extra=[{"id": "ENV-001", "status": "WARN", "msg": "x"}])
        gate = self.assertOverall(RISK, {"p0": extra_warn})
        self.assertEqual(gate["items"][0]["kind"], "extra")
        param_block = dict(base, param={"overall": "BLOCK", "items": [{"name": "--foo", "status": "BLOCK", "msg": "unknown", "replaced_by": "--bar"}]})
        gate = self.assertOverall(BLOCK, {"p0": param_block})
        self.assertEqual(gate["items"][0]["id"], "--foo")
        self.assertEqual(gate["items"][0]["remediation"], "--bar")
        not_executed = dict(base, extra=[{"id": "ENV-001", "status": "NOT_EXECUTED", "msg": "no env"}])
        gate = self.assertOverall(RISK, {"p0": not_executed})
        self.assertEqual(gate["not_executed"][0]["reason"], "extra")
        self.assertOverall(PASS, {"p0": dict(base, extra=[{"id": "MDB-001", "status": "NOT_APPLICABLE"}], param=[{"name": "--x", "status": "PASS"}])})

    def test_overall_status_block_without_records_is_block(self):
        result = vendor_result(ALL_PASS, exit_code=20)
        result["summary"]["overall_status"] = "BLOCK"
        self.assertOverall(BLOCK, {"p0": node(result)})

    def test_host_precheck(self):
        host_block = {"overall": "FAIL", "items": [{"id": "IMAGE-001", "status": "BLOCK", "msg": "image missing"}, {"id": "DOCKER-001", "status": "PASS"}]}
        gate = self.assertOverall(BLOCK, {"host_precheck": host_block, "p0": node(vendor_result(ALL_PASS))})
        self.assertEqual(gate["items"][0]["kind"], "host")
        host_warn = {"overall": "PASS", "items": [{"id": "DISK-001", "status": "WARN", "msg": "low"}]}
        self.assertOverall(RISK, {"host_precheck": host_warn, "p0": node(vendor_result(ALL_PASS))})
        self.assertOverall(PASS, {"host_precheck": {"overall": "PASS", "items": [{"id": "DOCKER-001", "status": "PASS"}]}, "p0": node(vendor_result(ALL_PASS))})

    def test_multi_node_worst_wins(self):
        results = {"p0": node(vendor_result(ALL_PASS)), "d0": node(vendor_result([record("HDK-001", "WARN", blocking=False)])), "d1": node(vendor_result(ALL_PASS))}
        gate = self.assertOverall(RISK, results)
        self.assertEqual(gate["nodes"]["p0"]["level"], PASS)
        self.assertEqual(gate["nodes"]["d0"]["exit_code"], 10)
        results["d1"] = node(vendor_result([record("CANN-001", "BLOCK")]))
        self.assertOverall(BLOCK, results)

    def test_parse_precheck_log(self):
        text = "[PASS] DOCKER-001 docker ok\n[BLOCK] IMAGE-001 image missing\n[WARN] DISK-001 low\nHOST_PRECHECK_WARN=1\nHOST_PRECHECK_FAIL\n"
        parsed = parse_precheck_log(text)
        self.assertEqual(parsed["overall"], "FAIL")
        self.assertEqual([item["status"] for item in parsed["items"]], ["PASS", "BLOCK", "WARN"])
        tab = parse_precheck_log("PASS\tDOCKER-001\tdocker ok\nBLOCK\tIMAGE-001\tmissing\nHOST_PRECHECK_OK\n")
        self.assertEqual(tab["items"][1]["msg"], "missing")
        self.assertEqual(tab["overall"], "PASS")

    def test_load_results_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "host_precheck.log").write_text("[PASS] DOCKER-001 ok\nHOST_PRECHECK_OK\n", encoding="utf-8")
            p0 = root / "p0"
            p0.mkdir()
            (p0 / "kvpool_envcheck_old.result.json").write_text(json.dumps(vendor_result([record("HDK-001", "BLOCK")], exit_code=20)), encoding="utf-8")
            (p0 / "kvpool_envcheck_new.result.json").write_text(json.dumps(vendor_result(ALL_PASS)), encoding="utf-8")
            (p0 / "exit_code").write_text("0\n", encoding="utf-8")
            (p0 / "extra_checks.json").write_text(json.dumps({"items": [{"id": "KVCFG-001", "status": "PASS"}]}), encoding="utf-8")
            d0 = root / "d0"
            d0.mkdir()
            (d0 / "exit_code").write_text("none", encoding="utf-8")
            loaded = load_results_dir(root, expected_nodes=["p0", "d0", "d1"])
            self.assertEqual(loaded["p0"]["result"]["exit_code"], 0)
            self.assertEqual(loaded["p0"]["extra"]["items"][0]["id"], "KVCFG-001")
            self.assertTrue(loaded["d0"]["error"].startswith("上游未运行"))
            self.assertTrue(loaded["d1"]["not_run"])
            gate = map_results(loaded)
            self.assertEqual(gate["overall"], BLOCK)
            self.assertTrue(any("d1" in reason and "未运行" in reason for reason in gate["reasons"]))


# ---------------------------------------------------------------------------
# plan → spec（夹具与 runs/kv_navigator-build-20261224/sample_plan.json 同构）
# ---------------------------------------------------------------------------
def kv_config(kv_role: str, side: str, store_backend: str = "mooncake") -> dict:
    extra: dict = {"backend": store_backend, "lookup_rpc_port": "0" if side == "p" else "1"}
    if store_backend == "mooncake":
        if side == "p":
            extra["enable_lookup"] = True
        else:
            extra.update(enable_lookup=False, save_decode_cache=False)
    elif side == "p":
        extra["use_layerwise"] = True
    store = {"kv_connector": "AscendStoreConnector", "kv_role": kv_role, "kv_connector_extra_config": extra}
    return {
        "kv_connector": "MultiConnector",
        "kv_role": kv_role,
        "kv_connector_extra_config": {"connectors": [{"kv_connector": "MooncakeConnectorV2", "kv_role": kv_role}, store]},
    }


def sample_plan() -> dict:
    return {
        "schema": {"version": "1.0"},
        "cluster": {"name": "glm53-a3-4n"},
        "platform": {
            "server_type": "A3",
            "physical_cards_per_node": 8,
            "logical_npus_per_node": 16,
            "nodes": 2,
            "hosts": ["192.0.2.11", "192.0.2.12"],
        },
        "model": {"name": "GLM", "inference_image": "quay.io/ascend/vllm-ascend:v0.34.0rc1", "inference_engine": "vLLM"},
        "kv_backend": {
            "type": "mooncake",
            "mode": "standalone",
            "level": 2,
            "per_npu_dram_gb": 40,
            "per_node_dram_gib": 640,
            "nodes": [
                {"name": "N0", "host": "192.0.2.11", "role": "prefill"},
                {"name": "N1", "host": "192.0.2.12", "role": "decode"},
            ],
        },
        "infra": {"memory": {"per_server_gb": 2048}, "ssd": {"enabled": False, "disks_per_server": 0}, "nic": {"name": "eth0"}},
        "instances": [
            {"role": "prefill", "name": "P0", "node": 0, "host": "192.0.2.11", "port": 8000, "engine_id": "0", "npus": 16, "env": {"A": "1"}, "kv_transfer_config": kv_config("kv_producer", "p")},
            {"role": "decode", "name": "D0", "node": 1, "host": "192.0.2.12", "port": 8000, "engine_id": "1", "npus": 16, "env": {"B": "2"}, "kv_transfer_config": kv_config("kv_consumer", "d")},
        ],
        "param_liveness": {
            "params": [
                {"name": "--kv-transfer-config", "kind": "cli", "status": "present", "replaced_by": None},
                {"name": "MOONCAKE_CONFIG_PATH", "kind": "env", "status": "present", "replaced_by": None},
                {"name": "--old-flag", "kind": "cli", "status": "absent", "replaced_by": "--new-flag"},
            ]
        },
        "envcheck": {"skip_heavy": True},
    }


def legacy_plan() -> dict:
    """旧形态：instances[] 的每一项就是一个节点。"""
    return {"hardware": "910B", "backend": "memcache", "instances": [{"role": "single", "ip": "10.0.0.5"}]}


class FromPlanTest(unittest.TestCase):
    def test_schema5_plan(self):
        spec = EnvCheckSpec.from_plan(sample_plan())  # cli.py 的调用方式
        self.assertEqual((spec.hardware, spec.backend, spec.deployment_mode, spec.link_type), ("A3", "mooncake", "multi-node", "hccs"))
        self.assertEqual(spec.image, "quay.io/ascend/vllm-ascend:v0.34.0rc1")
        self.assertEqual(spec.nic, "eth0")
        n0, n1 = spec.nodes
        self.assertEqual((n0.name, n0.role, n0.host, n0.npus, n0.physical_cards),
                         ("N0", "prefill", "192.0.2.11", 16, 8))
        self.assertEqual((n1.name, n1.role), ("N1", "decode"))
        # 每台 640GiB = per_node_dram_gib；P 与 D 相同
        self.assertEqual([managed_memory_mb_for(item, spec) for item in spec.nodes], [640 * 1024, 640 * 1024])
        self.assertEqual([item.container for item in spec.nodes], ["kv_navigator_glm53_a3_4n_N0", "kv_navigator_glm53_a3_4n_N1"])
        self.assertEqual([item.instances for item in spec.nodes], [["P0"], ["D0"]])
        self.assertEqual([item.env for item in spec.nodes], [{"A": "1"}, {"B": "2"}])
        self.assertEqual(json.loads(n1.kv_transfer_config_json)["kv_role"], "kv_consumer")
        self.assertEqual([(p.name, p.kind, p.replaced_by) for p in spec.expected_params][2], ("--old-flag", "cli", "--new-flag"))
        self.assertEqual(spec.heavy_rules(), ("MEM-001", "HCCS-002"))
        self.assertTrue(spec.skip_heavy)
        self.assertEqual(spec.ports, DEFAULT_PORTS)

    def test_capacity_only_node_from_extra_hosts(self):
        plan = sample_plan()
        plan["platform"].update(nodes=3, hosts=["192.0.2.11", "192.0.2.12", "192.0.2.13"])
        plan["instances"].append({"role": "capacity-only", "name": "N2", "node": 2, "host": "192.0.2.13", "port": None, "engine_id": None, "npus": 0})
        nodes = from_plan(plan).nodes
        self.assertEqual(len(nodes), 3)
        # kv_backend.nodes 没有第 3 台的条目时，节点名与 02 部署包一致，退回 node{序号}
        self.assertEqual((nodes[2].name, nodes[2].role, nodes[2].host, nodes[2].instances), ("node2", "capacity-only", "192.0.2.13", []))
        self.assertEqual(managed_memory_mb_for(nodes[2], from_plan(plan)), 640 * 1024)

    def test_colocated_prefill_and_decode_is_single(self):
        plan = sample_plan()
        plan["platform"].update(nodes=1, hosts=["192.0.2.11"])
        plan["kv_backend"]["nodes"] = [{"name": "N0", "host": "192.0.2.11"}]
        plan["instances"][1].update(node=0, host="192.0.2.11")
        spec = from_plan(plan)
        self.assertEqual((len(spec.nodes), spec.nodes[0].role, spec.deployment_mode), (1, "single", "single-node"))
        self.assertEqual(sorted(spec.nodes[0].instances), ["D0", "P0"])

    def test_legacy_shape_and_aliases(self):
        spec = from_plan(legacy_plan())
        self.assertEqual((spec.hardware, spec.backend, spec.link_type, spec.deployment_mode), ("A2", "memcache", "roce", "single-node"))
        item = spec.nodes[0]
        self.assertEqual((item.name, item.role, item.host, item.container), ("single-1", "single", "10.0.0.5", "kv-navigator-single-1"))
        self.assertEqual(spec.heavy_rules(), ())  # A2 的 MEM-001 只读 /proc/meminfo，不算重检查
        self.assertEqual(managed_memory_mb_for(item, spec), 40 * 1024 * 8)

    def test_explicit_memory_and_mode_override(self):
        plan = legacy_plan()
        plan["instances"][0]["managed_memory_mb"] = 655360
        plan["deployment_mode"] = "multi"
        with self.assertRaises(SpecError):  # 只有一个节点却声明多机
            from_plan(plan)
        plan["deployment_mode"] = "single"
        self.assertEqual(managed_memory_mb_for(from_plan(plan).nodes[0], from_plan(plan)), 655360)

    def test_heavy_rules_follow_hardware_and_link(self):
        for hardware, link, expected in (("A3", "hccs", ("MEM-001", "HCCS-002")), ("A3", "roce", ("MEM-001",)), ("A2", "roce", ()), ("A5", "ub", ())):
            self.assertEqual(heavy_rules_for({"hardware": hardware, "link_type": link}), expected)

    def test_ssd(self):
        plan = sample_plan()
        plan["infra"]["ssd"] = {"enabled": True}
        ssd = from_plan(plan).ssd
        self.assertTrue(ssd.enabled)
        self.assertEqual((ssd.kind, ssd.vendor_path()), ("dir", "/data2/mooncake_kv"))
        plan["infra"]["ssd"] = {"enabled": True, "devices": ["/dev/nvme1n1", "/dev/nvme2n1"]}
        self.assertEqual((from_plan(plan).ssd.kind, from_plan(plan).ssd.vendor_path()), ("device", "/dev/nvme1n1"))
        plan = sample_plan()  # level=3 即使 infra.ssd 未打开也按三级处理
        plan["kv_backend"]["level"] = 3
        self.assertTrue(from_plan(plan).ssd.enabled)

    def test_invalid_plans(self):
        def link(plan):
            plan["platform"]["link_type"] = "ub"

        def backend(plan):
            plan["kv_backend"]["type"] = "ucm"

        def hardware(plan):
            plan["platform"]["server_type"] = "A7"

        def json_broken(plan):
            plan["instances"][0]["kv_transfer_config"] = "{broken"

        def single_mismatch(plan):
            plan["platform"].update(nodes=1, hosts=["192.0.2.11"])
            plan["envcheck"]["deployment_mode"] = "multi-node"

        def ssd_dir_memcache(plan):
            plan.update(backend=None)
            plan["kv_backend"]["type"] = "memcache"
            plan["infra"]["ssd"] = {"enabled": True, "kind": "dir", "path": "/data2"}

        def ssd_without_path_memcache(plan):
            plan["kv_backend"]["type"] = "memcache"
            plan["infra"]["ssd"] = {"enabled": True}

        cases = (link, backend, hardware, json_broken, single_mismatch, ssd_dir_memcache, ssd_without_path_memcache)
        for mutate in cases:
            plan = sample_plan()
            mutate(plan)
            with self.assertRaises(SpecError, msg=mutate.__name__):
                from_plan(plan)
        for legacy in (
            {"hardware": "A3", "backend": "memcache", "instances": []},
            {"hardware": "A3", "backend": "memcache", "instances": [{"role": "worker", "host": "a"}]},
            {"hardware": "A3", "backend": "memcache", "instances": [{"role": "prefill", "host": ""}]},
            {"hardware": "A3", "backend": "memcache", "instances": [{"role": "prefill", "host": "a"}, {"role": "decode", "host": "b", "name": "prefill-1"}]},
            {"hardware": "A3", "backend": "memcache", "ssd": {"enabled": True, "path": "/dev/nvme1n1"}, "instances": [{"role": "single", "host": "a"}], "envcheck": {"ports": []}},
        ):
            with self.assertRaises(SpecError):
                from_plan(legacy)
        with self.assertRaises(SpecError):
            from_plan({"backend": "yuanrong", "hardware": "A3", "ssd": {"enabled": True, "path": "/dev/nvme1n1"}, "instances": [{"role": "single", "host": "a"}]})
        with self.assertRaises(SpecError):
            from_plan("not a dict")

    def test_maintenance_window_takes_precedence(self):
        plan = sample_plan()
        plan["envcheck"] = {"skip_heavy": True, "maintenance_window": True}
        spec = from_plan(plan)
        self.assertTrue(spec.maintenance_window)
        self.assertFalse(spec.skip_heavy)

    def test_envcheck_options(self):
        plan = sample_plan()
        plan["envcheck"].update(ports=[8000, 2379], mongodb={"host": "10.0.0.9", "port": 27017})
        spec = from_plan(plan)
        self.assertEqual(spec.ports, (8000, 2379))
        self.assertEqual(spec.mongodb, {"host": "10.0.0.9", "port": 27017, "enabled": True})
        plan["param_liveness"]["params"].append({"name": "x", "kind": "bool"})
        with self.assertRaises(SpecError):
            from_plan(plan)

    def test_to_dict_resolves_node_values(self):
        data = from_plan(sample_plan()).to_dict()
        self.assertEqual([item["managed_memory_mb"] for item in data["nodes"]], [655360, 655360])
        self.assertEqual(data["heavy_rules"], ["MEM-001", "HCCS-002"])
        self.assertEqual(json.loads(data["nodes"][1]["kv_transfer_config_json"])["kv_role"], "kv_consumer")


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------
def find_bash() -> str | None:
    return shutil.which("bash")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.files = render_envcheck_bundle(from_plan(sample_plan()), cls.out / "bundle")
        cls.bundle = cls.out / "bundle" / "01_envcheck"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_returns_relative_paths_and_expected_files(self):
        self.assertIsInstance(self.files, list)
        self.assertEqual(self.files, sorted(set(self.files)))
        self.assertTrue(all(isinstance(item, str) and item.startswith("01_envcheck/") for item in self.files))
        names = {Path(item).name for item in self.files}
        for name in (
            "00_host_precheck.sh",
            "run_envcheck.sh",
            "extra_checks.py",
            "param_precheck.sh",
            "param_precheck.py",
            "envcheck_spec.json",
            "envcheck_manifest.json",
            "kvpool_envcheck.py",
            "rules.json",
            "mem_scan.py",
            "hccs_test_a3.py",
            "gate_map.py",
        ):
            self.assertIn(name, names)
        for item in self.files:
            self.assertTrue((self.out / "bundle" / item).is_file(), item)
        self.assertEqual(len(json.loads((self.bundle / "vendor/kvpool_envcheck/rules.json").read_text(encoding="utf-8"))["rules"]), 24)

    def test_vendor_copy_matches_declared_hashes(self):
        declared = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", (MODULE_DIR / "vendor/VENDORED.md").read_text(encoding="utf-8"))
        self.assertEqual(len(declared), 7)
        for relative, digest in declared:
            path = MODULE_DIR / "vendor" / relative
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, relative)
            if relative.startswith("kvpool_envcheck/"):
                self.assertEqual(hashlib.sha256((self.bundle / "vendor" / relative).read_bytes()).hexdigest(), digest, relative)

    def test_shell_scripts_pass_bash_n(self):
        bash = find_bash()
        if not bash:
            self.skipTest("bash not available")
        for name in ("00_host_precheck.sh", "run_envcheck.sh", "param_precheck.sh"):
            # Git Bash 下绝对 Windows 路径会干扰 bash -n，因此进入目录用相对文件名。
            proc = subprocess.run([bash, "-n", name], cwd=self.bundle, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{name}: {proc.stderr}")

    def test_python_scripts_compile(self):
        for name in ("extra_checks.py", "param_precheck.py", "heavy_skip_launcher.py"):
            py_compile.compile(str(self.bundle / name), doraise=True, cfile=str(self.out / (name + "c")))

    def test_encoding_and_no_placeholders(self):
        for relative in self.files:
            raw = (self.out / "bundle" / relative).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), relative)
            self.assertNotIn(b"\r", raw, relative)
            raw.decode("utf-8")
        for name in ("00_host_precheck.sh", "run_envcheck.sh", "param_precheck.sh"):
            self.assertIsNone(re.search(r"@@[A-Z_]+@@", (self.bundle / name).read_text(encoding="utf-8")), name)

    def test_spec_json_and_rendered_values(self):
        spec = json.loads((self.bundle / "envcheck_spec.json").read_text(encoding="utf-8"))
        self.assertEqual([item["managed_memory_mb"] for item in spec["nodes"]], [655360, 655360])
        self.assertEqual(spec["heavy_rules"], ["MEM-001", "HCCS-002"])
        self.assertEqual([item["instances"] for item in spec["nodes"]], [["P0"], ["D0"]])
        run = (self.bundle / "run_envcheck.sh").read_text(encoding="utf-8")
        self.assertIn("SKIP_HEAVY=1", run)
        self.assertIn("HEAVY_RULES=('MEM-001' 'HCCS-002')", run)
        self.assertIn("'N0|prefill|kv_navigator_glm53_a3_4n_N0|655360|P0'", run)
        self.assertIn("SSD_ARGS=()", run)
        self.assertNotIn("rm -rf", run)
        host = (self.bundle / "00_host_precheck.sh").read_text(encoding="utf-8")
        self.assertIn("IMAGE='quay.io/ascend/vllm-ascend:v0.34.0rc1'", host)
        self.assertIn("PORTS=(50099 9003 19000 19001 19002 2379 2380 16600 8000 8001 8002 8003 8004 8005 8006 8007)", host)
        self.assertIn("'N0|prefill|kv_navigator_glm53_a3_4n_N0|192.0.2.11|16|655360|quay.io/ascend/vllm-ascend:v0.34.0rc1'", host)
        self.assertIn("HOST_PRECHECK_OK", host)
        self.assertIn("HOST_PRECHECK_FAIL", host)
        self.assertIn('DATA_DIR="${KV_NAVIGATOR_DATA_DIR:-/data2}"', host)  # 默认值位置不能带引号
        self.assertNotIn("rm -rf", host)

    def test_shell_quoting_and_variants(self):
        plan = sample_plan()
        plan["model"]["inference_image"] = "registry.example.com:5000/ascend/vllm'ascend:v1"
        plan["envcheck"] = {"maintenance_window": True}
        plan["infra"]["ssd"] = {"enabled": True, "kind": "device", "devices": ["/dev/nvme1n1"]}
        out = Path(tempfile.mkdtemp())
        render_envcheck_bundle(from_plan(plan), out)
        host = (out / "01_envcheck/00_host_precheck.sh").read_text(encoding="utf-8")
        self.assertIn("IMAGE='registry.example.com:5000/ascend/vllm'\"'\"'ascend:v1'", host)
        run = (out / "01_envcheck/run_envcheck.sh").read_text(encoding="utf-8")
        self.assertIn("SKIP_HEAVY=0", run)
        self.assertIn("MAINTENANCE_WINDOW=1", run)
        self.assertIn("SSD_ARGS=(--ssd-offload --ssd-path '/dev/nvme1n1')".replace("--ssd-offload --ssd-path", "'--ssd-offload' '--ssd-path'"), run)
        bash = find_bash()
        if bash:
            proc = subprocess.run([bash, "-n", "00_host_precheck.sh"], cwd=out / "01_envcheck", capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_gate_map_is_shipped_and_compiles(self):
        # I-008：脚本注释让现场用 gate_map.py 判定门禁，必须随包提供
        gm = self.bundle / "gate_map.py"
        self.assertTrue(gm.is_file(), "gate_map.py 未随包提供")
        self.assertIn("01_envcheck/gate_map.py", self.files)
        py_compile.compile(str(gm), doraise=True, cfile=str(self.out / "gate_map.pyc"))

    def test_serve_dir_default_probes_03_deploy_then_02_deploy(self):
        # I-004：默认部署脚本目录自动探测界面三件套布局（../03_deploy），其次 kv_navigator gen 布局（../02_deploy）
        run = (self.bundle / "run_envcheck.sh").read_text(encoding="utf-8")
        lines = run.splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith('SERVE_DIR="${KV_NAVIGATOR_SERVE_DIR:-}"'))
        block, fis = [], 0
        for line in lines[start:]:
            block.append(line)
            if line.strip() == "fi":
                fis += 1
                if fis == 2:
                    break
        self.assertEqual(fis, 2, "SERVE_DIR 探测块不完整")
        bash = find_bash()
        if not bash:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("01_plan", "02_envcheck", "03_deploy"):
                (root / sub).mkdir()
            cmd = 'BUNDLE_DIR="$1"; ' + "\n".join(block) + '; printf "%s" "$SERVE_DIR"'
            proc = subprocess.run([bash, "-c", cmd, "_", (root / "02_envcheck").as_posix()],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, f"{(root / '02_envcheck').as_posix()}/../03_deploy")
            shutil.rmtree(root / "03_deploy")
            proc = subprocess.run([bash, "-c", cmd, "_", (root / "02_envcheck").as_posix()],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, f"{(root / '02_envcheck').as_posix()}/../02_deploy")

    def test_host_precheck_npu_count_awk_handles_both_npu_smi_formats(self):
        # I-005：npu-smi 26.3 表格（编号+型号同列）不再数出 0 卡
        bash = find_bash()
        if not bash:
            self.skipTest("bash not available")
        host = (self.bundle / "00_host_precheck.sh").read_text(encoding="utf-8")
        host_lines = host.splitlines()
        # NPU_COUNT 的 awk 程序是跨行写法：截到以 )" 结尾的行
        start = next(i for i, l in enumerate(host_lines) if l.strip().startswith("NPU_COUNT="))
        end = next(i for i in range(start, len(host_lines)) if host_lines[i].rstrip().endswith(')"'))
        line = "\n".join(l.strip() for l in host_lines[start:end + 1])
        pipeline = line.split("=", 1)[1].strip()[3:-2]  # 去掉前缀 "$( 与后缀 )"
        old_format = NPU_INFO_A3 + "NPU | Process id | Process name\n| 2 | 12345 | python |\n"
        new_format = ("| NPU Name | Health | Power(W) |\n"
                      + "".join(f"| {i}     910B3 | OK | 100 |\n" for i in range(8))
                      + "| Process id | Process name |\n| 0 | 123 | python |\n")
        import os
        for sample, expected in ((old_format, "16"), (new_format, "8")):
            # Git Bash 会把以 / 开头的参数当作路径转换，改用 eval + 环境变量传入
            proc = subprocess.run([bash, "-c", 'eval "$PIPE"'], capture_output=True, text=True,
                                  env={**os.environ, "NPU_INFO": sample, "PIPE": pipeline})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), expected, sample[:60])

    def test_legacy_single_node_renders_without_heavy_rules(self):
        out = Path(tempfile.mkdtemp())
        render_envcheck_bundle(from_plan(legacy_plan()), out)
        run = (out / "01_envcheck/run_envcheck.sh").read_text(encoding="utf-8")
        self.assertIn("HEAVY_RULES=()", run)
        self.assertIn("LINK_TYPE='roce'", run)
        self.assertIn("'single-1|single|kv-navigator-single-1|327680|single-1'", run)


# ---------------------------------------------------------------------------
# 重检查跳过启动器：用真实 vendor 副本验证
# ---------------------------------------------------------------------------
class HeavySkipLauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        launcher_path = MODULE_DIR / "templates" / "heavy_skip_launcher.py"
        spec = importlib.util.spec_from_file_location("kv_navigator_heavy_skip_launcher_under_test", launcher_path)
        cls.lau = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.lau)
        try:
            cls.vendor = cls.lau.load_vendor(VENDOR_DIR)
        except Exception as exc:  # 本机缺 regex 等依赖时跳过
            raise unittest.SkipTest(f"vendor cannot be imported on this machine: {exc}") from None
        cls.catalog = cls.vendor.load_catalog(cls.vendor.DEFAULT_CATALOG)
        cls.context = cls.vendor.CheckContext(
            hardware="A3",
            backend="memcache",
            managed_memory_mb=32768,
            deployment_mode="multi-node",
            link_type="hccs",
            ssd_offload=False,
            ssd_path=None,
            peer_eid=None,
            progress=None,
        )

    def test_defers_heavy_rules(self):
        before = hashlib.sha256((VENDOR_DIR / "kvpool_envcheck.py").read_bytes()).hexdigest()
        self.lau.install_skip(self.vendor, {"MEM-001", "HCCS-002"})
        records = self.vendor.collect_check_results(self.catalog, self.context)
        by_id = {item["id"]: item for item in records}
        self.assertEqual(len(records), 10)  # A3 + memcache + hccs + multi-node 适用 10 条
        for rule_id in ("MEM-001", "HCCS-002"):
            self.assertEqual(by_id[rule_id]["status"], "NOT_EXECUTED", rule_id)
            self.assertTrue(by_id[rule_id]["blocking"], rule_id)
            self.assertTrue(by_id[rule_id]["evidence"]["skipped_by_plan"], rule_id)
            self.assertIn("maintenance window", by_id[rule_id]["detail"])
        # 静态规则 HCCS-001 仍然照常执行（本机无 NPU，因此如实 BLOCK）。
        self.assertEqual(by_id["HCCS-001"]["status"], "BLOCK")
        exit_code = self.vendor.result_exit_code(records)
        summary = self.vendor.build_summary(records, exit_code)
        self.assertEqual(exit_code, 20)
        self.assertEqual(summary["blocking_not_executed_count"], 2)
        gate = map_results({"p0": {"exit_code": exit_code, "result": {"exit_code": exit_code, "summary": summary, "check_results": records}}})
        self.assertEqual(gate["overall"], BLOCK)
        self.assertEqual(sorted(item["id"] for item in gate["not_executed"]), ["HCCS-002", "MEM-001"])
        self.assertEqual(hashlib.sha256((VENDOR_DIR / "kvpool_envcheck.py").read_bytes()).hexdigest(), before)

    def test_rejects_unskippable_rules(self):
        self.assertEqual(self.lau.main(["--vendor", str(VENDOR_DIR), "--skip", "CANN-001", "--", "--hardware", "A3"]), 2)


# ---------------------------------------------------------------------------
# 容器内脚本的纯函数（加载渲染后的文件）
# ---------------------------------------------------------------------------
SERVE_SCRIPT = """#!/bin/bash
export MMC_LOCAL_CONFIG_PATH="$POOL_DIR/configs/mmc-local-p.conf"
export MEMCACHE_HYBRID_HOME_PATH=/usr/local/memcache_hybrid/latest
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"fabric_memory.max_capacity": "32"}'
vllm serve model \\
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false}}]},"engine_id":"1"}' \\
  --port 8000
"""

NPU_INFO_A3 = (
    "+---+---+---+---+\n| NPU | Name | Health | Power(W) |\n| Chip | Bus-Id | AICore(%) | HBM |\n+---+---+---+---+\n"
    + "".join(f"| {index} | 910_93B1 | OK | 100 |\n| {index} | 0000:1B:00.0 | 0 | 0 |\n" for index in range(16))
)


class ExtraChecksFunctionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        render_envcheck_bundle(from_plan(sample_plan()), cls.out)
        cls.ec = load_module(cls.out / "01_envcheck/extra_checks.py", "kv_navigator_extra_checks_under_test")
        cls.pp = load_module(cls.out / "01_envcheck/param_precheck.py", "kv_navigator_param_precheck_under_test")
        cls.spec = json.loads((cls.out / "01_envcheck/envcheck_spec.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def kv(self, role: str) -> str:
        return next(item["kv_transfer_config_json"] for item in self.spec["nodes"] if item["role"] == role)

    def test_kv_transfer_config_roles_mooncake_is_strict(self):
        self.assertEqual(self.ec.validate_kv_transfer_config(self.kv("prefill"), "prefill", "mooncake"), [])
        self.assertEqual(self.ec.validate_kv_transfer_config(self.kv("decode"), "decode", "mooncake"), [])
        wrong_role = self.ec.validate_kv_transfer_config(self.kv("prefill"), "decode", "mooncake")
        self.assertTrue(any("enable_lookup" in error for error in wrong_role))
        self.assertTrue(any("save_decode_cache" in error for error in wrong_role))
        for broken, needle in (
            ("{bad", "JSON"),
            ("[]", "对象"),
            (json.dumps({"kv_connector": "MultiConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"connectors": []}}), "为空"),
            (json.dumps({"kv_connector": "MultiConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"connectors": [{"kv_connector": "MooncakeConnectorV2"}]}}), "AscendStoreConnector"),
            (json.dumps({"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer", "kv_connector_extra_config": {"backend": "mooncake", "enable_lookup": False}}), "kv_role 应为 kv_producer"),
            (json.dumps({"kv_role": "kv_producer"}), "kv_connector"),
        ):
            self.assertTrue(any(needle in error for error in self.ec.validate_kv_transfer_config(broken, "prefill", "mooncake")), broken)
        self.assertEqual(self.ec.validate_kv_transfer_config("", "prefill", "mooncake"), [])
        self.assertEqual(self.ec.validate_kv_transfer_config("", "prefill", "yuanrong"), [])

    def test_memcache_without_role_fields_is_not_blocked(self):
        # R5 实测形态：MemCache 的 AscendStore 不带 enable_lookup / save_decode_cache，不能误拦。
        plain = json.dumps({"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer", "kv_connector_extra_config": {"backend": "memcache", "use_layerwise": False}})
        self.assertEqual(self.ec.validate_kv_transfer_config(plain, "decode", "memcache"), [])
        # 带了字段就要核对取值。
        wrong = json.dumps({"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer", "kv_connector_extra_config": {"backend": "memcache", "enable_lookup": True}})
        self.assertTrue(self.ec.validate_kv_transfer_config(wrong, "decode", "memcache"))

    def test_extract_kv_transfer_from_serve_script(self):
        configs = self.ec.extract_kv_transfer(SERVE_SCRIPT)
        self.assertEqual(len(configs), 1)
        self.assertEqual(json.loads(configs[0])["kv_connector"], "MultiConnector")
        heredoc = "KV_TRANSFER=$(cat <<'JSON'\n" + self.kv("prefill") + "\nJSON\n)\nvllm serve m --kv-transfer-config \"$KV_TRANSFER\"\n"
        self.assertEqual(self.ec.extract_kv_transfer(heredoc), [self.kv("prefill")])
        self.assertEqual(self.ec.extract_kv_transfer("vllm serve m --kv-transfer-config=$KV_TRANSFER"), [])

    def test_npu_smi_parsing(self):
        process = "+---+---+---+---+\n| NPU | Process id | Process name | Memory |\n| 2 | 12345 | python | 1024 |\n| 3 | 12346 | vllm | 512 |\n"
        info = self.ec.classify_npu_smi(NPU_INFO_A3 + process)
        self.assertEqual(info, {"count": 16, "models": ["910_93B1"], "hardware": "A3"})
        self.assertEqual(self.ec.npu_processes(NPU_INFO_A3 + process), ["12345 python", "12346 vllm"])
        a2 = self.ec.classify_npu_smi("| NPU | Name | Health |\n| 0 | 910B4 | OK |\n| 0 | 0000:C1:00.0 | 0 |\n")
        self.assertEqual((a2["count"], a2["hardware"]), (1, "A2"))
        a5 = self.ec.classify_npu_smi("| NPU | Name | Health |\n| 0 | 950DT | OK |\n| 1 | 950DT | OK |\n")
        self.assertEqual((a5["count"], a5["hardware"]), (2, "A5"))
        self.assertEqual(self.ec.classify_npu_smi("")["hardware"], "")

    def test_classify_npu_smi_handles_26_3_merged_columns(self):
        # I-010：npu-smi 26.3.0.b081 的 NPU 行是 "| 0     910B3 | OK | ..."（编号+型号同列）
        npu_smi_263 = ("| NPU Name | Health | Power(W) |\n"
                       + "".join(f"| {i}     910B3 | OK | 100 |\n" for i in range(8))
                       + "| Process id | Process name |\n| 0 | 123 | python |\n")
        info = self.ec.classify_npu_smi(npu_smi_263)
        self.assertEqual(info, {"count": 8, "models": ["910B3"], "hardware": "A2"})

    def test_colocated_single_role_allows_policy_injected_producer(self):
        # I-007：合并部署（single，P/D 同体）policy p 侧注入 kv_producer 与 kv_both 同为合法；
        # 只 kv_consumer（不写池）不合法。
        store = {"kv_connector": "AscendStoreConnector",
                 "kv_connector_extra_config": {"backend": "memcache", "enable_lookup": True, "use_layerwise": True}}
        producer = json.dumps({"kv_connector": "MultiConnector", "kv_role": "kv_producer",
                               "kv_connector_extra_config": {"connectors": [
                                   {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer"}, store]}})
        both = json.dumps({"kv_connector": "MultiConnector", "kv_role": "kv_both",
                           "kv_connector_extra_config": {"connectors": [
                               {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_both"}, store]}})
        self.assertEqual(self.ec.validate_kv_transfer_config(producer, "single", "memcache"), [])
        self.assertEqual(self.ec.validate_kv_transfer_config(both, "single", "memcache"), [])
        consumer = json.dumps({"kv_connector": "MultiConnector", "kv_role": "kv_consumer",
                               "kv_connector_extra_config": {"connectors": [
                                   {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"},
                                   {"kv_connector": "AscendStoreConnector",
                                    "kv_connector_extra_config": {"backend": "memcache"}}]}})
        errors = self.ec.validate_kv_transfer_config(consumer, "single", "memcache")
        self.assertTrue(any("single" in error and "kv_role" in error for error in errors), errors)

    def test_env_file_and_launch_env(self):
        env = self.ec.parse_env_file("export A=1\nB='x y'\n# c\nexport C=\"/p/q.conf\"\nBAD\n")
        self.assertEqual(env, {"A": "1", "B": "x y", "C": "/p/q.conf"})
        self.assertEqual(set(self.ec.launch_env_rules("mooncake", "A3")[0]), {"MOONCAKE_CONFIG_PATH", "ASCEND_GLOBAL_RESOURCE_CONFIG", "ASCEND_ENABLE_USE_FABRIC_MEM"})
        self.assertEqual(self.ec.launch_env_rules("mooncake", "A2")[0], ["MOONCAKE_CONFIG_PATH"])
        # .129 真机测试 #2：MEMCACHE_HYBRID_HOME_PATH 降为 recommended（.129 实测 Provider 在同容器内实际初始化成功）
        self.assertEqual(self.ec.launch_env_rules("memcache", "A2")[0], ["MMC_LOCAL_CONFIG_PATH"])
        for backend_name in ("memcache", "mooncake"):
            # D-12：A5 不注入 ASCEND_ENABLE_USE_FABRIC_MEM（没有依据），fabric 只对 A3 必需
            self.assertFalse({"ASCEND_GLOBAL_RESOURCE_CONFIG", "ASCEND_ENABLE_USE_FABRIC_MEM"}
                             & set(self.ec.launch_env_rules(backend_name, "A5")[0]))
        full = {"MOONCAKE_CONFIG_PATH": "$POOL_DIR/c.json", "ASCEND_GLOBAL_RESOURCE_CONFIG": "{}", "ASCEND_ENABLE_USE_FABRIC_MEM": "1"}
        self.assertEqual(self.ec.check_launch_env("mooncake", "A3", full, None)["status"], "PASS")  # 含占位符的路径不查存在性
        self.assertEqual(self.ec.check_launch_env("mooncake", "A3", {"MOONCAKE_CONFIG_PATH": "/c.json"}, None)["status"], "BLOCK")
        self.assertEqual(self.ec.check_launch_env("mooncake", "A3", {}, None)["status"], "NOT_EXECUTED")
        self.assertEqual(self.ec.check_launch_env("mooncake", "A3", {}, full)["status"], "PASS")
        self.assertEqual(self.ec.check_launch_env("yuanrong", "A3", {"DS_ENABLE_REMOTE_H2D": "0"}, None)["status"], "PASS")

    def test_mongodb_ports(self):
        self.assertEqual(self.ec.check_mongodb(None)["status"], "NOT_APPLICABLE")
        self.assertEqual(self.ec.check_mongodb({"enabled": False, "host": "x"})["status"], "NOT_APPLICABLE")
        self.assertEqual(self.ec.check_mongodb({"enabled": True})["status"], "BLOCK")
        self.assertEqual(self.ec.check_mongodb({"enabled": True, "host": "h", "port": 1}, connect=lambda h, p: None)["status"], "PASS")
        self.assertEqual(self.ec.check_mongodb({"enabled": True, "host": "h"}, connect=self._refuse)["status"], "BLOCK")
        self.assertEqual(self.ec.check_ports([8000], bind=lambda port: True)["status"], "PASS")
        self.assertEqual(self.ec.check_ports([8000, 8001], bind=lambda port: port == 8000)["msg"], "端口已被占用：8001")

    @staticmethod
    def _refuse(host, port):
        raise OSError("refused")

    def test_run_checks(self):
        spec = dict(self.spec, mongodb={"enabled": True, "host": "h"})
        idle = "PID COMMAND\n7 python extra_checks.py --spec x\n"
        items = self.ec.run_checks(spec, spec["nodes"][0], {}, None, NPU_INFO_A3, idle, bind=lambda port: True)
        by_id = {item["id"]: item for item in items}
        self.assertEqual(by_id["ENV-001"]["status"], "NOT_EXECUTED")  # 没有 serve 脚本 / 环境文件
        self.assertEqual(by_id["KVCFG-001"]["status"], "PASS")  # plan 自带 kv_transfer_config
        self.assertEqual(by_id["MDB-001"]["status"], "BLOCK")
        self.assertEqual((by_id["PLAN-001"]["status"], by_id["PLAN-002"]["status"], by_id["PORT-001"]["status"], by_id["NPU-001"]["status"]), ("PASS", "PASS", "PASS", "PASS"))
        # 提供 serve 脚本：启动环境按脚本里的 export 核对；脚本的 kv 配置与 plan 的配置都要合格。
        items = self.ec.run_checks(spec, spec["nodes"][1], {}, None, NPU_INFO_A3, idle, bind=lambda port: True, serve_scripts=[SERVE_SCRIPT])
        by_id = {item["id"]: item for item in items}
        self.assertEqual(by_id["ENV-001"]["status"], "BLOCK")  # 脚本是 MemCache 形态，缺 Mooncake 必需变量
        self.assertEqual(by_id["KVCFG-001"]["status"], "PASS")
        self.assertIn("2 份", by_id["KVCFG-001"]["msg"])
        items = self.ec.run_checks(spec, spec["nodes"][0], {}, None, NPU_INFO_A3, idle, bind=lambda port: True, serve_scripts=[SERVE_SCRIPT])
        by_id = {item["id"]: item for item in items}
        self.assertEqual(by_id["KVCFG-001"]["status"], "BLOCK")  # 脚本里的 D 配置与 P 节点角色不符
        # 只贡献容量的节点
        capacity_only = dict(spec["nodes"][0], role="capacity-only")
        items = self.ec.run_checks(spec, capacity_only, {}, None, NPU_INFO_A3, idle, bind=lambda port: True)
        self.assertEqual({item["id"]: item["status"] for item in items}["KVCFG-001"], "NOT_APPLICABLE")

    def test_npu_not_idle(self):
        process = "NPU | Process id | Process name\n| 2 | 77 | python\n"
        busy = "PID COMMAND\n7 python extra_checks.py --spec x\n8 /usr/bin/python3 /usr/local/bin/vllm serve --x\n"
        items = self.ec.run_checks(self.spec, dict(self.spec["nodes"][0], npus=8), {}, None, NPU_INFO_A3 + process, busy, bind=lambda port: True)
        by_id = {item["id"]: item for item in items}
        self.assertEqual(by_id["NPU-001"]["status"], "BLOCK")
        self.assertIn("77 python", by_id["NPU-001"]["msg"])
        self.assertIn("8", by_id["NPU-001"]["msg"])
        self.assertEqual(self.ec.vllm_process_ids(busy), ["8"])
        self.assertEqual(self.ec.vllm_process_ids("PID COMMAND\n7 python extra_checks.py --spec x\n"), [])

    def test_param_precheck_functions(self):
        text = (
            "python3 -m vllm.entrypoints.openai.api_server \\\n  --model m \\\n"
            '  --kv-transfer-config "$KV_TRANSFER" \\\n  --tensor-parallel-size=8 \\\n  --port 8001 && echo done\n'
        )
        self.assertEqual(self.pp.extract_flags(text), ["--model", "--kv-transfer-config", "--tensor-parallel-size", "--port"])
        self.assertEqual(self.pp.extract_flags("vllm serve m --a --b"), ["--a", "--b"])
        self.assertEqual(self.pp.extract_flags("echo --not-serve"), [])
        self.assertEqual(self.pp.extract_flags('vllm serve --a="x y" --b'), ["--a", "--b"])
        help_text = "options:\n  --model MODEL\n  -h, --help\n  --tp TP, --tensor-parallel-size TP\n      --port PORT\n  --old, --new\n"
        self.assertEqual(self.pp.parse_help(help_text), {"--model", "--help", "--tp", "--tensor-parallel-size", "--port", "--old", "--new"})
        options = {"--model", "--tensor-parallel-size", "--new"}
        expected = [{"name": "--model", "kind": "cli"}, {"name": "--old", "kind": "cli", "replaced_by": "--new"}, {"name": "MOONCAKE_CONFIG_PATH", "kind": "env"}]
        results = self.pp.check_params(expected, ["--tensor-parallel-size", "--tensor-parallel"], options, {}, {"MOONCAKE_CONFIG_PATH": "/c.json"})
        by_name = {entry["name"]: entry for entry in results}
        self.assertEqual(by_name["--model"]["status"], "PASS")
        self.assertEqual(by_name["--old"]["status"], "BLOCK")
        self.assertEqual(by_name["--old"]["replaced_by"], "--new")
        self.assertEqual(by_name["--tensor-parallel"]["status"], "BLOCK")
        self.assertEqual(by_name["--tensor-parallel"]["closest"], "--tensor-parallel-size")
        self.assertFalse(by_name["--tensor-parallel"]["replaced_by"])
        self.assertEqual(by_name["MOONCAKE_CONFIG_PATH"]["status"], "PASS")
        self.assertEqual(self.pp.overall(results), "BLOCK")


# ---------------------------------------------------------------------------
# I-009：A2 MEM-001 改读默认池 /proc/sys/vm/nr_hugepages，非 2MB 页不 BLOCK
# ---------------------------------------------------------------------------
class VendorA2HugepagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        spec = importlib.util.spec_from_file_location("kv_navigator_vendor_a2_hugepages_under_test", VENDOR_DIR / "kvpool_envcheck.py")
        cls.vendor = importlib.util.module_from_spec(spec)
        sys.modules["kv_navigator_vendor_a2_hugepages_under_test"] = cls.vendor  # dataclass 需要 sys.modules 注册
        try:
            spec.loader.exec_module(cls.vendor)
        except Exception as exc:  # 本机缺 regex 等依赖时跳过
            raise unittest.SkipTest(f"vendor cannot be imported on this machine: {exc}") from None

    def probe(self, meminfo: dict, pool_pages: int, managed_mb: int) -> dict:
        self.vendor.read_proc_meminfo = lambda: dict(meminfo)
        self.vendor.read_default_hugepage_pool_pages = lambda: pool_pages
        return self.vendor.probe_a2_static_hugepages(managed_mb)

    def test_2mb_pool_passes_and_reads_nr_hugepages(self):
        probe = self.probe(
            {"Hugepagesize": "2048 kB", "HugePages_Total": "200000 ",
             "HugePages_Free": "199000 ", "HugePages_Rsvd": "0 "},
            200000, 320000)
        self.assertTrue(probe["ok"], probe)
        self.assertEqual(probe["page_size_kb"], 2048)
        self.assertEqual(probe["total_pages"], 200000)
        self.assertEqual(probe["total_pages_source"], "nr_hugepages")
        self.assertEqual(probe["available_memory_mb"], 199000 * 2)

    def test_non_2mb_default_pool_is_not_capability_blocked(self):
        # .130 现场：默认池 512MB × 640 页 = 320GB；托管 320GB → 按实际页大小核算后通过
        probe = self.probe(
            {"Hugepagesize": "524288 kB", "HugePages_Total": "640 ",
             "HugePages_Free": "640 ", "HugePages_Rsvd": "0 "},
            640, 327680)
        self.assertTrue(probe["ok"], probe)
        self.assertEqual(probe["page_size_kb"], 524288)
        self.assertEqual(probe["available_memory_mb"], 327680)
        self.assertEqual(probe["required_pages"], 640)

    def test_shortage_is_capacity_not_capability(self):
        probe = self.probe(
            {"Hugepagesize": "2048 kB", "HugePages_Total": "100 ",
             "HugePages_Free": "100 ", "HugePages_Rsvd": "0 "},
            100, 327680)
        self.assertFalse(probe["ok"])
        self.assertEqual(probe["failure_kind"], "capacity")
        self.assertIsNone(probe["error"])

    def test_missing_nr_hugepages_falls_back_to_meminfo_total(self):
        probe = self.probe(
            {"Hugepagesize": "2048 kB", "HugePages_Total": "100000 ",
             "HugePages_Free": "100000 ", "HugePages_Rsvd": "0 "},
            None, 327680)
        self.assertEqual(probe["total_pages"], 100000)
        self.assertEqual(probe["total_pages_source"], "HugePages_Total")


if __name__ == "__main__":
    unittest.main()
