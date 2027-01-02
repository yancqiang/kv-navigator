# -*- coding: utf-8 -*-
"""修复环与联合拓扑求解的回归。"""
from __future__ import annotations

import unittest

from kv_navigator import repair


def _inst(name, role, host, port=8000, eid="0", npus=8, tp=8, pp=1, pcp=1, dp=1):
    argv = ["--tensor-parallel-size", str(tp), "--port", str(port)]
    if dp > 1:
        argv += ["--data-parallel-size-local", str(dp)]
    if pp > 1:
        argv += ["--pipeline-parallel-size", str(pp)]
    if pcp > 1:
        argv += ["--prefill-context-parallel-size", str(pcp)]
    return {"name": name, "role": role, "node": 0, "host": host, "port": port,
            "engine_id": eid, "engine_group": 0 if role == "prefill" else 1, "npus": npus,
            "topology": {"tp": tp, "dp": dp, "pp": pp, "pcp": pcp, "nnodes": 1},
            "argv": argv, "env": {}, "kv_before": None}


def _plan(**over):
    plan = {
        "platform": {"server_type": "A3", "shape": "pd", "nodes": 2,
                     "pd_nodes": {"p": ["10.0.0.1"], "d": ["10.0.0.2"]},
                     "hosts": ["10.0.0.1", "10.0.0.2"], "cards_per_node": 8},
        "model": {"name": "GLM-5.3"},
        "kv_backend": {"type": "memcache", "level": 2, "per_node_dram_gib": 640, "total_dram_gib": 1280},
        "infra": {"ssd": {"disks_per_server": 0}},
        "instances": [_inst("P0", "prefill", "10.0.0.1", eid="0"),
                      _inst("D0", "decode", "10.0.0.2", eid="1")],
        "gates": [], "metadata": {},
    }
    plan.update(over)
    return plan


class SolverTest(unittest.TestCase):
    def test_product_equals_npus_and_pp_pcp_exclusive(self):
        for npus in (8, 16):
            for side in ("P", "D", "S"):
                sol = repair.solve_topology(npus, side, {"tp": 8, "dp": 1, "pp": 1, "pcp": 1}, layers=78)
                self.assertIsNotNone(sol)
                tp, dp, pp, pcp = sol
                self.assertEqual(tp * dp * pp * pcp, npus)
                self.assertFalse(pp > 1 and pcp > 1)

    def test_layers_limit_pp(self):
        tp, dp, pp, pcp = repair.solve_topology(16, "P", {"tp": 8, "dp": 1, "pp": 1, "pcp": 1}, layers=7)
        self.assertEqual(pp, 1, "7 层不能被 PP=2 整除")


class IssuesTest(unittest.TestCase):
    def test_clean_plan(self):
        self.assertEqual(repair.structural_issues(_plan()), [])

    def test_topology_issue(self):
        plan = _plan()
        plan["instances"][0]["topology"]["tp"] = 4
        ids = [i["id"] for i in repair.structural_issues(plan)]
        self.assertIn("TOPO-PRODUCT", ids)

    def test_port_issue(self):
        plan = _plan()
        plan["instances"][1]["host"] = "10.0.0.1"
        plan["instances"][1]["port"] = 8000
        ids = [i["id"] for i in repair.structural_issues(plan)]
        self.assertIn("PORT-DUP", ids)

    def test_engine_id_issue(self):
        plan = _plan()
        plan["instances"][1]["engine_id"] = "0"
        ids = [i["id"] for i in repair.structural_issues(plan)]
        self.assertIn("ENGINE-ID", ids)

    def test_nodes_coverage_issue(self):
        plan = _plan()
        plan["platform"]["shape"] = "colocated"
        plan["platform"]["nodes"] = 2
        plan["platform"]["hosts"] = ["10.0.0.1", "10.0.0.2"]
        plan["instances"] = [_inst("node0", "single", "10.0.0.1", eid="0"),
                             {"name": "N1", "role": "capacity-only", "node": 1, "host": "10.0.0.2",
                              "port": None, "engine_id": None, "npus": 0, "topology": {},
                              "argv": [], "env": {}, "kv_before": None}]
        ids = [i["id"] for i in repair.structural_issues(plan)]
        self.assertIn("NODES-COVERAGE", ids)


class RunTest(unittest.TestCase):
    def test_clean_plan_passes_without_repair(self):
        plan = _plan()
        out = repair.run(plan)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(out["iterations"], 0)

    def test_topology_repaired(self):
        plan = _plan()
        plan["instances"][0]["topology"]["tp"] = 4
        out = repair.run(plan)
        self.assertEqual(out["status"], "PASS")
        g = repair._geo(plan["instances"][0])
        self.assertEqual(g["tp"] * g["dp"] * g["pp"] * g["pcp"], 8)
        self.assertTrue(plan["metadata"]["repair_log"])

    def test_port_repaired(self):
        plan = _plan()
        plan["instances"].insert(1, _inst("P1", "prefill", "10.0.0.1", port=8000, eid="0"))
        out = repair.run(plan)
        self.assertEqual(out["status"], "PASS")
        # 端口修复或节点裁剪都算修好：最终 (host, port) 必须唯一
        pairs = [(i["host"], i["port"]) for i in plan["instances"] if i["role"] != "capacity-only"]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_engine_id_repaired(self):
        plan = _plan()
        plan["instances"][1]["engine_id"] = "0"
        out = repair.run(plan)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(plan["instances"][1]["engine_id"], "1")

    def test_nodes_coverage_clones(self):
        plan = _plan()
        plan["platform"]["shape"] = "colocated"
        plan["platform"]["nodes"] = 2
        plan["platform"]["hosts"] = ["10.0.0.1", "10.0.0.2"]
        plan["instances"] = [_inst("node0", "single", "10.0.0.1", eid="0"),
                             {"name": "N1", "role": "capacity-only", "node": 1, "host": "10.0.0.2",
                              "port": None, "engine_id": None, "npus": 0, "topology": {},
                              "argv": [], "env": {}, "kv_before": None}]
        out = repair.run(plan)
        self.assertEqual(out["status"], "PASS")
        live = [i for i in plan["instances"] if i["role"] != "capacity-only"]
        self.assertEqual(len(live), 2)
        self.assertEqual({i["host"] for i in live}, {"10.0.0.1", "10.0.0.2"})

    def test_unrepairable_hosts(self):
        plan = _plan()
        plan["instances"][1]["host"] = "10.0.0.1"
        out = repair.run(plan)
        self.assertEqual(out["status"], "UNREPAIRABLE")
        self.assertIn("REPAIR-UNREPAIRABLE", [g["id"] for g in plan["gates"]])


if __name__ == "__main__":
    unittest.main()
