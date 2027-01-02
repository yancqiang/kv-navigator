# -*- coding: utf-8 -*-
"""标签契约（kv_label/v1）单元测试：身份、向量、L0–L3、允许差异集。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kv_navigator.labels import contract as C


class TestClassify(unittest.TestCase):
    def test_candidate_path(self):
        got = C.classify(Path("A3_recipes/DeepSeek-V4.1-Flash/ascend_a3_w4a8_pd_mooncake"))
        self.assertEqual(got["generation"], "A3")
        self.assertEqual(got["model"], "DeepSeek-V4.1-Flash")
        self.assertEqual(got["recipe"], "ascend_a3_w4a8_pd_mooncake")
        self.assertEqual(got["pool"], "mooncake")
        self.assertEqual(got["level"], 2)

    def test_acceptance_path_has_no_generation_layer(self):
        got = C.classify(Path("DeepSeek-V4.1-Flash/ascend_a3_w4a8_pd_memcache"))
        self.assertEqual(got["generation"], "")
        self.assertEqual(got["model"], "DeepSeek-V4.1-Flash")

    def test_ssd_level(self):
        self.assertEqual(C.classify(Path("A2_recipes/M/ascend_a2_pool_ssd_memcache"))["level"], 3)


class TestScriptParsing(unittest.TestCase):
    ENV = """#!/usr/bin/env bash
NODE_IPS=("<NODE0_IP>" "<NODE1_IP>")            # 注释不影响解析
: "${IFACE_NAME:=enp162s0f0}"
: "${MODEL_PATH:=/mnt/weight2/m}"
export NODE_IP="${NODE_IP:-$(hostname -I)}"
export HOST_P="${HOST_P:-${NODE_IPS[0]}}"
"""

    def test_node_ips_with_trailing_comment(self):
        self.assertEqual(C.parse_node_ips(self.ENV), ["<NODE0_IP>", "<NODE1_IP>"])

    def test_env_defaults_only_static(self):
        env = C.parse_env_sh(self.ENV)
        self.assertEqual(env["IFACE_NAME"], "enp162s0f0")
        self.assertEqual(env["MODEL_PATH"], "/mnt/weight2/m")
        # 命令替换/变量引用不静态解析
        self.assertNotIn("NODE_IP", env)
        self.assertNotIn("HOST_P", env)

    def test_flag_value(self):
        text = "vllm serve m --tensor-parallel-size 8 --data-parallel-size-local=16"
        self.assertEqual(C.flag_value(text, "--tensor-parallel-size"), 8)
        self.assertEqual(C.flag_value(text, "--data-parallel-size-local"), 16)
        self.assertIsNone(C.flag_value(text, "--pipeline-parallel-size"))


class TestNormalize(unittest.TestCase):
    def test_masks_volatile(self):
        a = "IP=10.1.2.3\nTS=2027-01-03T10:00:00\nPATH=/mnt/weight2/x\n"
        b = "IP=<IP>\nTS=<TS>\nPATH=<PATH>\n"
        self.assertEqual(C.normalize_text(a), C.normalize_text(b))

    def test_crlf_and_trailing_blank(self):
        self.assertEqual(C.normalize_text("a\r\nb\r\n\r\n\r\n"), C.normalize_text("a\nb\n"))

    def test_system_paths_not_masked(self):
        text = "export LD_LIBRARY_PATH=/usr/local/Ascend/driver\n"
        self.assertIn("/usr/local/Ascend/driver", C.normalize_text(text))


class TestAllowedDiffs(unittest.TestCase):
    def test_ids_unique_and_levels_known(self):
        self.assertEqual(len(C.ALLOWED_DIFFS), len(set(C.ALLOWED_DIFFS)))
        for key, meta in C.ALLOWED_DIFFS.items():
            self.assertRegex(key, r"^AD-\d{2}$")
            self.assertIn(meta["min_level"], C.LEVELS)

    def test_levels_ordered(self):
        self.assertEqual(C.LEVELS, ("L0", "L1", "L2", "L3"))


class TestCompare(unittest.TestCase):
    def _mk(self, root: Path, files: dict) -> Path:
        for rel, text in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="")
        return root

    def test_identical_is_l0(self):
        with tempfile.TemporaryDirectory() as td:
            a = self._mk(Path(td) / "a", {"x.sh": "echo 1\n"})
            b = self._mk(Path(td) / "b", {"x.sh": "echo 1\n"})
            self.assertEqual(C.compare_cases(a, b)["level"], "L0")

    def test_crlf_is_l1(self):
        with tempfile.TemporaryDirectory() as td:
            a = self._mk(Path(td) / "a", {"x.sh": "echo 1\necho 2\n"})
            b = self._mk(Path(td) / "b", {"x.sh": "echo 1\r\necho 2\r\n"})
            got = C.compare_cases(a, b)
            self.assertEqual(got["level"], "L1")
            self.assertEqual({d["code"] for d in got["diffs"]}, {"AD-01"})

    def test_missing_file_is_fail(self):
        with tempfile.TemporaryDirectory() as td:
            a = self._mk(Path(td) / "a", {"x.sh": "echo 1\n"})
            b = self._mk(Path(td) / "b", {"x.sh": "echo 1\n", "y.sh": "echo 2\n"})
            got = C.compare_cases(a, b)
            self.assertEqual(got["level"], "FAIL")
            self.assertTrue(any(d["code"] == "AD-06" for d in got["diffs"]))


class TestLabelObject(unittest.TestCase):
    def test_label_schema_fields(self):
        root = C.candidate_root()
        dirs = C.iter_candidate_dirs()
        self.assertTrue(dirs, "03_候选 应有候选用例")
        case = dirs[0]
        label = C.label_of(case, grade="silver", rel=case.relative_to(root))
        self.assertEqual(label["schema"], C.KV_LABEL_SCHEMA)
        self.assertEqual(label["grade"], "silver")
        self.assertEqual(label["source"]["kind"], "candidate")
        self.assertTrue(label["vector"]["generation"] in ("A2", "A3", "A5"))
        self.assertEqual(len(label["vector_hash"]), 32)
        self.assertIn("L0", label["equivalence"]["levels"])

    def test_vector_key_unique_on_sample(self):
        root = C.candidate_root()
        seen = {}
        for case in C.iter_candidate_dirs()[:40]:
            v = C.extract_vector(C.read_case(case, case.relative_to(root)))
            seen[C.vector_hash(v)] = seen.get(C.vector_hash(v), 0) + 1
        self.assertEqual(max(seen.values()), 1, "向量键在样本内必须唯一")


class TestAcceptanceParity(unittest.TestCase):
    def test_gold_is_byte_identical_to_candidate(self):
        acc = C.iter_acceptance_dirs()
        if not acc:
            self.skipTest("没有 04_验收 用例")
        base = C.candidate_root() / "A3_recipes"
        checked = 0
        for case in acc[:3]:
            rel = case.relative_to(C.acceptance_root())
            cand = base / rel
            if not cand.is_dir():
                continue
            self.assertEqual(C.compare_cases(case, cand)["level"], "L0", str(rel))
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
