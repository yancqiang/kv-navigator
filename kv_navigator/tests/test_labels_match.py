# -*- coding: utf-8 -*-
"""标签匹配（R6）：精确命中、最近标签、冲突、距离分档。"""
from __future__ import annotations

import unittest

from kv_navigator.labels import contract as C
from kv_navigator.labels import match as M


def _vector(**kw):
    base = {
        "schema": C.VECTOR_SCHEMA, "generation": "A3", "model": "GLM5.3", "recipe": "r1",
        "pool": "memcache", "deploy": "pd", "level": 2, "nodes": 2, "nodes_p": 1, "nodes_d": 1,
        "image": "img:v1", "connector": "mooncake",
        "p": {"tp": 1, "dp": 2, "pp": 1, "pcp": 4}, "d": {"tp": 1, "dp": 8, "pp": 1, "pcp": 1},
    }
    base.update(kw)
    return base


class TestDistance(unittest.TestCase):
    def test_identical_is_zero(self):
        score, gaps = M.distance(_vector(), _vector())
        self.assertEqual(score, 0)
        self.assertEqual(gaps, [])

    def test_generation_is_hard(self):
        score, gaps = M.distance(_vector(), _vector(generation="A5"))
        self.assertGreaterEqual(score, M.DISTANCE_WEIGHTS["generation"])
        self.assertIn("generation", gaps)

    def test_unknown_zero_is_wildcard(self):
        a = _vector(p={"tp": 1, "dp": 0, "pp": 1, "pcp": 0})
        score, gaps = M.distance(a, _vector())
        self.assertEqual(score, 0, "标签侧 0 表示未知，不应制造差异")

    def test_topology_gap_reported(self):
        score, gaps = M.distance(_vector(), _vector(d={"tp": 2, "dp": 1, "pp": 1, "pcp": 1}))
        self.assertGreater(score, 0)
        self.assertTrue(any(g.startswith("d.") for g in gaps))

    def test_nodes_scale(self):
        s2, _ = M.distance(_vector(), _vector(nodes=4))
        s4, _ = M.distance(_vector(), _vector(nodes=6))
        self.assertLess(s2, s4)


class TestIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = M.LabelIndex()
        cls.labels = cls.idx.labels

    def test_index_size(self):
        self.assertEqual(len(self.labels), 405)

    def test_self_match_is_exact_and_unique(self):
        for label in self.labels[:60]:
            r = self.idx.match(label["vector"], top_k=3)
            self.assertEqual(r["verdict"], "exact", label["label_id"])
            self.assertEqual(len(r["exact"]), 1, label["label_id"])
            self.assertEqual(r["conflicts"], [])

    def test_perturb_image_is_near(self):
        label = self.labels[0]
        v = dict(label["vector"])
        v["image"] = "other:tag"
        r = self.idx.match(v, top_k=3)
        self.assertEqual(r["verdict"], "near")
        self.assertEqual(r["nearest"][0]["label_id"], label["label_id"])
        self.assertIn("image", r["nearest"][0]["gaps"])

    def test_perturb_generation_is_not_exact(self):
        label = self.labels[0]
        v = dict(label["vector"])
        v["generation"] = "A5" if label["vector"]["generation"] != "A5" else "A2"
        r = self.idx.match(v, top_k=3)
        self.assertNotEqual(r["verdict"], "exact")


if __name__ == "__main__":
    unittest.main()
