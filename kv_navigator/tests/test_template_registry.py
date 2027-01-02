# -*- coding: utf-8 -*-
"""四层模板注册表的回归：结构、可追源、确定性前置（构建器 --check 在 e2e 跑）。"""
from __future__ import annotations

import unittest

from kv_navigator import knowledge_base as kb
from kv_navigator import template_registry as tr


class RegistryTest(unittest.TestCase):
    def test_registry_exists_and_schema(self):
        reg = tr.registry()
        self.assertIsNotNone(reg, "templates/registry.yaml 缺失；先跑 tools/build_template_registry.py")
        self.assertEqual(reg.get("schema"), "kv-template-registry/1")
        self.assertEqual(set(reg.get("counts") or {}), {"serve", "borrows", "pool", "router", "env"})

    def test_serve_keys_unique_and_resolvable(self):
        keys = tr.serve_keys()
        self.assertTrue(keys)
        self.assertEqual(len(keys), len(set(keys)))
        recipes = {r.recipe_id: r for r in kb.load_recipes()}
        for key in keys:
            t = tr.serve_template(*key)
            self.assertIsNotNone(t)
            self.assertIn(t["source_recipe"], recipes)
            recipe, insts = tr.resolve_side(t)
            self.assertIsNotNone(recipe)
            self.assertTrue(insts, "模板 %s 的侧实例为空" % (key,))

    def test_borrow_points_to_existing_template(self):
        doc = tr.load("serve") or {}
        for b in doc.get("borrows") or []:
            k = b["borrow_from"]
            self.assertIsNotNone(tr.serve_template(k["gen"], k["model"], k["shape"], k["side"]),
                                 "borrow_from 指向不存在的模板: %s" % (k,))

    def test_pool_templates_have_connector_and_env(self):
        for backend in ("memcache", "mooncake"):
            for gen in ("A2", "A3", "A5"):
                for nodes in (1, 2, 4):
                    for level in (2, 3):
                        t = tr.pool_template(backend, gen, nodes, level)
                        self.assertIsNotNone(t, (backend, gen, nodes, level))
                        self.assertIn("p", t["connector"])
                        self.assertIn("d", t["connector"])
                        self.assertTrue(t["env"], (backend, gen))
                        self.assertEqual(t["connector"]["p"]["kv_role"], "kv_producer")
                        self.assertEqual(t["connector"]["d"]["kv_role"], "kv_consumer")

    def test_router_templates_are_layout_only(self):
        t = tr.router_template("memcache", 2, 2, "layerwise")
        self.assertIsNotNone(t)
        self.assertEqual(set(t["key"]), {"backend", "p", "d", "transport"})
        self.assertNotIn("model", t["key"])

    def test_env_templates_use_placeholders(self):
        t = tr.env_template("A3", 2)
        self.assertIsNotNone(t)
        env = t["env"]
        if "HCCL_SOCKET_IFNAME" in env:
            self.assertEqual(env["HCCL_SOCKET_IFNAME"], "${IFACE_NAME}")
        if "HCCL_IF_IP" in env:
            self.assertEqual(env["HCCL_IF_IP"], "${NODE_IP}")
        self.assertIsNotNone(tr.nearest_env("A3", 6))

    def test_pool_and_router_are_model_independent(self):
        doc_pool = tr.load("pool") or {}
        for t in doc_pool.get("templates") or []:
            self.assertNotIn("model", t["key"])
        doc_router = tr.load("router") or {}
        for t in doc_router.get("templates") or []:
            self.assertNotIn("model", t["key"])


if __name__ == "__main__":
    unittest.main()
