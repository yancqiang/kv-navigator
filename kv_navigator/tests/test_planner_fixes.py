# -*- coding: utf-8 -*-
"""kv_navigator.planner 修复回归测试（对拍问题修复轮，2026-12-25）。

覆盖：
- P1 脚本型 argv 的进程展开（bash -c / processes[].serve_argv）与 kv-transfer-config 注入；
- P2 匹配打分（同后端已池化 recipe 优先、台数按去重节点数）；
- G02/G03 DP 方式识别与拓扑乘积；G04 headless 不作访问目标；G12 端口清单从 plan 推导；
- engine_id 引擎分组（S3-07）；build_kv_transfer 的 recipe 覆盖合并（D-14）；
- pool_policy.json 的 D-14 修正值。

Run from the repository root::

    python -m unittest kv_navigator.planner.tests.test_planner_fixes -v
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from kv_navigator import contract, knowledge_base as kb, planner
from kv_navigator.recipe_io import load_recipe, _env_exports_of_script, _script_env_of_argv
from kv_navigator.recipe_schema import kv_transfer_of
from kv_navigator.render import deploy


def _recipe(rid: str):
    for r in kb.load_recipes():
        if r.recipe_id == rid:
            return r
    raise AssertionError(f"recipe {rid} 不在知识库中")


def _pd_raw(rid: str, backend: str = "memcache") -> dict:
    """按 recipe 的默认 point 构造 PD 用户输入（同对拍口径）。"""
    r = _recipe(rid)
    p_hosts = sorted({i.node for i in r.instances if i.role == "prefill"})
    d_hosts = sorted({i.node for i in r.instances if i.role == "decode"})
    hosts = [f"p{k}" for k in range(len(p_hosts))] + [f"d{k}" for k in range(len(d_hosts))]
    from kv_navigator.selfcheck import _raw_for_recipe  # 复用 selfcheck 的输入构造
    return _raw_for_recipe(r, backend)


class TestProcessExpansion(unittest.TestCase):
    """P1：脚本型 argv 按进程展开，kv-transfer-config 可替换。"""

    def test_script_recipe_expands_to_plain_serve_instances(self):
        r = _recipe("DeepSeek-V4.1-Flash/ascend_950dt_memcache_wide_ep_dram")
        self.assertEqual(len(r.instances), 3)
        for inst in r.instances:
            self.assertEqual(inst.argv[0], "vllm", "脚本型 argv 应展开为 vllm serve")
            self.assertEqual(inst.argv[1], "serve")
            self.assertIsNotNone(kv_transfer_of(inst.argv), "展开后应能取到原 kv-transfer-config")

    def test_expanded_env_keeps_script_exports(self):
        r = _recipe("DeepSeek-V4.1-Flash/ascend_950dt_deepinfer_memcache_dram")
        d = next(i for i in r.instances if i.role == "decode")
        p = next(i for i in r.instances if i.role == "prefill")
        # P 侧 export（rp.env / 脚本）保留；D 侧只带自己的 export，不串侧
        self.assertEqual(p.env.get("HCCL_BUFFSIZE"), "1024")
        self.assertNotIn("HCCL_BUFFSIZE", d.env, "P 侧脚本 export 不得串到 D 侧实例")
        # 命名不冲突：同 recipe 实例名唯一
        names = [i.name for i in r.instances]
        self.assertEqual(len(names), len(set(names)))

    def test_kv_replacement_lands_in_serve_argv(self):
        plan, errs = planner.build_plan(_pd_raw("DeepSeek-V4.1-Flash/ascend_950dt_memcache_wide_ep_dram"))
        self.assertFalse(errs)
        self.assertEqual(plan["metadata"]["recipe"]["selected"],
                         "DeepSeek-V4.1-Flash/ascend_950dt_memcache_wide_ep_dram")
        policy = deploy.load_policy(plan)
        for inst in plan["instances"]:
            if inst["role"] == "capacity-only":
                continue
            outer, _ = deploy.build_kv_transfer(plan, policy, inst)
            final = deploy.replace_kv_in_argv(list(inst["argv"]),
                                              json.dumps(outer, separators=(",", ":")))
            self.assertEqual(final[0], "vllm")
            idx = final.index("--kv-transfer-config")
            cfg = json.loads(final[idx + 1])
            self.assertEqual(cfg["kv_connector"], "MultiConnector")
            self.assertIn("AscendStoreConnector",
                          [c["kv_connector"] for c in cfg["kv_connector_extra_config"]["connectors"]])

    def test_env_exports_of_script(self):
        env = _env_exports_of_script("set -eu\nexport HCCL_BUFFSIZE=1024\nVLLM_HOST_IP='10.0.0.1'\n")
        self.assertEqual(env, {"HCCL_BUFFSIZE": "1024", "VLLM_HOST_IP": "10.0.0.1"})
        self.assertEqual(_script_env_of_argv(["vllm", "serve", "m"]), {})


class TestMatchScoring(unittest.TestCase):
    """P2：同后端已池化 recipe 优先；台数按去重节点数。"""

    def test_pooled_twin_preferred_over_unpooled(self):
        # GLM-5.3-Flash A2 PD：存在未池化 a2_w8a8_pd 与已池化 a2_w8a8_memcache_pd（同节点数）
        raw = _pd_raw("GLM-5.3-Flash/ascend_a2_w8a8_pd")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        self.assertEqual(plan["metadata"]["recipe"]["selected"],
                         "GLM-5.3-Flash/ascend_a2_w8a8_memcache_pd_dram",
                         "用户加池时应优先命中同后端的已池化 recipe")

    def test_node_count_is_by_distinct_nodes(self):
        # GLM5.3 a3 memcache：2 个 P 节点 + 2 个 D 节点但 18 个进程实例 → 台数按 4 匹配
        raw = _pd_raw("GLM5.3/ascend_a3_w8a8c8_memcache_dram")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        self.assertEqual(plan["metadata"]["recipe"]["selected"],
                         "GLM5.3/ascend_a3_w8a8c8_memcache_dram")
        self.assertEqual(len(plan["instances"]), 18)
        topo_blocks = [g for g in plan["gates"] if g["id"] == "TOPO-NODES"]
        self.assertEqual(topo_blocks, [], "按进程展开后不产生 TOPO-NODES BLOCK")

    def test_pool_backend_property(self):
        self.assertEqual(_recipe("DeepSeek-V4.1-Flash/ascend_950dt_mooncake_pool_dram").pool_backend, "mooncake")
        self.assertEqual(_recipe("GLM5.3/ascend_a3_w8a8c8_memcache_dram").pool_backend, "memcache")
        self.assertFalse(_recipe("GLM5.3/ascend_a3_w8a8c8_pd").has_pool)


class TestStartupRuleGates(unittest.TestCase):
    """P3：G01–G15 生成前校验。"""

    def test_dp_mode_detection(self):
        self.assertEqual(planner._dp_mode_of(
            ["vllm", "serve", "m", "--data-parallel-rank", "3"]), "external_lb")
        self.assertEqual(planner._dp_mode_of(
            ["vllm", "serve", "m", "--data-parallel-multi-port-external-lb"]), "multi_port")
        self.assertEqual(planner._dp_mode_of(
            ["vllm", "serve", "m", "--nnodes", "2", "--node-rank", "1"]), "multi_node")
        self.assertEqual(planner._dp_mode_of(["vllm", "serve", "m"]), "internal")

    def test_topology_product_gate(self):
        # 外部 LB：8 进程 × tp2 = 16 = A3 单机逻辑 NPU；可见设备每进程 2 → 不应触发门禁
        raw = _pd_raw("GLM5.3/ascend_a3_w8a8c8_memcache_dram")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        self.assertEqual([g for g in plan["gates"] if g["id"] == "TOPO-PRODUCT"], [])
        # 乘积 < 可见设备数：设备富余，RISK；乘积 > 可见设备数：设备不够，BLOCK（S3-12 起不来）
        for tp, want in (("4", "RISK"), ("32", "BLOCK")):
            p = {"platform": {"server_type": "A3"},
                 "instances": [{"name": "x", "role": "single", "host": "h", "port": 8000,
                                "engine_id": "0", "npus": 8,
                                "argv": ["vllm", "serve", "m", "--tensor-parallel-size", tp],
                                "env": {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"},
                                "source": "recipe"}],
                 "kv_backend": {"type": "memcache"}, "gates": []}
            planner._gates_startup_rules(p)
            levels = [g["level"] for g in p["gates"] if g["id"] == "TOPO-PRODUCT"]
            self.assertIn(want, levels, f"tp={tp} 应触发 {want}")

    def test_same_host_port_dup_gate(self):
        p = {"platform": {"server_type": "A3"},
             "instances": [
                 {"name": "a", "role": "single", "host": "h", "port": 8000, "engine_id": "0",
                  "npus": 8, "argv": ["vllm", "serve", "m"], "env": {}, "source": "recipe"},
                 {"name": "b", "role": "single", "host": "h", "port": 8000, "engine_id": "0",
                  "npus": 8, "argv": ["vllm", "serve", "m"], "env": {}, "source": "recipe"}],
             "kv_backend": {"type": "memcache"}, "gates": []}
        planner._gates_startup_rules(p)
        self.assertTrue(any(g["id"] == "PORT-DUP" and g["level"] == "BLOCK" for g in p["gates"]))

    def test_headless_excluded_from_acceptance_targets(self):
        # GLM5.3 a3 memcache 的 P 是 2 节点多机单引擎：p1 带 --headless，不进验收目标
        raw = _pd_raw("GLM5.3/ascend_a3_w8a8c8_memcache_dram")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        hosts = {t.rsplit(":", 1)[0] for t in plan["acceptance"]["targets"]}
        for inst in plan["instances"]:
            if "--headless" in (inst.get("argv") or []):
                self.assertNotIn(inst["host"], hosts)

    def test_envcheck_ports_derived_from_plan(self):
        raw = _pd_raw("GLM5.3/ascend_a3_w8a8c8_memcache_dram")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        ports = set(plan["envcheck"]["ports"])
        self.assertLessEqual({8000, 8001, 8002, 8003, 8004, 8005, 8006, 8007}, ports, "实例 HTTP 端口")
        self.assertLessEqual({19000, 19001, 19002}, ports, "MemCache 策略端口")
        self.assertIn(16600, ports, "D 组 --data-parallel-rpc-port")
        self.assertIn(30000, ports, "P 侧原 kv_port")

    def test_engine_id_grouped_by_engine_mooncake(self):
        raw = _pd_raw("GLM5.3/ascend_a3_w8a8c8_memcache_dram", backend="mooncake")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        ids = {}
        for inst in plan["instances"]:
            if inst["role"] == "capacity-only":
                continue
            ids.setdefault(inst["engine_id"], []).append(inst["name"])
        # P 多机单引擎一个 engine_id；D 外部 LB 组一个 engine_id；两组不得共用
        p_ids = {i["engine_id"] for i in plan["instances"] if i["role"] == "prefill"}
        d_ids = {i["engine_id"] for i in plan["instances"] if i["role"] == "decode"}
        self.assertEqual(len(p_ids), 1, "多机单引擎（P0/P1）必须共用一个 engine_id（S3-07）")
        self.assertEqual(len(d_ids), 1, "外部 LB 组（16 个 D 进程）必须共用一个 engine_id（S3-07）")
        self.assertNotIn(list(p_ids)[0], d_ids)


class TestPolicyAndConnector(unittest.TestCase):
    """P5：pool_policy.json 的 D-14 修正 + build_kv_transfer 的 recipe 覆盖合并。"""

    def test_policy_d14_fixes(self):
        pol = kb.load_policy()
        self.assertEqual(pol["defaults"]["cluster_id"], "aicoding_pool_v1", "D-14 第 7 处：与池化典配 SOP 统一")
        self.assertEqual(pol["backends"]["mooncake"]["connector"]["d"]["kv_connector_extra_config"]["lookup_rpc_port"],
                         "0", "D-14 第 5 处：以唯一的 Mooncake 池化 recipe 为准（P/D 都是 0）")
        self.assertEqual(pol["backends"]["memcache"]["connector"]["d"]["kv_connector_extra_config"]["enable_lookup"],
                         False, "O-11：D 侧 enable_lookup 以 R5 实测 + recipe 32 样本为准")
        self.assertIn("@SSD_PREFETCH@", pol["backends"]["mooncake"]["files"]["configs/mooncake_client.json"],
                      "D-14 第 9 处：SSD 预取改为占位符（L3 实测 true）")

    def test_build_kv_transfer_adopts_recipe_store_fields(self):
        # 已池化 recipe：AscendStoreConnector 的 extra_config 以 recipe 为准覆盖 policy 默认
        raw = _pd_raw("DeepSeek-V4.1-Flash/ascend_950dt_memcache_pool_dram")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        policy = deploy.load_policy(plan)
        inst = next(i for i in plan["instances"] if i["role"] == "decode")
        orig = deploy.original_kv(inst)
        outer, _ = deploy.build_kv_transfer(plan, policy, inst)
        subs = outer["kv_connector_extra_config"]["connectors"]
        store = [c for c in subs if c["kv_connector"] == "AscendStoreConnector"][0]
        r_store = [c for c in (orig.get("kv_connector_extra_config") or {}).get("connectors", [])
                   if c.get("kv_connector") == "AscendStoreConnector"][0]
        for k, v in (r_store.get("kv_connector_extra_config") or {}).items():
            if k != "backend":
                self.assertEqual(store["kv_connector_extra_config"].get(k), v,
                                 f"recipe 的 store 字段 {k} 应覆盖 policy 默认")

    def test_store_backend_follows_user_backend(self):
        # recipe 是 memcache 池化，用户选 mooncake：store 的 backend 必须跟用户走
        raw = _pd_raw("DeepSeek-V4.1-Flash/ascend_950dt_memcache_pool_dram", backend="mooncake")
        plan, errs = planner.build_plan(raw)
        self.assertFalse(errs)
        policy = deploy.load_policy(plan)
        inst = next(i for i in plan["instances"] if i["role"] == "decode")
        outer, _ = deploy.build_kv_transfer(plan, policy, inst)
        store = [c for c in outer["kv_connector_extra_config"]["connectors"]
                 if c["kv_connector"] == "AscendStoreConnector"][0]
        self.assertEqual(store["kv_connector_extra_config"]["backend"], "mooncake")

    def test_shm_size_by_series(self):
        self.assertEqual(deploy.SHM_SIZE_BY_SERIES["A2"], "500g")
        self.assertEqual(deploy.SHM_SIZE_BY_SERIES["A3"], "1g")
        self.assertEqual(deploy.SHM_SIZE_BY_SERIES["A5"], "1g")


class TestDockerArgvLoading(unittest.TestCase):
    """24 号第 5 项：官方的 docker run 参数带进实例的 docker_argv。"""

    def test_worker_docker_commands_string_is_split_into_argv(self):
        # 多机配置第 2 台起的 docker 命令是整行文字：按单字符拆开是坏读取
        r = _recipe("DeepSeek-V4-Pro/ascend_910c")
        self.assertGreaterEqual(len(r.instances), 2)
        for inst in r.instances:
            self.assertEqual(inst.docker_argv[:2], ["docker", "run"], inst.name)
            self.assertIn("--device", inst.docker_argv, inst.name)
            self.assertIn("/dev/davinci_manager", inst.docker_argv, inst.name)
            self.assertLess(len(inst.docker_argv), 200,
                            f"{inst.name}: docker 参数疑似被按单个字符拆开")

    def test_pd_launch_docker_run_is_loaded_per_node(self):
        # 已池化脚本型配置的 docker run 写在 pd_launch.steps.container.hosts[*].command
        r = _recipe("DeepSeek-V4.1-Flash/ascend_950dt_memcache_pcp8_dram")
        prefill = [i for i in r.instances if i.role == "prefill"]
        decode = [i for i in r.instances if i.role == "decode"]
        self.assertTrue(prefill and decode)
        for inst in prefill + decode:
            self.assertTrue(inst.docker_argv, f"{inst.name} 的 pd_launch docker run 没被读取")
            self.assertIn("--device", inst.docker_argv, inst.name)
            self.assertIn("/dev/ummu", inst.docker_argv, inst.name)       # A5 的通用内存设备
            self.assertIn("/dev/uburma", inst.docker_argv, inst.name)     # A5 的远程直接访问设备
            self.assertIn("--shm-size=512g", inst.docker_argv, inst.name)
            self.assertIn("quay.io/ascend/vllm-ascend:v0.34.0rc1-a5", inst.docker_argv,
                          "脚本里 export IMAGE=… 应替换成镜像名")
            self.assertNotIn("--name", inst.docker_argv, inst.name)      # 部署包统一命名
            self.assertIn("${MODEL_PATH}:${MODEL_PATH}:ro", inst.docker_argv, inst.name)


class TestOfficialConnectorUntouched(unittest.TestCase):
    """24 号第 6 项 b：已池化配置的连接器以官方为准——policy 只出兜底，不再补键。"""

    def _plan_inst(self, kv_before: dict) -> tuple:
        plan = {"kv_backend": {"type": "memcache"},
                "model": {"inference_image": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a3",
                          "engine_version": "v0.34.0rc1"}}
        inst = {"name": "P0", "role": "prefill", "engine_id": "0", "kv_before": kv_before}
        policy = deploy.load_policy(plan)
        return plan, policy, inst

    def test_official_store_connector_gets_no_policy_default_keys(self):
        plan, policy, inst = self._plan_inst({
            "kv_connector": "MultiConnector", "kv_role": "kv_producer", "kv_port": "29100",
            "kv_connector_extra_config": {"connectors": [
                {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer",
                 "kv_connector_extra_config": {"prefill": {"dp_size": 1}, "decode": {"dp_size": 8}}},
                {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
                 "kv_connector_extra_config": {"backend": "mooncake", "lookup_rpc_port": "520"}},
            ]}})
        outer, _ = deploy.build_kv_transfer(plan, policy, inst)
        subs = outer["kv_connector_extra_config"]["connectors"]
        store = next(c for c in subs if c["kv_connector"] == "AscendStoreConnector")
        # 官方已有的键保持官方取值；官方没有的键（enable_lookup / layerwise_prefetch_layers /
        # use_layerwise / use_scheduler_lookup 等 policy 默认）不再补
        self.assertEqual(store["kv_connector_extra_config"],
                         {"backend": "memcache", "lookup_rpc_port": "520"})

    def test_official_p2p_connector_gets_no_policy_extra(self):
        plan, policy, inst = self._plan_inst({
            "kv_connector": "MultiConnector", "kv_role": "kv_producer", "kv_port": "29100",
            "kv_connector_extra_config": {"connectors": [
                {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer",
                 "kv_connector_extra_config": {"prefill": {"dp_size": 1}, "decode": {"dp_size": 8}}},
                {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
                 "kv_connector_extra_config": {"backend": "memcache"}},
            ]}})
        outer, _ = deploy.build_kv_transfer(plan, policy, inst)
        first = outer["kv_connector_extra_config"]["connectors"][0]
        self.assertEqual(first["kv_connector_extra_config"],
                         {"prefill": {"dp_size": 1}, "decode": {"dp_size": 8}},
                         "policy 的 p2p.extra（use_layerwise）不得补进官方连接器")

    def test_kv_tuning_still_wins_on_official_connectors(self):
        plan, policy, inst = self._plan_inst({
            "kv_connector": "MultiConnector", "kv_role": "kv_producer", "kv_port": "29100",
            "kv_connector_extra_config": {"connectors": [
                {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
                 "kv_connector_extra_config": {"backend": "memcache", "lookup_rpc_port": "520"}},
            ]}})
        inst["kv_tuning"] = {"AscendStoreConnector": {"enable_lookup": False}}
        outer, _ = deploy.build_kv_transfer(plan, policy, inst)
        store = next(c for c in outer["kv_connector_extra_config"]["connectors"]
                     if c["kv_connector"] == "AscendStoreConnector")
        self.assertIs(store["kv_connector_extra_config"]["enable_lookup"], False,
                      "调优参数写入的键仍最后套用、优先级最高")

    def test_fallback_p2p_connector_keeps_policy_extra(self):
        # 官方只有池连接器时，工具补的兜底 P2P 连接器不受"以官方为准"影响
        plan, policy, inst = self._plan_inst({
            "kv_connector": "AscendStoreConnector", "kv_role": "kv_producer", "kv_port": "29100",
            "kv_connector_extra_config": {"backend": "memcache", "lookup_rpc_port": "520"}})
        outer, _ = deploy.build_kv_transfer(plan, policy, inst)
        subs = outer["kv_connector_extra_config"]["connectors"]
        fallback = subs[0]
        self.assertEqual(fallback["kv_connector"], policy["backends"]["memcache"]["p2p"]["kv_connector"])
        self.assertIs(fallback["kv_connector_extra_config"]["use_layerwise"], True,
                      "兜底 P2P 连接器照常带 policy 的 p2p.extra")


class TestUserImageAndFloatingTag(unittest.TestCase):
    """A2 真机轮修复（2026-12-25）：I-002 用户镜像优先；I-003 浮动 tag RISK。"""

    A2_RECIPE = "Qwen3.8-27B/ascend_910b_python"

    def _plan(self, image=None):
        from kv_navigator.selfcheck import _raw_for_recipe  # 复用 selfcheck 的输入构造
        raw = _raw_for_recipe(_recipe(self.A2_RECIPE), "memcache")
        if image is not None:
            raw["image"] = image
        plan, errors = planner.build_plan(raw)
        self.assertEqual(errors, [])
        return plan

    def test_user_image_wins_over_recipe_image(self):
        user_image = "registry.example.com/team/vllm-ascend:v0.35.0rc1"
        plan = self._plan(user_image)
        # 生成物（部署 docker run / envcheck IMAGE-001）取的都是 plan.model.inference_image
        self.assertEqual(plan["model"]["inference_image"], user_image)
        # recipe 镜像被拒收，留痕 decisions
        decisions = [d for d in plan["metadata"]["decisions"]
                     if d["field"] == "model.inference_image"]
        self.assertTrue(decisions, plan["metadata"]["decisions"])
        self.assertEqual(decisions[0]["kept"], user_image)
        # envcheck 的镜像检查同样用用户镜像（I-002 的另一半）
        from kv_navigator.environment_check.spec import EnvCheckSpec
        self.assertEqual(EnvCheckSpec.from_plan(plan).image, user_image)

    def test_recipe_image_used_when_user_left_empty(self):
        r = _recipe(self.A2_RECIPE)
        plan = self._plan()
        self.assertEqual(plan["model"]["inference_image"], r.image)

    def test_floating_tag_gets_risk_gate(self):
        plan = self._plan("quay.io/ascend/vllm-ascend:nightly-main")
        gates = [g for g in plan["gates"] if g["id"] == "IMAGE-FLOAT"]
        self.assertEqual(len(gates), 1, plan["gates"])
        self.assertEqual(gates[0]["level"], "RISK")
        self.assertIn("nightly-main", gates[0]["msg"])

    def test_date_anchored_nightly_is_not_floating(self):
        anchored = "quay.io/ascend/vllm-ascend:nightly-20261220"
        plan = self._plan(anchored)
        self.assertFalse([g for g in plan["gates"] if g["id"] == "IMAGE-FLOAT"], plan["gates"])



if __name__ == "__main__":
    unittest.main()
