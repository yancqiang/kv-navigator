# -*- coding: utf-8 -*-
"""参数定义表（kv_navigator/param_meta.py）与输入契约（kv_navigator/contract.py）的单元测试。

用例来源：22 号第 3 轮 e 节 P03–P07、P10、X22（第 1 层）、X37、X39，第 2 轮 3.2 节 N02、N06、N08。
运行（在 仓库根目录）：python -m pytest kv_navigator/tests/test_perf_param_meta.py -q
"""
from __future__ import annotations

import pytest

from kv_navigator import contract, param_meta
from kv_navigator.tests import _perf_support as s

GLM = "glm"
RECORDS = param_meta.records()
BY_KEY = {r["key"]: r for r in RECORDS}
FIELDS = ["key", "label", "target", "frameworks", "applies", "value_domain", "tier", "readonly_reason", "group",
          "perf_impact", "pd", "appears_when", "rules", "version", "perf_note", "change_effect", "source_ref"]


def ctx(**kw):
    base = {"framework": "vllm", "generation": "A3", "model_family": "deepseek", "pool_backend": "memcache",
            "deploy_mode": "pd", "pool_selected": True, "level": 2, "values": {}, "recipe_names": set(),
            "recipe_json_leaves": {}}
    base.update(kw)
    return base


class TestParamTable:
    """参数定义表本身（22 号 4.1 节）。"""

    def test_table_version_and_counts(self):
        meta = param_meta.load_meta()
        assert meta["param_meta_version"] == param_meta.PARAM_META_VERSION == "1.1.0"
        assert len(RECORDS) == 123
        tiers = [r["tier"] for r in RECORDS]
        assert tiers.count("editable") == 73 and tiers.count("readonly") == 43 and tiers.count("derived") == 7

    def test_every_record_has_all_fields_and_unique_key(self):
        keys = [r["key"] for r in RECORDS]
        assert len(keys) == len(set(keys)), "参数键不能重复"
        missing = [(r["key"], f) for r in RECORDS for f in FIELDS if f not in r]
        assert missing == []

    @pytest.mark.parametrize("key", ["engine.tp", "engine.dp", "engine.pp", "engine.pcp", "engine.dcp", "engine.dp_local"])
    def test_topology_keys_are_editable_and_registered(self, key):
        assert key in param_meta.TOPOLOGY_KEYS
        assert BY_KEY[key]["tier"] == "editable"
        assert param_meta.registered_flags()[BY_KEY[key]["target"][0]["flag"]] == key

    def test_default_open_groups(self):
        """第一段工作记录：A、B、C、D、K 五组默认展开（规格写四组，以记录为准）。"""
        assert sorted({r["group"] for r in RECORDS if r.get("default_open")}) == ["A", "B", "C", "D", "K"]

    def test_machine_models_and_dp_modes(self):
        assert param_meta.MACHINE_MODELS == ("950DT", "950PR")
        assert set(param_meta.DP_MODES) == {"external_lb", "multi_port", "multi_node", "internal"}


class TestJsonLeaf:
    """子键级读写（19 号 §6.2 第 3 条）。"""

    def test_get_and_has(self):
        obj = {"a": {"b": {"c": 1}}, "x": 0}
        assert param_meta.get_json_leaf(obj, "a.b.c") == 1
        assert param_meta.has_json_leaf(obj, "a.b.c")
        assert param_meta.get_json_leaf(obj, "a.b.z") is None and not param_meta.has_json_leaf(obj, "a.b.z")
        assert param_meta.get_json_leaf(obj, "a.b.c.d") is None
        assert param_meta.get_json_leaf(obj, "x.y") is None

    def test_set_creates_intermediate_and_keeps_siblings(self):
        obj = {"ascend_compilation_config": {"enable_static_kernel": True}, "keep": 1}
        out = param_meta.set_json_leaf(obj, "ascend_compilation_config.enable_npugraph_ex", True)
        assert out["ascend_compilation_config"] == {"enable_static_kernel": True, "enable_npugraph_ex": True}
        assert out["keep"] == 1
        assert obj == {"ascend_compilation_config": {"enable_static_kernel": True}, "keep": 1}, "不能改入参"

    def test_set_overwrites_existing_leaf_and_builds_from_nothing(self):
        assert param_meta.set_json_leaf({"a": {"b": 1}}, "a.b", 2) == {"a": {"b": 2}}
        assert param_meta.set_json_leaf({}, "scheduler_config.recompute_scheduler_enable", True) == \
            {"scheduler_config": {"recompute_scheduler_enable": True}}
        assert param_meta.set_json_leaf({"a": 5}, "a.b", 1) == {"a": {"b": 1}}, "中间层不是对象时重建"

    @pytest.mark.parametrize("path,expected", [("a.x", True), ("a.y", False)])
    def test_has_json_leaf(self, path, expected):
        assert param_meta.has_json_leaf({"a": {"x": None}}, path) is expected


class TestScope:
    """取值范围按代次、模型族、池底座、推理框架过滤（P05–P07，规则 C04、S2-11）。"""

    @pytest.mark.parametrize("generation,allowed,forbidden", [
        ("A2", {"bfloat16", "int8", "auto", "fp8_e4m3", "fp8_e5m2"}, {"fp8", "hif8", "mxfp8", "tq4"}),
        ("A3", {"bfloat16", "int8", "auto", "fp8", "fp8_e4m3"}, {"hif8", "mxfp8", "tq4"}),
        ("A5", {"bfloat16", "int8", "auto", "fp8", "fp8_e4m3", "hif8", "mxfp8"}, {"tq4"}),
    ])
    def test_p05_kv_dtype_by_generation(self, generation, allowed, forbidden):
        dom = param_meta.resolve_domain(BY_KEY["engine.kv_dtype"], ctx(generation=generation))
        assert set(dom["values"]) == allowed and not (set(dom["values"]) & forbidden)
        for v in allowed:
            assert param_meta.check_value(v, dom) is None
        for v in forbidden:
            assert param_meta.check_value(v, dom) is not None

    @pytest.mark.parametrize("family,visible", [("glm", True), ("kimi", True), ("deepseek", False), ("qwen", False)])
    def test_p06_indexer_dtype_by_model_family(self, family, visible):
        rec = BY_KEY["engine.attn.indexer_kv_dtype"]
        ok, _ = param_meta.appears(rec, ctx(model_family=family))
        assert ok is visible

    @pytest.mark.parametrize("key,family,generation,ok", [
        ("engine.num_gpu_blocks", "kimi", "A3", True), ("engine.num_gpu_blocks", "glm", "A3", False),
        ("engine.attn_backend", "deepseek", "A5", True), ("engine.attn_backend", "deepseek", "A3", False),
        ("engine.attn_backend", "glm", "A5", False), ("engine.linear_backend", "deepseek", "A5", True),
        ("engine.kernel.moe_backend", "deepseek", "A5", True), ("engine.indexer_topk_backend", "deepseek", "A5", True),
    ])
    def test_p06_other_family_and_generation_scopes(self, key, family, generation, ok):
        rec = BY_KEY[key]
        context = ctx(model_family=family, generation=generation, recipe_names={"--num-gpu-blocks-override"})
        got = param_meta.applies(rec, context)[0] and param_meta.appears(rec, context)[0]
        assert got is ok

    @pytest.mark.parametrize("backend,layerwise,p2p", [("memcache", True, True), ("mooncake", False, True)])
    def test_p07_pool_backend_scope(self, backend, layerwise, p2p):
        got, _ = param_meta.applies(BY_KEY["kv.layerwise"], ctx(pool_backend=backend))
        assert got is layerwise, "kv.layerwise 只属于 MemCache 连接器"
        got, _ = param_meta.applies(BY_KEY["kv.p2p_layerwise"], ctx(pool_backend=backend))
        assert got is p2p

    def test_sglang_framework_has_no_registered_params(self):
        bad = [r["key"] for r in RECORDS if param_meta.applies(r, ctx(framework="sglang"))[0]]
        assert bad == []
        assert param_meta.norm_framework("vllm-ascend") == "vllm"


class TestAppears:
    """出现条件（P04、X39，N06）。"""

    @pytest.mark.parametrize("cond,context,expected", [
        ('deploy_mode == "pd"', ctx(deploy_mode="pd"), True),
        ('deploy_mode == "pd"', ctx(deploy_mode="colocated"), False),
        ('pool_backend == "memcache"', ctx(pool_backend="memcache"), True),
        ('pool_backend == "memcache"', ctx(pool_backend="mooncake"), False),
        ("pool_selected == true", ctx(pool_selected=True), True),
        ("pool_selected == true", ctx(pool_selected=False), False),
        ("level == 3", ctx(level=3), True),
        ("level == 3", ctx(level=2), False),
        ("recipe_has --block-size", ctx(recipe_names={"--block-size"}), True),
        ("recipe_has --block-size", ctx(recipe_names=set()), False),
        ("recipe_has --additional-config.enable_flashcomm1", ctx(recipe_json_leaves={"--additional-config": {"enable_flashcomm1"}}), True),
        ("recipe_has --additional-config.enable_flashcomm1", ctx(recipe_json_leaves={"--additional-config": set()}), False),
        ("model_family in [deepseek, qwen, kimi]", ctx(model_family="qwen"), True),
        ("model_family in [deepseek, qwen, kimi]", ctx(model_family="glm"), False),
        ("engine.pp > 1", ctx(values={"engine.pp": {"p": 2, "d": 1}}), True),
        ("engine.pp > 1", ctx(values={"engine.pp": {"p": 1, "d": 2}}), False),   # 取 P 侧的值判断
        ("engine.pp > 1", ctx(values={}), True),      # 取值还不知道时不按这个条件隐藏
        ("engine.pp >= 1", ctx(values={"engine.pp": 1}), True),
    ])
    def test_single_condition(self, cond, context, expected):
        assert param_meta.appears({"appears_when": [cond]}, context)[0] is expected

    def test_or_condition_for_decode_context_parallel(self):
        """第一段记录第 11 项：解码上下文并行的条件是"或"，其余记录都是"且"。"""
        rec = BY_KEY["engine.dcp"]
        assert rec["appears_when"] == ["any(recipe_has --decode-context-parallel-size, model_family in [deepseek])"]
        assert param_meta.appears(rec, ctx(recipe_names={"--decode-context-parallel-size"}, model_family="glm"))[0]
        assert param_meta.appears(rec, ctx(model_family="deepseek"))[0]
        assert not param_meta.appears(rec, ctx(model_family="glm"))[0]
        ands = [r for r in RECORDS if len(r.get("appears_when") or []) > 1]
        assert all(not any(str(c).startswith("any(") for c in r["appears_when"]) for r in ands)

    def test_all_conditions_must_hold(self):
        rec = BY_KEY["pool.ssd.path_p"]
        assert rec["appears_when"] == ["pool_selected == true", "level == 3"]
        assert not param_meta.appears(rec, ctx(pool_selected=True, level=2))[0]
        assert param_meta.appears(rec, ctx(pool_selected=True, level=3))[0]
        assert not param_meta.appears(rec, ctx(pool_selected=False, level=3))[0]

    @pytest.mark.parametrize("text,expected", [
        ('recipe_has --x, model_family in [a, b]', ["recipe_has --x", "model_family in [a, b]"]),
        ('model_family in ["x, y"], level == 3', ['model_family in ["x, y"]', "level == 3"]),
        ("level == 3", ["level == 3"]), ("", []),
    ])
    def test_split_top_level_commas(self, text, expected):
        assert [x.strip() for x in param_meta._split_top(text)] == expected


class TestValueCheck:
    """类型与取值范围（第 1 层）。"""

    @pytest.mark.parametrize("typ,dom,value,ok", [
        ("int", {"min": 1, "max": 16}, 8, True), ("int", {"min": 1, "max": 16}, 0, False), ("int", {"min": 1, "max": 16}, 17, False),
        ("int", {}, True, False), ("int", {}, "8", False), ("int", {}, 8.0, False),
        ("float", {"min": 0.5, "max": 0.98}, 0.9, True), ("float", {"min": 0.5, "max": 0.98}, 0.99, False),
        ("float", {}, True, False), ("float", {}, 0.9, True),
        ("bool", {}, True, True), ("bool", {}, 0, False), ("bool", {}, "true", False),
        ("int_list", {}, [1, 2], True), ("int_list", {}, [], False), ("int_list", {}, [1, True], False), ("int_list", {}, "1,2", False),
        ("enum", {"values": ["a", "b"]}, "a", True), ("enum", {"values": ["a", "b"]}, "c", False),
        ("str", {}, "x", True), ("str", {}, 1, False),
    ])
    def test_types_and_ranges(self, typ, dom, value, ok):
        assert (param_meta.check_value(value, dict(dom, type=typ)) is None) is ok

    def test_multiple_of(self):
        dom = BY_KEY["pool.local_buffer_bytes"]["value_domain"]
        assert dom["min"] == 1073741824 and dom["multiple_of"] == 1073741824
        assert param_meta.check_value(2 * 1073741824, dom) is None
        assert "整数倍" in param_meta.check_value(1073741825, dom)
        assert "不能小于" in param_meta.check_value(512, dom)

    def test_p10_batch_budget_options_are_measured_values(self):
        measured = BY_KEY["engine.max_batch_tokens"]["value_domain"]["measured_values"]
        assert 240 in measured and 288 in measured, "实测值里有不是 2 的幂的取值"
        assert 8192 in measured and 1000 not in measured


class TestValidateTuning:
    """tuning 的登记、适用范围、类型、范围四项校验（L55、N06、N08）。"""

    def test_empty_and_non_dict(self):
        assert param_meta.validate_tuning(None, ctx()) == ({}, [])
        assert param_meta.validate_tuning({}, ctx()) == ({}, [])
        out, issues = param_meta.validate_tuning([1], ctx())
        assert out == {} and [(i["id"], i["level"]) for i in issues] == [("TUNE-TYPE", "BLOCK")]

    def test_unknown_key_has_no_target(self):
        out, issues = param_meta.validate_tuning({"not.a.param": 1}, ctx())
        assert out == {} and issues[0]["id"] == "NO-TARGET" and issues[0]["key"] == "not.a.param"

    def test_not_applicable_key_is_rejected(self):
        out, issues = param_meta.validate_tuning({"engine.kv_cache_bytes": 1}, ctx(generation="A3"))
        assert out == {} and issues[0]["id"] == "NO-TARGET" and "代次 A3" in issues[0]["msg"]
        out, issues = param_meta.validate_tuning({"engine.kv_cache_bytes": 1}, ctx(model_family="glm", generation="A2"))
        assert out == {} and issues[0]["id"] == "NO-TARGET" and "模型族 glm" in issues[0]["msg"]
        out, issues = param_meta.validate_tuning({"kv.layerwise": True}, ctx(pool_backend="mooncake"))
        assert out == {} and issues[0]["id"] == "NO-TARGET" and "池底座 mooncake" in issues[0]["msg"]

    def test_out_of_range_value(self):
        out, issues = param_meta.validate_tuning({"engine.tp": {"p": 0}}, ctx())
        assert out == {} and issues[0]["id"] == "TUNE-RANGE" and "P 侧" in issues[0]["msg"]
        out, issues = param_meta.validate_tuning({"engine.mem_util": 1.5}, ctx())
        assert out == {} and issues[0]["id"] == "TUNE-RANGE"

    def test_x22_fp8_is_out_of_range_on_a2_only(self):
        out, issues = param_meta.validate_tuning({"engine.kv_dtype": "fp8"}, ctx(generation="A2"))
        assert out == {} and issues[0]["id"] == "TUNE-RANGE" and "bfloat16, int8" in issues[0]["msg"]
        out, issues = param_meta.validate_tuning({"engine.kv_dtype": "fp8"}, ctx(generation="A3"))
        assert out == {"engine.kv_dtype": "fp8"} and issues == []

    def test_side_specific_rules(self):
        out, issues = param_meta.validate_tuning({"engine.dcp": {"p": 2}}, ctx())
        assert out == {} and issues[0]["id"] == "NO-TARGET" and "P 侧" in issues[0]["msg"]
        out, issues = param_meta.validate_tuning({"engine.dcp": {"x": 2}}, ctx())
        assert issues[0]["id"] == "TUNE-TYPE"
        out, issues = param_meta.validate_tuning({"engine.tp": {}}, ctx())
        assert issues[0]["id"] == "TUNE-TYPE"
        out, issues = param_meta.validate_tuning({"engine.tp": {"p": 2, "d": None}}, ctx())
        assert out == {"engine.tp": {"p": 2}} and issues == []
        out, _ = param_meta.validate_tuning({"engine.tp": {"p": 2, "d": 1}, "engine.max_seqs": 8}, ctx())
        assert out == {"engine.tp": {"p": 2, "d": 1}, "engine.max_seqs": 8}

    def test_max_len_can_be_filled_per_side(self):
        assert param_meta.split_sides(BY_KEY["engine.max_len"]) == ["p", "d"]
        assert param_meta.sides_of(BY_KEY["engine.max_len"]) == ["p"]
        assert param_meta.split_sides(BY_KEY["engine.pcp"]) == ["p"] and param_meta.split_sides(BY_KEY["engine.dcp"]) == ["d"]


class TestRawArgsShape:
    """raw_args 的结构校验；禁改名单等拦截在 planner 里做。"""

    def test_empty_and_defaults(self):
        assert param_meta.normalize_raw_args(None) == ([], [])
        out, issues = param_meta.normalize_raw_args([{"flag": "--seed", "value": "1"}, {"op": "env", "flag": "A=B"}])
        assert issues == [] and out[0] == {"scope": "all", "op": "set", "flag": "--seed", "value": "1"}
        assert out[1] == {"scope": "all", "op": "env", "flag": "A=B", "value": None}

    @pytest.mark.parametrize("item,word", [
        ("x", "不是对象"), ({"scope": "x", "flag": "--a"}, "scope"), ({"op": "x", "flag": "--a"}, "op"),
        ({"flag": "a"}, "参数名"), ({"flag": "--a", "op": "env"}, None), ({"op": "env", "flag": "PATH"}, None),
    ])
    def test_bad_items(self, item, word):
        out, issues = param_meta.normalize_raw_args([item])
        if word is None:
            assert issues == [] and len(out) == 1
        else:
            assert out == [] and issues[0]["id"] == "RAW-TYPE" and word in issues[0]["msg"]

    def test_non_list(self):
        out, issues = param_meta.normalize_raw_args({"flag": "--a"})
        assert out == [] and issues[0]["msg"] == "raw_args 必须是列表"


class TestReadValue:
    """从实例读参数当前取值（预填值、与官方配置比差异）。"""

    def test_flag_and_env_and_json_leaf(self):
        rec = BY_KEY["engine.tp"]
        assert param_meta.read_value(rec, {"argv": ["--tensor-parallel-size", "4"]}) == 4
        assert param_meta.read_value(rec, {"argv": ["--tensor-parallel-size=2"]}) == 2
        assert param_meta.read_value(rec, {"argv": []}) is None
        assert param_meta.read_value(BY_KEY["env.HCCL_BUFFSIZE"], {"argv": [], "env": {"HCCL_BUFFSIZE": "1024"}}) == 1024
        rec = BY_KEY["engine.graph_mode"]
        assert param_meta.read_value({"key": "k", "target": [rec["target"][1]], "pd": "same"},
                                     {"argv": ["--compilation-config", '{"cudagraph_mode": "PIECEWISE", "x": 1}']}) == "PIECEWISE"

    def test_store_true_and_tri_state(self):
        rec = {"key": "k", "target": [{"kind": "flag", "flag": "--enable-prefix-caching", "store_true": True}]}
        assert param_meta.read_value(rec, {"argv": ["--enable-prefix-caching"]}) is True
        assert param_meta.read_value(rec, {"argv": []}) is False
        rec = {"key": "k", "target": [{"kind": "flag", "flag": "--on", "neg_flag": "--off", "store_true": True, "tri_state": True}]}
        assert param_meta.read_value(rec, {"argv": []}) is None and param_meta.read_value(rec, {"argv": ["--off"]}) is False
        assert param_meta.read_value(rec, {"argv": ["--on"]}) is True

    def test_kv_leaf_reads_recipe_connector(self):
        rec = BY_KEY["kv.d_lookup"]
        kvb = {"kv_connector": "MultiConnector", "kv_connector_extra_config": {"connectors": [
            {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {"use_layerwise": True}},
            {"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": {"enable_lookup": False}}]}}
        assert param_meta.read_value(rec, {"argv": [], "kv_before": kvb}) is False
        assert param_meta.read_value(rec, {"argv": [], "kv_before": {"kv_connector": "MultiConnector"}}) is None


class TestContract:
    """输入契约：机型、每台卡数、tuning、raw_args 四个输入字段，来源 user-raw，下线字段。"""

    def test_sources_order(self):
        assert contract.SOURCES[:3] == ("user", "user-raw", "recipe")
        assert contract.DEPRECATED_FIELDS == ("topology_override", "quantization")

    def test_defaults(self):
        inp, resolved = contract.normalize_input(s.raw_for(s.A3_PD))
        assert inp["cards_per_node"] == 8 and resolved["cards_per_node"]["source"] == "default"
        assert resolved["machine_model"]["source"] == "default"
        assert resolved["tuning"]["source"] == "default" and resolved["raw_args"]["source"] == "default"
        assert resolved["deprecated"]["source"] == "derived" and resolved["deprecated"]["value"] == {}

    def test_machine_model_only_on_a5(self):
        with pytest.raises(contract.ContractError, match="机型只在服务器代次为 A5 时填写"):
            contract.normalize_input(dict(s.raw_for(s.A3_PD), machine_model="950DT"))
        with pytest.raises(contract.ContractError, match="无法识别机型"):
            contract.normalize_input(dict(s.raw_for(s.DSV41_A5), machine_model="950XX"))
        inp, resolved = contract.normalize_input(dict(s.raw_for(s.DSV41_A5), machine_model="950pr"))
        assert inp["machine_model"] == "950PR" and resolved["machine_model"]["source"] == "user"

    @pytest.mark.parametrize("rid,value", [(s.A3_PD, 1), (s.A3_PD, 8), (s.QWEN_A2, 8), (s.A3_PD, "4")])
    def test_cards_per_node_accepted_range(self, rid, value):
        inp, resolved = contract.normalize_input(dict(s.raw_for(rid), cards_per_node=str(value)))
        assert inp["cards_per_node"] == int(value) and resolved["cards_per_node"]["source"] == "user"

    @pytest.mark.parametrize("value", [0, 9, "x", "2.5", 16])
    def test_cards_per_node_rejected(self, value):
        with pytest.raises(contract.ContractError, match="每台卡数"):
            contract.normalize_input(dict(s.raw_for(s.QWEN_A2), cards_per_node=value))

    def test_tuning_and_raw_args_validated_at_input(self):
        with pytest.raises(contract.ContractError, match="调优参数不合法"):
            contract.normalize_input(dict(s.raw_for(s.QWEN_A2), tuning={"engine.kv_dtype": "fp8"}))
        with pytest.raises(contract.ContractError, match="raw_args 不合法"):
            contract.normalize_input(dict(s.raw_for(s.A3_PD), raw_args=[{"scope": "x", "flag": "--a"}]))
        inp, resolved = contract.normalize_input(dict(s.raw_for(s.A3_PD), tuning={"engine.tp": {"p": 2}},
                                                       raw_args=[{"scope": "d", "op": "append", "flag": "--seed", "value": "1"}]))
        assert resolved["tuning"]["source"] == "user" and resolved["raw_args"]["source"] == "user-raw"
        assert inp["raw_args"][0]["scope"] == "d"

    def test_deprecated_fields_are_not_user_settings(self):
        inp, resolved = contract.normalize_input(dict(s.raw_for(s.A3_PD), topology_override={"tp": 8}, quantization="w8a8"))
        assert resolved["deprecated"]["value"] == {"topology_override": {"tp": 8}, "quantization": "w8a8"}
        assert not [k for k in resolved if k in ("topology_override", "quantization")]
        assert resolved["deprecated"]["source"] == "derived"
