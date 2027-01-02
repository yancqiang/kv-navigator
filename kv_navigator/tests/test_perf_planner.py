# -*- coding: utf-8 -*-
"""方案生成（kv_navigator/planner.py）里性能高级参数内核的单元测试和进程内集成测试。

用例来源：
- 22 号第 3 轮 e 节：P01–P04、P09、P11，X01–X48（联动与互斥清单 d 节的每条规则）；
- 22 号第 2 轮 3.1 节：会让推理起不来或行为错误的 28 条操作序列（test_sequence_01 … 28）。
规格与实现不一致处，以 runs/perf_kernel_part1_20261226.md、runs/perf_kernel_part2_20261226.md 记录的出入为准；
工作记录没有登记、但与规格要求不符的行为，用严格预期失败（xfail）标出，并列入 runs/perf_tests_20261226.md 的缺陷清单。
运行（在 仓库根目录）：python -m pytest kv_navigator/tests/test_perf_planner.py -q
"""
from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from kv_navigator import contract, param_meta, planner
from kv_navigator.recipe_schema import kv_transfer_of
from kv_navigator.tests import _perf_support as s

RECORDS = param_meta.records()
BY_KEY = {r["key"]: r for r in RECORDS}
WRITE_KINDS = ("flag", "json_leaf", "env", "kv_leaf")
EDITABLE_KEYS = [r["key"] for r in RECORDS if r["tier"] == "editable" and r["target"][0].get("kind") in WRITE_KINDS]
READONLY_KEYS = [r["key"] for r in RECORDS if r["tier"] == "readonly"]
SPLIT_KEYS = [k for k in EDITABLE_KEYS if BY_KEY[k]["pd"] == "split"]
CONDITIONAL_KEYS = [r["key"] for r in RECORDS if r.get("appears_when")]
NEED = {"LINK-TOPO-ENGINE", "LINK-TOPO-PROC", "LINK-DP-SPLIT", "LINK-DP-PROCS"}


# ---------------------------------------------------------------- 公共辅助
@pytest.fixture(scope="module")
def base() -> Dict[str, Tuple[Dict[str, Any], List[str]]]:
    """88 条官方配置只填基础信息的方案（模块内只算一次，调用方只读）。"""
    return {rid: s.base_plan(rid) for rid in s.ALL_IDS}


def _values(rid: str) -> Dict[str, Any]:
    plan, _ = s.base_plan(rid)
    return plan["tuning_meta"]["param_values"]


def _new_value(rec: Dict[str, Any], old: Any, generation: str) -> Any:
    """按取值范围给一个与当前值不同的合法取值。"""
    dom = param_meta.resolve_domain(rec, {"generation": generation})
    typ = dom.get("type", "str")
    if isinstance(old, dict):
        old = next((v for v in (old.get("p"), old.get("d")) if v is not None), None)
    if typ == "bool":
        return not old
    if typ == "enum":
        rest = [v for v in dom["values"] if v != old]
        return rest[0] if rest else None
    if typ == "int_list":
        return old[:-1] if len(old) > 1 else old + [old[0]]
    if typ in ("int", "float"):
        step = 1 if typ == "int" else 0.01
        for cand in (old + step, old - step, old * 2, max(old, 1)):
            if cand != old and param_meta.check_value(cand, dom) is None:
                return cand
    return None


def _present(target: Dict[str, Any], instance: Any) -> bool:
    kind = target.get("kind")
    argv = [str(a) for a in instance.argv]
    if kind == "flag":
        return target["flag"] in argv or any(a.startswith(target["flag"] + "=") for a in argv)
    if kind == "env":
        return target["env"] in dict(instance.env or {})
    if kind == "json_leaf":
        return target["flag"] in argv
    if kind == "kv_leaf":
        return True
    return False


def _recipe_with_both_sides(key: str) -> Optional[str]:
    """找一条 P、D 两侧都带该参数的 PD 分离官方配置。"""
    rec = BY_KEY[key]
    for rid, r in s.RECIPES.items():
        if r.deploy != "pd":
            continue
        p = [i for i in r.instances if i.role == "prefill"]
        d = [i for i in r.instances if i.role == "decode"]
        if p and d and all(_present(t, p[0]) and _present(t, d[0]) for t in rec["target"]):
            return rid
    return None


def _different_legal_value(rec: Dict[str, Any], old: Any, generation: str) -> Any:
    """给一个与当前值不同、又能通过第 1 层取值范围校验的值；没有候选值时原值返回。"""
    dom = param_meta.resolve_domain(rec, {"generation": generation})
    for cand in (_new_value(rec, old, generation), str(old) + "x", "x", (old or 0) + 1 if isinstance(old, (int, float)) and not isinstance(old, bool) else None,
                 not old, 1, True, "1", old):
        if cand is not None and cand != old and param_meta.check_value(cand, dom) is None:
            return cand
    return old


def _recipes_with(key: str, role: Optional[str] = None) -> List[str]:
    out = []
    for rid in s.ALL_IDS:
        v = _values(rid).get(key)
        if v is None:
            continue
        if role and (not isinstance(v, dict) or v.get(role) is None):
            continue
        out.append(rid)
    return out


def _flagval(plan: Dict[str, Any], role: str, name: str) -> Optional[str]:
    return s.flag(s.inst(plan, role)["argv"], name)


def _num(text: Optional[str]) -> int:
    return int(str(text))


def _ports(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x != ""]


def _expect_block(plan: Dict[str, Any], gid: str, words: str = "") -> None:
    got = [g for g in plan["gates"] if g["id"] == gid and g["level"] == "BLOCK"]
    assert got, f"应出现拦截 {gid}，实际检查结果：{[(g['id'], g['level']) for g in plan['gates'] if g['level'] == 'BLOCK']}"
    if words:
        assert any(words in g["msg"] for g in got), [g["msg"] for g in got]


def _expect_hint(plan: Dict[str, Any], gid: str, words: str = "") -> None:
    got = [g for g in plan["gates"] if g["id"] == gid and g["level"] == "RISK"]
    assert got and any(words in g["msg"] for g in got), f"应出现提示 {gid}：{[g['msg'] for g in plan['gates'] if g['level'] == 'RISK']}"


def _no_block(plan: Dict[str, Any], *ids: str) -> None:
    hit = sorted({g["id"] for g in plan["gates"] if g["level"] == "BLOCK" and g["id"] in (ids or s.KERNEL_BLOCK_IDS)})
    assert not hit, f"不应出现拦截级检查：{[(g['id'], g['msg']) for g in plan['gates'] if g['level'] == 'BLOCK' and g['id'] in hit]}"


def _port_dup_raw() -> Dict[str, Any]:
    """第 2 轮第 24 条：P 侧 4 个进程挤到同一台，HTTP 端口相同。"""
    raw = s.raw_for(s.DSV4PRO_A2)
    raw["nodes"] = [{"host": "10.0.0.1"}, {"host": "10.0.0.2"}]
    raw["pd_nodes"] = {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}
    raw["disable_repair"] = True      # 对抗用例：看原始 PORT-DUP，不让修复环抹掉
    raw["disable_template"] = True    # 也不让模板路径换掉原始拓扑
    return raw


# ================================================================ P11、X40：官方配置不被误拦
class TestRecipePristine:

    @pytest.mark.parametrize("rid", s.ALL_IDS)
    def test_p11_recipe_untouched_generates_recipe_commands(self, base, rid):
        plan, errs = base[rid]
        assert errs == []
        selected = plan["metadata"]["recipe"]["selected"]
        assert selected, "只填基础信息应命中官方配置"
        rec = s.RECIPES[selected]
        weight = plan["metadata"]["resolved"]["weight_path"]["value"]
        by_name = {i["name"]: i for i in plan["instances"]}
        leaf = str((plan.get("model") or {}).get("name") or "").lower()
        static_kv = ("c8" in leaf or "w8a8c8" in leaf)

        def _strip_kv(argv):
            """允许的官方命令改编：静态 KV 量化模型去掉 `--kv-cache-dtype int8`
            （2026-12-27 真机：vLLM 报 GQA static quantization 冲突，见 KV-DTYPE-STATIC 门禁）；
            `--kv-transfer-config` 由池化注入（I-019），比较时两边都去掉。"""
            a = list(argv)
            if static_kv and "--kv-cache-dtype" in a:
                i = a.index("--kv-cache-dtype")
                if i + 1 < len(a) and a[i + 1] == "int8":
                    del a[i:i + 2]
            if "--kv-transfer-config" in a:
                i = a.index("--kv-transfer-config")
                if i + 1 < len(a):
                    del a[i:i + 2]
                else:
                    del a[i]
            return a

        for ri in rec.instances:
            want = list(ri.argv)
            if want[:2] == ["vllm", "serve"]:
                want[2] = weight          # 生成器把模型位置换成用户的权重路径
            assert _strip_kv(by_name[ri.name]["argv"]) == _strip_kv(want), \
                f"{ri.name} 的启动命令与官方配置不一致"
            # 官方 env 必须原样保留；池化 env 是允许的新增项
            got_env = by_name[ri.name].get("env") or {}
            for k, v in dict(ri.env).items():
                assert got_env.get(k) == v, f"{ri.name} 的官方环境变量 {k} 被改动"
        def _has_int8(argv):
            a = list(argv or [])
            if "--kv-cache-dtype" not in a:
                return False
            i = a.index("--kv-cache-dtype")
            return i + 1 < len(a) and a[i + 1] == "int8"

        if static_kv and any(_has_int8(ri.argv) for ri in rec.instances):
            assert any(g["id"] == "KV-DTYPE-STATIC" for g in plan["gates"]), "去掉 kv-cache-dtype 必须留门禁说明"
        if rec.router and rec.router.argv:
            assert plan["router"]["argv"] == rec.router.argv
        assert plan["diff"].get("user") == [] and plan["diff"].get("user-raw") == []
        # 连接器声明随实际并行度同步（模板/池化功能的既有行为），不算“改了官方启动参数”
        auto = plan["diff"].get("auto") or []
        assert all(str(x.get("key") or "").startswith("connector.") for x in auto), auto
        assert plan["metadata"]["topology_modified"] == []
        _no_block(plan)

    def test_p11_and_x40_recipe_only_gets_hints_never_kernel_blocks(self, base):
        """拦截级规则一律受 N01 约束：取值等于官方配置原值时只给 -RECIPE 提示。"""
        recipe_hints: Dict[str, int] = {}
        for rid, (plan, errs) in base.items():
            assert errs == []
            for g in plan["gates"]:
                if g["id"].endswith("-RECIPE"):
                    assert g["level"] == "RISK", (rid, g["id"], g["level"])
                    assert g["id"][:-7] not in {x["id"] for x in plan["gates"] if x["level"] == "BLOCK"}
                    recipe_hints[g["id"]] = recipe_hints.get(g["id"], 0) + 1
        assert recipe_hints, "官方配置里本来就有不满足规则的组合，应有降级提示"
        assert set(recipe_hints) == {"PARAM-CONFLICT-RECIPE", "POOL-CP-RECIPE"}

    def test_recipe_hit_uses_machine_model(self):
        rid = "DeepSeek-V4-Flash/ascend_950dt_8x"
        dt, _ = s.plan_for(rid, machine_model="950DT")
        pr, _ = s.plan_for(rid, machine_model="950PR")
        assert dt["metadata"]["recipe"]["selected"].endswith("950dt_8x")
        assert pr["metadata"]["recipe"]["selected"].endswith("950pr_8x")

    def test_recipe_hit_uses_cards_per_node(self):
        """第一段记录第 1 项：每台卡数按"官方配置需要的 NPU 数不超过每台卡数"过滤，不是必须相等。"""
        plan, errs = s.plan_for(s.DSV41_A5, cards_per_node=1)
        assert errs == [] and plan["metadata"]["recipe"]["selected"] is None
        plan, _ = s.plan_for(s.DSV41_A5, cards_per_node=8)
        assert plan["metadata"]["recipe"]["selected"] == s.DSV41_A5

    def test_cards_per_node_converts_to_npus(self):
        plan, _ = s.base_plan(s.A3_PD)
        assert plan["platform"]["cards_per_node"] == 8 and planner._npus_per_node(plan) == 16, "A3 每台 8 卡换算成 16 个 NPU"
        plan, _ = s.base_plan(s.QWEN_A2)
        assert planner._npus_per_node(plan) == 8


# ================================================================ P01–P04、P09：参数写入
def _apply_editable(key: str) -> Tuple[str, Any, Dict[str, Any]]:
    """给一条可改记录找一个合法的新值，并确认它写进了方案。返回 (官方配置, 新值, 方案)。"""
    rec = BY_KEY[key]
    tried = []
    for rid in _recipes_with(key):
        old = _values(rid)[key]
        new = _new_value(rec, old, s.RECIPES[rid].series)
        if new is None:
            continue
        plan, errs = s.plan_for(rid, tuning={key: new})
        tried.append(rid)
        if errs:
            continue
        now = planner._param_values(plan).get(key)
        if now == new or (isinstance(now, dict) and new in now.values()):
            return rid, new, plan
    raise AssertionError(f"{key} 没有找到能生效的官方配置；试过 {tried}")


class TestParamWrite:

    @pytest.mark.parametrize("key", EDITABLE_KEYS)
    def test_p01_every_editable_record_takes_effect(self, key):
        """每条可改记录各改一个合法的值，新值必须能在方案里读到。"""
        rec = BY_KEY[key]
        rids = _recipes_with(key)
        if not rids:
            assert any(str(c).startswith("recipe_has") for c in rec["appears_when"]), key
            return          # 88 条官方配置都不带该参数，界面上不出现，无从修改
        news = [_new_value(rec, _values(r)[key], s.RECIPES[r].series) for r in rids]
        if all(n is None for n in news):
            dom = param_meta.resolve_domain(rec, {"generation": s.RECIPES[rids[0]].series})
            assert dom.get("values") and len(dom["values"]) == 1, key
            return          # 取值范围只有一个候选值，没有别的合法取值可填
        rid, new, plan = _apply_editable(key)
        target = rec["target"][0]
        kind = target.get("kind")
        edited = [i for i in plan["instances"] if any(d["key"] == key and d.get("instance") == i["name"] for d in s.user_diff(plan, key))]
        assert edited, f"{key} 应记为用户修改"
        now = planner._param_values(plan)[key]
        assert now == new or (isinstance(now, dict) and new in now.values())
        for instance in edited:
            if kind == "env":
                assert instance["env"][target["env"]] == planner._fmt_value(new, target.get("type", "str"))
            elif kind == "flag" and not target.get("store_true"):
                assert s.flag(instance["argv"], target["flag"]) == planner._fmt_value(new, target.get("type", "str"))
            elif kind == "flag":
                assert (target["flag"] in instance["argv"]) is bool(new)
            elif kind == "json_leaf":
                leaves = [param_meta.get_json_leaf(s.json_arg(instance["argv"], tg["flag"]), tg.get("path", "")) for tg in rec["target"]]
                assert new in leaves, f"子键 {key} 的新值没有出现在启动参数里：{leaves}"

    @pytest.mark.parametrize("key", [k for k in SPLIT_KEYS if BY_KEY[k]["target"][0].get("kind") != "kv_leaf" and _recipe_with_both_sides(k)
                                      and (lambda v: isinstance(v, dict) and v.get("p") is not None and v.get("d") is not None)(_values(_recipe_with_both_sides(k)).get(k))])
    def test_p02_split_param_changes_only_requested_side(self, key):
        rid = _recipe_with_both_sides(key)
        rec = BY_KEY[key]
        plan0, _ = s.base_plan(rid)
        base_p = planner._read_param(rec, s.inst(plan0, "prefill"))
        base_d = planner._read_param(rec, s.inst(plan0, "decode"))
        new_p = _new_value(rec, base_p, s.RECIPES[rid].series)
        new_d = _new_value(rec, base_d, s.RECIPES[rid].series)
        plan, errs = s.plan_for(rid, tuning={key: {"p": new_p}})
        assert errs == []
        assert planner._read_param(rec, s.inst(plan, "prefill")) == new_p
        assert planner._read_param(rec, s.inst(plan, "decode")) == base_d, "只改 P 侧时 D 侧不能变"
        plan, errs = s.plan_for(rid, tuning={key: {"d": new_d}})
        assert errs == []
        assert planner._read_param(rec, s.inst(plan, "decode")) == new_d
        assert planner._read_param(rec, s.inst(plan, "prefill")) == base_p, "只改 D 侧时 P 侧不能变"

    @pytest.mark.parametrize("key", [k for k in READONLY_KEYS if _recipes_with(k)])
    def test_p03_readonly_record_is_not_applied(self, key):
        """只读记录：请求里带着它的值时不生效，命令里的取值不变，并提示只读原因。"""
        rec = BY_KEY[key]
        checked = []
        for rid in _recipes_with(key):
            old = _values(rid)[key]
            if isinstance(old, dict):
                old = next((v for v in old.values() if v is not None), None)
            new = _different_legal_value(rec, old, s.RECIPES[rid].series)
            plan, errs = s.plan_for(rid, tuning={key: new})
            checked.append(rid)
            if errs:
                continue
            if new == old:                 # 取值范围只有一个值：带着原值请求，同样不写入
                assert not s.user_diff(plan, key) and planner._param_values(plan)[key] == _values(rid)[key]
                return
            if not s.gates(plan, "PARAM-READONLY"):
                continue
            assert not s.user_diff(plan, key), f"只读参数 {key} 不应写入"
            assert planner._param_values(plan)[key] == _values(rid)[key]
            _expect_hint(plan, "PARAM-READONLY", rec["label"])
            return
        raise AssertionError(f"只读参数 {key} 没有给出只读提示；试过 {checked}")

    @pytest.mark.parametrize("key", CONDITIONAL_KEYS)
    def test_p04_appears_condition_has_both_cases(self, base, key):
        rec = BY_KEY[key]
        shown = [rid for rid in s.ALL_IDS if param_meta.appears(rec, base[rid][0]["tuning_meta"]["ctx"])[0]]
        hidden = [rid for rid in s.ALL_IDS if not param_meta.appears(rec, base[rid][0]["tuning_meta"]["ctx"])[0]]
        tweaks = [{"level": 3}, {"pool_selected": False}, {"deploy_mode": "colocated"}, {"model_family": "qwen"}]
        for tw in tweaks:
            if not shown:
                ctx = dict(base[s.ALL_IDS[0]][0]["tuning_meta"]["ctx"], **tw)
                if param_meta.appears(rec, ctx)[0]:
                    shown = ["<ctx " + list(tw)[0] + ">"]
            if not hidden:
                ctx = dict(base[s.ALL_IDS[0]][0]["tuning_meta"]["ctx"], **tw)
                if not param_meta.appears(rec, ctx)[0]:
                    hidden = ["<ctx " + list(tw)[0] + ">"]
        if not shown:
            assert len(hidden) == len(s.ALL_IDS), f"{key} 在 88 条官方配置里一次也不出现"
            return                  # 知识库里没有带该参数的官方配置：只核对"不出现"这一侧
        assert hidden, f"{key} 在 88 条官方配置里总是出现，无法核对'不出现'"

    @pytest.mark.parametrize("rid,key,value", [
        (s.DSV41_A5, "engine.async_scheduling", False),
        (s.A3_PD, "engine.num_gpu_blocks", 16),
        (s.A3_PD, "engine.chunked_prefill", True),
        (s.GLM_A3, "pool.ssd.disks_per_server", 2),
        (s.DSV41_A5, "engine.attn.indexer_kv_dtype", "fp8"),
    ])
    def test_hidden_param_is_ignored_without_residue(self, rid, key, value):
        """请求里带着当前场景不出现的参数：不写入，提示已忽略，启动命令没有残留。"""
        plan0, _ = s.base_plan(rid)
        plan, errs = s.plan_for(rid, tuning={key: value})
        assert errs == []
        _expect_hint(plan, "PARAM-IGNORED", BY_KEY[key]["label"])
        assert not s.user_diff(plan, key)
        for a, b in zip(plan0["instances"], plan["instances"]):
            assert a["argv"] == b["argv"] and a["env"] == b["env"]

    @pytest.mark.parametrize("key", [r["key"] for r in RECORDS if r["tier"] == "editable" and r["target"][0].get("kind") == "env"])
    def test_p09_env_records_take_effect(self, key):
        rid, new, plan = _apply_editable(key)
        env = BY_KEY[key]["target"][0]["env"]
        for instance in s.side(plan, "prefill") + s.side(plan, "single"):
            assert instance["env"][env] == planner._fmt_value(new, BY_KEY[key]["target"][0].get("type", "str"))


class TestWriteMechanics:
    """改写顺序、JSON 子键合并、按角色改实例、多目标写入要么全写要么不写。"""

    def test_json_subkey_merge_keeps_siblings(self):
        argv = ["vllm", "serve", "m", "--additional-config", '{"enable_cpu_binding": true, "ascend_compilation_config": {"enable_static_kernel": false}}']
        out = planner._set_json_leaf(argv, "--additional-config", "ascend_compilation_config.enable_npugraph_ex", True)
        obj = json.loads(out[out.index("--additional-config") + 1])
        assert obj == {"enable_cpu_binding": True, "ascend_compilation_config": {"enable_static_kernel": False, "enable_npugraph_ex": True}}
        assert out[:3] == argv[:3] and len(out) == len(argv), "原位替换，不追加第二个同名参数"

    def test_json_merge_in_plan_keeps_other_leaves(self):
        key = "engine.additional.enable_cpu_binding"
        rid = _recipes_with(key)[0]
        rec = BY_KEY[key]
        new = not _values(rid)[key]
        plan, errs = s.plan_for(rid, tuning={key: new})
        assert errs == []
        t = rec["target"][0]
        name = s.user_diff(plan, key)[0]["instance"]
        before_inst = next(i for i in s.base_plan(rid)[0]["instances"] if i["name"] == name)
        after_inst = next(i for i in plan["instances"] if i["name"] == name)
        before = s.json_arg(before_inst["argv"], t["flag"])
        after = s.json_arg(after_inst["argv"], t["flag"])
        assert after[t["path"]] is new
        assert {k: v for k, v in after.items() if k != t["path"]} == {k: v for k, v in before.items() if k != t["path"]}

    def test_edit_applies_to_requested_role_only(self):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.max_seqs": {"p": 64}})
        assert errs == []
        assert _flagval(plan, "prefill", "--max-num-seqs") == "64"
        plan0, _ = s.base_plan(s.A3_PD)
        assert s.inst(plan, "decode")["argv"] == s.inst(plan0, "decode")["argv"]

    def test_rewrite_order_tuning_then_raw_args(self):
        """改写顺序：官方配置命令 → tuning → raw_args → 池化。tuning 先于逃生口，逃生口只追加在末尾。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.max_seqs": {"p": 64}}, raw_args=[
            {"scope": "p", "op": "append", "flag": "--not-a-real-flag", "value": "1"}])
        assert errs == []
        argv = s.inst(plan, "prefill")["argv"]
        assert s.flag(argv, "--max-num-seqs") == "64"
        assert argv[-2:] == ["--not-a-real-flag", "1"], "逃生口参数追加在启动命令末尾"
        assert s.flag(argv, "--kv-transfer-config") is not None, "池化连接器配置注入启动命令"

    def test_multi_target_write_is_all_or_nothing(self):
        """同一概念有多个写入目标，其中一个写不进去时整体不写并报拦截。"""
        rec = BY_KEY["engine.spec.num_speculative_tokens"]
        inst = {"name": "P9", "argv": ["vllm", "serve", "m", "--speculative-config", "{bad json"], "env": {}}
        w, touched, err = planner._write_instance(inst, rec, 2, "p", "v0.34.0rc1")
        assert w is None and touched == [] and "不是合法 JSON" in err
        assert inst["argv"][4] == "{bad json", "不能改入参"

    def test_graph_mode_with_unparsable_config_is_not_written(self):
        rec = BY_KEY["engine.graph_mode"]
        inst = {"name": "P9", "argv": ["vllm", "serve", "m", "--enforce-eager", "--compilation-config", "{bad json"], "env": {}}
        w, touched, err = planner._write_instance(inst, rec, "piecewise", "p", "v0.34.0rc1")
        assert err is not None

    def test_tune_apply_block_when_json_unparsable(self):
        """写入目标的现有取值不是合法 JSON、无法按子键合并时：整体不写，并报拦截。"""
        plan, errs = s.plan_for(s.GLM_A3)
        assert errs == []
        for i in plan["instances"]:
            argv = list(i["argv"])
            k = argv.index("--attention-config")
            i["argv"] = argv[:k + 1] + ["{bad json"] + argv[k + 2:]
        plan["diff"]["user"] = []
        planner._apply_tuning(plan, {"engine.attn.indexer_kv_dtype": "fp8"}, plan["tuning_meta"]["ctx"])
        _expect_block(plan, "TUNE-APPLY", "整体未写入")
        assert not s.user_diff(plan, "engine.attn.indexer_kv_dtype")

    def test_diff_groups(self):
        """F11：差异项分用户修改、原始命令行追加、工具自动调整三组。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}}, raw_args=[
            {"scope": "p", "op": "append", "flag": "--not-a-real-flag", "value": "1"}])
        assert errs == []
        assert [d["key"] for d in s.user_diff(plan)] == ["engine.tp"]
        assert [d["flag"] for d in plan["diff"]["user-raw"]] == ["--not-a-real-flag"]
        assert {d["key"] for d in s.auto_diff(plan)} >= {"connector.prefill.tp_size", "env.ASCEND_RT_VISIBLE_DEVICES"}
        assert plan["metadata"]["resolved"]["raw_args"]["source"] == "user-raw"
        assert contract.SOURCES.index("user-raw") == 1

    def test_prefill_values_equal_recipe_values(self):
        plan, _ = s.base_plan(s.A3_PD)
        tm = plan["tuning_meta"]
        pv, rv = dict(tm["param_values"]), dict(tm["recipe_values"])
        # MemCache 主备由 pool_policy 决定（当前 false：真主备需 etcd HA ConfigStore + META_POD_NAME，未验证），
        # 本用例是「Mooncake 配置强行按 memcache 生成」，主备取值差异属已登记口径差，渲染期有 RISK 说明。
        if plan["kv_backend"]["type"] == "memcache":
            assert pv.pop("pool.master_ha") is False
            rv.pop("pool.master_ha")
        assert pv == rv
        assert tm["param_values"]["engine.tp"] == {"p": 4, "d": 1}
        assert tm["param_values"]["engine.dp"] == {"p": 4, "d": 16}
        assert tm["dp_mode"] == {"p": "multi_port", "d": "multi_port"}
        assert plan["refs"]["param_meta_version"] == param_meta.PARAM_META_VERSION

    def test_pool_tuning_lands_in_plan(self):
        plan, errs = s.plan_for(s.GLM_A3, "mooncake", tuning={"pool.eviction_high_watermark": 70, "pool.eviction_ratio": 25,
                                                               "pool.local_buffer_bytes": 2 * 1073741824}, level=3,
                                ssd={"path_p": "/data/ssd_p", "path_d": "/data/ssd_d", "disks_per_server": 2})
        assert errs == []
        assert plan["kv_backend"]["pool_tuning"] == {"pool.eviction_high_watermark": 70, "pool.eviction_ratio": 25,
                                                     "pool.local_buffer_bytes": 2 * 1073741824}
        assert plan["infra"]["ssd"]["enabled"] == 1 and plan["infra"]["ssd"]["disks_per_server"] == 2
        _no_block(plan)


# ================================================================ 第 1 类：并行度改动后的联动
def _x01() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
    assert errs == []
    for role in ("prefill", "decode"):
        pre, dec = s.decl(plan, role)
        assert pre["tp_size"] == 2 and pre["dp_size"] == 4 and pre["pp_size"] == 1
        assert dec == {"tp_size": 1, "dp_size": 16, "pp_size": 1}, "decode 段保持 D 侧实际值"
    assert s.all_decls_equal(plan)
    assert "P: TP2×PP1×PCP1×DP4，D: TP1×PP1×DP16" in s.gate_msgs(plan, "LINK-DECL-SYNC")[0]
    return plan


def _x09() -> Dict[str, Any]:
    plan, _ = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 16}})
    _expect_block(plan, "LINK-TOPO-ENGINE", "P 侧需要 64 个 NPU，超过 1 台 × 每台 16 个，推理起不来")
    return plan


def _x11() -> Dict[str, Any]:
    plan, _ = s.plan_for(s.QWEN_A2, tuning={"engine.tp": 16})
    _expect_block(plan, "LINK-TOPO-PROC", "P 侧单个进程（node0）需要 16 个 NPU，超过每台 8 个")
    return plan


def _x05() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.dp": {"d": 8}})
    assert errs == []
    _expect_block(plan, "LINK-DP-PROCS", "DP 总数须等于进程数（现为 16）")
    assert any(g["level"] == "RISK" and "rank" in g["msg"].lower() for g in plan["gates"]), "D2 的提示"
    return plan


def _x34() -> None:
    plan0, _ = s.base_plan(s.A3_PD)
    plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "all", "op": "set", "flag": "--port", "value": "9999"}])
    assert errs == []
    _expect_block(plan, "RAW-FORBIDDEN", "--port")
    assert s.flag(s.inst(plan, "prefill")["argv"], "--port") == s.flag(s.inst(plan0, "prefill")["argv"], "--port") == "8001"


def _x12() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dp_local": {"d": 8}})
    assert errs == []
    ports = s.router_list(plan, "--decoder-ports")
    assert ports == [str(p) for p in s.http_ports(s.inst(plan, "decode"))], "router 条目应等于实例端口"
    assert len(ports) == 8 and len(s.router_list(plan, "--decoder-hosts")) == 8
    assert s.auto_diff(plan, "router") and s.auto_diff(plan, "router")[0]["reason"].startswith("D 侧并发规模变化后")
    return plan


def _x18() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.max_len": 130000})
    assert errs == []
    assert plan["workload"]["max_model_len"] == 130000
    assert "已同步为 130000" in s.gate_msgs(plan, "ACCEPT-LEN-SYNC")[0]
    return plan


def _x19() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.max_len": {"p": 200000, "d": 100000}})
    assert errs == []
    _expect_hint(plan, "PD-MAX-MODEL-LEN", "D 侧放不下 P 的更长上下文")
    _no_block(plan, "PARAM-CONFLICT")
    return plan


def _x20() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.max_batch_tokens": 1000})
    assert errs == []
    assert _flagval(plan, "prefill", "--max-num-batched-tokens") == "1000"
    _expect_hint(plan, "PARAM-HINT", "不是 2 的幂")
    _no_block(plan)
    return plan


def _x22_two_sides() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.kv_dtype": {"d": "int8"}})
    assert errs == []
    _expect_hint(plan, "PARAM-HINT", "两侧 KV 精度不同")
    _no_block(plan)
    return plan


def _x22_a2_fp8() -> None:
    plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.kv_dtype": "fp8"})
    assert plan == {} and "bfloat16, int8" in "；".join(errs)


def _x24() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.KIMI_A5, tuning={"engine.mem_util": 0.9})
    assert errs == []
    _expect_hint(plan, "PARAM-HINT", "两者一起决定块数")
    return plan


def _x26() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.layerwise": True, "engine.graph_mode": {"d": "full_decode_only"}})
    assert errs == []
    got = [g for g in plan["gates"] if g["id"] == "PARAM-CONFLICT" and g["level"] == "BLOCK"]
    assert got and all("L31" in g["rules"] for g in got) and "图模式必须为分段模式" in got[0]["msg"]
    return plan


def _x27() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.d_save": True, "kv.layerwise": True})
    assert errs == []
    got = [g for g in plan["gates"] if g["id"] == "PARAM-CONFLICT" and g["level"] == "BLOCK" and "L32" in g["rules"]]
    assert got and "写回池不能与按层传输同时开启" in got[0]["msg"]
    return plan


def _x29(old: bool = True) -> Dict[str, Any]:
    extra = {"image": s.OLD_IMAGE_A3} if old else {}
    plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.d_lookup": False}, **extra)
    assert errs == []
    store = s.store_extra(plan, "decode")
    if old:
        assert "consumer_is_to_load" in store and "enable_lookup" not in store
        assert plan["model"]["engine_version"] == "v0.23.0"
    else:
        assert "enable_lookup" in store and "consumer_is_to_load" not in store
    return plan


def _x37() -> Dict[str, Any]:
    plan0, _ = s.base_plan(s.A3_PD)
    plan, errs = s.plan_for(s.A3_PD, topology_override={"tp": 8}, quantization="w8a8")
    assert errs == []
    msgs = s.gate_msgs(plan, "INPUT-DEPRECATED")
    assert any("topology_override" in m and "本次未生效" in m for m in msgs)
    assert any("quantization" in m and "未生效" in m for m in msgs)
    assert s.inst(plan, "prefill")["argv"] == s.inst(plan0, "prefill")["argv"]
    assert plan["metadata"]["resolved"]["deprecated"]["source"] == "derived"
    return plan


def _x46() -> Dict[str, Any]:
    plan, errs = s.plan_for(s.KIMI_A5, tuning={"engine.block_size": 128})
    assert errs == []
    _expect_hint(plan, "PARAM-HINT", "交错粒度 1536 不是块大小 128 的 1 倍或 2 倍")
    return plan


class TestTopologyLink:
    """重点第 1 类：改 TP、DP、PP、PCP、DCP、每节点 DP 后，连接器声明、engine_id、端口地址、router 条目同步。"""

    def test_x01_l01_tp_change_syncs_connector_decls_on_both_sides(self):
        _x01()

    def test_tp_change_keeps_engine_ids_and_roles(self):
        plan = _x01()
        p_ids = {i["engine_id"] for i in s.side(plan, "prefill")}
        d_ids = {i["engine_id"] for i in s.side(plan, "decode")}
        assert len(p_ids) == 1 and len(d_ids) == 1 and p_ids != d_ids
        for i in plan["instances"]:
            outer = s.effective_kv(plan, i)
            assert outer["kv_role"] == ("kv_consumer" if i["role"] == "decode" else "kv_producer")
            assert all("engine_id" not in c for c in s.sub_connectors(plan, i))

    @pytest.mark.parametrize("role,tuning,section,key", [
        ("prefill", {"engine.tp": {"p": 2}}, "prefill", "tp_size"),
        ("decode", {"engine.tp": {"d": 2}}, "decode", "tp_size"),
        ("prefill", {"engine.dp": {"p": 2}}, "prefill", "dp_size"),
        ("decode", {"engine.dp_local": {"d": 4}}, "decode", "dp_size"),
        ("prefill", {"engine.pp": {"p": 2}, "engine.tp": {"p": 2}}, "prefill", "pp_size"),
        ("prefill", {"engine.pcp": {"p": 2}, "engine.tp": {"p": 1}}, "prefill", "pcp_size"),
    ])
    def test_each_parallelism_edit_syncs_the_matching_declaration(self, role, tuning, section, key):
        """合法修改：改哪一项，两侧所有进程里对应那一段的声明就跟着变，其它声明不变。"""
        plan0, _ = s.base_plan(s.A3_PD)
        plan, errs = s.plan_for(s.A3_PD, tuning=tuning)
        assert errs == []
        g = planner._inst_geo(s.inst(plan, role))
        for r in ("prefill", "decode"):
            pre, dec = s.decl(plan, r)
            assert (pre if section == "prefill" else dec)[key] == g[{"tp_size": "tp", "dp_size": "dp", "pp_size": "pp", "pcp_size": "pcp"}[key]]
        pre0, dec0 = s.decl(plan0, "prefill")
        pre, dec = s.decl(plan, "prefill")
        other = "decode" if section == "prefill" else "prefill"
        assert (dec if other == "decode" else pre) == (dec0 if other == "decode" else pre0), "没改的那一段声明不能变"
        assert s.all_decls_equal(plan)
        _no_block(plan, "LINK-DECL")

    @pytest.mark.parametrize("tuning,gid,words", [
        ({"engine.tp": {"p": 16}}, "LINK-TOPO-PROC", "P 侧单个进程（P0）需要 64 个 NPU，超过每台 16 个"),
        ({"engine.tp": {"d": 2}}, "LINK-TOPO-PROC", "D 侧单个进程（D0）需要 32 个 NPU"),
        ({"engine.pp": {"p": 8}}, "LINK-TOPO-PROC", "P 侧单个进程（P0）需要 128 个 NPU"),
        ({"engine.pcp": {"p": 16}}, "LINK-TOPO-PROC", "P 侧单个进程（P0）需要 256 个 NPU"),
        ({"engine.dp_local": {"p": 16}}, "LINK-TOPO-ENGINE", "P 侧需要 64 个 NPU，超过 1 台 × 每台 16 个，推理起不来"),
        ({"engine.dp_local": {"d": 32}}, "LINK-TOPO-ENGINE", "D 侧需要 32 个 NPU，超过 1 台 × 每台 16 个"),
    ])
    def test_blocked_parallelism_edit(self, tuning, gid, words):
        plan, errs = s.plan_for(s.A3_PD, tuning=tuning)
        assert errs == []
        _expect_block(plan, gid, words)

    def test_tp_change_with_spare_cards_only_warns(self):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        _expect_hint(plan, "TOPO-SPARE", "P 侧每台有 8 个 NPU 未使用")
        _no_block(plan)

    def test_dcp_change_syncs_decode_declaration(self):
        """DCP 只有 D 侧有：改 DCP 后 decode 段的 dcp_size 同步到两侧进程。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dcp": {"d": 4}})
        assert errs == []
        for r in ("prefill", "decode"):
            assert s.decl(plan, r)[1]["dcp_size"] == 4
        assert s.auto_diff(plan, "connector.decode.dcp_size")

    def test_pp_change_recomputes_layer_partition(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.pp": {"p": 1}})
        assert errs == []
        parts = {i["env"]["VLLM_PP_LAYER_PARTITION"] for i in s.side(plan, "prefill")}
        assert parts == {"78"}
        assert s.auto_diff(plan, "env.VLLM_PP_LAYER_PARTITION")
        plan, _ = s.plan_for(s.GLM_A3, tuning={"engine.pp": {"p": 3}})
        assert {i["env"]["VLLM_PP_LAYER_PARTITION"] for i in s.side(plan, "prefill")} == {"26,26,26"}

    def test_visible_devices_follow_parallelism(self):
        """L06：可见设备列表重算为 TP × PP × PCP × 每节点 DP 个设备。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        assert _ports(s.inst(plan, "prefill")["env"]["ASCEND_RT_VISIBLE_DEVICES"]) == list(range(8))
        plan, errs = s.plan_for("Qwen3.8-Flash-Next/ascend_910c_pd", tuning={"engine.tp": {"p": 4}})
        assert errs == []
        before = _ports(s.inst(s.base_plan("Qwen3.8-Flash-Next/ascend_910c_pd")[0], "prefill")["env"]["ASCEND_RT_VISIBLE_DEVICES"])
        after = _ports(s.inst(plan, "prefill")["env"]["ASCEND_RT_VISIBLE_DEVICES"])
        assert len(after) == 2 * len(before) == 16 and after == list(range(16))
        plan, _ = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 16}})
        _expect_block(plan, "LINK-DEVICES", "无法按新的并行度扩展到 64 个设备")

    def test_x02_l02_dp_local_change_recomputes_dp_total(self):
        plan, errs = s.plan_for("Qwen3.8-27B/pd_measured", tuning={"engine.dp_local": {"d": 2}})
        assert errs == []
        d = s.inst(plan, "decode")
        assert s.flag_int(d["argv"], "--data-parallel-size") == 2 and s.flag_int(d["argv"], "--data-parallel-size-local") == 2
        auto = s.auto_diff(plan, "engine.dp")
        assert auto and auto[0]["from"] == 1 and auto[0]["to"] == 2

    def test_x03_l03_dp_not_splittable_across_nodes_is_blocked(self):
        plan, errs = s.plan_for(s.GLM_A3_COLO, tuning={"engine.dp": {"p": 5}})
        assert errs == []
        _expect_block(plan, "LINK-DP-SPLIT")

    def test_x04_l04_dp_local_readonly_under_external_lb(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.dp_local": {"d": 2}})
        assert errs == []
        assert not s.user_diff(plan)
        _expect_hint(plan, "PARAM-READONLY", "外部负载均衡下每节点 DP 固定为 1")
        assert all(s.flag_int(i["argv"], "--data-parallel-size-local", 1) == 1 for i in s.side(plan, "decode"))

    def test_x05_l05_dp_must_equal_process_count_under_external_lb(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.dp": {"d": 8}})
        assert errs == []
        _expect_block(plan, "LINK-DP-PROCS", "DP 总数须等于进程数（现为 16）")
        assert any(g["level"] == "RISK" and "rank" in g["msg"].lower() for g in plan["gates"]), "D2 的提示"

    def test_x06_l06_visible_devices_double(self):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        assert len(_ports(s.inst(plan, "prefill")["env"]["ASCEND_RT_VISIBLE_DEVICES"])) == 8

    def test_x07_l07_pp_change_recomputes_layer_partition(self):
        plan, errs = s.plan_for(s.KIMI_A5, tuning={"engine.pp": {"p": 2}})
        assert errs == []
        assert {i["env"]["VLLM_PP_LAYER_PARTITION"] for i in s.side(plan, "prefill")} == {"47,46"}
        _expect_block(plan, "POOL-CP", "共享池要求 PP、PCP、DCP 都为 1")

    def test_x08_l08_start_rank_recomputed_after_dp_local_change(self):
        """L08：起始 rank = 节点序号 × 每节点 DP，应随每节点 DP 重算。"""
        plan, errs = s.plan_for(s.GLM_A3_COLO, tuning={"engine.dp_local": {"p": 2}})
        assert errs == []
        assert s.flag_int(s.inst(plan, "single", 1)["argv"], "--data-parallel-start-rank") == 2

    def test_x08_start_rank_has_no_stale_recipe_value(self):
        """K-D2 修复后：每节点 DP 改为 2，第二台的起始 rank 重算为 2（节点序号 × 每节点份数），没有残留。"""
        plan, errs = s.plan_for(s.GLM_A3_COLO, tuning={"engine.dp_local": {"p": 2}})
        assert errs == []
        nodes = s.side(plan, "single")
        assert s.flag_int(nodes[1]["argv"], "--data-parallel-start-rank") == 2
        assert [s.flag_int(i["argv"], "--data-parallel-size-local") for i in nodes] == [2, 2]
        _no_block(plan)

    def test_x12_l11_router_entries_follow_dp_local(self):
        _x12()

    def test_router_entries_regenerated_when_dp_total_changes(self):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dp": {"d": 8}})
        assert errs == []
        assert s.flag_int(s.inst(plan, "decode")["argv"], "--data-parallel-size-local") == 8
        assert s.router_list(plan, "--decoder-ports") == [str(p) for p in s.http_ports(s.inst(plan, "decode"))]

    def test_router_matches_after_dp_total_change(self):
        """K-D1 修复后：只改 DP 总数（D 侧 16→8）时每节点 DP 自动重算，router 条目跟着重新生成。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dp": {"d": 8}})
        assert errs == []
        assert s.router_list(plan, "--decoder-ports") == [str(p) for p in s.http_ports(s.inst(plan, "decode"))]
        assert len(s.router_list(plan, "--decoder-ports")) == 8
        assert s.auto_diff(plan, "router")

    def test_x41_l12_roles_engine_ids_and_ports(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        p_ids = {i["engine_id"] for i in s.side(plan, "prefill")}
        d_ids = {i["engine_id"] for i in s.side(plan, "decode")}
        assert len(p_ids) == 1 and len(d_ids) == 1 and p_ids != d_ids
        used: Dict[Tuple[str, int], str] = {}
        for i in plan["instances"]:
            for port in s.http_ports(i):
                assert (i["host"], port) not in used, f"{i['host']}:{port} 被 {used.get((i['host'], port))} 和 {i['name']} 重复占用"
                used[(i["host"], port)] = i["name"]

    def test_x14_l14_tp_relation_is_not_checked_without_model_facts(self):
        """第二段记录第 2 项：模型事实表里没有'是否 MLA'，L14 没有做。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2, "d": 4}})
        assert errs == []
        assert not any("L14" in (g.get("rules") or []) for g in plan["gates"])

    def test_x15_l16_layerwise_with_dcp_and_pcp_is_blocked(self):
        plan, errs = s.plan_for(s.KIMI_A5, tuning={"engine.dcp": {"d": 4}})
        assert errs == []
        _expect_block(plan, "PARAM-CONFLICT", "PCP、DCP 至多一个大于 1")

    def test_x16_l17_pp_and_pcp_both_above_one(self):
        """第二段记录第 6 项：共享池要求 PP、PCP、DCP 都为 1，改过才拦截；L17 本身不产生任何检查。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.pp": {"p": 2}, "engine.pcp": {"p": 2}, "engine.tp": {"p": 1}})
        assert errs == []
        assert not any("L17" in (g.get("rules") or []) for g in plan["gates"])
        _expect_block(plan, "POOL-CP")
        assert not [g for g in plan["gates"] if g["id"] == "PARAM-CONFLICT" and "L16" in g["rules"] and "PCP、DCP" in g["msg"]]

    def test_x23_hif8_with_context_parallel_is_blocked(self):
        rid = "GLM5.3/ascend_950dt_w8a8c8_memcache_dram"
        plan, errs = s.plan_for(rid, tuning={"engine.kv_dtype": "hif8", "engine.pcp": {"p": 4}})
        assert errs == []
        _expect_block(plan, "HW-DTYPE-HIF8")

    def test_x43_l22_short_sequence_hint(self):
        plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.max_len": 32000})
        assert errs == []
        _expect_hint(plan, "PARAM-HINT", "短序列不需要上下文并行和按层传输")

    def test_dp_change_keeps_load_balancing_mode(self):
        """N03：负载均衡方式只取自官方配置，改 DP 不换方式。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dp": {"p": 2}})
        assert errs == []
        assert plan["tuning_meta"]["dp_mode"] == {"p": "multi_port", "d": "multi_port"}

    def test_hisparse_with_mooncake_backend(self):
        """X31 / L42：当前渲染路径下，官方配置里的 HiSparse 连接器在套上池化连接器后不出现，L42 没有可触达的路径。"""
        plan, errs = s.plan_for("GLM5.3/ascend_950dt_w8a8c8_memcache_1m_dram", "mooncake")
        assert errs == []
        names = {c.get("kv_connector") for i in plan["instances"] for c in s.sub_connectors(plan, i)}
        assert "HiSparseConnector" not in names and "POOL-BACKEND" not in {g["id"] for g in plan["gates"]}

    def test_l42_hisparse_mooncake_rule_when_connector_present(self):
        """规则本身已实现：连接器里出现 HiSparse 且池底座为 Mooncake 时拦截。"""
        plan, errs = s.plan_for("GLM5.3/ascend_950dt_w8a8c8_memcache_1m_dram")
        assert errs == []
        inp, _ = contract.normalize_input(s.raw_for("GLM5.3/ascend_950dt_w8a8c8_memcache_1m_dram"))
        plan["kv_backend"]["type"] = "mooncake"
        for i in plan["instances"]:
            if isinstance(i.get("kv_before"), dict):
                i["kv_before"].setdefault("kv_connector_extra_config", {}).setdefault("connectors", []).append(
                    {"kv_connector": "HiSparseConnector", "kv_role": "kv_producer"})
        planner._gates_combos(plan, inp, s.RECIPES["GLM5.3/ascend_950dt_w8a8c8_memcache_1m_dram"])
        _expect_block(plan, "POOL-BACKEND", "HiSparse")


# ================================================================ 第 2 类：长度、并发、批预算
class TestLengthAndConcurrency:

    def test_x18_l20_max_len_change_syncs_acceptance_length(self):
        _x18()

    def test_x19_l21_decode_len_smaller_only_warns(self):
        _x19()

    def test_x20_l23_batch_budget_not_power_of_two_only_warns(self):
        _x20()

    def test_batch_budget_240_is_a_measured_value(self):
        plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.max_batch_tokens": 240})
        assert errs == []
        msgs = s.gate_msgs(plan, "PARAM-HINT")
        assert any("240" in m and "不是 2 的幂" in m and "官方配置中未见" not in m for m in msgs)

    def test_x21_l24_speculative_tokens_change_asks_to_review_concurrency(self):
        plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.spec.num_speculative_tokens": 2})
        assert errs == []
        _expect_hint(plan, "PARAM-HINT", "请复核并发数")

    def test_x44_l25_replayssm_without_speculation_only_warns(self):
        """L25：开启状态回放而没有投机配置只提示。官方配置都同时带投机配置，这里直接构造这种组合来核对规则。"""
        plan, errs = s.plan_for(s.A3_PD)
        assert errs == []
        inp, _ = contract.normalize_input(s.raw_for(s.A3_PD))
        for i in plan["instances"]:
            argv = list(i["argv"])
            k = argv.index("--speculative-config")
            i["argv"] = argv[:k] + argv[k + 2:] + ["--use-replayssm"]
        planner._gates_combos(plan, inp, None)
        _expect_hint(plan, "PARAM-HINT", "开启了 --use-replayssm 但没有投机配置")
        assert len([g for g in plan["gates"] if "use-replayssm" in g["msg"]]) == len(plan["instances"])

    def test_max_seqs_change_on_one_side(self):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.max_seqs": {"d": 8}})
        assert errs == []
        assert _flagval(plan, "decode", "--max-num-seqs") == "8"
        assert s.user_diff(plan, "engine.max_seqs") and all(d["side"] == "d" for d in s.user_diff(plan, "engine.max_seqs"))


# ================================================================ 第 3 类：图模式与池行为
class TestGraphModeAndPool:

    @pytest.mark.parametrize("mode,eager,cudagraph", [
        ("eager", True, None), ("piecewise", False, "PIECEWISE"), ("full_decode_only", False, "FULL_DECODE_ONLY"),
        ("full_and_piecewise", False, "FULL_AND_PIECEWISE"),
    ])
    def test_x48_l30_graph_mode_one_control_decides_two_flags(self, mode, eager, cudagraph):
        plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.graph_mode": {"p": mode}})
        assert errs == []
        argv = s.inst(plan, "prefill")["argv"]
        assert ("--enforce-eager" in argv) is eager
        assert param_meta.get_json_leaf(s.json_arg(argv, "--compilation-config") or {}, "cudagraph_mode") == cudagraph
        assert not (eager and cudagraph), "立即执行和图捕获模式不能同时出现"
        assert planner._read_param(BY_KEY["engine.graph_mode"], s.inst(plan, "prefill")) == mode

    def test_x26_l31_layerwise_with_non_piecewise_graph_is_blocked(self):
        _x26()

    def test_layerwise_with_eager_or_piecewise_is_allowed(self):
        for mode in ("eager", "piecewise"):
            plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.layerwise": True, "engine.graph_mode": mode})
            assert errs == []
            assert not [g for g in plan["gates"] if g["id"] == "PARAM-CONFLICT" and g["level"] == "BLOCK"]

    def test_x27_l32_write_back_with_layerwise_is_blocked(self):
        _x27()

    def test_x28_l33_write_back_without_lookup_only_warns(self):
        plan, errs = s.plan_for(s.A3_PD, tuning={"kv.d_lookup": False, "kv.d_save": True})
        assert errs == []
        store = s.store_extra(plan, "decode")
        # 这条官方配置的镜像早于 v0.34.0rc1，键名按 L40 写成旧键名
        assert store.get("enable_lookup", store.get("consumer_is_to_load")) is False
        assert store.get("save_decode_cache", store.get("consumer_is_to_put")) is True
        _expect_hint(plan, "PARAM-HINT", "开启了写回池但关闭了读池")
        assert not [g for g in plan["gates"] if g["id"] == "PARAM-CONFLICT" and "L32" in g["rules"]]

    def test_pool_switches_are_not_auto_written_to_other_side(self):
        """第 5 类联动：三个池行为开关不自动改写对侧，只做成对校验。"""
        plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.d_save": {"d": True}})
        assert errs == []
        assert s.store_extra(plan, "decode").get("save_decode_cache") is True
        assert s.store_extra(plan, "prefill").get("save_decode_cache") is not True

    def test_x47_l34_async_scheduling_with_speculation_only_warns(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.graph_mode": "eager"})
        assert errs == []
        _expect_hint(plan, "PARAM-HINT", "异步调度与投机解码")

    def test_write_back_switch_writes_old_key_name_on_old_image(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.d_save": True}, image=s.OLD_IMAGE_A3)
        assert errs == []
        store = s.store_extra(plan, "decode")
        assert "consumer_is_to_put" in store and "save_decode_cache" not in store

    def test_x32_l43_level3_without_ssd_path_is_blocked(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"pool.level": 3})
        assert errs == []
        _expect_block(plan, "POOL-SSD-PATH", "没有填写：P 侧 SSD 路径、D 侧 SSD 路径")
        plan, errs = s.plan_for(s.GLM_A3, tuning={"pool.level": 3, "pool.ssd.path_p": "/data/ssd_p", "pool.ssd.path_d": "/data/ssd_d"})
        assert errs == []
        assert not [g for g in plan["gates"] if g["id"] == "POOL-SSD-PATH" and g["level"] == "BLOCK"]
        plan, errs = s.plan_for(s.GLM_A3, tuning={"pool.level": 3, "pool.ssd.path_p": "data/ssd_p", "pool.ssd.path_d": "/data/ssd_d"})
        assert errs == []
        _expect_hint(plan, "POOL-SSD-PATH", "data/ssd_p")

    def test_x33_l44_lease_ttl_change_asks_to_review_watermark(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"pool.kv_lease_ttl": 120000})
        assert errs == []
        assert plan["kv_backend"]["kv_lease_ttl"] == 120000
        _expect_hint(plan, "PARAM-HINT", "请同时复核水位与驱逐比例")


# ================================================================ 第 4 类：KV 精度与代次
class TestKvDtype:

    def test_x22_fp8_rejected_on_a2(self):
        _x22_a2_fp8()

    def test_x22_two_sides_different_only_warns(self):
        _x22_two_sides()

    def test_a2_accepts_bfloat16_and_int8(self):
        for value in ("bfloat16", "int8"):
            plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.kv_dtype": value})
            assert errs == []
            assert _flagval(plan, "single", "--kv-cache-dtype") == value

    def test_x45_l27_kv_dtype_change_asks_to_review_concurrency(self):
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.kv_dtype": "int8"})
        assert errs == []
        _expect_hint(plan, "PARAM-HINT", "请按新的 KV 占用复核并发数")

    def test_a5_accepts_fp8_hif8_mxfp8(self):
        for value in ("fp8", "hif8", "mxfp8"):
            plan, errs = s.plan_for("DeepSeek-V4.1-Flash/ascend_950dt_deepinfer", tuning={"engine.kv_dtype": value})
            assert errs == [] and _flagval(plan, "prefill", "--kv-cache-dtype") == value

    def test_indexer_dtype_tier_mismatch_only_warns(self):
        plan, errs = s.plan_for("GLM-5.2/ascend_a2_w8a8c8_pd", tuning={"engine.attn.indexer_kv_dtype": "fp8", "engine.kv_dtype": "int8"})
        assert errs == []
        _expect_hint(plan, "PARAM-HINT", "不属于同一档")

    def test_gqa_int8_rule_not_checked_without_model_facts(self):
        """第二段记录第 2 项：GQA 模型加 int8 的拦截需要模型事实表里的'是否 MLA'，目前为空。"""
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.kv_dtype": "int8"})
        assert errs == []
        assert not [g for g in plan["gates"] if "S2-13" in (g.get("rules") or [])]


# ================================================================ 第 5 类：拓扑乘积两层核对
class TestTopologyProduct:

    def test_x09_l09_engine_exceeds_nodes_times_npus_is_blocked(self):
        _x09()

    def test_x10_l09_partial_cards_only_warns(self):
        plan, errs = s.plan_for(s.QWEN_A2)
        assert errs == []
        _expect_hint(plan, "TOPO-SPARE", "P 侧每台有 6 个 NPU 未使用")
        _no_block(plan)

    def test_x11_l10_single_process_exceeds_npus_per_node_is_blocked(self):
        _x11()

    def test_uneven_split_across_nodes_is_blocked(self):
        """总卡数不超过，但不能按台数均分 → 拦截 LINK-TOPO-ENGINE。"""
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.pcp": {"p": 8}})
        assert errs == []
        assert "LINK-TOPO-ENGINE" not in {g["id"] for g in plan["gates"] if g["level"] == "BLOCK"}, "PCP 8 能在 2 台间均分，不应拦截"
        # 两台上的进程大小不同（界面上统一填写时做不出来，这里直接改一个实例来核对规则本身）
        uneven = copy.deepcopy(plan)
        second = s.side(uneven, "prefill")[1]
        second["argv"] = planner._set_flag(second["argv"], "--prefill-context-parallel-size", "4")
        uneven["gates"] = [g for g in uneven["gates"] if not g["id"].startswith(("LINK-TOPO", "TOPO-SPARE"))]
        planner._gates_topology_layers(uneven)
        _expect_block(uneven, "LINK-TOPO-ENGINE", "无法在 2 台之间均分")

    def test_exact_fit_has_no_topology_gate(self):
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.tp": 8})
        assert errs == []
        assert _flagval(plan, "single", "--tensor-parallel-size") == "8"
        assert not [g for g in plan["gates"] if g["id"].startswith("LINK-TOPO") or g["id"] == "TOPO-SPARE"]

    def test_topology_block_gates_carry_related_keys(self):
        plan, _ = s.plan_for(s.QWEN_A2, tuning={"engine.tp": 16})
        for gid in ("LINK-TOPO-PROC", "LINK-TOPO-ENGINE"):
            assert all(g.get("keys") for g in plan["gates"] if g["id"] == gid)

    def test_blocked_combination_has_no_topology_pass_note(self):
        plan, _ = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 16}})
        assert s.gate_msgs(plan, "TOPO-SPARE") == []


# ================================================================ 第 6 类：换镜像版本后的内层键
class TestImageVersion:

    def test_x29_l40_key_name_follows_engine_version(self):
        _x29(old=True)
        _x29(old=False)

    def test_x30_l41_old_image_mooncake_connector_is_blocked(self):
        """MX34：用户把镜像换成 v0.23.0 后，官方配置带来的连接器名 MooncakeConnectorV2 在该版本不存在
        → 拦截 PARAM-ABSENT（此前只提示 MATRIX-CONFLICT，可以生成带着该连接器的配置，键被引擎静默丢弃）。"""
        plan, errs = s.plan_for(s.GLM_A3, image=s.OLD_IMAGE_A3)
        assert errs == []
        got = [g for g in plan["gates"] if g["id"] == "PARAM-ABSENT"]
        assert got and all(g["level"] == "BLOCK" for g in got) and "MooncakeConnectorV2" in got[0]["msg"]
        assert not [g for g in plan["gates"] if g["id"] == "MATRIX-CONFLICT"]
        assert plan["leaf_liveness"]["counts"]["absent"] == 1

    def test_param_absent_blocks_when_key_is_not_from_recipe(self):
        """不是官方配置带来的键，在当前引擎版本不存在 → 拦截 PARAM-ABSENT。"""
        plan, errs = s.plan_for(s.GLM_A3, image=s.OLD_IMAGE_A3)
        assert errs == []
        plan["metadata"]["recipe_usage"]["kv"] = [k for k in plan["metadata"]["recipe_usage"]["kv"] if not k.startswith("MooncakeConnectorV2.")]
        plan["gates"] = [g for g in plan["gates"] if g["id"] != "MATRIX-CONFLICT"]
        planner._gates_leaf_versions(plan)
        _expect_block(plan, "PARAM-ABSENT", "MooncakeConnectorV2 在引擎版本 v0.23.0 不存在")

    def test_version_matrix_states_are_reported_as_hints(self):
        plan, errs = s.plan_for(s.GLM_A3, image=s.OLD_IMAGE_A3)
        assert errs == []
        assert plan["leaf_liveness"]["counts"]["unknown"] > 0
        _expect_hint(plan, "PARAM-UNKNOWN", "unknown")
        _expect_hint(plan, "PARAM-NOT-IN-MATRIX", "不在版本矩阵里")

    def test_sequence_14_newer_image_gets_image_newer_hint(self):
        plan, errs = s.plan_for(s.QWEN_A2, image=s.NEWER_IMAGE)
        assert errs == []
        assert any(g["id"] == "IMAGE-NEWER" for g in plan["gates"])

    def test_newer_image_is_checked_against_matrix_baseline(self):
        plan, errs = s.plan_for(s.QWEN_A2, image=s.NEWER_IMAGE)
        assert errs == []
        assert plan["model"]["engine_version"] == "v0.34.0rc1" and plan["model"]["inference_image"] == s.NEWER_IMAGE


# ================================================================ 第 7 类：逃生口 raw_args
class TestRawArgs:

    @pytest.mark.parametrize("flag", [f for f in planner._RAW_FORBIDDEN if f != "--kv-transfer-config"] + ["--kv-transfer-config"])
    def test_forbidden_flag_is_blocked_and_not_written(self, flag):
        plan0, _ = s.base_plan(s.A3_PD)
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "all", "op": "set", "flag": flag, "value": "9999"}])
        assert errs == []
        _expect_block(plan, "RAW-FORBIDDEN", flag)
        for a, b in zip(plan0["instances"], plan["instances"]):
            assert a["argv"] == b["argv"], f"{flag} 被拦截后不能写进启动命令"

    @pytest.mark.parametrize("name", list(planner._RAW_ENV_FORBIDDEN))
    def test_tool_assigned_env_is_blocked(self, name):
        plan0, _ = s.base_plan(s.A3_PD)
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "p", "op": "env", "flag": name, "value": "1.2.3.4"}])
        assert errs == []
        # 已在参数表登记的环境变量（如可见设备列表）按"已登记"拦截，其余按"工具分配"拦截
        blocked = {g["id"] for g in plan["gates"] if g["level"] == "BLOCK" and g["id"] in ("RAW-FORBIDDEN", "RAW-DUP")}
        assert blocked and all(name in g["msg"] for g in plan["gates"] if g["level"] == "BLOCK" and g["id"] in blocked)
        assert s.inst(plan, "prefill")["env"] == s.inst(plan0, "prefill")["env"]

    def test_x34_l50_port_is_forbidden(self):
        _x34()

    def test_x13_l13_load_balancing_switch_is_forbidden(self):
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "all", "op": "append", "flag": "--data-parallel-external-lb"}])
        assert errs == []
        _expect_block(plan, "RAW-FORBIDDEN", "--data-parallel-external-lb")
        assert "--data-parallel-external-lb" not in s.inst(plan, "prefill")["argv"]

    def test_x25_l51_registered_flag_is_blocked_as_duplicate(self):
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "d", "op": "append", "flag": "--enforce-eager"}])
        assert errs == []
        got = [g for g in plan["gates"] if g["id"] == "RAW-DUP"]
        assert got and got[0]["level"] == "BLOCK" and "engine.graph_mode" in got[0]["msg"]

    @pytest.mark.parametrize("flag", list(planner._RAW_TOPO))
    def test_x35_l52_parallelism_flags_must_use_topology_group(self, flag):
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "p", "op": "set", "flag": flag, "value": "2"}])
        assert errs == []
        _expect_block(plan, "RAW-TOPO", flag)

    def test_x36_l53_unregistered_flag_is_written_with_hint(self):
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "d", "op": "append", "flag": "--not-a-real-flag", "value": "1"}])
        assert errs == []
        _expect_hint(plan, "RAW-UNKNOWN", "未经本工具校验")
        assert s.inst(plan, "decode")["argv"][-2:] == ["--not-a-real-flag", "1"]
        assert "--not-a-real-flag" not in s.inst(plan, "prefill")["argv"]
        assert [d["flag"] for d in plan["diff"]["user-raw"]] == ["--not-a-real-flag"]

    def test_registered_flag_by_raw_args_is_blocked_as_duplicate(self):
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "d", "op": "set", "flag": "--max-num-seqs", "value": "7"}])
        assert errs == []
        _expect_block(plan, "RAW-DUP", "engine.max_seqs")
        assert _flagval(plan, "decode", "--max-num-seqs") == "32"

    def test_ops_set_append_remove_env_and_scope(self):
        plan0, _ = s.base_plan(s.A3_PD)
        plan, errs = s.plan_for(s.A3_PD, raw_args=[
            {"scope": "p", "op": "append", "flag": "--zz-a", "value": "1"},
            {"scope": "d", "op": "append", "flag": "--zz-b"},
            {"scope": "p", "op": "env", "flag": "VLLM_LOGGING_LEVEL", "value": "INFO"},
            {"scope": "d", "op": "remove", "flag": "--zz-c"},
            {"scope": "router", "op": "set", "flag": "--max-iterations", "value": "5"},
            {"scope": "all", "op": "set", "flag": "--zz-d", "value": "3"}])
        assert errs == []
        p, d = s.inst(plan, "prefill"), s.inst(plan, "decode")
        assert p["argv"][-4:] == ["--zz-a", "1", "--zz-d", "3"] and "--zz-b" not in p["argv"]
        assert d["argv"][-3:] == ["--zz-b", "--zz-d", "3"] and "--zz-a" not in d["argv"]
        assert p["env"]["VLLM_LOGGING_LEVEL"] == "INFO" and "VLLM_LOGGING_LEVEL" not in d["env"]
        assert plan["router"]["argv"][-2:] == ["--max-iterations", "5"]
        assert len(plan["diff"]["user-raw"]) == 7, "每条按作用范围逐个实例记录（all 作用范围记 P、D 各一次）"
        assert {(d["flag"], d["scope"]) for d in plan["diff"]["user-raw"]} == {("--zz-a", "p"), ("--zz-b", "d"), ("VLLM_LOGGING_LEVEL", "p"), ("--zz-c", "d"),
                                                                          ("--max-iterations", "router"), ("--zz-d", "all")}
        assert p["raw_args"][0]["flag"] == "--zz-a" and plan["metadata"]["resolved"]["instances.0.raw_args"]["source"] == "user-raw"

    def test_scope_without_instances_is_ignored(self):
        plan, errs = s.plan_for(s.QWEN_A2, raw_args=[{"scope": "d", "op": "append", "flag": "--zz", "value": "1"}])
        assert errs == []
        _expect_hint(plan, "RAW-SCOPE", "没有对应实例")


# ================================================================ 第 2 轮 3.1 节：28 条操作序列
def _seq03() -> None:
    plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2, "d": 4}})
    assert errs == [] and not any("L14" in (g.get("rules") or []) for g in plan["gates"])


def _seq04() -> None:
    plan, errs = s.plan_for("Qwen3.8-27B/pd_measured", tuning={"engine.dp": {"d": 2}})
    assert errs == []
    assert s.flag_int(s.inst(plan, "decode")["argv"], "--data-parallel-size-local") == 2
    assert s.auto_diff(plan, "engine.dp_local")


def _seq06() -> None:
    from kv_navigator.ui import server
    pv = server._tuning_preview(s.raw_for(s.GLM_A3))
    row = next(x for x in pv["params"] if x["key"] == "engine.dp_local")
    assert row["tier"] == "editable" and row["readonly_sides"] == ["d"] and row["value"]["d"] == 1
    pv = server._tuning_preview(s.raw_for(s.DSV4PRO_A2))
    row = next(x for x in pv["params"] if x["key"] == "engine.dp_local")
    assert row["tier"] == "readonly" and "外部负载均衡" in row["readonly_reason"] and row["value"] == {"p": 1, "d": 1}


def _seq12() -> None:
    plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "d", "op": "append", "flag": "--enforce-eager"}])
    assert errs == []
    _expect_block(plan, "RAW-DUP", "engine.graph_mode")


def _seq13() -> None:
    _x29(old=True)
    plan, errs = s.plan_for(s.GLM_A3, image=s.OLD_IMAGE_A3)
    assert errs == []
    assert any(g["id"] == "PARAM-ABSENT" and g["level"] == "BLOCK" and "MooncakeConnectorV2" in g["msg"]
               for g in plan["gates"])


def _seq14() -> None:
    plan, errs = s.plan_for(s.QWEN_A2, image=s.NEWER_IMAGE)
    assert errs == [] and plan["model"]["engine_version"] == "v0.34.0rc1"


def _seq15() -> None:
    plan, errs = s.plan_for("GLM5.3/ascend_950dt_w8a8c8_memcache_1m_dram", "mooncake")
    assert errs == []
    assert "POOL-BACKEND" not in {g["id"] for g in plan["gates"]}, "选 Mooncake 底座后命中的是另一条不带 HiSparse 的官方配置"


def _seq17() -> None:
    plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.kv_cache_bytes": 1})
    assert plan == {} and "不适用于当前代次 A3" in "；".join(errs)


def _seq19() -> None:
    plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "all", "op": "append", "flag": "--another-framework-flag"}])
    assert errs == []
    _expect_hint(plan, "RAW-UNKNOWN", "不在当前推理框架的版本矩阵中")


def _seq21() -> None:
    plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.pp": {"p": 1}})
    assert errs == []
    assert {i["env"]["VLLM_PP_LAYER_PARTITION"] for i in s.side(plan, "prefill")} == {"78"}


def _seq23() -> None:
    plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dp": {"p": 2}})
    assert errs == [] and plan["tuning_meta"]["dp_mode"] == {"p": "multi_port", "d": "multi_port"}


def _seq24() -> Dict[str, Any]:
    plan, errs = s.build(_port_dup_raw())
    assert errs == []
    _expect_block(plan, "PORT-DUP")
    return plan


def _seq26() -> None:
    from kv_navigator.ui import server
    vd = server._tuning_validate(dict(s.raw_for(s.A3_PD), tuning={"engine.tp": {"p": 16}}))
    assert vd["ok"] is False and vd["can_generate"] is False
    topo = [i for i in vd["issues"] if i["id"] in ("LINK-TOPO-PROC", "LINK-TOPO-ENGINE")]
    assert topo and all(i["layer"] == 2 and i["level"] == "BLOCK" for i in topo)


def _seq28() -> None:
    plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dcp": {"p": 2}})
    assert plan == {} and "不能按 P 侧填写" in "；".join(errs)
    plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.async_scheduling": False})
    assert errs == []
    _expect_hint(plan, "PARAM-IGNORED", "已忽略")


def _seq25() -> None:
    from kv_navigator.ui import server
    other = {"schema": "kv-navigator-tuning-profile/1", "param_meta_version": param_meta.PARAM_META_VERSION,
             "context": {"server_type": "A5", "model": "Kimi-K3.1-Pro", "pool_backend": "memcache", "engine": "vLLM"},
             "tuning": {"engine.attn.indexer_kv_dtype": "fp8", "engine.num_gpu_blocks": 4096, "engine.kv_cache_bytes": 1,
                        "engine.tp": {"p": 2}}}
    got = server._tuning_import({"profile": other, "input": s.raw_for(s.A3_PD)})
    assert got["ok"] is True
    # 索引精度只对 GLM、Kimi 出现；块数覆盖只对 Kimi；KV 显存字节只在 A2
    assert {x["key"] for x in got["rejected"]} == {"engine.attn.indexer_kv_dtype", "engine.num_gpu_blocks", "engine.kv_cache_bytes"}
    assert {x["reason"] for x in got["rejected"]} == {"只对模型族 glm,kimi 出现", "只对模型族 kimi 出现", "不适用于当前代次"}
    assert [d["key"] for d in got["diff"]] == ["engine.tp"]
    assert got["input"]["tuning"] == {"engine.tp": {"p": 2}}


SEQUENCES: Dict[str, List[Callable[[], Any]]] = {
    "01": [_x11], "02": [_x01], "03": [_seq03], "04": [_seq04], "05": [_x05],
    "06": [_seq06], "07": [_x12], "08": [_x18], "09": [_x19], "10": [_x26], "11": [_x27], "12": [_seq12], "13": [_seq13],
    "14": [_seq14], "15": [_seq15], "16": [_x22_a2_fp8], "17": [_seq17], "18": [_x34],
    "19": [_seq19], "20": [_x20], "21": [_seq21], "22": [_x37], "23": [_seq23], "24": [_seq24], "25": [_seq25],
    "26": [_seq26], "27": [_x24], "28": [_seq28],
}


class TestAdversarialSequences:
    """第 2 轮 3.1 节的 28 条操作序列，每条对应用例里的一个编号。"""

    @pytest.mark.parametrize("seq", sorted(SEQUENCES))
    def test_sequence(self, seq):
        for body in SEQUENCES[seq]:
            body()


class TestImportExportOnPlanner:

    def test_x38_l55_not_applicable_param_is_rejected_before_writing(self):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"engine.kv_cache_bytes": 1})
        assert plan == {} and "不适用于当前代次 A3" in "；".join(errs)


class TestRecordedGaps:
    """工作记录里登记的'没做'，用用例把现状固定下来，避免以后悄悄变化。"""

    def test_l15_kv_heads_divisibility_not_checked(self):
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.tp": 4})
        assert errs == [] and not any("L15" in (g.get("rules") or []) for g in plan["gates"])

    def test_layer_partition_rule_needs_recipe_partition(self):
        """N07：官方配置不带层切分时，改 PP 不需要模型层数（不会报 NO-MODEL-FACTS）。"""
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.pp": 2})
        assert errs == [] and not [g for g in plan["gates"] if g["id"] == "NO-MODEL-FACTS"]

    def test_x31_l42_hisparse_mooncake_not_reachable(self):
        _seq15()


class TestColocated:

    def test_colocated_scalar_tuning_reports_no_spurious_ignored_hint(self):
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.tp": 4})
        assert errs == []
        assert not [g for g in plan["gates"] if g["id"] == "PARAM-IGNORED"]

    def test_colocated_scalar_tuning_is_applied(self):
        plan, errs = s.plan_for(s.QWEN_A2, tuning={"engine.tp": 4})
        assert errs == []
        assert _flagval(plan, "single", "--tensor-parallel-size") == "4"
        assert s.user_diff(plan, "engine.tp")[0]["side"] == "p"
