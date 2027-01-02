# -*- coding: utf-8 -*-
"""服务端接口（kv_navigator/ui/server.py）的性能高级参数部分：预览命中、校验、导出、导入四个接口和共享脚本路由。

既直接调用模块里的函数，也在本机随机端口起一次服务（不打开浏览器）走 HTTP 核对状态码和鉴权。
用例来源：22 号第 3 轮 c 节、e 节 F01–F04、F07–F09、F12，第 2 轮第 6、25、26 条；第二段工作记录 6.2–6.4。
运行（在 仓库根目录）：python -m pytest kv_navigator/tests/test_tuning_server.py -q
"""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from kv_navigator import contract, param_meta, planner
from kv_navigator.selfcheck import _equivalent
from kv_navigator.tests import _perf_support as s
from kv_navigator.ui import server

TUNING_PATHS = ("/api/tuning/preview", "/api/tuning/validate", "/api/tuning/import", "/api/tuning/export")


@pytest.fixture(scope="module")
def http(tmp_path_factory):
    """本机随机端口起一次服务；KV_NAVIGATOR_NO_BROWSER=1，不打开浏览器。"""
    home = tmp_path_factory.mktemp("kv_navigator_home")
    os.environ["KV_NAVIGATOR_HOME"] = str(home)
    os.environ["KV_NAVIGATOR_NO_BROWSER"] = "1"
    state = server._State(home)
    httpd = server._SoloHTTPServer(("127.0.0.1", 0), server.make_handler(state))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", state
    finally:
        httpd.shutdown()
        httpd.server_close()


def call(base: str, path: str, token: Optional[str] = "", body: Optional[Dict[str, Any]] = None, raw_body: Optional[bytes] = None):
    url = base + path + ("&" if "?" in path else "?") + f"token={token}"
    data = raw_body if raw_body is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def jcall(base: str, path: str, token: str = "", body: Optional[Dict[str, Any]] = None) -> Tuple[int, Any]:
    code, _, data = call(base, path, token, body)
    return code, json.loads(data.decode("utf-8"))


def param(params: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    return next(p for p in params if p["key"] == key)


class TestTuningFunctions:
    """直接调用模块里的函数。"""

    def test_f04_no_recipe_only_tp_and_dp_editable(self):
        pv = server._tuning_preview(dict(s.raw_for(s.A3_PD), model="NoSuchModel-99"))
        assert pv["ok"] is True and pv["recipe"] is None
        editable = {p["key"] for p in pv["params"] if p["tier"] == "editable"}
        assert editable == {"engine.tp", "engine.dp"}
        readonly = [p for p in pv["params"] if p["tier"] == "readonly"]
        assert readonly and all(p["readonly_reason"] for p in readonly)
        assert {p["group"] for p in pv["params"] if p["tier"] == "readonly"} >= set("ABCD")

    def test_f03_default_open_groups_and_count(self):
        """第一段记录：A、B、C、D、K 五组默认展开；展开组里可改的输入框不超过 15 个。"""
        pv = server._tuning_preview(s.raw_for(s.GLM_A3))
        assert pv["recipe"]["recipe_id"] == s.GLM_A3
        opened = [g["id"] for g in pv["groups"] if g["open"]]
        assert opened == ["A", "B", "C", "D", "K"]
        n = len([p for p in pv["params"] if p["tier"] == "editable" and p["group"] in opened])
        assert n <= 15, f"默认展开的可改输入框有 {n} 个"

    def test_preview_param_rows_and_hidden(self):
        pv = server._tuning_preview(s.raw_for(s.A3_PD))
        assert {"recipe", "dp_mode", "params", "groups", "hidden", "issues"} <= set(pv)
        assert pv["recipe"] == {"recipe_id": s.A3_PD, "need_nodes": {"p": 1, "d": 1}, "engine_version": "v0.30.0",
                                "image": "quay.io/ascend/vllm-ascend:v0.30.0rc2-a3", "tied": None}
        row = param(pv["params"], "engine.tp")
        assert row == dict(row, key="engine.tp", group="E", visible=True, tier="editable", value={"p": 4, "d": 1},
                           recipe_value={"p": 4, "d": 1}, options=[1, 2, 4, 8, 16], pd="split", modified=False)
        assert all({"key", "label", "group", "visible", "tier", "value", "recipe_value", "options", "pd", "modified"} <= set(p) for p in pv["params"])
        hidden = {h["key"]: h["reason"] for h in pv["hidden"]}
        assert hidden and all(hidden.values()), "不出现的参数要给出原因"
        assert hidden["engine.eplb.policy"] == "命中的官方配置没有该参数"
        assert "engine.attn_backend" in hidden, "只对 DeepSeek 的 A5 出现的参数列为不适用"
        assert param(pv["params"], "engine.pcp")["pd"] == "p_only" and param(pv["params"], "engine.dcp")["pd"] == "d_only"
        assert not ({p["key"] for p in pv["params"]} & {h["key"] for h in pv["hidden"]})

    def test_preview_marks_modified_and_follows_tuning(self):
        pv = server._tuning_preview(dict(s.raw_for(s.A3_PD), tuning={"engine.max_seqs": {"p": 64}}))
        row = param(pv["params"], "engine.max_seqs")
        assert row["value"] == {"p": 64, "d": 32} and row["modified"] is True
        assert param(pv["params"], "engine.tp")["modified"] is False

    def test_sequence_06_dp_local_readonly_sides(self):
        """6.2：哪一侧是外部负载均衡，哪一侧的每节点 DP 只读。"""
        row = param(server._tuning_preview(s.raw_for(s.GLM_A3))["params"], "engine.dp_local")
        assert row["tier"] == "editable" and row["readonly_sides"] == ["d"] and row["value"] == {"p": None, "d": 1}
        row = param(server._tuning_preview(s.raw_for(s.DSV4PRO_A2))["params"], "engine.dp_local")
        assert row["tier"] == "readonly" and "外部负载均衡" in row["readonly_reason"] and row["readonly_sides"] == ["p", "d"]

    def test_validate_reports_layers_and_auto_applied(self):
        vd = server._tuning_validate(dict(s.raw_for(s.A3_PD), tuning={"engine.tp": {"p": 16}}))
        assert vd["ok"] is False and vd["can_generate"] is False
        issue = next(i for i in vd["issues"] if i["id"] == "LINK-TOPO-PROC")
        assert {"id", "layer", "level", "keys", "group", "rules", "msg"} <= set(issue)
        assert issue["layer"] == 2 and issue["level"] == "BLOCK" and issue["msg"].startswith("P 侧单个进程（P0）需要 64 个 NPU")
        assert any(i["id"] == "LINK-TOPO-ENGINE" and i["layer"] == 2 for i in vd["issues"])

    def test_validate_input_error_is_layer_1(self):
        vd = server._tuning_validate(dict(s.raw_for(s.QWEN_A2), tuning={"engine.kv_dtype": "fp8"}))
        assert vd["ok"] is False and vd["auto_applied"] == []
        assert vd["issues"][0]["layer"] == 1 and vd["issues"][0]["level"] == "BLOCK"

    def test_validate_clean_input_can_generate(self):
        vd = server._tuning_validate(s.raw_for(s.A3_PD))
        assert vd["ok"] is True and vd["can_generate"] is True and vd["auto_applied"] == []
        assert all(i["level"] == "RISK" for i in vd["issues"])

    def test_6_4_auto_applied_carries_side_instance_target(self):
        vd = server._tuning_validate(dict(s.raw_for(s.A3_PD), tuning={"engine.dp_local": {"d": 8}}))
        assert vd["ok"] is True
        rec = next(a for a in vd["auto_applied"] if a["key"] == "engine.dp")
        assert rec == {"key": "engine.dp", "side": "d", "instance": "D0", "target": "--data-parallel-size", "from": 16, "to": 8,
                       "reason": "每节点 DP 由 16 改为 8，DP 总数已按 1 台重算"}
        assert any(a["key"] == "router" and a["side"] == "d" for a in vd["auto_applied"])

    def test_f08_import_lists_difference_from_recipe(self):
        raw = s.raw_for(s.A3_PD)
        ex = server._tuning_export(dict(raw, tuning={"engine.max_seqs": {"p": 64, "d": 32}}))
        got = server._tuning_import({"profile": ex, "input": raw})
        assert got["ok"] is True
        assert got["diff"] == [{"key": "engine.max_seqs", "recipe_value": {"p": 32, "d": 32}, "value": {"p": 64, "d": 32}}]
        assert got["rejected"] == [] and got["warnings"] == []
        assert got["input"]["tuning"] == {"engine.max_seqs": {"p": 64, "d": 32}}

    def test_f09_rejects_files_not_exported_by_tool(self):
        got = server._tuning_import({"profile": {"foo": 1}, "input": s.raw_for(s.A3_PD)})
        assert got["ok"] is False and got["error"] == "不是本工具导出的调优配置" and got["input"] is None
        got = server._tuning_import({"input": s.raw_for(s.A3_PD)})
        assert got["ok"] is False

    def test_import_warns_on_other_param_table_version(self):
        ex = server._tuning_export(s.raw_for(s.A3_PD))
        ex["param_meta_version"] = "0.9.0"
        got = server._tuning_import({"profile": ex, "input": s.raw_for(s.A3_PD)})
        assert got["ok"] is True and got["warnings"] == ["配置文件由另一版参数表导出，请核对"]

    def test_x22_import_fp8_from_a5_is_rejected_at_import(self):
        """D4 修复：导入按当前场景的取值范围逐项核对，A5 导出的 fp8 导入 A2 时列为"已拒绝"，
        不再列进"与官方配置不同"（界面会把 fp8 显示成已选值，用户以为改成功了）。"""
        ex = server._tuning_export(dict(s.raw_for(s.DSV41_A5), tuning={"engine.kv_dtype": "fp8"}))
        assert ex["context"]["server_type"] == "A5"
        target = s.raw_for(s.QWEN_A2)
        got = server._tuning_import({"profile": ex, "input": target})
        assert got["rejected"] == [{"key": "engine.kv_dtype",
                                    "reason": "取值 'fp8' 不在当前场景的取值范围内：取值应为 bfloat16, int8, auto, fp8_e4m3, fp8_e5m2 之一"}]
        assert got["diff"] == [] and got["input"]["tuning"] == {}

    def test_export_format(self):
        ex = server._tuning_export(dict(s.raw_for(s.DSV41_A5), tuning={"engine.max_seqs": {"p": 64}},
                                        raw_args=[{"scope": "d", "op": "append", "flag": "--zz", "value": "1"}]))
        assert set(ex) == {"schema", "exported_at", "app_version", "param_meta_version", "context", "recipe_id", "tuning", "raw_args"}
        assert ex["schema"] == "kv-navigator-tuning-profile/1" and ex["param_meta_version"] == param_meta.PARAM_META_VERSION
        assert ex["context"] == {"engine": "vLLM", "server_type": "A5", "machine_model": "950DT", "cards_per_node": 8,
                                 "model": s.RECIPES[s.DSV41_A5].model, "deploy_mode": "pd", "pool_backend": "memcache",
                                 "image": s.RECIPES[s.DSV41_A5].image}
        assert ex["tuning"] == {"engine.max_seqs": {"p": 64}} and ex["raw_args"][0]["flag"] == "--zz"

    def test_f07_export_then_import_round_trip(self):
        raw = dict(s.raw_for(s.GLM_A3), tuning={"engine.pp": {"p": 1}, "pool.kv_lease_ttl": 120000},
                   raw_args=[{"scope": "p", "op": "env", "flag": "VLLM_LOGGING_LEVEL", "value": "INFO"}])
        before = server._tuning_export(raw)
        got = server._tuning_import({"profile": before, "input": {k: v for k, v in raw.items() if k not in ("tuning", "raw_args")}})
        after = server._tuning_export(got["input"])
        assert got["ok"] is True and got["rejected"] == []
        assert {k: v for k, v in after.items() if k != "exported_at"} == {k: v for k, v in before.items() if k != "exported_at"}

    def test_f01_three_pages_reference_shared_script(self):
        static = Path(server.__file__).with_name("static")
        for page in ("wizard.html", "smart.html", "workbench.html"):
            text = (static / page).read_text(encoding="utf-8")
            assert "tuning.js" in text, f"{page} 没有引用共享脚本"
        assert (static / "tuning.js").is_file()


class TestOverHttp:

    def test_meta_has_param_table(self, http):
        base, state = http
        code, meta = jcall(base, "/api/meta", state.token)
        assert code == 200
        assert meta["param_meta_version"] == meta["param_meta"]["param_meta_version"] == param_meta.PARAM_META_VERSION
        assert len(meta["param_meta"]["records"]) == 123
        assert meta["machine_models"] == ["950DT", "950PR"]
        assert meta["dp_modes"] == {"external_lb": "外部负载均衡", "multi_port": "多端口模式", "multi_node": "多机单引擎", "internal": "内部负载均衡"}
        assert meta["tuning_js"] == f"/static/tuning.js?v={param_meta.PARAM_META_VERSION}"

    def test_f12_shared_script_route_needs_no_token(self, http):
        base, _ = http
        code, headers, body = call(base, f"/static/tuning.js?v={param_meta.PARAM_META_VERSION}")
        assert code == 200 and headers["Content-Type"].startswith("application/javascript")
        # 共享脚本路由带版本号参数；no-store 防止开发/升级后浏览器继续用旧 JS
        assert headers.get_all("Cache-Control") == ["no-store"] and len(body) > 1000

    def test_shared_script_route_returns_404_when_file_missing(self, http, tmp_path, monkeypatch):
        base, _ = http
        monkeypatch.setattr(server, "STATIC", tmp_path)
        code, body = jcall(base, "/static/tuning.js")
        assert code == 404 and "不存在" in body["error"]

    @pytest.mark.parametrize("path,method", [("/api/meta", "GET")] + [(p, "POST") for p in TUNING_PATHS])
    def test_tuning_apis_require_token(self, http, path, method):
        base, state = http
        code, body = jcall(base, path, "", {} if method == "POST" else None)
        assert code == 403 and "token" in body["error"]
        code, body = jcall(base, path, "wrong-token", {} if method == "POST" else None)
        assert code == 403

    @pytest.mark.parametrize("rid", s.ALL_IDS)
    def test_f02_preview_hits_the_same_recipe(self, http, rid):
        base, state = http
        code, pv = jcall(base, "/api/tuning/preview", state.token, s.raw_for(rid))
        assert code == 200 and pv["ok"] is True and pv["recipe"], rid
        selected = pv["recipe"]["recipe_id"]
        assert selected == rid or _equivalent(selected, s.RECIPES[rid], list(s.RECIPES.values())), (rid, selected)
        rec = s.RECIPES[selected]
        want = {"p": len({i.node for i in rec.instances if i.role in ("prefill", "single")}),
                "d": len({i.node for i in rec.instances if i.role == "decode"})}
        assert pv["recipe"]["need_nodes"] == want, rid
        assert pv["recipe"]["engine_version"] and pv["recipe"]["image"]

    def test_preview_validate_import_export_over_http(self, http):
        base, state = http
        tok = state.token
        raw = s.raw_for(s.A3_PD)
        code, pv = jcall(base, "/api/tuning/preview", tok, dict(raw, tuning={"engine.tp": {"p": 2}}))
        assert code == 200 and param(pv["params"], "engine.tp")["value"] == {"p": 2, "d": 1}
        code, vd = jcall(base, "/api/tuning/validate", tok, dict(raw, tuning={"engine.tp": {"p": 16}}))
        assert code == 200 and vd["can_generate"] is False
        code, ex = jcall(base, "/api/tuning/export", tok, dict(raw, tuning={"engine.max_seqs": {"p": 64}}))
        assert code == 200 and ex["schema"] == "kv-navigator-tuning-profile/1"
        code, im = jcall(base, "/api/tuning/import", tok, {"profile": ex, "input": raw})
        assert code == 200 and im["ok"] is True and im["input"]["tuning"] == {"engine.max_seqs": {"p": 64}}
        code, im = jcall(base, "/api/tuning/import", tok, {"profile": {"foo": 1}, "input": raw})
        assert code == 200 and im["ok"] is False

    def test_bad_json_is_400(self, http):
        base, state = http
        code, _, body = call(base, "/api/tuning/validate", state.token, raw_body=b"{not json")
        assert code == 400 and json.loads(body.decode("utf-8"))["error"] == "JSON 解析失败"

    def test_sequence_26_plan_endpoint_keeps_working_with_tuning(self, http):
        base, state = http
        code, got = jcall(base, "/api/plan", state.token, dict(s.raw_for(s.A3_PD), tuning={"engine.tp": {"p": 2}}))
        assert code == 200 and got["ok"] is True
        gates = {g["id"] for g in got["plan"]["gates"]}
        assert {"LINK-DECL-SYNC", "TOPO-SPARE"} <= gates
        assert got["plan"]["metadata"]["topology_modified"] == ["p"]

    def test_x17_l18_bundle_withheld_when_final_check_blocks(self, http):
        base, state = http
        raw = s.raw_for(s.DSV4PRO_A2)
        raw["nodes"] = [{"host": "10.0.0.1"}, {"host": "10.0.0.2"}]
        raw["pd_nodes"] = {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}
        raw["disable_repair"] = True      # 对抗用例：看原始 PORT-DUP
        raw["disable_template"] = True    # 也不让模板路径换掉原始拓扑
        with state.lock:
            state.plan = s.build(raw)[0]
        code, body = jcall(base, "/api/bundle", state.token, {})
        assert code == 409 and body["ok"] is False and "未生成压缩包" in body["error"]
        assert any("R14" in m for m in body["static_gate"]["failures"])

    def test_bundle_download_for_clean_plan(self, http):
        base, state = http
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        with state.lock:
            state.plan = plan
        code, headers, data = call(base, "/api/bundle", state.token, {})
        assert code == 200 and data[:2] == b"PK" and "attachment" in headers["Content-Disposition"]
        with state.lock:
            state.plan = None
        code, body = jcall(base, "/api/bundle", state.token, {})
        assert code == 404
