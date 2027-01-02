# -*- coding: utf-8 -*-
"""脚本生成后的语义核对（kv_navigator/render/static_gate.py 的 semantic 部分，R01–R22）的集成测试。

每个用例真实渲染三件套（部署脚本、环境检查、验收脚本）后核对；需要制造问题时直接改落盘的脚本。
用例来源：22 号第 2.5 节第 4 层、e 节 X17，第 2 轮第 24 条；第二段工作记录第 2、3 节。
运行（在 仓库根目录）：python -m pytest kv_navigator/render/tests/test_perf_static_gate.py -q
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from kv_navigator import planner
from kv_navigator.acceptance.render import render_accept_bundle
from kv_navigator.cli import _accept_ctx, _accept_workload
from kv_navigator.environment_check.render import render_envcheck_bundle
from kv_navigator.environment_check.spec import EnvCheckSpec
from kv_navigator.render import static_gate
from kv_navigator.render.deploy import render_deploy_bundle
from kv_navigator.tests import _perf_support as s

SYNTAX_CHECKS = ["bash_n", "json_parse", "yaml_parse", "encoding", "no_dollar_brace", "manifest_files"]
BLOCKED = ("R01", "R02", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R11", "R12", "R13", "R14", "R15", "R16", "R17",
           "R18", "R19", "R20", "R21", "R22", "RAW-SCRIPT")


def render(plan: Dict[str, Any], tmp_path: Path, tamper: Optional[Callable[[Path], None]] = None) -> Dict[str, Any]:
    """在临时目录里真实渲染三件套，再跑脚本生成后的核对。"""
    render_deploy_bundle(plan, tmp_path)
    render_envcheck_bundle(EnvCheckSpec.from_plan(plan), tmp_path)
    render_accept_bundle(_accept_ctx(plan), tmp_path)
    if tamper:
        tamper(tmp_path)
    return static_gate.run(tmp_path, plan)


def blocked(report: Dict[str, Any]) -> List[str]:
    return sorted(k for k, v in report["semantic"]["items"].items() if v["level"] == "BLOCK")


def rewrite(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{path.name} 里找不到 {old!r}"
    path.write_text(text.replace(old, new, count), encoding="utf-8", newline="\n")


def script(root: Path, pattern: str) -> Path:
    hits = sorted(root.glob(pattern))
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


class TestSemanticGate:

    def test_syntax_and_semantic_results_are_separate(self, tmp_path):
        """第二段记录第 1 项：6 项语法检查仍在 checks 里，语义结果放在 semantic 下。"""
        plan, errs = s.base_plan(s.A3_PD)
        assert errs == []
        report = render(plan, tmp_path)
        assert list(report["checks"]) == SYNTAX_CHECKS
        assert all(c["ok"] for c in report["checks"].values())
        assert report["ok"] is True and report["failures"] == []
        assert set(report["semantic"]) == {"ok", "items", "warnings"} and report["semantic"]["ok"] is True
        assert blocked(report) == []
        assert "R14" in report["semantic"]["items"] and "R22" in report["semantic"]["items"]

    def test_r22_every_script_equals_plan(self, tmp_path):
        plan, _ = s.base_plan(s.A3_PD)
        report = render(plan, tmp_path)
        live = [i for i in plan["instances"] if i["role"] != "capacity-only"]
        assert report["semantic"]["items"]["R22"]["detail"] == f"{len(live)}/{len(live)} 个实例的启动脚本与 plan.json 逐项相等"

    def test_r22_reads_plan_json_from_bundle(self, tmp_path):
        """不给方案对象时，核对读取随包落盘的 plan.json。"""
        plan, _ = s.base_plan(s.A3_PD)
        with_plan = render(plan, tmp_path)
        assert static_gate.run(tmp_path)["semantic"]["items"]["R22"]["ok"] is True
        assert with_plan["semantic"]["items"]["R22"]["ok"] is True

    def test_r22_detects_tampered_command(self, tmp_path):
        plan, _ = s.base_plan(s.A3_PD)
        report = render(plan, tmp_path, lambda root: rewrite(script(root / "02_deploy", "02_*.sh"), "--tensor-parallel-size 4", "--tensor-parallel-size 2"))
        assert blocked(report) == ["R22"] and report["ok"] is False
        assert any(m.startswith("semantic/R22") for m in report["failures"])

    def test_r22_detects_missing_script(self, tmp_path):
        plan, _ = s.base_plan(s.A3_PD)
        report = render(plan, tmp_path, lambda root: script(root / "02_deploy", "02_*.sh").unlink())
        assert blocked(report) == ["R22"] and any("没有找到" in m for m in report["semantic"]["items"]["R22"]["failures"])

    def test_x17_l18_r01_declaration_must_match_actual_parallelism(self, tmp_path):
        """改 TP 后连接器声明同步，R01、R02 通过；把脚本里的声明改回旧值则拦截。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        clean = render(plan, tmp_path)
        assert clean["ok"] is True and "R01" not in clean["semantic"]["items"] and "R02" not in clean["semantic"]["items"]

        def stale(root: Path) -> None:
            path = script(root / "02_deploy", "02_*.sh")
            rewrite(path, '"prefill":{"dp_size":4,"tp_size":2', '"prefill":{"dp_size":4,"tp_size":4')

        report = render(plan, tmp_path, stale)
        assert "R01" in blocked(report) and any("拓扑声明与实际并行度不一致" in m for m in report["semantic"]["items"]["R01"]["failures"])

    def test_r02_two_sides_must_declare_the_same(self, tmp_path):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        report = render(plan, tmp_path, lambda root: rewrite(script(root / "02_deploy", "03_*.sh"), '"prefill":{"dp_size":4,"tp_size":2', '"prefill":{"dp_size":4,"tp_size":8'))
        assert {"R02", "R22"} <= set(blocked(report)), "两侧脚本里的 prefill 段不相等"
        assert any("prefill 段不相等" in m for m in report["semantic"]["items"]["R02"]["failures"])

    def test_r04_role_tampered(self, tmp_path):
        plan, _ = s.base_plan(s.A3_PD)
        report = render(plan, tmp_path, lambda root: rewrite(script(root / "02_deploy", "02_*.sh"), '"kv_role":"kv_producer"', '"kv_role":"kv_consumer"'))
        assert "R04" in blocked(report) and any("P 侧须为 kv_producer" in m for m in report["semantic"]["items"]["R04"]["failures"])

    def test_r08_engine_id_in_sub_connector(self, tmp_path):
        plan, _ = s.base_plan(s.A3_PD)
        report = render(plan, tmp_path, lambda root: rewrite(
            script(root / "02_deploy", "02_*.sh"), '"kv_connector":"MooncakeHybridConnector","kv_role"', '"kv_connector":"MooncakeHybridConnector","engine_id":"9","kv_role"'))
        assert "R08" in blocked(report) and any("只能写在外层" in m for m in report["semantic"]["items"]["R08"]["failures"])

    def test_r10_write_back_with_layerwise(self, tmp_path):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.d_save": True, "kv.layerwise": True})
        assert errs == []
        report = render(plan, tmp_path)
        assert "R10" in blocked(report) and any("写回池" in m and "按层传输" in m for m in report["semantic"]["items"]["R10"]["failures"])

    def test_r10_write_back_without_lookup_only_warns(self, tmp_path):
        # 已池化配置（GLM_A3）的 store 连接器以官方为准（24 号第 6 项 b）：
        # 官方没写 enable_lookup，读池警告失去依据；换未池化配置核对警告本身
        plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.d_save": True})
        assert errs == []
        report = render(plan, tmp_path)
        assert "R10" not in report["semantic"]["items"]
        plan, errs = s.plan_for(s.A3_PD, tuning={"kv.d_save": True})
        assert errs == []
        report = render(plan, tmp_path)
        assert report["semantic"]["items"]["R10"]["ok"] is True
        assert any("读池关闭" in w for w in report["semantic"]["warnings"])

    def test_r11_enforce_eager_with_cudagraph_mode(self, tmp_path):
        plan, errs = s.plan_for(s.GLM_A3, tuning={"kv.layerwise": False, "kv.p2p_layerwise": False, "engine.graph_mode": "full_decode_only"})
        assert errs == []

        def eager(root: Path) -> None:
            path = sorted((root / "02_deploy").glob("03_*.sh"))[0]      # 这条官方配置有 16 个 D 实例，改第一个
            text = path.read_text(encoding="utf-8")
            new = re.sub(r"\nexec vllm\b", "\nexec vllm --enforce-eager", text, count=1)
            assert new != text, "没有改到启动命令"
            path.write_text(new, encoding="utf-8", newline="\n")

        report = render(plan, tmp_path, eager)
        assert "R11" in blocked(report) and any("同时设置了 --enforce-eager 和 cudagraph_mode" in m for m in report["semantic"]["items"]["R11"]["failures"])

    def test_r12_router_entries_follow_dp_local(self, tmp_path):
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.dp_local": {"d": 4}})
        assert errs == []
        report = render(plan, tmp_path)
        assert "R12" not in report["semantic"]["items"] or report["semantic"]["items"]["R12"]["ok"] is True

    def test_r12_missing_entry_blocks_after_topology_change(self, tmp_path):
        """第二段记录第 3 项：改过并行度后 router 缺条目拦截；没改过只提示。"""
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        def drop(root: Path) -> None:
            path = script(root / "02_deploy", "04_proxy.sh")
            text = path.read_text(encoding="utf-8")
            new = text.replace("  8003 \\\n  8004 \\\n", "  8003 \\\n", 1).replace('"$PREFILL_NODE_1" \\\n  ', "", 1)
            assert new.count("8004") < text.count("8004") and new != text, "没有删到 router 的实例条目"
            path.write_text(new, encoding="utf-8", newline="\n")

        report = render(plan, tmp_path, drop)
        assert "R12" in blocked(report) and any("缺少实例的端点" in m for m in report["semantic"]["items"]["R12"]["failures"])
        plan0, _ = s.base_plan(s.A3_PD)
        # 路由现在按实际实例补齐（多端口 DP）；未改动的生成物 R12 通过，删条目后必须拦截
        report_base = render(plan0, tmp_path)
        assert "R12" not in blocked(report_base)
        report0 = render(plan0, tmp_path, drop)
        assert "R12" in blocked(report0)

    def test_sequence_24_r14_same_port_twice_on_one_host(self, tmp_path):
        raw = s.raw_for(s.DSV4PRO_A2)
        raw["nodes"] = [{"host": "10.0.0.1"}, {"host": "10.0.0.2"}]
        raw["pd_nodes"] = {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}
        raw["disable_repair"] = True      # 对抗用例：看原始 PORT-DUP
        raw["disable_template"] = True    # 也不让模板路径换掉原始拓扑
        plan, errs = s.build(raw)
        assert errs == []
        assert any(g["id"] == "PORT-DUP" and g["level"] == "BLOCK" for g in plan["gates"]), "生成时就应拦截"
        report = render(plan, tmp_path)
        assert "R14" in blocked(report) and any("被 4 个不同对象占用" in m for m in report["semantic"]["items"]["R14"]["failures"])
        assert report["ok"] is False

    def test_r18_non_integer_declaration(self, tmp_path):
        plan, _ = s.base_plan(s.A3_PD)
        report = render(plan, tmp_path, lambda root: rewrite(script(root / "02_deploy", "02_*.sh"), '"tp_size":4', '"tp_size":"4"'))
        assert "R18" in blocked(report)

    def test_raw_script_checks_escape_hatch_env(self, tmp_path):
        """逃生口写入的环境变量必须出现在脚本里（RAW-SCRIPT）。"""
        plan, errs = s.plan_for(s.A3_PD, raw_args=[{"scope": "p", "op": "env", "flag": "VLLM_LOGGING_LEVEL", "value": "INFO"}])
        assert errs == []
        clean = render(plan, tmp_path)
        assert clean["ok"] is True and "RAW-SCRIPT" not in clean["semantic"]["items"]

        def drop_export(root: Path) -> None:
            path = script(root / "02_deploy", "02_*.sh")
            text = path.read_text(encoding="utf-8")
            new = re.sub(r"^export VLLM_LOGGING_LEVEL=.*\n", "", text, count=1, flags=re.M)
            assert new != text, "没有找到逃生口写入的环境变量"
            path.write_text(new, encoding="utf-8", newline="\n")

        report = render(plan, tmp_path, drop_export)
        assert "RAW-SCRIPT" in blocked(report) and any("VLLM_LOGGING_LEVEL" in m for m in report["semantic"]["items"]["RAW-SCRIPT"]["failures"])

    def test_old_image_only_produces_hints(self, tmp_path):
        """第二段记录：旧镜像下官方配置自带的连接器名、内层键在版本矩阵里不存在，只提示。"""
        plan, errs = s.plan_for(s.GLM_A3, image=s.OLD_IMAGE_A3)
        assert errs == []
        report = render(plan, tmp_path)
        assert report["ok"] is True and blocked(report) == []
        r06 = report["semantic"]["items"]["R06"]["failures"] + report["semantic"]["items"]["R07"]["failures"]
        assert any("MooncakeConnectorV2" in m and "未注册" in m for m in r06)

    def test_pool_params_reach_master_script_and_vars(self, tmp_path):
        plan, errs = s.plan_for(s.GLM_A3, "mooncake", tuning={"pool.eviction_high_watermark": 70, "pool.eviction_ratio": 25,
                                                               "pool.local_buffer_bytes": 2 * 1073741824}, level=3,
                                ssd={"path_p": "/data/ssd_p", "path_d": "/data/ssd_d", "disks_per_server": 2})
        assert errs == []
        render_deploy_bundle(plan, tmp_path)
        master = "\n".join(p.read_text(encoding="utf-8") for p in sorted(tmp_path.rglob("01_master*.sh")))
        assert "--eviction_high_watermark_ratio=0.7" in master and "--eviction_ratio=0.25" in master
        vars_sh = next(tmp_path.rglob("00_vars.sh")).read_text(encoding="utf-8")
        assert re.search(r'LOCAL_BUFFER="2GB"', vars_sh)

    def test_acceptance_length_follows_max_len(self, tmp_path):
        """R19：改小最大长度后，验收脚本的请求长度不超过两侧最大长度中较小的一个。"""
        plan, errs = s.plan_for(s.DSV41_A5, tuning={"engine.max_len": 130000})
        assert errs == []
        report = render(plan, tmp_path)
        assert report["ok"] is True and "R19" not in report["semantic"]["items"]
        env = next(tmp_path.rglob("00_accept_env.sh")).read_text(encoding="utf-8")
        vals = {k: int(v) for k, v in re.findall(r"^export (PREFIX_LEN|SUFFIX_LEN|OUTPUT_LEN)=(\d+)$", env, re.M)}
        assert 0 < sum(vals.values()) <= 130000

    def test_missing_directory(self, tmp_path):
        report = static_gate.run(tmp_path / "nope")
        assert report["ok"] is False and report["checks"]["exists"]["ok"] is False
        assert report["semantic"]["skipped"] == "目录不存在"

    def test_semantic_skips_without_plan_file(self, tmp_path):
        assert static_gate.semantic(tmp_path, None, tmp_path)["skipped"].startswith("没有找到")


class TestBundleRefusesBlockedPlan:
    """L18：终检不通过时不输出压缩包。"""

    def test_sequence_24_bundle_is_withheld(self, tmp_path):
        from kv_navigator.ui import server
        raw = s.raw_for(s.DSV4PRO_A2)
        raw["nodes"] = [{"host": "10.0.0.1"}, {"host": "10.0.0.2"}]
        raw["pd_nodes"] = {"p": ["10.0.0.1"], "d": ["10.0.0.2"]}
        raw["disable_repair"] = True      # 对抗用例：看原始 PORT-DUP
        raw["disable_template"] = True    # 也不让模板路径换掉原始拓扑
        plan, errs = s.build(raw)
        assert errs == []
        data, manifest = server._bundle_zip(plan, tmp_path)
        assert data is None and manifest["static_gate"]["ok"] is False
        assert any("R14" in m for m in manifest["static_gate"]["failures"])

    def test_clean_plan_still_zips(self, tmp_path):
        from kv_navigator.ui import server
        plan, errs = s.plan_for(s.A3_PD, tuning={"engine.tp": {"p": 2}})
        assert errs == []
        data, manifest = server._bundle_zip(plan, tmp_path)
        assert isinstance(data, bytes) and data[:2] == b"PK" and manifest["static_gate"]["ok"] is True
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
        assert "manifest.json" in names and any(n.endswith("04_proxy.sh") for n in names)
        assert not [n for n in names if "__pycache__" in n]
