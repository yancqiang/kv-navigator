# -*- coding: utf-8 -*-
"""验收模块（kv_navigator.acceptance）：W0–W5 六段、判定器、守门量、golden case、验收脚本渲染。

- ``parsers``  解析 bench / AISBench / Prometheus / master / audit / npu-smi / meminfo，统一 dict
- ``sanity``   输入健全性检查 + 数据可信性三查
- ``judge``    判定矩阵（PASS/RISK/BLOCK）+ 守门量 ``guard``
- ``golden``   三套样例日志自测：``python -m kv_navigator.acceptance.golden``
- ``render``   生成 03_acceptance 验收脚本包（全部 ``.sh`` 过 ``bash -n``）

口径见 ``00_设计/03_总体设计.md`` §6；缺失数据一律 ``not_available``。

注意：
* 这里**不**把 ``judge.judge`` 以原名导出到包上——那会盖住子模块 ``kv_navigator.acceptance.judge``，
  让 ``import kv_navigator.acceptance.judge`` 拿到函数。调用方用 ``judge_run`` 或 ``from .judge import judge``。
* ``golden`` / ``render`` 不在包初始化时导入：``python -m kv_navigator.acceptance.golden`` 要求目标模块
  不能已被包导入，否则 Python 会告警并以另一份副本运行。
"""
from . import judge, parsers, sanity  # noqa: F401
from .judge import guard  # noqa: F401
from .parsers import NA  # noqa: F401

judge_run = judge.judge
load_case = parsers.load_case

__all__ = ["NA", "guard", "judge", "judge_run", "load_case", "parsers", "sanity"]
