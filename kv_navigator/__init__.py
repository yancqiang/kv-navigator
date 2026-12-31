# -*- coding: utf-8 -*-
"""KV Navigator 1.0 内核包（kv_navigator）。

模块分工：
- contract          输入/plan 契约与校验
- knowledge_base    三库一表 + 参数×版本矩阵 加载
- planner           输入 → 匹配 → 合并 → 推导 → 参数存活检查 → 门禁 → plan
- render            plan → 三件套（02 部署）
- environment_check 01 环境检查（vendor kvpool_envcheck + 自补）
- acceptance        03 验收（W0–W5、判定器、golden case）
- cli               命令行
"""

__version__ = "1.0.0"
