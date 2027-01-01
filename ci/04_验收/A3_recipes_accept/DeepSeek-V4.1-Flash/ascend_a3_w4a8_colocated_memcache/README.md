# DP4 × TP4

- preset id：`ascend_a3_w4a8_colocated`
- 模型：`deepseek-ai/DeepSeek-V4.1-Flash`
- 硬件 / 策略：`ascend_910c` / `single_node_dep`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：单机
- 权重：https://modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash

## 启动顺序

1. `steps/` 下的准备步骤（建容器 / 写 pool 配置 / 查端点）按编号顺序执行
2. 再起引擎，最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `single_node.sh` | 单机 | docker run |
| `steps/01_vllm-router-start-after-vllm.native.sh` | 前置步骤 | — |
| `steps/02_vllm-router-start-after-vllm.docker.sh` | 前置步骤 | — |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `single_node_dep` (Data + Expert Parallel) · variant `ascend_w4a8` (W4A8 (Ascend)) · features `tool_calling`, `reasoning`, `spec_deco`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 必须先起 companion：**vLLM Router**（Routes client requests across the DP ranks of the single engine process. --intra）

