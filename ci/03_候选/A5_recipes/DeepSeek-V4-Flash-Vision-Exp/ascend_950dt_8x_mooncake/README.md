# ascend_950dt_8x

- preset id：`ascend_950dt_8x`
- 模型：`deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`
- 硬件 / 策略：`ascend_950dt_8x` / `single_node_dep`
- 默认 point：`default` — 站点硬件默认配置（无 tuned preset）
- 拓扑：单机
- 权重：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp
- 镜像：`quay.io/ascend/vllm-ascend:v0.23.0-a5`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp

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

- preset 已生效（Key 行）：n/a
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_950dt_8x` (8× Ascend 950DT 8x) · strategy `single_node_dep` (Data + Expert Parallel) · variant `default` (FP8) · features `tool_calling`, `reasoning``

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 必须先起 companion：**vLLM Router**（Routes client requests across the DP ranks of the single engine process. --intra）

