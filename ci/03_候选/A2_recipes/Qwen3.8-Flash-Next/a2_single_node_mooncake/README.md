# A2 single service, TP8 (W4A8)

- preset id：`a2_single_node`
- 模型：`Qwen/Qwen3.8-Flash-Next`
- 硬件 / 策略：`ascend_910b` / `single_node_tp`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：单机
- 权重：https://modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8
- 镜像：`quay.io/ascend/vllm-ascend:nightly-main`
- 站点原页：https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next

## 启动顺序

1. 起引擎（多机先起 head 或 P0），最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `single_node.sh` | 单机 | docker run |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_910b` (8× Ascend 910B) · strategy `single_node_tp` (Tensor Parallel) · variant `ascend_w4a8` (W4A8 (Ascend A2)) · features `tool_calling`, `reasoning`, `spec_decoding` `

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

