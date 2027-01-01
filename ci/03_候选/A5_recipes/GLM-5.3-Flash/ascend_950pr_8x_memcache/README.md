# ascend_950pr_8x

- preset id：`ascend_950pr_8x`
- 模型：`zai-org/GLM-5.3-Flash`
- 硬件 / 策略：`ascend_950pr_8x` / `single_node_tp`
- 默认 point：`default` — 站点硬件默认配置（无 tuned preset）
- 拓扑：单机
- 权重：https://huggingface.co/zai-org/GLM-5.3-Flash
- 镜像：`quay.io/ascend/vllm-ascend:nightly-main-a5`
- 站点原页：https://recipes.vllm.ai/zai-org/GLM-5.3-Flash

## 启动顺序

1. 起引擎（多机先起 head 或 P0），最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `single_node.sh` | 单机 | docker run |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：n/a
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_950pr_8x` (8× Ascend 950PR 8x) · strategy `single_node_tp` (Tensor Parallel) · variant `default` (FP8) · features `tool_calling`, `reasoning` · frontend `rust``

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

