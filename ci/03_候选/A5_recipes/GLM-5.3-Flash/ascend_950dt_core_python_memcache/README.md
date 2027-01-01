# 950DT core checkpoints (Python)

- preset id：`ascend_950dt_core_python`
- 模型：`zai-org/GLM-5.3-Flash`
- 硬件 / 策略：`ascend_950dt` / `single_node_tep`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：单机
- 权重：https://huggingface.co/zai-org/GLM-5.3-Flash
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`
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

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `single_node_tep` (Tensor + Expert Parallel) · variant `default` (FP8) · features `tool_calling`, `reasoning` · preset `ascend_950dt`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

