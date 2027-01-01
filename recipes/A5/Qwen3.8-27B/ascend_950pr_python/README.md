# 950PR Python frontend

- preset id：`ascend_950pr_python`
- 模型：`Qwen/Qwen3.8-27B`
- 硬件 / 策略：`ascend_950pr` / `single_node_tp`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：单机
- 权重：https://modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`
- 站点原页：https://recipes.vllm.ai/Qwen/Qwen3.8-27B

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
- 配置行：`Configuration: hardware `ascend_950pr` (1× Ascend 950PR) · strategy `single_node_tp` (Tensor Parallel) · variant `ascend_w8a8c8_mxfp8` (W8A8C8 MXFP8 (950DT / 950PR)) · features `encoder_parallel` · pr`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

