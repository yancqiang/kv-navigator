# A3 single service (W4A8C8, TP2)

- preset id：`a3_single_node`
- 模型：`Qwen/Qwen4-35B-A3B`
- 硬件 / 策略：`ascend_910c` / `single_node_tp`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：单机
- 权重：https://modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8c8
- 镜像：`quay.io/ascend/vllm-ascend:nightly-main-a3`
- 站点原页：https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B

## 运行前必须 export

```bash
export LOCAL_SERVICE_IP="<fill>"    # 站点脚本使用，含义见 recipe.md 的 Endpoints/前置说明
export SERVICE_NIC="<fill>"    # 站点脚本使用，含义见 recipe.md 的 Endpoints/前置说明
```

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
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `single_node_tp` (Tensor Parallel) · variant `ascend_w4a8c8` (W4A8C8 (Ascend 910C)) · features `tool_calling`, `reasoning`, `spec_dec`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

