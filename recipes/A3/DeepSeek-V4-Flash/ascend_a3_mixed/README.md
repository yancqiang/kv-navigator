# A3 W8A8 MTP (single node)

- preset id：`ascend_a3_mixed`
- 模型：`deepseek-ai/DeepSeek-V4-Flash`
- 硬件 / 策略：`ascend_910c` / `single_node_tep`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：单机
- 权重：https://modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp
- 镜像：`quay.io/ascend/vllm-ascend:v0.30.0rc2-a3`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Flash

## 运行前必须 export

```bash
export LD_PRELOAD=""    # 可选：需预加载的 .so，无则留空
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
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `single_node_tep` (Tensor + Expert Parallel) · variant `ascend_w8a8` (W8A8 (Ascend A3)) · features `tool_calling`, `reasoning`, `spec`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

