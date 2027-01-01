# ascend_910c

- preset id：`ascend_910c`
- 模型：`deepseek-ai/DeepSeek-V4-Pro`
- 硬件 / 策略：`ascend_910c` / `multi_node_tp_dp`
- 默认 point：`default` — 站点硬件默认配置（无 tuned preset）
- 拓扑：head + 1 worker
- 权重：https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813
- 镜像：`quay.io/ascend/vllm-ascend:v0.23.0.post1-a3`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro

## 运行前必须 export

```bash
export HEAD_IP="<ip>"    # 多机 TP 的首节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
```

## 启动顺序

1. 起引擎（多机先起 head 或 P0），最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `node0.sh` | 多机节点 | docker run |
| `node1.sh` | 多机节点 | docker run |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：n/a
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `multi_node_tp_dp` (Multi-Node TP + Data Parallel) · 2 nodes · variant `default` (FP8 (0813)) · features `tool_calling`, `reasoning`,`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

