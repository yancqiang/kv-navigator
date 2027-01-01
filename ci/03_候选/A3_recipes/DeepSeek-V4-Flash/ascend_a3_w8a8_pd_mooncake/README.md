# A3 W8A8 1P1D

- preset id：`ascend_a3_w8a8_pd`
- 模型：`deepseek-ai/DeepSeek-V4-Flash`
- 硬件 / 策略：`ascend_910c` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP4×TP4（1 主机） / Decode DP16（1 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp
- 镜像：`quay.io/ascend/vllm-ascend:v0.30.0rc2-a3`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Flash

## 运行前必须 export

```bash
export DECODE_DP_RPC_PORT="<port>"    # DP RPC 端口（同机多实例/多进程时需错开）
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export LD_PRELOAD=""    # 可选：需预加载的 .so，无则留空
export PREFILL_DP_RPC_PORT="<port>"    # DP RPC 端口（同机多实例/多进程时需错开）
export PREFILL_NODE_1="<ip>"    # Prefill 1 号节点 IP
```

## 启动顺序

1. 起引擎（多机先起 head 或 P0），最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `D0.sh` | Decode | docker run |
| `P0.sh` | Prefill | docker run |
| `router.sh` | Router | docker run |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- prefill 主机数：✅
- decode 主机数：✅
- router.sh：✅
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8` (W8A8 (Ascend A3)) · features `tool_calling`, `reasoning`, `spec`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

