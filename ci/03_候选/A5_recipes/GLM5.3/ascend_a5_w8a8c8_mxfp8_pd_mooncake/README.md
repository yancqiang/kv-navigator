# 950DT W8A8C8 MXFP8 PD (legacy DP2 × PCP8)

- preset id：`ascend_a5_w8a8c8_mxfp8_pd`
- 模型：`zai-org/GLM-5.3`
- 硬件 / 策略：`ascend_950dt` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP2×PCP8（2 主机） / Decode DP16（2 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/GLM-5.3-W8A8C8-mxfp8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`
- 站点原页：https://recipes.vllm.ai/zai-org/GLM-5.3

## 运行前必须 export

```bash
export DECODE_DP_RPC_PORT="<port>"    # DP RPC 端口（同机多实例/多进程时需错开）
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
export DECODE_NODE_2="<ip>"    # Decode 2 号节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export PREFILL_DP_RPC_PORT="<port>"    # DP RPC 端口（同机多实例/多进程时需错开）
export PREFILL_NODE_1="<ip>"    # Prefill 1 号节点 IP
export PREFILL_NODE_2="<ip>"    # Prefill 2 号节点 IP
```

## 启动顺序

1. 起引擎（多机先起 head 或 P0），最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `D0.sh` | Decode | docker run |
| `D1.sh` | Decode | docker run |
| `P0.sh` | Prefill | docker run |
| `P1.sh` | Prefill | docker run |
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
- 配置行：`Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8c8_mxfp8` (W8A8C8 MXFP8 (950DT)) · features `tool_calling`, `reas`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

