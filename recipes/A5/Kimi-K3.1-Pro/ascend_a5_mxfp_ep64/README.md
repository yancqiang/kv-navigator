# MXFP PP4/PCP8 + DP64/EP64 (local TP8)

- preset id：`ascend_a5_mxfp_ep64`
- 模型：`moonshotai/Kimi-K3.1-Pro`
- 硬件 / 策略：`ascend_950dt` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP1×PP4×PCP8（4 主机） / Decode DP64（8 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`
- 站点原页：https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro

## 运行前必须 export

```bash
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
export DECODE_NODE_2="<ip>"    # Decode 2 号节点 IP
export DECODE_NODE_3="<ip>"    # Decode 3 号节点 IP
export DECODE_NODE_4="<ip>"    # Decode 4 号节点 IP
export DECODE_NODE_5="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export DECODE_NODE_6="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export DECODE_NODE_7="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export DECODE_NODE_8="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export PREFILL_NODE_1="<ip>"    # Prefill 1 号节点 IP
export PREFILL_NODE_2="<ip>"    # Prefill 2 号节点 IP
export PREFILL_NODE_3="<ip>"    # Prefill 3 号节点 IP
export PREFILL_NODE_4="<ip>"    # Prefill 4 号节点 IP
```

## 启动顺序

1. 起引擎（多机先起 head 或 P0），最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `D0.sh` | Decode | docker run |
| `D1.sh` | Decode | docker run |
| `D2.sh` | Decode | docker run |
| `D3.sh` | Decode | docker run |
| `D4.sh` | Decode | docker run |
| `D5.sh` | Decode | docker run |
| `D6.sh` | Decode | docker run |
| `D7.sh` | Decode | docker run |
| `P0.sh` | Prefill | docker run |
| `P1.sh` | Prefill | docker run |
| `P2.sh` | Prefill | docker run |
| `P3.sh` | Prefill | docker run |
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
- 配置行：`Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_mxfp` (MXFP (Ascend)) · features `tool_calling`, `reasoning`, `spec_d`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

