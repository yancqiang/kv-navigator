# A2 W4A8 PD Separation (two-node 1P1D)

- preset id：`ascend_a2_w4a8_pd`
- 模型：`Qwen/Qwen3.8-Flash-Next`
- 硬件 / 策略：`ascend_910b` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP1×TP4×PP2（1 主机） / Decode DP4×TP2（1 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8
- 镜像：`quay.io/ascend/vllm-ascend:nightly-main`
- 站点原页：https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next

## 运行前必须 export

```bash
export DECODE_DP_RPC_PORT="<port>"    # DP RPC 端口（同机多实例/多进程时需错开）
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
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
- 配置行：`Configuration: hardware `ascend_910b` (8× Ascend 910B) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w4a8` (W4A8 (Ascend A2)) · features `spec_decoding` · PD router `ascend`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

