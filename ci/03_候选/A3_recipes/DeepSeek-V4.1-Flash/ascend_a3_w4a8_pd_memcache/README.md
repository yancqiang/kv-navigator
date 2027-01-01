# 1P1D(DP4/PCP4 or DP16/PCP1 + DP16/TP1)

- preset id：`ascend_a3_w4a8_pd`
- 模型：`deepseek-ai/DeepSeek-V4.1-Flash`
- 硬件 / 策略：`ascend_910c` / `pd_cluster`
- 默认 point：`pcp4` — DP4/PCP4 Prefill
- 拓扑：Prefill DP4×PCP4（1 主机） / Decode DP16（1 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash

## 运行前必须 export

```bash
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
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
| `points/dp16/` | 备选 point（含独立 recipe.md） | — |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- prefill 主机数：✅
- decode 主机数：✅
- router.sh：✅
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w4a8` (W4A8 (Ascend)) · features `tool_calling`, `reasoning`, `spec_de`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 该配置有 2 个 point：默认 `pcp4`，其余在 `points/`。

