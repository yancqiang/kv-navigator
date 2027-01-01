# 950DT W8A8C8 MXFP8 PD (PP2 × PCP8)

- preset id：`ascend_950dt_w8a8c8_pd`
- 模型：`zai-org/GLM-5.3`
- 硬件 / 策略：`ascend_950dt` / `pd_cluster`
- 默认 point：`standard` — 135K on six hosts (2P1D)
- 拓扑：Prefill DP1×PP2×PCP8（4 主机） / Decode DP16（2 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/GLM-5.3-W8A8C8-mxfp8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`
- 站点原页：https://recipes.vllm.ai/zai-org/GLM-5.3

## 运行前必须 export

```bash
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
export DECODE_NODE_2="<ip>"    # Decode 2 号节点 IP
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
| `P0.sh` | Prefill | docker run |
| `P1.sh` | Prefill | docker run |
| `P2.sh` | Prefill | docker run |
| `P3.sh` | Prefill | docker run |
| `router.sh` | Router | docker run |
| `points/long_context/` | 备选 point（含独立 recipe.md） | — |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- prefill 主机数：✅
- decode 主机数：✅
- router.sh：✅
- 配置行：`Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 6 nodes total · variant `ascend_w8a8c8_mxfp8` (W8A8C8 MXFP8 (950DT)) · features `tool`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 该配置有 2 个 point：默认 `standard`，其余在 `points/`。
- 多实例：engine_id 依次为 ['0', '1', '3']，同一实例内各主机的 `--nnodes/--node-rank` 已对齐。

