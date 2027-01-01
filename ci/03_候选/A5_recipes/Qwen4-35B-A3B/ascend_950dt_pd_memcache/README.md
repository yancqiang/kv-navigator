# 950DT W4A8C8 MXFP8 direct 1P1D (one host)

- preset id：`ascend_950dt_pd`
- 模型：`Qwen/Qwen4-35B-A3B`
- 硬件 / 策略：`ascend_950dt` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP1（1 主机） / Decode DP1（1 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp
- 镜像：`quay.io/ascend/vllm-ascend:nightly-main-a5`
- 站点原页：https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B

## 运行前必须 export

```bash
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
- 配置行：`Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 2 nodes total · variant `ascend_a5_w4a8c8_mxfp` (W4A8C8-MXFP (Ascend 950DT)) · featur`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 多实例：engine_id 依次为 ['2', '3']，同一实例内各主机的 `--nnodes/--node-rank` 已对齐。

