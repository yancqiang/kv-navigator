# 1P1D(DP8/TP1 + DP8/TP1)

- preset id：`ascend_a5_pd`
- 模型：`deepseek-ai/DeepSeek-V4.1-Flash`
- 硬件 / 策略：`ascend_950dt` / `pd_cluster`
- 默认 point：`direct` — DP8 Prefill and DP8 Decode
- 拓扑：Prefill DP8（1 主机） / Decode DP8（1 主机）
- 权重：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`
- 站点原页：https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash

## 运行前必须 export

```bash
export DECODE_NODE_1="<ip>"    # Decode 1 号节点 IP
export DECODE_NODE_2="<ip>"    # Decode 2 号节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export LOCAL_IP="<fill>"    # 站点脚本使用，含义见 recipe.md 的 Endpoints/前置说明
export NODE_IP="<ip>"    # 当前节点本机 IP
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
| `points/pcp8/` | 备选 point（含独立 recipe.md） | — |
| `points/wide_ep/` | 备选 point（含独立 recipe.md） | — |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- prefill 主机数：✅
- decode 主机数：✅
- router.sh：✅
- 配置行：`Configuration: hardware `ascend_950dt` (8× Ascend 950DT) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 2 nodes total · variant `default` (FP8 (1017)) · features `tool_calling`, `reasoning``

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 该配置有 3 个 point：默认 `direct`，其余在 `points/`。
- 多实例：engine_id 依次为 ['decode-0', 'prefill-0']，同一实例内各主机的 `--nnodes/--node-rank` 已对齐。

