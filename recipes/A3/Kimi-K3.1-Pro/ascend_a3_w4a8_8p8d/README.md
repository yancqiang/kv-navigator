# W4A8 8P+8D · 2 × PP4/PCP16 + DP128

- preset id：`ascend_a3_w4a8_8p8d`
- 模型：`moonshotai/Kimi-K3.1-Pro`
- 硬件 / 策略：`ascend_910c` / `pd_cluster`
- 默认 point：`long_context` — 1M
- 拓扑：Prefill DP1×PP4×PCP16（8 主机） / Decode DP128（8 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`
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
export LD_LIBRARY_PATH="<path>"    # 库/预加载路径（MemFabric、MemCache 或自定义 .so）
export PREFILL_NODE_1="<ip>"    # Prefill 1 号节点 IP
export PREFILL_NODE_2="<ip>"    # Prefill 2 号节点 IP
export PREFILL_NODE_3="<ip>"    # Prefill 3 号节点 IP
export PREFILL_NODE_4="<ip>"    # Prefill 4 号节点 IP
export PREFILL_NODE_5="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export PREFILL_NODE_6="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export PREFILL_NODE_7="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export PREFILL_NODE_8="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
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
| `P4.sh` | Prefill | docker run |
| `P5.sh` | Prefill | docker run |
| `P6.sh` | Prefill | docker run |
| `P7.sh` | Prefill | docker run |
| `router.sh` | Router | docker run |
| `points/basic/` | 备选 point（含独立 recipe.md） | — |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- prefill 主机数：✅
- decode 主机数：✅
- router.sh：✅
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · 16 nodes total · variant `ascend_w4a8` (W4A8 (Ascend)) · features `tool_calling`, `rea`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 该配置有 2 个 point：默认 `long_context`，其余在 `points/`。
- 多实例：engine_id 依次为 ['kimi-p0', 'kimi-p4']，同一实例内各主机的 `--nnodes/--node-rank` 已对齐。

