# A3 W8A8C8 on two nodes

- preset id：`ascend_a3_w8a8c8_colocated`
- 模型：`zai-org/GLM-5.3`
- 硬件 / 策略：`ascend_910c` / `multi_node_dep`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：head + 1 worker
- 权重：https://modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`
- 站点原页：https://recipes.vllm.ai/zai-org/GLM-5.3

## 运行前必须 export

```bash
export HEAD_IP="<ip>"    # 多机 TP 的首节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export NODE_IP="<ip>"    # 当前节点本机 IP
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

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `multi_node_dep` (Multi-Node Data + Expert Parallel) · 2 nodes · variant `ascend_w8a8c8` (W8A8C8) · features `tool_calling`, `reasoni`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。

