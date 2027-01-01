# A2 W8A8 · 2P + 2D · Memcache

- preset id：`ascend_a2_w8a8_memcache_pd`
- 模型：`zai-org/GLM-5.3-Flash`
- 硬件 / 策略：`ascend_910b` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP2×PCP8（2 主机） / Decode DP8×TP2（2 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1`
- 站点原页：https://recipes.vllm.ai/zai-org/GLM-5.3-Flash

## 运行前必须 export

```bash
export HOST_D0="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D1="<ip>"    # Decode 二号节点 IP
export HOST_P0="<ip>"    # P0 节点 IP
export HOST_P1="<ip>"    # P1 节点 IP
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export MEMCACHE_CONFIG_DIR="/path/to/mmc"    # pool 配置目录绝对路径
export MEMCACHE_ROOT="<path>"    # MemCache 安装/根目录
export MODEL_PATH="/path/to/model"    # 权重本地绝对路径
export PYTHON_LIB_DIR="<path>"    # 库/预加载路径（MemFabric、MemCache 或自定义 .so）
```

## 启动顺序

1. `steps/` 下的准备步骤（建容器 / 写 pool 配置 / 查端点）按编号顺序执行
2. 再起引擎，最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `D0.sh` | Decode | 容器内原生命令 |
| `D1.sh` | Decode | 容器内原生命令 |
| `P0.sh` | Prefill | 容器内原生命令 |
| `P1.sh` | Prefill | 容器内原生命令 |
| `router.sh` | Router | 容器内原生命令 |
| `steps/01_container-on-p0-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/02_container-on-p1-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/03_container-on-d0-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/04_container-on-d1-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/05_pool-config-mmc-local-conf-on-p0.native.sh` | 前置步骤 | — |
| `steps/06_pool-config-mmc-local-conf-on-p1.native.sh` | 前置步骤 | — |
| `steps/07_pool-config-mmc-local-conf-on-d0.native.sh` | 前置步骤 | — |
| `steps/08_pool-config-mmc-local-conf-on-d1.native.sh` | 前置步骤 | — |
| `steps/09_check-existing-pool-endpoints-on-p0.native.sh` | 前置步骤 | — |
| `steps/10_check-existing-pool-endpoints-on-p1.native.sh` | 前置步骤 | — |
| `steps/11_check-existing-pool-endpoints-on-d0.native.sh` | 前置步骤 | — |
| `steps/12_check-existing-pool-endpoints-on-d1.native.sh` | 前置步骤 | — |
| `steps/mmc_conf/meta.conf` | 前置步骤 | — |
| `steps/mmc_conf/mmc-local.conf` | 前置步骤 | — |
| `recipe.md` | 站点原文档（含 Endpoints/Runbook/原生命令） | — |
| `preset.json` | 机器可读全量（points/instances/env/argv） | — |

## 校验

- preset 已生效（Key 行）：✅
- 硬件匹配：✅
- 策略匹配：✅
- prefill 主机数：✅
- decode 主机数：✅
- router.sh：✅
- 配置行：`Configuration: hardware `ascend_910b` (8× Ascend 910B) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8` (W8A8 (Ascend)) · features `tool_calling`, `reasoning`, `spec_dec`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 引擎脚本是**容器内原生命令**：先按 `steps/` 建常驻容器，再在容器里跑这些命令。

