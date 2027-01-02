# A3 W4A8 8P+8D · 1M with MemCache (start Prefill group 2 manually)

- preset id：`ascend_a3_w4a8_memcache`
- 模型：`moonshotai/Kimi-K3.1-Pro`
- 硬件 / 策略：`ascend_910c` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP1×PP4×PCP16×DCP16（4 主机） / Decode DP128（8 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`
- 站点原页：https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro

## 运行前必须 export

```bash
export HOST_D0="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D1="<ip>"    # Decode 二号节点 IP
export HOST_D2="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D3="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D4="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D5="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D6="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_D7="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export HOST_P0="<ip>"    # P0 节点 IP
export HOST_P1="<ip>"    # P1 节点 IP
export HOST_P2="<ip>"    # P2 节点 IP
export HOST_P3="<ip>"    # P3 节点 IP
export HOST_P4="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export IFACE_NAME="eth0"    # 通信网卡名（填网卡名，不要填 IP）
export MEMCACHE_CONFIG_DIR="/path/to/mmc"    # pool 配置目录绝对路径
export MODEL_PATH="/path/to/model"    # 权重本地绝对路径
```

## 启动顺序

1. `steps/` 下的准备步骤（建容器 / 写 pool 配置 / 查端点）按编号顺序执行
2. 再起引擎，最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `D0.sh` | Decode | 容器内原生命令 |
| `D1.sh` | Decode | 容器内原生命令 |
| `D2.sh` | Decode | 容器内原生命令 |
| `D3.sh` | Decode | 容器内原生命令 |
| `D4.sh` | Decode | 容器内原生命令 |
| `D5.sh` | Decode | 容器内原生命令 |
| `D6.sh` | Decode | 容器内原生命令 |
| `D7.sh` | Decode | 容器内原生命令 |
| `P0.sh` | Prefill | 容器内原生命令 |
| `P1.sh` | Prefill | 容器内原生命令 |
| `P2.sh` | Prefill | 容器内原生命令 |
| `P3.sh` | Prefill | 容器内原生命令 |
| `router.sh` | Router | 容器内原生命令 |
| `steps/01_container-on-p0-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/02_container-on-p1-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/03_container-on-p2-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/04_container-on-p3-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/05_container-on-d0-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/06_container-on-d1-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/07_container-on-d2-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/08_container-on-d3-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/09_container-on-d4-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/10_container-on-d5-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/11_container-on-d6-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/12_container-on-d7-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/13_container-on-meta-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/14_pool-config-mmc-local-conf-on-p0.native.sh` | 前置步骤 | — |
| `steps/15_pool-config-mmc-local-standalone-conf-on-p0.native.sh` | 前置步骤 | — |
| `steps/16_pool-config-mmc-local-conf-on-p1.native.sh` | 前置步骤 | — |
| `steps/17_pool-config-mmc-local-standalone-conf-on-p1.native.sh` | 前置步骤 | — |
| `steps/18_pool-config-mmc-local-conf-on-p2.native.sh` | 前置步骤 | — |
| `steps/19_pool-config-mmc-local-standalone-conf-on-p2.native.sh` | 前置步骤 | — |
| `steps/20_pool-config-mmc-local-conf-on-p3.native.sh` | 前置步骤 | — |
| `steps/21_pool-config-mmc-local-standalone-conf-on-p3.native.sh` | 前置步骤 | — |
| `steps/22_pool-config-mmc-local-conf-on-d0.native.sh` | 前置步骤 | — |
| `steps/23_pool-config-mmc-local-standalone-conf-on-d0.native.sh` | 前置步骤 | — |
| `steps/24_pool-config-mmc-local-conf-on-d1.native.sh` | 前置步骤 | — |
| `steps/25_pool-config-mmc-local-standalone-conf-on-d1.native.sh` | 前置步骤 | — |
| `steps/26_pool-config-mmc-local-conf-on-d2.native.sh` | 前置步骤 | — |
| `steps/27_pool-config-mmc-local-standalone-conf-on-d2.native.sh` | 前置步骤 | — |
| `steps/28_pool-config-mmc-local-conf-on-d3.native.sh` | 前置步骤 | — |
| `steps/29_pool-config-mmc-local-standalone-conf-on-d3.native.sh` | 前置步骤 | — |
| `steps/30_pool-config-mmc-local-conf-on-d4.native.sh` | 前置步骤 | — |
| `steps/31_pool-config-mmc-local-standalone-conf-on-d4.native.sh` | 前置步骤 | — |
| `steps/32_pool-config-mmc-local-conf-on-d5.native.sh` | 前置步骤 | — |
| `steps/33_pool-config-mmc-local-standalone-conf-on-d5.native.sh` | 前置步骤 | — |
| `steps/34_pool-config-mmc-local-conf-on-d6.native.sh` | 前置步骤 | — |
| `steps/35_pool-config-mmc-local-standalone-conf-on-d6.native.sh` | 前置步骤 | — |
| `steps/36_pool-config-mmc-local-conf-on-d7.native.sh` | 前置步骤 | — |
| `steps/37_pool-config-mmc-local-standalone-conf-on-d7.native.sh` | 前置步骤 | — |
| `steps/38_check-existing-pool-endpoints-on-p0.native.sh` | 前置步骤 | — |
| `steps/39_check-existing-pool-endpoints-on-p1.native.sh` | 前置步骤 | — |
| `steps/40_check-existing-pool-endpoints-on-p2.native.sh` | 前置步骤 | — |
| `steps/41_check-existing-pool-endpoints-on-p3.native.sh` | 前置步骤 | — |
| `steps/42_check-existing-pool-endpoints-on-d0.native.sh` | 前置步骤 | — |
| `steps/43_check-existing-pool-endpoints-on-d1.native.sh` | 前置步骤 | — |
| `steps/44_check-existing-pool-endpoints-on-d2.native.sh` | 前置步骤 | — |
| `steps/45_check-existing-pool-endpoints-on-d3.native.sh` | 前置步骤 | — |
| `steps/46_check-existing-pool-endpoints-on-d4.native.sh` | 前置步骤 | — |
| `steps/47_check-existing-pool-endpoints-on-d5.native.sh` | 前置步骤 | — |
| `steps/48_check-existing-pool-endpoints-on-d6.native.sh` | 前置步骤 | — |
| `steps/49_check-existing-pool-endpoints-on-d7.native.sh` | 前置步骤 | — |
| `steps/mmc_conf/mmc-local-standalone.conf (one provider per host)` | 前置步骤 | — |
| `steps/mmc_conf/mmc-local.conf (engine clients)` | 前置步骤 | — |
| `steps/mmc_conf/mmc-meta.conf` | 前置步骤 | — |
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
- 引擎脚本是**容器内原生命令**：先按 `steps/` 建常驻容器，再在容器里跑这些命令。

