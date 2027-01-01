# A3 W8A8 · PCP16 Prefill and DP16 Decode with Memcache

- preset id：`ascend_a3_w8a8_memcache_pd`
- 模型：`zai-org/GLM-5.3-Flash`
- 硬件 / 策略：`ascend_910c` / `pd_cluster`
- 默认 point：`default` — （站点未给该 point 命名）
- 拓扑：Prefill DP1×PCP16（1 主机） / Decode DP16（1 主机）
- 权重：https://modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8
- 镜像：`quay.io/ascend/vllm-ascend:v0.34.0rc1-a3`
- 站点原页：https://recipes.vllm.ai/zai-org/GLM-5.3-Flash

## 运行前必须 export

```bash
export HOST_D="<ip>"    # Decode 节点 IP
export HOST_P="<ip>"    # 节点 IP（P/PREFILL=Prefill 池，D/DECODE=Decode 池，编号从 1）
export MEMCACHE_CONFIG_DIR="/path/to/mmc"    # pool 配置目录绝对路径
export MEMCACHE_PACKAGE_DIR="<fill>"    # 站点脚本使用，含义见 recipe.md 的 Endpoints/前置说明
export MODEL_PATH="/path/to/model"    # 权重本地绝对路径
export NIC_NAME="eth0"    # 通信网卡名（950 系列示例用此名）
export PYTHON_LIB_DIR="<path>"    # 库/预加载路径（MemFabric、MemCache 或自定义 .so）
```

## 启动顺序

1. `steps/` 下的准备步骤（建容器 / 写 pool 配置 / 查端点）按编号顺序执行
2. 再起引擎，最后起 router

## 文件清单

| 文件 | 角色 | 形式 |
|---|---|---|
| `D0.sh` | Decode | 容器内原生命令 |
| `P0.sh` | Prefill | 容器内原生命令 |
| `router.sh` | Router | 容器内原生命令 |
| `steps/01_container-on-p-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/02_container-on-d-on-the-host.docker.sh` | 前置步骤 | — |
| `steps/03_pool-config-mmc-local-conf-on-p.native.sh` | 前置步骤 | — |
| `steps/04_pool-config-mmc-local-standalone-conf-on-p.native.sh` | 前置步骤 | — |
| `steps/05_pool-config-mmc-local-conf-on-d.native.sh` | 前置步骤 | — |
| `steps/06_pool-config-mmc-local-standalone-conf-on-d.native.sh` | 前置步骤 | — |
| `steps/07_check-existing-pool-endpoints-on-p.native.sh` | 前置步骤 | — |
| `steps/08_check-existing-pool-endpoints-on-d.native.sh` | 前置步骤 | — |
| `steps/mmc_conf/mmc-local-standalone.conf (capacity provider)` | 前置步骤 | — |
| `steps/mmc_conf/mmc-local.conf (vLLM clients)` | 前置步骤 | — |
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
- 配置行：`Configuration: hardware `ascend_910c` (16× Ascend 910C) · strategy `pd_cluster` (Prefill/Decode Disaggregation) · variant `ascend_w8a8` (W8A8 (Ascend)) · features `tool_calling`, `reasoning`, `spec_de`

## 注意

- 站点该硬件**没有 tuned preset**，本文按站点硬件默认配置抓取。
- 引擎脚本是**容器内原生命令**：先按 `steps/` 建常驻容器，再在容器里跑这些命令。

