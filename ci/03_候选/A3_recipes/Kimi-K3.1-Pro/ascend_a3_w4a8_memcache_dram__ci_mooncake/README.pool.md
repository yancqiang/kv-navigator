# ascend_a3_w4a8_memcache — Kimi-K3.1-Pro + Mooncake standalone KV 池

- 派生自：`Kimi-K3.1-Pro/ascend_a3_w4a8_memcache_dram`（**本目录只加 KV 池底座，vLLM 参数一字不改**）
- 池：**Mooncake standalone-store（1 master + 每台 1 holder）** · 三级缓存（HBM → DRAM 640 GiB/台 → SSD 800 GiB/台）
- 容量：每台服务器 **DRAM 640 GiB + SSD 800 GiB**（12 台 → 池合计 DRAM 8246337208320 / SSD 10307921510400）
- 约定：`mooncake` 后缀 = 池底座；基线原文档见 `README.base.md`、`recipe.md`（末尾追加了本目录的池增量说明）

> 本目录是**配置配方**，不是实测记录：池地址、共享目录、SSD 目录按本机实际情况 export；
> 未在本目录声明的 vLLM 参数与基线完全一致（用 `tools/check_recipe_delta.py` 校验）。
> 本配方无 `points/` 备用 point。

## 1. 改了什么（只有 3 处）

| # | 位置 | 改动 |
|---|---|---|
| 1 | `--kv-transfer-config` | PD 配方：把原有 P2P connector 包进 `MultiConnector` 并追加 `AscendStoreConnector(backend=mooncake)`；PD-Mixed/单机：直接加 `AscendStoreConnector(kv_both)`。P2P 传输链路不变 |
| 2 | 引擎 env | `MOONCAKE_CONFIG_PATH`、`MC_STORE_CLUSTER_ID`、`ASCEND_ENABLE_USE_FABRIC_MEM=1`、`ASCEND_GLOBAL_RESOURCE_CONFIG`、`MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=16GiB`、`PYTHONHASHSEED=0` |
| 3 | 池服务 / 配置 | `mooncake_master`（50099 / metrics 9003，`--enable_offload --offload_on_evict`，`--promotion_on_hit=false`）+ 每台 `mooncake_client`（50052，640 GiB DRAM + 800 GiB 本地 SSD） |

其余（模型、TP/DP/PP/PCP、MTP、EPLB、graph、max-seqs、max-model-len、端口、router）**完全不动**。

## 拓扑与池位置

| 角色 | 节点脚本 | 池内角色 |
|---|---|---|
| P0 | `P0.sh` | master + holder + vLLM |
| P1 | `P1.sh` | holder + vLLM |
| P2 | `P2.sh` | holder + vLLM |
| P3 | `P3.sh` | holder + vLLM |
| D0 | `D0.sh` | holder + vLLM |
| D1 | `D1.sh` | holder + vLLM |
| D2 | `D2.sh` | holder + vLLM |
| D3 | `D3.sh` | holder + vLLM |
| D4 | `D4.sh` | holder + vLLM |
| D5 | `D5.sh` | holder + vLLM |
| D6 | `D6.sh` | holder + vLLM |
| D7 | `D7.sh` | holder + vLLM |

池容量（12 台全部挂上）：DRAM 8246337208320 B（7.50 TiB）、SSD 10307921510400 B（9.38 TiB）。


## 2. 本机参数（跑之前 export）

| 变量 | 说明 | 默认 |
|---|---|---|
| `POOL_CFG_DIR` | 池配置目录（**vLLM 容器必须挂载**） | `/mnt/share_space/kvpool/ascend_a3_w4a8_memcache_dram__ci_mooncake` |
| `POOL_CLUSTER_ID` | mooncake 池命名空间（P/D/holder 必须一致） | `ascend_a3_w4a8_memcache_dram__ci_mooncake` |
| `HCCL_SOCKET_IFNAME` / `HOLDER_DIR` | holder 的通信网卡 / 本地 SSD 目录（**不能是 NFS**） | `eth0` / `/data3/kvpool/ascend_a3_w4a8_memcache_dram__ci_mooncake/holder` |
| `NIC_NAME` / 基线里的节点 IP 变量 | 见基线 README | HOST_P0 |

池目录里先放：

```bash
# 1) 生成池配置（在任一能写共享目录的节点执行一次）
bash steps/14_pool-config.sh <MASTER_IP>
# 2) 把 $POOL_CFG_DIR 同步/挂载到 12 台机器（容器内也要能看到）
```

## 3. 启动顺序（严格按编号）

| # | 步骤 | 在哪执行 | 做什么 |
|---|---|---|---|
| 1 | `steps/14_pool-config.sh <MASTER_IP>` | 任一节点 | 生成池配置 |
| 2 | `steps/15_pool-master-on-P0.sh` | P0 宿主机 | 起 mooncake master |
| 3 | `steps/16_pool-holder-on-P0.sh <本节点IP> <MASTER_IP>` | P0 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 4 | `steps/17_pool-holder-on-P1.sh <本节点IP> <MASTER_IP>` | P1 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 5 | `steps/18_pool-holder-on-P2.sh <本节点IP> <MASTER_IP>` | P2 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 6 | `steps/19_pool-holder-on-P3.sh <本节点IP> <MASTER_IP>` | P3 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 7 | `steps/20_pool-holder-on-D0.sh <本节点IP> <MASTER_IP>` | D0 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 8 | `steps/21_pool-holder-on-D1.sh <本节点IP> <MASTER_IP>` | D1 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 9 | `steps/22_pool-holder-on-D2.sh <本节点IP> <MASTER_IP>` | D2 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 10 | `steps/23_pool-holder-on-D3.sh <本节点IP> <MASTER_IP>` | D3 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 11 | `steps/24_pool-holder-on-D4.sh <本节点IP> <MASTER_IP>` | D4 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 12 | `steps/25_pool-holder-on-D5.sh <本节点IP> <MASTER_IP>` | D5 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 13 | `steps/26_pool-holder-on-D6.sh <本节点IP> <MASTER_IP>` | D6 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 14 | `steps/27_pool-holder-on-D7.sh <本节点IP> <MASTER_IP>` | D7 宿主机 | 起 holder（640 GiB + 800 GiB） |
| 15 | `steps/28_pool-check.sh <MASTER_IP>` | 任一节点 | 等容量（POOL_READY） |
| 16 | 基线引擎脚本（+ router，如有） | 各节点 | 起 vLLM / router（顺序同基线） |

## 4. 验收

```bash
# 容量：DRAM = 台数 x 640 GiB，SSD = 台数 x 800 GiB
bash steps/28_pool-check.sh <MASTER_IP>
# 引擎起来后：
curl -sS --noproxy '*' http://<router_ip>:<router_port>/v1/models
# 命中：P 日志 grep 'kvpool hit tokens'；master metrics 看 mem_cache_nums_ 增长
```

## 5. 已知限制 / 坑

- **promotion-on-hit（SSD→DRAM 回填）在 Ascend standalone 上有已知缺陷**：实测 `12,496/12,496` 失败、holder 报 `EE1018`。因此 master 固定 `--promotion_on_hit=false`；SSD 命中本身可用（约 1.4 s，DRAM 命中约 0.44 s）。要验证回填需单独开，并预期失败。
- **SSD 必须是本地盘，不能是 NFS**：holder 脚本会拒绝 `nfs/nfs4`。
- **holder 必须先于 vLLM 起**，且运行中不要重启 holder（重建会丢池内容）。
- **FabricMem 必开**（A3）：`ASCEND_ENABLE_USE_FABRIC_MEM=1` + `ASCEND_GLOBAL_RESOURCE_CONFIG`；不开时 put 会 `-800 TRANSFER_FAIL`。
- 池容量口径是 **GiB**：640 GiB = 687194767360 B，800 GiB = 858993459200 B。
- HA（etcd + 2 master）不在本配方范围；需要 HA 时把 master 步骤换成 etcd 选举版本，并去掉 `--offload_on_evict`（走 oplog/eager offload）。
- 本配方基线是 MemCache recipe：已**移除** memcache 专有的 `MMC_LOCAL_CONFIG_PATH`、`memcache_hybrid/lib` 与 mmc 配置校验步骤；池配置以 `pool/` + `steps/*_pool-*` 为准。

## 6. 与基线的差异校验

```bash
cd "KV_NAVIGATOR V5.0/人工验收"
python tools/check_recipe_delta.py --base "../recipes/Kimi-K3.1-Pro/ascend_a3_w4a8_memcache_dram" --new "A3_recipes/Kimi-K3.1-Pro/ascend_a3_w4a8_memcache_dram_dram__ci_mooncake"
```

期望：`flag-diffs=0`（`--kv-transfer-config` 的差异只来自 AscendStoreConnector / 结构包装）。

## 7. 文件清单

| 文件 | 说明 |
|---|---|
| `P0.sh、P1.sh、P2.sh、P3.sh、D0.sh、D1.sh、D2.sh、D3.sh、D4.sh、D5.sh、D6.sh、D7.sh` | 基线引擎脚本（仅注入池 env + 池 connector） |
| `router.sh`（如有） | 基线 router，未改动 |
| `steps/14_pool-config.sh` | 生成池配置 |
| `steps/*_pool-*.sh` | 起池 / 查池 |
| `pool/` | 池配置模板（client_P/D/S.json.template） |
| `preset.json` | 基线机器可读全量（仅改 preset 名、KV connector、追加 `kv_offload`） |
| `preset.pool.json` | 池增量（容量/端口/角色），机器可读 |
| `recipe.md` | 站点原文档 + 末尾“KV 池底座”增量 |
| `README.base.md` | 基线 README 原样 |
