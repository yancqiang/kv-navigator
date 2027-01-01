# ascend_a3_w4a8_8p8d — Kimi-K3.1-Pro + MemCache standalone KV 池

- 派生自：`Kimi-K3.1-Pro/ascend_a3_w4a8_8p8d`（**本目录只加 KV 池底座，vLLM 参数一字不改**）
- 池：**MemCache standalone（MetaService + 每台 1 standalone LocalService）** · 二级缓存（HBM → DRAM 640 GiB/台；SSD 800 GiB/台 本配方不启用）
- 容量：每台服务器 **DRAM 640 GiB + SSD 800 GiB（未启用）**（16 台 → 池合计 DRAM 10995116277760 / SSD 未启用）
- 约定：`memcache` 后缀 = 池底座；基线原文档见 `README.base.md`、`recipe.md`（末尾追加了本目录的池增量说明）

> 本目录是**配置配方**，不是实测记录：池地址、共享目录、SSD 目录按本机实际情况 export；
> 未在本目录声明的 vLLM 参数与基线完全一致（用 `tools/check_recipe_delta.py` 校验）。
> `points/` 子目录原样继承（备用 point **未池化**，需要时按本目录同一方法自行加池）。

## 1. 改了什么（只有 3 处）

| # | 位置 | 改动 |
|---|---|---|
| 1 | `--kv-transfer-config` | PD 配方：把原有 P2P connector 包进 `MultiConnector` 并追加 `AscendStoreConnector(backend=memcache)`；PD-Mixed/单机：直接加 `AscendStoreConnector(kv_both)` |
| 2 | 引擎 env | `MMC_LOCAL_CONFIG_PATH`（→ `mmc-local.conf`，客户端 dram=0）、`LD_LIBRARY_PATH`（memcache_hybrid/lib）、`PYTHONHASHSEED=0` |
| 3 | 池服务 / 配置 | `MetaService`（mmc-meta.conf）+ 每台 1 个 standalone LocalService（`mmc-local-standalone.conf`，每 die 40GB × 16 die = 640 GiB/台；`storage.enabled=false`） |

其余（模型、TP/DP/PP/PCP、MTP、EPLB、graph、max-seqs、max-model-len、端口、router）**完全不动**。

## 拓扑与池位置

| 角色 | 节点脚本 | 池内角色 |
|---|---|---|
| P0 | `P0.sh` | standalone LocalService + vLLM |
| P1 | `P1.sh` | standalone LocalService + vLLM |
| P2 | `P2.sh` | standalone LocalService + vLLM |
| P3 | `P3.sh` | standalone LocalService + vLLM |
| P4 | `P4.sh` | standalone LocalService + vLLM |
| P5 | `P5.sh` | standalone LocalService + vLLM |
| P6 | `P6.sh` | standalone LocalService + vLLM |
| P7 | `P7.sh` | standalone LocalService + vLLM |
| D0 | `D0.sh` | standalone LocalService + vLLM |
| D1 | `D1.sh` | standalone LocalService + vLLM |
| D2 | `D2.sh` | standalone LocalService + vLLM |
| D3 | `D3.sh` | standalone LocalService + vLLM |
| D4 | `D4.sh` | standalone LocalService + vLLM |
| D5 | `D5.sh` | standalone LocalService + vLLM |
| D6 | `D6.sh` | standalone LocalService + vLLM |
| D7 | `D7.sh` | standalone LocalService + vLLM |

池容量（16 台全部挂上）：DRAM 10995116277760 B（10.00 TiB）；SSD 未启用。


## 2. 本机参数（跑之前 export）

| 变量 | 说明 | 默认 |
|---|---|---|
| `POOL_CFG_DIR` | 池配置目录（**vLLM 容器必须挂载**） | `/mnt/share_space/kvpool/ascend_a3_w4a8_8p8d_memcache` |
| `MEMCACHE_INSTALL_PATH` | `pip show memcache_hybrid` 的 Location（容器内） | 必须 export |
| `NIC_NAME` / 基线里的节点 IP 变量 | 见基线 README | PREFILL_NODE_1 |

池目录里先放：

```bash
# 1) 生成池配置（在任一能写共享目录的节点执行一次）
bash steps/01_pool-config.sh <META_IP>
# 2) 把 $POOL_CFG_DIR 同步/挂载到 16 台机器（容器内也要能看到）
```

## 3. 启动顺序（严格按编号）

| # | 步骤 | 在哪执行 | 做什么 |
|---|---|---|---|
| 1 | `steps/01_pool-config.sh <META_IP>` | 任一节点 | 生成池配置 |
| 2 | `steps/02_pool-meta-on-P0.sh` | P0 宿主机 | 起 MetaService |
| 3 | `steps/03_pool-standalone-on-P0.sh` | P0 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 4 | `steps/04_pool-standalone-on-P1.sh` | P1 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 5 | `steps/05_pool-standalone-on-P2.sh` | P2 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 6 | `steps/06_pool-standalone-on-P3.sh` | P3 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 7 | `steps/07_pool-standalone-on-P4.sh` | P4 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 8 | `steps/08_pool-standalone-on-P5.sh` | P5 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 9 | `steps/09_pool-standalone-on-P6.sh` | P6 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 10 | `steps/10_pool-standalone-on-P7.sh` | P7 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 11 | `steps/11_pool-standalone-on-D0.sh` | D0 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 12 | `steps/12_pool-standalone-on-D1.sh` | D1 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 13 | `steps/13_pool-standalone-on-D2.sh` | D2 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 14 | `steps/14_pool-standalone-on-D3.sh` | D3 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 15 | `steps/15_pool-standalone-on-D4.sh` | D4 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 16 | `steps/16_pool-standalone-on-D5.sh` | D5 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 17 | `steps/17_pool-standalone-on-D6.sh` | D6 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 18 | `steps/18_pool-standalone-on-D7.sh` | D7 宿主机 | 起 standalone LocalService（640 GiB/台） |
| 19 | `steps/19_pool-check.sh` | meta 节点 | 端口 + 容量核对 |
| 20 | 基线引擎脚本（+ router，如有） | 各节点 | 起 vLLM / router（顺序同基线） |

## 4. 验收

```bash
bash steps/19_pool-check.sh        # 端口 + 期望容量
# 引擎起来后：/v1/models + 1+1=2；命中看 D 日志 'kvpool hit tokens' / audit 的 dram_total
```

## 5. 已知限制 / 坑

- **分离部署（standalone）**：vLLM 的 `mmc-local.conf` 贡献 `dram.size=0GB`，DRAM 全部由 standalone 进程贡献；这样池在模型权重加载前就占住内存。
- **mount 是惰性的**：`health 200` 后 `mount_req=0` 属正常，必须先发一笔**写**（put/batch_alloc）再查 mount。
- **不要 SIGKILL vLLM**（HBM 不释放，驱动级泄露）。
- **SSD（L3）本配方关闭**（`storage.enabled=false`）：MemCache 的 SSD 走 UBSIO，需要独占块设备；本配方按“二级缓存”口径只做 DRAM 640 GiB/台。
- `world_size=256` 是全局 rank 空间，不是台数；池大小看 audit 的 `dram_total`（= 40 GB × 16 die × 台数）。
- `max.dram.size` 必须 ≥ 任一 LocalService 的 `dram.size`（本配方统一 1024GB）。

## 6. 与基线的差异校验

```bash
cd "KV_NAVIGATOR V5.0/人工验收"
python tools/check_recipe_delta.py --base "../recipes/Kimi-K3.1-Pro/ascend_a3_w4a8_8p8d" --new "A3_recipes/Kimi-K3.1-Pro/ascend_a3_w4a8_8p8d_memcache"
```

期望：`flag-diffs=0`（`--kv-transfer-config` 的差异只来自 AscendStoreConnector / 结构包装）。

## 7. 文件清单

| 文件 | 说明 |
|---|---|
| `P0.sh、P1.sh、P2.sh、P3.sh、P4.sh、P5.sh、P6.sh、P7.sh、D0.sh、D1.sh、D2.sh、D3.sh、D4.sh、D5.sh、D6.sh、D7.sh` | 基线引擎脚本（仅注入池 env + 池 connector） |
| `router.sh`（如有） | 基线 router，未改动 |
| `steps/01_pool-config.sh` | 生成池配置 |
| `steps/*_pool-*.sh` | 起池 / 查池 |
| `pool/` | 池配置模板（mmc-meta.conf.template、mmc-local.conf.template、mmc-local-standalone.conf.template、memcache_standalone.py） |
| `preset.json` | 基线机器可读全量（仅改 preset 名、KV connector、追加 `kv_offload`） |
| `preset.pool.json` | 池增量（容量/端口/角色），机器可读 |
| `recipe.md` | 站点原文档 + 末尾“KV 池底座”增量 |
| `README.base.md` | 基线 README 原样 |
