# A2 recipes × KV 池（mooncake standalone / memcache standalone）

> 由仓库 `recipes/A2` 的官方配方派生：**vLLM 普通参数一字不改**，只加 KV 池底座与启动形态。
> 生成器：`02_工具/gen_a3_recipes.py`（可重跑，确定性）；对拍：`02_工具/diff_chain.py`（FAIL=0 才算通过）。
> 三层基准链：`recipes/A2`（唯一格式基准）→ `A2_recipes`（候选）→ `A2_recipes_accept`（字节拷贝 + 验证记录）。

## 口径（统一）

| 项 | 值 |
|---|---|
| 每台服务器 DRAM（池） | **320 GiB** = 343597383680 B |
| 每台服务器 SSD（池） | **800 GiB** = 858993459200 B |
| `_mooncake` | **三级缓存**：HBM → DRAM 320 GiB/台 → SSD 800 GiB/台；mooncake standalone（1 master 50099 / metrics 9003 + 每台 1 holder 50052） |
| `_memcache` | **二级缓存**：HBM → DRAM 320 GiB/台（SSD 不启用）；MemCache standalone（MetaService + 每台 1 standalone LocalService，40 GB/die × 8 die） |
| 不动的部分 | 模型、TP/DP/PP/PCP、MTP、EPLB、graph、max-seqs、max-model-len、端口、router |

## 每个目录改了什么（只有 4 类，全部可声明）

1. `--kv-transfer-config`：加 `AscendStoreConnector(backend=mooncake|memcache)`（PD 配方包进 `MultiConnector`，保留原 P2P connector；PD-Mixed/单机用 `kv_both`）。
2. 池 env + 离线：mooncake → `MOONCAKE_CONFIG_PATH` / `MC_STORE_CLUSTER_ID` / FabricMem；memcache → `MMC_LOCAL_CONFIG_PATH` / `LD_LIBRARY_PATH`；统一追加 `VLLM_USE_MODELSCOPE=False`（基线原行保留）。
3. 池服务：`pool/`（客户端/服务端配置模板）+ `steps/*_pool-*.sh`（生成配置、起池、查池）。
4. 启动形态：`00_env.sh`（唯一机器相关文件，只改 `NODE_IPS` / `IFACE_NAME`）+ `-d/--name/--label/挂载/--log-opt/--ulimit memlock/HCCL env`。

> `points/` 子目录原样继承（备用 point 未池化）；基线 `README.md` / `recipe.md` **原样保留**，池说明单独在 `README.pool.md`；`_delta.json` 声明本目录相对基线的全部增量。

## 清单

| 模型 | 基线 recipe | 台数 | `_mooncake`（三级） | `_memcache`（二级） |
|---|---|---|---|---|
| DeepSeek-V4-Flash | `ascend_910b_w8a8_0731` | 1 | `ascend_910b_w8a8_0731_mooncake` | `ascend_910b_w8a8_0731_memcache` |
| DeepSeek-V4-Pro | `ascend_a2_w4a8_multinode_dep` | 4 | `ascend_a2_w4a8_multinode_dep_mooncake` | `ascend_a2_w4a8_multinode_dep_memcache` |
| DeepSeek-V4-Pro | `ascend_pd_a2` | 8 | `ascend_pd_a2_mooncake` | `ascend_pd_a2_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a2_memcache_pool_dram` | 2 | `ascend_a2_memcache_pool_dram__ci_mooncake` | `ascend_a2_memcache_pool_dram__ci_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a2_memcache_pool_ssd` | 2 | `ascend_a2_memcache_pool_ssd__ci_mooncake` | `ascend_a2_memcache_pool_ssd__ci_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a2_w4a8_colocated` | 2 | `ascend_a2_w4a8_colocated_mooncake` | `ascend_a2_w4a8_colocated_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a2_w4a8_pd` | 2 | `ascend_a2_w4a8_pd_mooncake` | `ascend_a2_w4a8_pd_memcache` |
| GLM-5.2 | `ascend_a2_w8a8c8_pd` | 8 | `ascend_a2_w8a8c8_pd_mooncake` | `ascend_a2_w8a8c8_pd_memcache` |
| GLM-5.3-Flash | `ascend_910b_core_python` | 2 | `ascend_910b_core_python_mooncake` | `ascend_910b_core_python_memcache` |
| GLM-5.3-Flash | `ascend_a2_w8a8_colocated` | 2 | `ascend_a2_w8a8_colocated_mooncake` | `ascend_a2_w8a8_colocated_memcache` |
| GLM-5.3-Flash | `ascend_a2_w8a8_memcache_pd_dram` | 4 | `ascend_a2_w8a8_memcache_pd_dram__ci_mooncake` | `ascend_a2_w8a8_memcache_pd_dram__ci_memcache` |
| GLM-5.3-Flash | `ascend_a2_w8a8_pd` | 4 | `ascend_a2_w8a8_pd_mooncake` | `ascend_a2_w8a8_pd_memcache` |
| GLM-5.4 | `ascend_a2_w8a8_1m_pd_dram` | 8 | `ascend_a2_w8a8_1m_pd_dram_mooncake` | `ascend_a2_w8a8_1m_pd_dram_memcache` |
| GLM5.3 | `ascend_910b_core_python` | 4 | `ascend_910b_core_python_mooncake` | `ascend_910b_core_python_memcache` |
| GLM5.3 | `ascend_a2_w8a8c8_colocated` | 4 | `ascend_a2_w8a8c8_colocated_mooncake` | `ascend_a2_w8a8c8_colocated_memcache` |
| GLM5.3 | `ascend_a2_w8a8c8_memcache_dram` | 8 | `ascend_a2_w8a8c8_memcache_dram__ci_mooncake` | `ascend_a2_w8a8c8_memcache_dram__ci_memcache` |
| GLM5.3 | `ascend_a2_w8a8c8_pcp` | 8 | `ascend_a2_w8a8c8_pcp_mooncake` | `ascend_a2_w8a8c8_pcp_memcache` |
| GLM5.3 | `ascend_a2_w8a8c8_pcp__long_context` | 8 | `ascend_a2_w8a8c8_pcp__long_context_mooncake` | `ascend_a2_w8a8c8_pcp__long_context_memcache` |
| GLM5.3 | `ascend_a2_w8a8c8_pd` | 8 | `ascend_a2_w8a8c8_pd_mooncake` | `ascend_a2_w8a8c8_pd_memcache` |
| Kimi-K2.7-Code | `ascend_a2_w4a8_pd` | 4 | `ascend_a2_w4a8_pd_mooncake` | `ascend_a2_w4a8_pd_memcache` |
| MiniMax-M3.1-Flash | `ascend_a2_w4a8_multinode_dep` | 2 | `ascend_a2_w4a8_multinode_dep_mooncake` | `ascend_a2_w4a8_multinode_dep_memcache` |
| MiniMax-M3.1-Flash | `ascend_a2_w4a8_pd` | 6 | `ascend_a2_w4a8_pd_mooncake` | `ascend_a2_w4a8_pd_memcache` |
| Qwen3.5-397B-A17B | `ascend_a2_w4a8_mtp_pd` | 2 | `ascend_a2_w4a8_mtp_pd_mooncake` | `ascend_a2_w4a8_mtp_pd_memcache` |
| Qwen3.5-397B-A17B | `ascend_a2_w4a8c8_pd` | 2 | `ascend_a2_w4a8c8_pd_mooncake` | `ascend_a2_w4a8c8_pd_memcache` |
| Qwen3.6-27B | `ascend_910b_python` | 1 | `ascend_910b_python_mooncake` | `ascend_910b_python_memcache` |
| Qwen3.6-35B-A3B | `ascend_910b_measured` | 1 | `ascend_910b_measured_mooncake` | `ascend_910b_measured_memcache` |
| Qwen3.8-27B | `ascend_910b_python` | 1 | `ascend_910b_python_mooncake` | `ascend_910b_python_memcache` |
| Qwen3.8-27B | `ascend_910b_short` | 1 | `ascend_910b_short_mooncake` | `ascend_910b_short_memcache` |
| Qwen3.8-27B | `ascend_a2_w8a8c8` | 1 | `ascend_a2_w8a8c8_mooncake` | `ascend_a2_w8a8c8_memcache` |
| Qwen3.8-27B | `pd_measured` | 2 | `pd_measured_mooncake` | `pd_measured_memcache` |
| Qwen3.8-Flash-Next | `a2_single_node` | 1 | `a2_single_node_mooncake` | `a2_single_node_memcache` |
| Qwen3.8-Flash-Next | `ascend_a2_w4a8_pd` | 2 | `ascend_a2_w4a8_pd_mooncake` | `ascend_a2_w4a8_pd_memcache` |
| Qwen4-35B-A3B | `ascend_910b_bf16_measured` | 1 | `ascend_910b_bf16_measured_mooncake` | `ascend_910b_bf16_measured_memcache` |
| Qwen4-35B-A3B | `ascend_910b_measured` | 1 | `ascend_910b_measured_mooncake` | `ascend_910b_measured_memcache` |

## 跑之前（每个配方都一样）

```bash
# 1) 池配置（在任一能写共享目录的节点执行一次）
bash steps/<NN>_pool-config.sh <MASTER_IP 或 META_IP>
# 2) 起池：mooncake = master 1 台 + 每台 holder；memcache = meta 1 台 + 每台 standalone
# 3) 查池：bash steps/<NN>_pool-check.sh <MASTER_IP>   # 期望 DRAM = 台数 x 320 GiB
# 4) 起 vLLM / router：顺序与基线一致（池先起，引擎后起）
```

每个目录的 `README.md` 有该配方的节点/端口/启动顺序/验收/已知限制。
