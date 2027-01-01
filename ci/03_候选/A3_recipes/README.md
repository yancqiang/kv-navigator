# A3 recipes × KV 池（mooncake standalone / memcache standalone）

> 由仓库 `recipes/A3` 的官方配方派生：**vLLM 普通参数一字不改**，只加 KV 池底座与启动形态。
> 生成器：`02_工具/gen_a3_recipes.py`（可重跑，确定性）；对拍：`02_工具/diff_chain.py`（FAIL=0 才算通过）。
> 三层基准链：`recipes/A3`（唯一格式基准）→ `A3_recipes`（候选）→ `A3_recipes_accept`（字节拷贝 + 验证记录）。

## 口径（统一）

| 项 | 值 |
|---|---|
| 每台服务器 DRAM（池） | **640 GiB** = 687194767360 B |
| 每台服务器 SSD（池） | **800 GiB** = 858993459200 B |
| `_mooncake` | **三级缓存**：HBM → DRAM 640 GiB/台 → SSD 800 GiB/台；mooncake standalone（1 master 50099 / metrics 9003 + 每台 1 holder 50052） |
| `_memcache` | **二级缓存**：HBM → DRAM 640 GiB/台（SSD 不启用）；MemCache standalone（MetaService + 每台 1 standalone LocalService，40 GB/die × 16 die） |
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
| DeepSeek-V4-Flash | `ascend_a3_mixed` | 1 | `ascend_a3_mixed_mooncake` | `ascend_a3_mixed_memcache` |
| DeepSeek-V4-Flash | `ascend_a3_w8a8_pd` | 2 | `ascend_a3_w8a8_pd_mooncake` | `ascend_a3_w8a8_pd_memcache` |
| DeepSeek-V4-Pro | `ascend_910c` | 2 | `ascend_910c_mooncake` | `ascend_910c_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a3_memcache_dp16` | 2 | `ascend_a3_memcache_dp16_mooncake` | `ascend_a3_memcache_dp16_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a3_memcache_pool` | 2 | `ascend_a3_memcache_pool_mooncake` | `ascend_a3_memcache_pool_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a3_w4a8_colocated` | 1 | `ascend_a3_w4a8_colocated_mooncake` | `ascend_a3_w4a8_colocated_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a3_w4a8_pd` | 2 | `ascend_a3_w4a8_pd_mooncake` | `ascend_a3_w4a8_pd_memcache` |
| DeepSeek-V4.1-Flash | `ascend_a3_w4a8_pd__dp16` | 2 | `ascend_a3_w4a8_pd__dp16_mooncake` | `ascend_a3_w4a8_pd__dp16_memcache` |
| GLM-5.3-Flash | `ascend_910c_core_python` | 1 | `ascend_910c_core_python_mooncake` | `ascend_910c_core_python_memcache` |
| GLM-5.3-Flash | `ascend_a3_w8a8_memcache_pd` | 2 | `ascend_a3_w8a8_memcache_pd_mooncake` | `ascend_a3_w8a8_memcache_pd_memcache` |
| GLM-5.3-Flash | `ascend_a3_w8a8_pd` | 2 | `ascend_a3_w8a8_pd_mooncake` | `ascend_a3_w8a8_pd_memcache` |
| GLM-5.3-Flash | `ascend_a3_w8a8_single` | 1 | `ascend_a3_w8a8_single_mooncake` | `ascend_a3_w8a8_single_memcache` |
| GLM5.3 | `ascend_910c_core_python` | 1 | `ascend_910c_core_python_mooncake` | `ascend_910c_core_python_memcache` |
| GLM5.3 | `ascend_a3_w8a8c8_colocated` | 2 | `ascend_a3_w8a8c8_colocated_mooncake` | `ascend_a3_w8a8c8_colocated_memcache` |
| GLM5.3 | `ascend_a3_w8a8c8_memcache` | 4 | `ascend_a3_w8a8c8_memcache_mooncake` | `ascend_a3_w8a8c8_memcache_memcache` |
| GLM5.3 | `ascend_a3_w8a8c8_pd` | 4 | `ascend_a3_w8a8c8_pd_mooncake` | `ascend_a3_w8a8c8_pd_memcache` |
| GLM5.3 | `ascend_a3_w8a8c8_pd__input_4k` | 4 | `ascend_a3_w8a8c8_pd__input_4k_mooncake` | `ascend_a3_w8a8c8_pd__input_4k_memcache` |
| GLM5.3 | `ascend_a3_w8a8c8_pd__long_context` | 4 | `ascend_a3_w8a8c8_pd__long_context_mooncake` | `ascend_a3_w8a8c8_pd__long_context_memcache` |
| GLM5.3 | `ascend_a3_w8a8c8_single` | 1 | `ascend_a3_w8a8c8_single_mooncake` | `ascend_a3_w8a8c8_single_memcache` |
| Kimi-K3.1-Pro | `ascend_a3_w4a8_8p8d` | 16 | `ascend_a3_w4a8_8p8d_mooncake` | `ascend_a3_w4a8_8p8d_memcache` |
| Kimi-K3.1-Pro | `ascend_a3_w4a8_8p8d__basic` | 12 | `ascend_a3_w4a8_8p8d__basic_mooncake` | `ascend_a3_w4a8_8p8d__basic_memcache` |
| Kimi-K3.1-Pro | `ascend_a3_w4a8_memcache` | 12 | `ascend_a3_w4a8_memcache_mooncake` | `ascend_a3_w4a8_memcache_memcache` |
| Qwen3.8-27B | `ascend_910c_python` | 1 | `ascend_910c_python_mooncake` | `ascend_910c_python_memcache` |
| Qwen3.8-27B | `ascend_a3_3p1d` | 4 | `ascend_a3_3p1d_mooncake` | `ascend_a3_3p1d_memcache` |
| Qwen3.8-27B | `ascend_a3_w8a8c8` | 1 | `ascend_a3_w8a8c8_mooncake` | `ascend_a3_w8a8c8_memcache` |
| Qwen3.8-Flash-Next | `a3_single_node` | 1 | `a3_single_node_mooncake` | `a3_single_node_memcache` |
| Qwen3.8-Flash-Next | `ascend_910c_pd` | 2 | `ascend_910c_pd_mooncake` | `ascend_910c_pd_memcache` |
| Qwen4-35B-A3B | `a3_single_node` | 1 | `a3_single_node_mooncake` | `a3_single_node_memcache` |
| Qwen4-35B-A3B | `ascend_910c_pd` | 2 | `ascend_910c_pd_mooncake` | `ascend_910c_pd_memcache` |

## 跑之前（每个配方都一样）

```bash
# 1) 池配置（在任一能写共享目录的节点执行一次）
bash steps/<NN>_pool-config.sh <MASTER_IP 或 META_IP>
# 2) 起池：mooncake = master 1 台 + 每台 holder；memcache = meta 1 台 + 每台 standalone
# 3) 查池：bash steps/<NN>_pool-check.sh <MASTER_IP>   # 期望 DRAM = 台数 x 640 GiB
# 4) 起 vLLM / router：顺序与基线一致（池先起，引擎后起）
```

每个目录的 `README.md` 有该配方的节点/端口/启动顺序/验收/已知限制。
