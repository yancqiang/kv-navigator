# 方法：在官方 recipe 上增加 Mooncake standalone KV 池

> 目的：把“官方 recipe（PD / Memcache）”变成“官方 recipe + Mooncake KV 池”，**vLLM 参数一字不改**，只加池底座。
> 已用于：DeepSeek-V4.1-Flash（2 节点）、GLM-5.3（4 节点）。
> 配套校验：`tools/check_recipe_delta.py`。

---

## 0. 先判定“对应哪个 recipe”

不要凭感觉选。用 vLLM 参数做指纹：

1. 取被测脚本 `P*.sh` / `D*.sh`，抽出 `vllm serve` 后面的 flag/值。
2. 在 `知识库/recipes/<模型>/` 下逐个 recipe 比对，**flag 集合与取值完全一致**的那个就是基线。
3. 只看拓扑容易选错（例如 GLM 的 memcache 版和 PD 版拓扑相同，但 `--kv-transfer-config` 不同）。

判据：`check_recipe_delta.py` 的 `flag-diffs=0`。

---

## 1. 复制基线，原样保留

- `P0.sh` / `P1.sh` / `D0.sh` / `D1.sh` / `router.sh`：**逐行复制**基线 recipe。
- 不动的：模型、TP/DP/PP/PCP、MTP、EPLB、graph、max-seqs、max-model-len、端口、router。
- 只在文件头加一个“本机参数”块（IP/网卡），把变量写死，方便手工执行。

---

## 2. 只改 4 处

### 2.1 `--kv-transfer-config`：加 `AscendStoreConnector`

在 `MultiConnector` 的 `connectors` 列表里**追加**一项：

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_producer",            // P: kv_producer；D: kv_consumer
  "kv_connector_extra_config": {
    "backend": "mooncake",
    "lookup_rpc_port": "0",            // D 用 "1"
    "use_layerwise": false,
    "enable_lookup": true              // P: true；D: false + "save_decode_cache": false
  }
}
```

- 已有的 `MooncakeConnectorV2` **保留**（PD 传输仍用它）。
- P 的 `kv_role=kv_producer`、D 的 `kv_role=kv_consumer`。
- `use_layerwise` 按实测：GLM 用 `false`；DeepSeek 用 `true`（P）——以实测脚本为准。

### 2.2 池 env

在 `docker run` 的 env 里加：

```text
-v <本地配置目录>:<本地配置目录>
-e MOONCAKE_CONFIG_PATH=<本地配置目录>/mooncake_P.json   # D 用 mooncake_D.json
-e MC_STORE_CLUSTER_ID=<cluster_id>
-e ASCEND_ENABLE_USE_FABRIC_MEM=1
-e ASCEND_GLOBAL_RESOURCE_CONFIG='{"fabric_memory.max_capacity":"32","comm_resource_config.protocol_desc":["hccs:device"]}'
```

### 2.3 客户端 JSON（`mooncake_P.json` / `mooncake_D.json`）

```json
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "master_server_address": "etcd://<etcd_ip>:2379",   // 单 master 时用 <master_ip>:50099
  "global_segment_size": "0",
  "local_buffer_size": "1GB",
  "enable_ssd_offload": false,
  "enable_ssd_prefetch": true                          // P: true；D: false
}
```

### 2.4 池服务

- **单 master**：1 个 `mooncake_master`（50099/9003），`--enable_offload=true --offload_on_evict=true --enable_disk_eviction=true`。
- **HA**：etcd + 2 个 master（etcd 选举），`--enable_ha=true --ha_backend_type=etcd ... --enable_oplog=true`，**不能传 `--offload_on_evict`**（用 eager offload）。
- **holder**：每台 1 个 `mooncake_client`（50052），`--global_segment_size=<DRAM>`、`--enable_offload=true`；SSD 用本地盘（`MOONCAKE_OFFLOAD_FILE_STORAGE_PATH`）。
- 容量口径：DRAM = 节点数 × 640GiB；SSD = 节点数 × 800GiB；staging 8GiB（A3+FabricMem 1GiB 对齐）。

---

## 3. 校验（必须做，别靠肉眼）

```bash
python tools/check_recipe_delta.py \
  --base 知识库/recipes/<模型>/<基线recipe> \
  --new  KV_NAVIGATOR\ V5.0/人工验收/<新recipe>
```

判据：

| 项 | 期望 |
|---|---|
| P*/D* 的 `flag-diffs` | **0** |
| `--kv-transfer-config` 的 kv-diffs | 只有 `AscendStoreConnector` 的 `backend`/`lookup` 字段（或新增该项） |
| `router.sh` 的 port/workers/主机数 | 与基线一致 |

`kv-diffs` 有两种正常形态，别误判：

- **基线本身是 `MultiConnector`**（如 memcache recipe）：只应看到 `connectors[1].backend: memcache -> mooncake`。
- **基线是单个 `MooncakeConnectorV2`**（如 PD recipe）：加池需要把它包进 `MultiConnector` 并追加 `AscendStoreConnector`，会看到 4 条 kv-diff（`kv_connector` 改名、`connectors` 新增、`prefill`/`decode` 挪进子项）。这是**结构包装**，不是 vLLM 参数变化。

再加两项人工核对：

- `grep -rn "memcache\|MMC_"` 只应出现在“差异说明”里；
- `grep -rn "promotion_on_hit"` 不应出现在生效命令里（standalone 回填有已知缺陷，默认关）。

---

## 4. 上机验收顺序

1. 池：etcd → master（HA 两份 / 单 master）→ 每台 holder → 查容量（DRAM/SSD 到 节点数×640GiB / ×800GiB）。
2. 引擎：P0 → P1 → D0 → D1；每台 `/health` 通过。
3. router：放在 headless 节点或独立节点（避开已占用的 8000）。
4. 冒烟：`/v1/models` + `1+1=2`（注意 reasoning 模型 `max_tokens` 给 256 以上）。
5. 命中：两条同前缀不同后缀 → P 日志 `kvpool hit tokens`、master `mem_cache_nums_` 增长。

---

## 5. 三个已验证样例

| 样例 | 基线 recipe | 新 recipe | 节点 | 池形态 |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | `ascend_a3_memcache_pool` | `DeepSeek-V4.1-Flash/ascend_a3_memcache_pool_mooncake` | 2（P/D 各 1） | 单 master + 2 holder |
| GLM-5.3 | `ascend_a3_w8a8c8_pd` | `GLM5.3/ascend_a3_w8a8c8_pd_mooncake` | 4（P0/P1/D0/D1） | etcd + 2×master（HA）+ 4 holder |
| GLM-5.3-Flash | `ascend_a3_w8a8_pd` | `GLM-5.3-Flash/ascend_a3_w8a8_pd_mooncake` | 2（P/D 各 1） | 单 master + 2 holder |

---

## 6. 坑清单（都是踩过的）

| 坑 | 处理 |
|---|---|
| 选错基线（只看拓扑） | 用 flag 指纹 + `check_recipe_delta.py`，flag-diffs 必须 0 |
| HA + `--offload_on_evict` | HA 走 oplog，`offload_on_evict` 不生效；用 eager offload |
| holder 晚于 vLLM | holder 必须先起；运行中不要重启 |
| SSD 放到 NFS | holder 脚本拒绝 nfs/nfs4；必须本地盘 |
| 容器内没有 `ss` | 端口检查用 `curl`（master）或 `python3 socket`（holder） |
| 登录 shell 带代理 | curl 加 `--noproxy '*'` |
| reasoning 模型 `content=null` | `max_tokens` ≥ 256 |
| 容量口径 | 640/800 是 GiB；4 台 = 2.5TiB / 3.125TiB（不是 2.56/3.2 TB） |
| router 端口冲突 | 不要跑在 P0/D0/D1（8000/8000–8007 已占） |

---

## 7. 固化产物

| 产物 | 用途 |
|---|---|
| `tools/check_recipe_delta.py` | 基线 vs 新配方的 flag/KV/router 差异检查 |
| `DeepSeek-V4.1-Flash/ascend_a3_memcache_pool_mooncake/` | 2 节点样例（单 master） |
| `GLM5.3/ascend_a3_w8a8c8_pd_mooncake/` | 4 节点样例（HA） |
| `GLM-5.3-Flash/ascend_a3_w8a8_pd_mooncake/` | 2 节点样例（单 master，GLM-5.3-Flash） |
| 本文 | 方法正文；新增模型/拓扑照此执行 |
