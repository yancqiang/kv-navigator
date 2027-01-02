# recipes（代次 × 部署形态 × 池）

目录名自解释：**带不带池、哪个后端、DRAM 还是 SSD**，看名字就能答。

```text
recipes/
├─ A2/<模型>/<recipe>/preset.json      910B
├─ A3/<模型>/<recipe>/preset.json      910C
├─ A5/<模型>/<recipe>/preset.json      950DT / 950PR
├─ index.yaml                          自解释清单（形态/池/层级/基准/same_launch）
└─ catalog.yaml                        三级目录（family → model → quant）
```

共 202 条 = 173 个上游 preset + 29 个 point 副本。

## 1. 命名规则

```text
<上游 preset id>[_<dram|ssd>][__<point>]
```

| 你关心 | 看哪 | 例子 |
|---|---|---|
| 带不带池 | 有没有 `memcache` / `mooncake` | `ascend_a3_w8a8c8_pd`（无池） |
| 哪个后端 | `memcache` / `mooncake` | `ascend_a3_w8a8c8_memcache_dram` |
| DRAM 还是 SSD | 结尾 `_dram` / `_ssd` | `ascend_950dt_w8a8c8_memcache_ssd` |
| 哪个负载点 | `__<point>` | `ascend_a3_w8a8c8_pd__long_context` |

- **无池的 recipe 不加后缀**（`ascend_a3_w8a8c8_pd`）。
- **池化的一律带层级**：`_dram`（二级，默认）或 `_ssd`（三级）；`_dram` / `_ssd` 是并列关系，不是叠加。
- 上游 id 不动，只追加后缀 → 不与页面 `preset=` 脱节，也不撞名（`<基准>_<池>` 会撞，见 §5）。

真实对照（GLM-5.3 / A3）：

```text
ascend_a3_w8a8c8_single                 无池 · 单机共置
ascend_a3_w8a8c8_colocated              无池 · 多机共置
ascend_a3_w8a8c8_pd                     无池 · P/D 分离（默认 point=standard）
ascend_a3_w8a8c8_pd__input_4k           无池 · P/D 分离 · 4K 输入 point
ascend_a3_w8a8c8_pd__long_context       无池 · P/D 分离 · 1M 长上下文 point
ascend_a3_w8a8c8_memcache_dram          池 · MemCache · DRAM
```

## 2. 部署形态词表（对应上游 `strategy`）

| 名字里的形态 | 上游 `strategy` | 含义 |
|---|---|---|
| `single` | `single_node_tp / tep / dep` | 单机共置，一台跑完整模型 |
| `colocated` | `multi_node_tp / tep / dep` | **多机共置**（每台一个完整副本，P/D 不分离） |
| `pd` | `pd_cluster` | P/D 分离（P 池 + D 池 + router） |
| `deepinfer` / `pcp8` / `wide_ep` / `1m` / `dp16` | 同上 | 预填/EP/上下文/并行的**变体词**，不是形态 |

> `colocated` 不是单机；`memcache` / `mooncake` 不是形态，是池。

## 3. 池词表

| 名字 | 池 | 层级 |
|---|---|---|
| 无 | 不加池 | HBM |
| `_memcache_dram` | MemCache standalone | HBM → DRAM |
| `_memcache_ssd` | MemCache + 块设备 | HBM → DRAM → SSD |
| `_mooncake_dram` | Mooncake standalone（etcd + master + holder） | HBM → DRAM |
| `_mooncake_ssd` | Mooncake + holder SSD | HBM → DRAM → SSD |

## 4. 池化 recipe ↔ 基准（全 44 条）

名字表达**家族**，不表达**等价**：`same_launch=false` 表示池化版改了 vLLM 启动参数，不能当"基准 + 池"理解。

### A 类：逐参数等价（`same_launch = true`）

| 池化 recipe | 基准 |
|---|---|
| `ascend_a2_memcache_pool_dram` / `_ssd` | `ascend_a2_w4a8_pd` |
| `ascend_950dt_deepinfer_memcache_dram` | `ascend_950dt_deepinfer` |
| `ascend_950dt_memcache_pool_dram` / `_ssd` | `ascend_950dt_deepinfer` |

### B 类：只差 decode 进程模型（`same_launch = false`；差 `--pipeline-parallel-size 1`、`--data-parallel-size-local 1`）

| 池化 recipe | 基准 |
|---|---|
| `ascend_a2_w8a8c8_memcache_dram` | `ascend_a2_w8a8c8_pcp` |
| `ascend_a3_w8a8c8_memcache_dram` | `ascend_a3_w8a8c8_pd` |
| `ascend_950dt_w8a8c8_memcache_dram` / `_ssd` | `ascend_950dt_w8a8c8_pd` |
| `ascend_a3_w4a8_memcache_dram` | `ascend_a3_w4a8_8p8d` |
| `ascend_a5_mxfp_memcache_dram` | `ascend_a5_mxfp_4p4d` |
| `ascend_a2_w8a8_memcache_pd_dram` | `ascend_a2_w8a8_pd` |
| `ascend_a3_w8a8_memcache_pd_dram` | `ascend_a3_w8a8_pd` |
| `ascend_a5_w8a8_mxfp8_memcache_pd_dram` | `ascend_a5_w8a8_mxfp8_pd` |

### C 类：差异较大（`same_launch = false`，**不能按"基准 + 池"理解**）

| 池化 recipe | 最近基准 | 主要差异 |
|---|---|---|
| `ascend_950dt_w8a8c8_memcache_1m_dram` / `_ssd` | `ascend_950dt_w8a8c8_pd__long_context` | TP 1↔8、DP 16↔2、PCP |
| `ascend_950dt_memcache_pcp8_dram` / `_ssd` | `ascend_950dt_deepinfer` | `max-num-seqs` 64↔86 |
| `ascend_950dt_memcache_wide_ep_dram` / `_ssd` | `ascend_950dt_deepinfer` | DP 16↔8、`max-num-seqs` |
| `ascend_950dt_mooncake_pool_dram` | `ascend_950dt_deepinfer` | `max-num-seqs` |
| `ascend_a3_memcache_pool_dram` / `_ssd` | `ascend_a3_w4a8_pd` | 台数 2↔1、PCP |
| `ascend_a3_memcache_dp16_dram` / `_ssd` | `ascend_a3_w4a8_pd__dp16` | 台数 2↔1、PCP |

## 5. 为什么不用 `<基准>_<池>` 全量改名

同一个基准会对应多条不同池化形态，改完会撞名、丢区分词：

| 上游名 | 若改成 `基准_池` | 结果 |
|---|---|---|
| `ascend_950dt_deepinfer_memcache` | `ascend_950dt_deepinfer_memcache` | — |
| `ascend_950dt_memcache_pool` | `ascend_950dt_deepinfer_memcache` | **撞** |
| `ascend_950dt_memcache_pcp8` | `ascend_950dt_deepinfer_memcache` | **撞** |
| `ascend_950dt_memcache_wide_ep` | `ascend_950dt_deepinfer_memcache` | **撞** |

所以采用"上游 id + 层级后缀"，基准关系放 `index.yaml`。

## 6. 清单 `recipes/index.yaml`（自解释的唯一入口）

由 `python tools/recipes_sync.py index` 生成，`check` 校验（`INDEX-STALE`）：

```yaml
- recipe_id: DeepSeek-V4.1-Flash/ascend_950dt_memcache_pool_dram
  gen: A5
  model: DeepSeek-V4.1-Flash
  upstream_preset: ascend_950dt_memcache_pool
  form: pd
  pool: memcache
  pool_mode: existing
  tier: dram
  base: DeepSeek-V4.1-Flash/ascend_950dt_deepinfer
  same_launch: true
  points: [dram, ssd]
  default_point: dram
```

## 7. 怎么查

```bash
ls recipes/A3/GLM5.3/ | grep a3_w8a8c8_pd                          # 无池 / 带 point
ls recipes/A5/GLM5.3/ | grep memcache                              # 池化：_dram / _ssd
python tools/recipes_sync.py check --verbose | grep memcache       # points= 与 default=
grep -l '"default_point": "long_context"' recipes/A3/GLM5.3/*/preset.json
```

页面 point ↔ 目录（GLM-5.3 / A3 PD）：

| 页面 point | 目录后缀 | `default_point` |
|---|---|---|
| `135K with PCP16 Prefill`（默认） | 无 | `standard` |
| `135K with eager PCP16 Prefill (4K inputs)` | `__input_4k` | `input_4k` |
| `1M with DCP16 Prefill and DCP8 Decode` | `__long_context` | `long_context` |

## 8. 生成候选（`ci/03_候选`）

| base 形态 | 候选动作 | 候选名 |
|---|---|---|
| 不带池 | 加 `AscendStoreConnector` + 池服务端 | `<base>_<pool>` |
| 官方带池（A/B/C） | **复用** connector（只改 `backend`），只补服务端 | `<base>__ci_<pool>` |

- 不要拿池化 recipe 剥池冒充基准（C 类会错），也不要拿基准加池冒充池化 recipe（B/C 类 decode 不同）。
- 候选启动顺序固定：**池 → 等就绪（`Successfully initialized Memcache` / master-holder 端口）→ vLLM**。

## 9. 规则

- **代次口径唯一**：910B=A2、910C=A3、950DT/950PR=A5。
- `recipe_id` = `<模型>/<recipe>`（不含代次层）。
- **禁止跨代次混放**：FP8 / MXFP8 / MXFP4 / HiF8 只有 A5 支持；A5 的低精度 recipe 放进 A2/A3 上机会报「不支持 FP8」。
- 每个 recipe 目录必须有 `preset.json` + 启动脚本（`P*.sh`/`D*.sh` 或 `single_node.sh`）；缺脚本 `check` 报 `MISSING-SCRIPTS`。
- 校验：`python tools/recipes_sync.py check`（E 级清零）。
- 抓取：`python tools/recipes_sync.py fetch --url "<recipes.vllm.ai 链接>"`；补脚本：`python tools/recipes_sync.py scripts`；
  重建清单/目录：`python tools/recipes_sync.py index` + `python tools/build_recipe_catalog.py --no-copy`
  （**不要**用不带 `--no-copy` 的，会从知识库覆盖 fetch 下来的内容）。
- 老树补 point：`python tools/recipes_sync.py split`（离线、幂等）。
