---
name: vllm-recipes-fetch
description: 从 recipes.vllm.ai 抓取昇腾 recipe preset，按代次落盘到 recipes/<A2|A3|A5>/<模型>/<recipe>/preset.json，并校验代次一致性（910B=A2、910C=A3、950DT/950PR=A5；FP8/MXFP8/MXFP4/HiF8 只有 A5）。触发词：获取 recipes、抓 recipes、recipes.vllm.ai、recipe 按代次分目录、校验 recipe 代次、A5 配方放到 A3、不支持 FP8 报错。
whenToUse: 用户给出 recipes.vllm.ai 链接/模型名要求同步配方；或要把扁平 recipes 按代次整理；或怀疑某条 recipe 代次放错（上机报「不支持 FP8」）需要定位时。
---

# vllm-recipes-fetch（recipes 抓取 + 代次校验）

KV Navigator 的 recipes 代次流水线。**所有命令在仓库根执行**（含 `tools/recipes_sync.py`、`recipes/`）：

- 抓取 / 校验 / 归位：`tools/recipes_sync.py`（`fetch` / `check` / `migrate`）
- 代次判定与校验规则：`kv_navigator/generation.py`
- 回归：`kv_navigator/tests/test_recipe_generation.py`
- 本地 agent 安装：见 [`skills/README.md`](../README.md)

## 解决什么

- `recipes.vllm.ai/<org>/<repo>` 的昇腾 preset → `recipes/<代次>/<模型>/<recipe>/preset.json`，代次由工具判定，不靠人记。
- 每次落盘/校验都拦两类事故：**代次放错目录**（A5 的配方进 A3）、**A2/A3 出现 FP8/MXFP 低精度**——后者上机会直接报「不支持 FP8」。

## 铁律

1. **代次口径唯一**：910B=A2、910C=A3、950DT/950PR=A5（与 `kv_navigator/recipe_schema.series_of` 同一张表）。
2. **FP8 / MXFP8 / MXFP4 / HiF8 只有 A5 支持**；A2/A3 的 dtype 矩阵里没有 FP8 计算。出现即错，不是"先用着"。
3. **禁止手工建代次目录、手工搬 preset**；归位一律走 `python tools/recipes_sync.py migrate`。
4. **不改上游 preset 内容**：原样落盘，不做裁剪/改写；不猜代次——`GEN-CONFLICT` 必须停下来问人。
5. `--kv-cache-dtype fp8` **不是**错误（官方 A2/A3 配方自己也这么配），只有 `mxfp8/mxfp4` 才是 A5 专属。

## 页面按钮 = preset + point

- **第一排按钮 = preset**：每个对应 `presets/<id>.json`，必须逐个抓；`fetch --model` 遍历全部 `ascend_*`
  （清单取 `.md` 目录与页面 payload 的并集，防目录漏项）。
- **第二排按钮 = point**（如 `135K with PCP16 Prefill` / `135K with eager PCP16 Prefill (4K inputs)` /
  `1M with DCP16 Prefill and DCP8 Decode`）：数据在**同一个** `preset.json` 的 `points` 里，不用单独发请求，
  但**每个 point 是一份独立 recipe**。落盘命名：
  - 池化 recipe 的基准名带层级：`_dram`（默认）/ `_ssd`（三级），如 `ascend_a3_w8a8c8_memcache_dram`；
  - 非池化基准不加后缀，其它 point 用 `__<point>`（如 `ascend_a3_w8a8c8_pd__long_context`），
    `ssd` 这个 point 用 `_ssd`（与 `_dram` 并列，如 `ascend_950dt_w8a8c8_memcache_ssd`）。
  `fetch` 每行打印 `points=...`，`check --verbose` 列出每个 recipe 的 point；老树用 `split` 补齐。
- `preset=baseline` 是页面伪选项（`presets/baseline.json` 返回 404），不是 recipe，按"全部"处理。
- URL 里的 `hardware / variant / strategy / nodes / pd_router / pd_connector / kv_offload` 是**筛选条件**，
  最终只落到某个 preset id；不要按 URL 组合建目录，也不要按 URL 判断"少抓了"。
- 上游模型名与本地目录名可能不同（`zai-org/GLM-5.3` ↔ 本地 `GLM5.3`）：`fetch` 会按归一化名字归到已有目录；
  `check` 出现 `MODEL-DIR-ALIAS` 说明同一模型有两套目录，先合并。

## 工作流

```bash
# 0) 先看现状（扁平布局会报 LAYOUT-FLAT）
python tools/recipes_sync.py check

# 1) 干跑，确认每条会被放到哪个代次目录
python tools/recipes_sync.py fetch --dry-run --url "<recipes.vllm.ai 链接>"

# 2) 真正落盘（--preset 可只抓一条；--force 仅在你确认过误报时用）
python tools/recipes_sync.py fetch --model deepseek-ai/DeepSeek-V4.1-Flash
python tools/recipes_sync.py fetch --url "https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash?...&preset=ascend_a3_memcache_pool"

# 3) 补 point 副本 + 启动脚本（离线、幂等）
python tools/recipes_sync.py split
python tools/recipes_sync.py scripts

# 4) 重建清单与三级目录（catalog.yaml / index.yaml 都是生成物，不要手改）
python tools/recipes_sync.py index
python tools/build_recipe_catalog.py --no-copy

# 5) 校验必须 PASS（E=0）
python tools/recipes_sync.py check

# 6) 回归
python -m pytest kv_navigator/tests/test_recipe_generation.py -q
python -m kv_navigator.selfcheck
```

`--url` 会从链接里取 `org/repo` 和 `preset=` 参数；`--model` 可重复，抓整个模型的全部 `ascend_*` preset。

## 校验码

| code | 级别 | 含义 | 处置 |
|---|---|---|---|
| `GEN-DIR-MISMATCH` | E | 所在代次目录与 hardware/镜像/名字不符 | 用 `migrate` 归位，或 `fetch` 重抓 |
| `PRECISION-A5-ONLY` | E | A2/A3 出现 FP8/MXFP 权重或 MXFP KV cache | 移到 A5 目录；A2/A3 换 w8a8/w4a8 权重 |
| `GEN-CONFLICT` | E | hardware / 镜像 tag / 目录名互相矛盾 | 停手，人工确认上游到底哪个代次 |
| `CATALOG-STALE` | E | `catalog.yaml` 与磁盘 recipe 不一致 | `python tools/build_recipe_catalog.py` |
| `DUPLICATE-RECIPE` | E | 同一 `<模型>/<recipe>` 出现在多个代次目录 | 只留正确代次那一份，另一份删掉 |
| `LAYOUT-FLAT` | E | 还是旧扁平布局 `<模型>/<recipe>` | `python tools/recipes_sync.py migrate` |
| `PRESET-BROKEN` | E | preset.json 读不了 | 重抓该条 |
| `GEN-UNKNOWN` | W | 无 hardware/镜像/名字信号 | 人工确认代次后再落盘 |
| `MODEL-DIR-ALIAS` | W | 同一模型有多个目录（如 `GLM5.3` 与 `GLM-5.3`） | 合并目录后再抓 |
| `MISSING-POINT` | E | 多 point 的 preset 少了 `<preset>__<point>` 或 `_ssd` 副本 | `python tools/recipes_sync.py split` |
| `MISSING-SCRIPTS` | E | recipe 目录只有 preset.json、没有启动脚本 | `python tools/recipes_sync.py scripts` |
| `INDEX-STALE` | W | `recipes/index.yaml` 与磁盘条数不一致 | `python tools/recipes_sync.py index` |
| `POINT-MISMATCH` | E | point 副本的 `default_point` 与目录名不符 | 重跑 `split`（会保留已有目录，需先删错的那份） |
| `POINT-ORPHAN` | E | 只有 point 副本，缺基准目录 | 补基准或删掉副本 |
| `NO-HARDWARE` | W | preset 没 `hardware` 字段 | 仅记录；代次靠镜像/目录名推断 |
| `KV-FP8-DTYPE` | I | A2/A3 带 `--kv-cache-dtype fp8` | 官方配方如此，不拦 |

## 新增条数会动基线条数（当前 118 = 101 preset + 17 point 副本）

`fetch` 新增 recipe 后会打印待同步清单，逐项改完再跑测试：
`01_知识库补齐/三库一表/kb/recipe_var_map.yaml`（`preset_count` / `recipe_count`）、`01_知识库补齐/三库一表/validate.py`、
`kv_navigator/tests/test_recipe_picker.py`、`kv_navigator/tests/test_recipe_generation.py`、
`tools/build_recipe_catalog.py`、`README.md` / `docs/04` / `recipes/README.md`。

## 排错

- **SSL 报错**：办公网走代理证书，工具内部已 `verify=False`（与其它抓取工具同口径），不要改成 `True`。
- **`没有可抓的 ascend preset`**：该模型上游没有昇腾配方，或 `--preset` 名字写错（先跑不带 `--preset` 的 dry-run 看清单）。
- **`SKIP 代次无法判定`**：preset 缺 `hardware`、镜像无代次 tag、名字也无 `a2/a3/a5/910b/910c/950`，不要硬塞，问人。
- **上游内容有更新（dry-run 显示"将写入"）**：是 `source.revision` 漂移，属正常；要更新就整条重抓，不要手工改字段。

## 不要做

- 不要把 A5 的 recipe 复制到 A3 目录"先用着"——上机必报「不支持 FP8」。
- 不要手改 `recipes/catalog.yaml`（生成物）。
- 不要在上游扁平 recipes 源里手工加代次目录：仓库 `recipes/` 由 `build_recipe_catalog.py` 按代次归位。
