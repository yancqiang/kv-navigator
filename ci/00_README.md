# A3 验收用例与 CI 基线

> 本目录是 KV Navigator 的 **A3（910C）验收用例基线**：配方生成器、对拍工具、方法文档，以及真机验证通过的 16 个用例。
> 用例与 `03_候选` 生成物**字节一致**；只有 `verified.json.stale == false` 的用例才允许进入 `04_验收`。

## 目录

| 路径 | 内容 |
|---|---|
| `01_方法/` | 三层基准链、从测试目录生成 recipe、加池方法、A/B 验证手册 |
| `02_工具/` | `gen_a3_recipes.py`、`make_accept.py`、`diff_chain.py`、`check_recipe_delta.py`、`match_recipe.py` |
| `03_候选/` | 候选变体：`A2_recipes`（48）、`A3_recipes`（50）、`A5_recipes`（78） |
| `04_验收/A3_recipes_accept/` | **16 个已验证用例**（字节拷贝）+ `_verified/` 记录 |

## 用例怎么跑

```bash
cp -a 04_验收/A3_recipes_accept/<模型>/<配方> /mnt/share_space/<run>/
vi 00_env.sh                 # 只改 NODE_IPS（+ 必要时 IFACE_NAME/MODEL_PATH）
bash steps/01_pool-config.sh <MASTER_IP>
bash steps/02_pool-master... # 或 meta
bash steps/03.._pool-holder...   # 每台
bash steps/0N_pool-check.sh <MASTER_IP> [holder 数]
bash P0.sh / D0.sh / single_node.sh / node0.sh
bash router.sh（如有）
curl /v1/models → warmup 3 → 1+1
```

## 怎么重新生成候选

基础 recipe 在仓库根 `recipes/A2|A3|A5/`（官方脚本原样）；生成 A2/A3/A5 候选：

```bash
export KVN_RECIPES_SRC=$PWD/recipes
export KVN_RECIPES_DST=$PWD/ci/03_候选/A3_recipes
python ci/02_工具/gen_a3_recipes.py
python ci/02_工具/make_accept.py
python ci/02_工具/diff_chain.py --accept-root ci/04_验收/A3_recipes_accept   # FAIL=0 才算通过
```

## 验证状态

- 16 个用例：12 个完整跑通 + 4 个 4 台拆分（纯 P + 纯 D 都过）；
- GLM5.3 `core_python` ×2 为 **BLOCKED**（1M `max-model-len` 超 A3 KV；FP8 权重 A5 专用），只在候选；
- 4 个未重验用例（DS4-Flash mixed、GLM-5.3-Flash ×3）只在候选，不进 accept。

## 规则

1. `04_验收` 只放当前字节真机验证通过的用例；未验证/过期只能留 `03_候选`；
2. accept 与候选**字节 0 差异**；验证记录放 `_verified/`，不进配方目录；
3. 任何测试期改动回写 `02_工具/gen_a3_recipes.py`，重生成后重新验证；
4. 生成器修复必须是模型族/拓扑/池类型/镜像版本的通用规则，禁止用例名特判。
