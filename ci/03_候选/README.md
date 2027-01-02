# 03_候选

> 候选变体由 `02_工具/gen_a3_recipes.py` 从官方 recipes 生成，**已随仓库分发**（A3 166 个：83 recipe × mooncake/memcache）。
> `04_验收` 是其中真机验证通过的子集，两者逐字节一致。
> 基础 recipe 在仓库根 `recipes/A2|A3|A5/`（官方脚本原样）。
> 候选：`A2_recipes`（68）、`A3_recipes`（166）、`A5_recipes`（170）。
> 池服务容器的 die 数按代次生成：**A2/A5 = 8 die，A3 = 16 die**（`GEN_CFG`）。

## 重新生成（仓库内自包含）

```bash
export KVN_RECIPES_SRC=$PWD/recipes
export KVN_RECIPES_DST=$PWD/ci/03_候选/A3_recipes
python ci/02_工具/gen_a3_recipes.py --gen A2   # 或 A3 / A5 / all
python ci/02_工具/make_accept.py
python ci/02_工具/diff_chain.py --accept-root ci/04_验收/A3_recipes_accept   # FAIL=0 才算通过
```

## 规则

- 未验证/过期的用例只能留在本目录；
- 只有 `_verified/<模型>/<配方>/verified.json` 中 `stale == false` 的用例才允许进入 `04_验收`；
- `make_accept.py` 只提升 `06_验证/<run>/<模型>/<配方>/result.json` 里 `verdict == PASS` 的用例，非 PASS / 候选缺失 / hash 漂移一律不提升。
