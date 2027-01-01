# 03_候选

> 候选变体由 `02_工具/gen_a3_recipes.py` 从官方 recipes 生成，**已随仓库分发**（50 个：25 recipe × mooncake/memcache）。
> `04_验收` 是其中真机验证通过的子集，两者逐字节一致。
> 基础 recipe 在仓库根 `recipes/A2|A3|A5/`（官方脚本原样）。
> 候选：`A2_recipes`（48）、`A3_recipes`（50）、`A5_recipes`（78）。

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
- `make_accept.py` 默认拒绝提升没有 fresh verified.json 的用例。
