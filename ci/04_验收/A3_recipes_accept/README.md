# A3_recipes_accept

> 本目录只放**当前字节已在真机验证通过**的用例，且与 `03_候选/A3_recipes` **字节完全一致**。
> 候选不随仓库分发（见 `../../03_候选/README.md`）；验证记录在 `_verified/`，不放在配方目录内。

## 规则

1. 只放 `_verified/<模型>/<配方>/verified.json` 中 `stale == false` 的用例；
2. `04_验收/A3_recipes_accept/<模型>/<配方>/` 必须等于 `03_候选/A3_recipes/<模型>/<配方>/`；
3. 任何测试期改动都要回写 `02_工具/gen_a3_recipes.py`，重生成后重新验证；
4. 未验证/过期的用例只能留在 `03_候选`；
5. `make_accept.py` 默认拒绝提升没有 fresh verified.json 的用例。

## 当前

- 已验证：**16** 个（见 `_verified/index.csv`）
