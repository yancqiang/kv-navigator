# A3_recipes_accept

> 本目录是**已验证用例**，与 `A3_recipes` **字节完全一致**（硬约束）。
> 验证记录在 `_verified/`，不放在配方目录内，否则会破坏字节一致。

## 规则

1. 只放 `06_验证/<run>/<模型>/<配方>/result.json` 中 `verdict == PASS` 的用例；
2. `04_验收/A3_recipes_accept/<模型>/<配方>/` 必须等于 `03_候选/A3_recipes/<模型>/<配方>/`；
3. 任何测试期改动都要回写 `02_工具/gen_a3_recipes.py`，重生成后重新验证；
4. `verified.json.content_hash` 与当前目录哈希不一致 = stale，不得作为 CI 基准。

## 当前（20270101_a3_new_cases）

- 已提升：**2** 个用例（见 `_verified/index.csv`，共 18 条记录）
- 未提升：1 个（非 PASS / 候选缺失 / hash 漂移）
