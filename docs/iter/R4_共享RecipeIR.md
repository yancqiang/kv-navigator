# R4 共享 Recipe IR

> 目标：让"生成器输出"与"kv_navigator 输出"收敛到**同一个 IR + 同一份渲染器**，而不是两套模板靠人工对齐。

## 1. 关键发现：405 候选 = 202 基线 recipe × 池后端

| 事实 | 证据 |
|---|---|
| 405 个候选**全部**有 `_delta.json` | 扫描 405/405 |
| `_delta.derived_from` **全部**能解析到知识库 202 条基线 recipe | 405/405，无 miss |
| 候选名 = 基线名 + `_memcache/_mooncake`（已带池则 `__ci_<pool>`） | `gen_a3_recipes.cand_name` |
| 候选里的引擎脚本（P*/D*/single_node）来自基线 recipe 原样拷贝 | 生成器只注入池 env / connector |

**结论**：`ci/03_候选` 不是独立配方集，而是"基线 recipe × 池后端"的派生矩阵。所以 IR 只需 4 个字段。

## 2. IR 定义

```python
case_ir(generation, base_recipe, pool) -> {
  "schema": "kv_recipe_case/v1",
  "generation": "A2|A3|A5",
  "model": "<model>",
  "base_recipe": "<recipe>",
  "pool": "memcache|mooncake",
  "case_name": "<cand_name(base_recipe, pool)>",
}
```

IR → 用例树是**确定性函数**：同一 IR + 同一生成器 + 同一 recipes 语料 → 同一棵树。

## 3. 实现（`kv_navigator/recipe_case/`）

| 模块 | 作用 |
|---|---|
| `emit.case_ir()` | 构造 IR（含候选名推导，与生成器同口径） |
| `emit.emit_case(ir, out, compat=())` | 导入 `ci/02_工具/gen_a3_recipes.py` 作为库，注入代次/目标目录全局，发射用例树 |
| `emit.list_base_recipes(gen)` | 列出基线 recipe（`<model>/<recipe>`） |
| `emit.recipe_module()` | 按路径导入生成器（模块级全局按代次注入） |

设计取舍：

1. **不重写第二套模板**：`gen_a3_recipes.py` 已包含 40+ 个渲染函数（池配置、master/holder 步骤、env 接线、
   docs、preset 补丁）。重写等于复制一份会漂移的实现——这正是"两套渲染器必须收敛"的根因。
2. **生成器作为库**：`importlib` 按路径导入，注入 `SRC_A3 / DST / DRAM_PER_SERVER / SSD_PER_SERVER /
   DRAM_PER_DIE_GB / DIES_PER_SERVER / CURRENT_GEN`，与 `main()` 的口径一致。
3. **point 副本**：只有 `preset.json` 的 recipe 先 `render_point_scripts()` 渲染引擎脚本，再走同一套加池流程。
4. **只写目标目录**：`DST` 由调用方给，禁止指向 `ci/03_候选`（标签只读）。

## 4. 验证

```
python - <<'PY'
from kv_navigator.recipe_case import case_ir, emit_case
ir = case_ir("A3", "DeepSeek-V4.1-Flash/ascend_a3_w4a8_pd", "memcache")
res = emit_case(ir, tmp, verify=True)
PY
→ files: 23   verify: True   ctx: {n_hosts: 2, pool: memcache, image: quay.io/ascend/vllm-ascend:v0.34.0rc1-a3}
```

- 单例发射 23 个文件，生成器自检 `verify(res)` 为 True（池配置/端口/连接器一致性通过）。
- 全量 405 发射由 `tools/label_diff.py --all` 驱动（R5/R7）。

## 5. 出口判据

- [x] IR 四字段可唯一确定用例（405/405 有 derived_from + pool）
- [x] 发射器复用同一渲染器，单例自检通过
- [x] 只写目标目录，不触碰 03/04
