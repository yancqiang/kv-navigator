# recipes（按代次分目录）

```text
recipes/
├─ A2/<模型>/<recipe>/preset.json      910B
├─ A3/<模型>/<recipe>/preset.json      910C
├─ A5/<模型>/<recipe>/preset.json      950DT / 950PR
└─ catalog.yaml                        三级目录（family → model → quant）
```

- 代次口径唯一：910B=A2、910C=A3、950DT/950PR=A5。
- `recipe_id` = `<模型>/<recipe>`，不含代次层；同一模型跨代次时在多个代次目录各有一份。
- **禁止跨代次混放**：FP8 / MXFP8 / MXFP4 / HiF8 只有 A5 支持，A2/A3 的 dtype 矩阵里没有 FP8 计算。
  把 A5 的低精度 recipe 放进 A2/A3 目录，上机会直接报「不支持 FP8」。
- 校验：`python tools/recipes_sync.py check`（E 级必须清零：代次放错、A2/A3 带 FP8·MXFP、catalog 过期）。
- 抓取：`python tools/recipes_sync.py fetch --url "<recipes.vllm.ai 链接>"`，落盘后再跑
  `python tools/build_recipe_catalog.py` 更新 `catalog.yaml`。
