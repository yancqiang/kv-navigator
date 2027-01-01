# recipes（按代次分目录）

```text
recipes/
├─ A2/<模型>/<recipe>/preset.json            910B
├─ A3/<模型>/<recipe>/preset.json            910C
├─ A5/<模型>/<recipe>/preset.json            950DT / 950PR
└─ catalog.yaml                              三级目录（family → model → quant）
```

共 105 条 recipe = 88 个上游 preset + 17 个 point 副本。**一个 point = 一份 recipe**：
页面上第二排按钮（如 `135K with PCP16 Prefill` / `135K with eager PCP16 Prefill (4K inputs)` /
`1M with DCP16 Prefill and DCP8 Decode`）各自是独立可部署配置，落盘为
`<preset>`（default point）和 `<preset>__<point>`（其余 point，只改 `default_point`）。

- 代次口径唯一：910B=A2、910C=A3、950DT/950PR=A5。
- `recipe_id` = `<模型>/<recipe>`，不含代次层；同一模型跨代次时在多个代次目录各有一份。
- **禁止跨代次混放**：FP8 / MXFP8 / MXFP4 / HiF8 只有 A5 支持，A2/A3 的 dtype 矩阵里没有 FP8 计算。
  把 A5 的低精度 recipe 放进 A2/A3 目录，上机会直接报「不支持 FP8」。
- 校验：`python tools/recipes_sync.py check`（E 级必须清零：代次放错、A2/A3 带 FP8·MXFP、catalog 过期、
  多 point 未拆（`MISSING-POINT`）、point 副本 `default_point` 不对（`POINT-MISMATCH`））。
- 抓取：`python tools/recipes_sync.py fetch --url "<recipes.vllm.ai 链接>"`（自动按 point 拆目录），
  落盘后再跑 `python tools/build_recipe_catalog.py` 更新 `catalog.yaml`。
- 老树没有拆 point：`python tools/recipes_sync.py split`（离线、幂等）。
