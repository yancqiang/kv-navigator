# 变更记录

## 2027-01-01 · point 拆成独立 recipe（88 → 105）

- 上游一个 `preset.json` 里的多个 **point**（页面第二排按钮，如 `135K with PCP16 Prefill` /
  `135K with eager PCP16 Prefill (4K inputs)` / `1M with DCP16 Prefill and DCP8 Decode`）是不同可部署配置，
  但 KV Navigator 一条 recipe 只读 `default_point`，此前另外两个 point 实际用不上。
- 现在按 point 拆分：default point 用裸 preset 名，其余为 `<preset>__<point>`（只改 `default_point`）。
  88 个上游 preset → **105 条 recipe**（A2 26 / A3 31 / A5 48）。
- 新增 `kv_navigator/recipe_points.py`（拆分/钉 point），`tools/recipes_sync.py` 增加 `split` 子命令；
  `fetch` 落盘自动拆分，`check` 新增 `MISSING-POINT` / `POINT-MISMATCH` / `POINT-ORPHAN`。
- 基线条数同步：`selfcheck` 105 recipes / 210 plans；catalog、测试、`recipe_var_map.yaml`
  （`preset_count: 88` + `recipe_count: 105`）、`validate.py`、README/docs 全部更新。

## 2027-01-01 · recipes 按代次分目录

- `recipes/` 由 `<模型>/<recipe>` 改为 `<代次>/<模型>/<recipe>`（A2 / A3 / A5），88 条全部归位：
  A2 24 条、A3 25 条、A5 39 条。`recipe_id` 仍是 `<模型>/<recipe>`，下游调用方无需改 ID。
- 新增 `kv_navigator/generation.py`：代次判定（hardware / 镜像 tag / 目录名）与一致性校验。
  拦截两类事故：代次放错目录（`GEN-DIR-MISMATCH`）、A2/A3 出现 FP8/MXFP 低精度（`PRECISION-A5-ONLY`）。
- 新增 `tools/recipes_sync.py`：`check`（离线校验）、`fetch`（从 recipes.vllm.ai 按代次落盘）、`migrate`（扁平布局归位）。
- 版本矩阵 `recipes/...` 证据路径同步加上代次层；`recipe_var_map.yaml` 的 `source.path` 更新为 `<代次>/<模型>/<recipe>`。
- 文档：`docs/04`、`docs/09`、`README.md` 更新目录口径；`recipes/README.md` 说明禁止跨代次混放。
- 新增 `skills/vllm-recipes-fetch/`：随工具交付的 agent skill（抓取 + 代次校验流程、校验码表、排错红线），
  与 `tools/recipes_sync.py`、`kv_navigator/generation.py` 配套；安装方式见 `skills/README.md`。

## 2026-12-31 · 初始公开仓库整理

- 从内部交付件整理出第一个公开版本 1.0 的可独立运行源码仓库：
  - `kv_navigator/` 内核、`tools/` 辅助工具；
  - `recipes/` 88 条 recipe；
  - `01_知识库补齐/三库一表/`、`01_知识库补齐/版本矩阵/`；
  - `examples/` 输入样例。
- 文档重写为 `docs/` 结构：
  - 项目概述、快速开始、输入与推导、三库一表、环境检查、部署、验收、真机台账、开发测试、限制、脱敏说明；
  - 新增设计思路与备选方案、未改事项与问题清单、构建与发布；
  - 统一术语与验证状态，不再保留内部评审编号和现场路径。
- 许可证：Apache-2.0（`LICENSE`），第三方声明见 `THIRD_PARTY_NOTICES.md`。
- CI：`.github/workflows/ci.yml` 运行数据校验、pytest、recipe 自检和静态端到端回归。
- 构建：已验证 `tools/build_portable.py`（单 exe + zip）和 `tools/build_three.py`（单壳 exe）可在干净源码树上构建。
- 审核：完成自动扫描、人工结构审核、干净副本构建三轮；记录见 `docs/15_三次审核记录.md`。
- 历史：以当前干净工作树重建功能提交；旧的内部引用不再位于 `main` 历史（远端初始化提交保留为父提交）。
- 脱敏：
  - 移除真实 IP、内部镜像仓库、工号/姓名/客户信息；
  - 示例地址统一为 `192.0.2.x` / `10.0.0.x`；
  - 移除真机日志、二进制交付包、第三方参考源码。
- 测试夹具：
  - `kv_navigator/tests/fixtures/sample_plan.yaml` 随仓库提供并脱敏；
  - golden 样例改为从仓库根 `samples/` 读取，样例日志不随仓库分发；
  - 无样例时 6 项依赖样例的测试自动跳过。
- 验证：
  - `pytest kv_navigator`：1081 passed + 6 skipped（无样例）；带样例 1087 passed；
  - `selfcheck`：176 plans / 0 failures；
  - `e2e_regression`：带样例 13 PASS / 0 FAIL / 1 NOT_VERIFIED；无样例 12 PASS / 0 FAIL / 2 NOT_VERIFIED。
