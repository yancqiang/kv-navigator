# 变更记录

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
