# 第三方组件声明

本项目整体采用 **Apache License 2.0**（见 `LICENSE`）。以下为随仓库分发的第三方组件及其许可证。

## kvpool_envcheck

- 位置：`kv_navigator/environment_check/vendor/kvpool_envcheck/`
- 来源：<https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck>
- 上游 commit：`d74134525104d95262a61d1970d44152cb2c281a`
- 许可证：Apache-2.0
- 许可证全文：`kv_navigator/environment_check/vendor/LICENSE-vllm-ascend`
- 说明：作为容器内环境检查的 vendored 组件保留；修改请遵循 Apache-2.0 的 NOTICE/修改说明要求。

## Python 依赖

- PyYAML：MIT License。
- pytest / Playwright（仅开发测试）：各自许可证见其发行包。

## Recipe 与配置样例

`recipes/` 中的配置样例来自公开/官方配置示例的整理，使用时请自行确认上游模型的许可与使用条款。
本仓库不包含 NVIDIA 参考仓库源码，也不包含内部交付包或现场日志。
