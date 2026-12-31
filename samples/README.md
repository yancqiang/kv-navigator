# 验收样例（不随仓库分发）

`kv_navigator/acceptance/golden_cases.yaml` 使用外部验收样例验证判定器。样例日志体积大、可能含现场信息，
因此仓库只保留本说明，不包含日志。

## 目录结构

把样例放到仓库根的 `samples/` 下：

```text
samples/
  README.md
  04_样例日志_128K_5case/
    mooncake_5G/
    mooncake_20G/
    mooncake_50G/
    UCM_64G/
    ...
  05_样例日志_1M_mooncake100G/
  07_样例日志_memcache_11.19/
    s1_320G/
    s2_800G/
    ...
  aisbench/
```

`kv_navigator/acceptance/golden_cases.yaml` 的 `dir` / `nopool_dir` 相对 `samples/`；`aisbench:` 前缀相对
`samples/aisbench/`。

## 运行

```bash
python -m kv_navigator.acceptance.golden
# 输出 golden_report.md / golden_report.json
```

没有样例时：

- `pytest kv_navigator` 自动跳过 6 项依赖样例的测试；
- golden 返回 `not_available`，不会伪造 PASS。

## 注意

- 不要把真实客户名、内部 IP、凭据或大体积日志提交到仓库；
- 样例只用于判定器自测，不参与生产部署。
