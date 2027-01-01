# 验证记录

每个用例一份 `verified.json`：

| 字段 | 含义 |
|---|---|
| `status` | `PASS` / `BLOCKED` |
| `content_hash` | 该用例目录（除 `_verified`）的 sha256，必须与当前 `04_验收` 目录一致 |
| `stale` | `false` 才允许作为 CI 基准；字节变了必须重验 |
| `verified_at` | 真机验证日期 |
| `source_result` | 内部运行目录（不随仓库分发，仅作溯源） |

`index.csv` 是 16 个用例的汇总索引。
