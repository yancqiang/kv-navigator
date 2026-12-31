# 参数×版本矩阵

用于判断 plan 中的参数在目标镜像版本上是否仍然存在：

| 文件 | 参数数 | 覆盖 |
|---|---:|---|
| `vllm_ascend_params.yaml` | 183 | 引擎启动参数、环境变量 |
| `kv_pool_params.yaml` | 113 | KV 池化（MemCache / Mooncake / 连接器） |
| `cann_params.yaml` | 31 | CANN 参数 |

## 加载方式

`kv_navigator/knowledge_base.py` 按文件名前缀加载 `*_params.yaml`。版本矩阵的 schema 为 `version-matrix/1.0`。

生成时：

- `absent` → BLOCK，并提示替代参数；
- `unknown` → WARN；
- 镜像新于矩阵基线 → WARN/按基线口径检查。

## 维护

- 新增/删除参数时，同步更新对应 YAML 和 `kv_navigator/data/param_meta.json`（如涉及）。
- 修改后运行：

```bash
python -m pytest kv_navigator -q
python -m kv_navigator.selfcheck
```

- 不把内部镜像标签、内部地址或客户信息写入矩阵；示例版本使用公开 tag。
