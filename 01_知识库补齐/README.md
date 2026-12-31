# 知识数据

本目录只放工具运行所需的机器可读数据：

| 路径 | 内容 |
|---|---|
| `三库一表/` | 参数、公式、约束、动作、门禁、场景、硬件、recipe 变量、文档覆盖 |
| `版本矩阵/` | 引擎 / KV 池化 / CANN 参数×版本存活矩阵 |

不含训练数据、现场日志、客户信息或二进制交付物。

## 校验

```bash
python 三库一表/validate.py
# 期望：DATA_OK
```

## 与代码的关系

`kv_navigator/knowledge_base.py` 在仓库根运行时自动加载：

- `recipes/`
- `01_知识库补齐/三库一表/`
- `01_知识库补齐/版本矩阵/`
- `kv_navigator/data/pool_policy.json`、`param_meta.json`、`model_facts.json`

修改数据后，至少运行：

```bash
python -m kv_navigator selftest
python -m pytest kv_navigator -q
```
