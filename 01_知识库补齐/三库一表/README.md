# 三库一表 · 机器可读数据

本目录把参数、公式、约束、场景、硬件、recipe 变量和官方文档覆盖情况整理成
`yaml.safe_load` 可直接读取的 YAML，供 KV Navigator 内核加载。

- 所有文件均为 UTF-8 无 BOM、LF 换行。
- 校验：在本目录运行 `python validate.py`；全部通过输出 `DATA_OK` 并返回 0，否则逐条列错并返回 1。
- 纪律：每个数字能回到来源章节；来源里找不到的字段留 `null`，不做推测填补。

## 1. 文件一览

| 文件 | 内容 | 条数 |
|---|---|---:|
| `rules/params.yaml` | 七族具名参数 | 79 |
| `rules/formulas.yaml` | 取值公式 | 34 |
| `rules/constraints.yaml` | 硬约束、互斥、依赖、成套开关、对齐 | 45 |
| `rules/playbook.yaml` | 高杠杆调优动作 | 11 |
| `rules/gates.yaml` | 门禁编号 V01–V17 | 17 |
| `kb/scenes.yaml` | 业务场景与负载字段映射 | 4 |
| `kb/hardware.yaml` | A2 / A3 / A5 机型事实 | 3 |
| `kb/recipe_var_map.yaml` | recipe 变量名 | 62 |
| `kb/docs_coverage.yaml` | 官方文档是否含可执行命令 | 59 |

各规则文件的 `sources` 段记录来源文档的 SHA-256；来源更新后可对照复核。

## 2. 字段说明

### rules/params.yaml

| 字段 | 含义 |
|---|---|
| `id` | 参数编号 |
| `family` / `title` | 所属族与中文名称 |
| `name` | 参数名；命令行参数带 `--`，配置键只写键名 |
| `kind` | `cli` / `env` / `config_key` / `master_flag`；推导量与 recipe 特性字段为 `null` |
| `side` | 配在引擎、Mooncake、连接器、MemCache、推导或 Recipe 侧 |
| `default` | 来源明确写出的默认值；其余为 `null` |
| `example_value` | 参数表里的样例取值，不是默认值 |
| `applies` | 适用模型或硬件条件，没有则为 `null` |
| `restart` | 修改后需要重启的对象；`restart_raw` 保留原文 |
| `value_domain` / `inputs` / `algorithm` | 类型/取值域、需要的输入、取值算法 |
| `doc` / `section` | 出处 |

按族：甲 8、乙 5、丙 7、丁 12、戊 8、己 7、庚 32。
按侧：引擎 26、Mooncake 27、连接器 10、MemCache 8、推导 6、Recipe 2。

### rules/formulas.yaml

`expr` 是公式的人工转写，用于展示和核对，不是可直接求值的表达式；内核按 `id` 自行实现。
容量、块数、并发三类公式是恒等式，可代入实测值复算；水位、租约、迁移并发、预取深度是经验式，需要一轮压测校准。

### rules/constraints.yaml

`kind` 取值：`equality`、`mutual_exclusion`、`requires`、`alignment`、`forbidden`。
`level`：`BLOCK`（应拦截）或 `RISK`（警告）。级别是按违反后的现象归纳的，不是来源原文的字段。

### rules/playbook.yaml

包含十一项动作、四类指标不达标时的动作序列、整轮调参收敛判据、命中率现象与动作、三级重启对象。

### kb/scenes.yaml

四个业务场景及负载字段映射。部分字段（如 `output_len_max`、`concurrency_*`、绝对 SLA 门限）来源没有数值，保留为 `null`。

### kb/hardware.yaml

| 机型 | 每机物理卡 | 每机逻辑 NPU | 主机内存（GB） | 单卡 HBM（GB） |
|---|---:|---:|---:|---:|
| A3 | 8 | 16 | 3072（仅 3.0T 机型） | 128（推算） |
| A5 | `null` | `null` | `null` | 96 |
| A2 | `null` | `null` | `null` | `null` |

A2/A5 的完整机型规格在来源中不齐全；实际部署应以现场采集值为准。

### kb/recipe_var_map.yaml

对 88 个 `preset.json` 的 `argv` / `docker_argv` / `env` 扫描 `$变量名` 得到：

- `role_hint`：`P` / `D` / `common`，按命名和出现位置推断；
- `definition`：`external_input` 表示需要现场提供；其余为 preset 内赋值、默认值或系统环境变量；
- `example_recipe` / `example_usage`：首次出现的 recipe 与上下文；
- `example_value`：仅当 preset 写成 `${变量:-默认值}` 时有值。

### kb/docs_coverage.yaml

`has_command` 的判定标准：任一代码块出现行首 `docker run` 或 `vllm serve`。
当前 59 篇中 31 篇含命令，28 篇不含（多数是已停止支持模型的说明页或目录页）。

## 3. 使用注意

- 公式与约束的 `expr` 是给人看的写法，内核求值需按 `id` 实现。
- `params.yaml` 中 `kind=null` 的 8 项不是可配置开关：6 项是推导量，2 项是 recipe 特性字段。
- recipe 变量表里少量是 preset 脚本内部 shell 变量，`definition` 可区分。
- `gates.yaml` 只保留了 V01–V17 编号；部分条目在来源中没有完整定义，不能当作已落地门禁使用。
