# KV Navigator

> 当前版本：**1.0.0**（第一个公开版本）

KV Navigator 是一个**离线配置生成器**：输入已知的集群、模型和业务信息，输出一套可执行的
KV 池化方案与交付脚本。

```text
输入（7 项已知信息 + 可改默认值）
  → plan.yaml（每个值带来源）
  → 三件套：
      01 环境检查
      02 部署脚本
      03 验收脚本 + 判定器
  → PASS / RISK / BLOCK 报告
```

## 特性

- **确定性推导**：三库一表 + 版本矩阵驱动，不依赖在线服务；AI 不参与门禁和正式取值。
- **模板化生成**：未命中官方 recipe 时，按 **serve / pool / router / env 四层正交模板** 选最近模板（P/D 可分侧），再用 34 条规则魔改 + 修复环收敛；每个参数都有 `origin`，可追到模板或规则。
- **Recipe 匹配**：内置 202 条 recipe（173 个上游 preset，一个 point 一份 recipe），支持精确/模糊/基础三级匹配，也支持显式指定 `recipe_id`。
- **池化策略**：MemCache / Mooncake standalone；二级（HBM+DRAM）/ 三级（+SSD）；P/D 分离与合并部署。
- **三件套生成**：环境检查（宿主机 + 容器内）、部署脚本（容器/池进程/serve/编排/收集）、验收脚本（W0–W5 + 判定器）。
- **三个界面**：分步向导 / 智能单页 / 工作台，每个界面可切快速、推荐、高级三种能力档；另有 CLI。
- **可离线打包**：Windows 免安装 exe（PyInstaller onedir），不要求目标机器安装 Python。

> 设计思路与备选方案见 [`docs/12_设计思路与备选方案.md`](docs/12_设计思路与备选方案.md)；
> 模板化生成（宗旨/三轮设计/四层模板）见 [`docs/16_模板化生成实施方案.md`](docs/16_模板化生成实施方案.md)；
> 真机排期与预检见 [`docs/17_真机验证排期.md`](docs/17_真机验证排期.md)；
> 未改事项与问题见 [`docs/13_未改事项与问题清单.md`](docs/13_未改事项与问题清单.md)；
> 构建与发布见 [`docs/14_构建与发布.md`](docs/14_构建与发布.md)；
> 三轮审核记录见 [`docs/15_三次审核记录.md`](docs/15_三次审核记录.md)。

## 快速开始

要求：Python 3.12+、PyYAML。

```bash
# 本地界面（127.0.0.1 + 随机 token）
python -m kv_navigator serve

# 输入 → 方案
python -m kv_navigator plan --input examples/input_glm53_a3_4node.json --out plan.yaml

# 方案 → 三件套
python -m kv_navigator gen --plan plan.yaml --out bundle

# 内置自检
python -m kv_navigator selftest
python -m kv_navigator.selfcheck

# 全量单元测试
python -m pytest kv_navigator -q

# 端到端回归（生成 5 组三件套并跑静态门禁）
python tools/e2e_regression.py
```

> `python -m kv_navigator selftest` 是轻量 unittest 发现；全量口径以 `pytest kv_navigator` 为准。

### 模板化生成（四层模板）

```bash
# 1) 从 recipes/ 构建四层模板注册表（确定性；--check 只校验）
python tools/build_template_registry.py

# 2) 合成模板 CI（静态 + 形态类，不占卡）
python tools/template_ci.py --check

# 3) 分侧 leave-one-out（隐藏一条 recipe 重建，量化可恢复性）
python tools/leave_one_out.py --limit 20

# 4) 三档：standard 保持模板原值；high/low 应用偏好规则
python -m kv_navigator plan --input examples/input_glm53_a3_4node.json --tier low --out plan_low.yaml
```

> 未命中官方 recipe 时，工具按 `serve / pool / router / env` 四层模板选最近模板（P/D 可分侧），
> 再跑 34 条规则并进入修复环；plan 的 `metadata.template` / `metadata.origins` / `metadata.repair_log`
> 记录用了哪条模板、每个参数从哪来、修了什么。
> `--tier` 是生成能力档（high/standard/low）；输入里的 `tier` 仍是验收深度（quick/standard/full），两者独立。

## 目录

| 路径 | 内容 |
|---|---|
| `kv_navigator/` | 内核包：契约、三库一表加载、方案推导、部署/环境检查/验收生成、UI、CLI |
| `kv_navigator/data/` | `pool_policy.json`、`param_meta.json`、`model_facts.json` |
| `recipes/` | 202 条 recipe preset（173 个上游 preset + 29 个 point 副本），按代次分 `A2/`、`A3/`、`A5/` 三个目录 + `catalog.yaml` |
| `01_知识库补齐/三库一表/` | 规则库、场景表、硬件表、变量映射等机器可读数据 |
| `01_知识库补齐/版本矩阵/` | 引擎 / KV 池化 / CANN 参数×版本矩阵 |
| `examples/` | 输入样例（IP 均为文档示例地址） |
| `docs/` | 刷新后的项目文档（建议从这里开始） |
| `samples/` | 外部验收样例的放置说明；样例日志不随仓库分发 |
| `tools/` | `e2e_regression.py`、`build_portable.py`、`recipes_sync.py`（recipes 抓取/代次校验）、`build_template_registry.py`（四层模板）、`template_ci.py`（合成模板 CI）、`leave_one_out.py`（LOO） |
| `templates/` | 四层模板注册表（serve 指针 / pool / router / env，生成物进 git） |
| `skills/` | 随工具交付的 agent skill（`vllm-recipes-fetch`：抓 recipes + 代次校验），安装方式见 `skills/README.md` |

详细文档见 [`docs/00_文档索引.md`](docs/00_文档索引.md)。

## 验证状态

| 项目 | 状态 |
|---|---|
| 全量单元测试 | `pytest kv_navigator`：**1486 通过 / 6 跳过 / 44 失败**。其中 43 项来自工作树里**未提交的模板化改动**（HEAD 上同批 450 项全过），1 项为既有 `PARAM-ABSENT`（`VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 版本矩阵冲突） |
| 模板注册表 | **160 serve / 182 borrow / 60 pool / 30 router / 15 env**；`build_template_registry.py --check` 确定性通过 |
| 合成模板 CI | `template_ci.py --check` **PASS**（静态 + 形态类） |
| LOO 抽样（8 条） | flag F1 **0.65** / env F1 **0.66** / A 类 **0.60**；同源孪生 recipe **1.00** |
| 202 条 recipe 自检 | **402 通过 / 2 失败**（202 × 2 后端；2 例为既有 `PARAM-ABSENT`，与模板化改动无关） |
| 端到端回归 | **19 通过 / 0 失败 / 2 未验证**（7 组：A3 4 节点 memcache/mooncake L3、A3 单机、A2 2 节点、未知模型、A3 2 节点 PD、A5 单机） |
| 三件套快照 | `ci/02_工具/bundle_snapshot.py --check`：**6 组输入 / 300 个文件**逐字节一致 |
| 验收 golden | **14 套样例 / 211 项断言**（需要外部样例；不随仓库分发） |
| 真机 | A2 单机 + MemCache standalone L2 + 合并部署：**4 例部署成功且请求成功**；其中 2 例 W0 PASS；**W1–W5 未完成**。A3 `.20/.21`：宿主预检 PASS、容器与 MetaService 起来；Provider 因并行会话占用全部 16 die 未启动（见 `docs/22`） |
| 未验证 | PD 分离、多机、Mooncake 真机、A3/A5 端到端、标准负载验收、无 Python 干净机器上的免安装包；模板化真机 A/B（见 `docs/17`） |

真机结论的边界见 [`docs/08_真机验证台账.md`](docs/08_真机验证台账.md)。

## 数据与脱敏

- 仓库中的 IP 均为文档示例地址（`192.0.2.x` / `10.0.0.x`），不是真实环境地址。
- 不包含内部镜像仓库、凭据、工号、姓名、客户信息、现场日志和二进制交付包。
- 使用前请提供你自己的推理镜像、权重路径和池配置；示例镜像仅用于说明。

## 参与贡献

1. Fork 本仓库，在自己的分支修改；
2. 修改代码或数据后，至少运行 `python -m pytest kv_navigator -q`；
3. 提交 PR，说明改动范围、验证方式和未验证项；
4. 不要在仓库中提交真实 IP、凭据、客户信息或大体积日志/二进制。

## 许可证

本项目采用 **Apache-2.0**（Apache License 2.0），见 [`LICENSE`](LICENSE)。
第三方组件声明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
