# R3 标签 Harness 与基线指标

> 目标：把"输出像不像 03_候选"变成一条命令、一组数字，后续每轮都能回归。

## 1. Harness

`tools/label_harness.py`

| 模式 | 含义 |
|---|---|
| `--labels-only` | 只统计标签（可读性、代次/池/形态分布、向量唯一性） |
| 默认（free） | 只给参数（模型/台数/形态/池/层级/镜像），**不点选 recipe** |
| `--with-recipe-id` | 点选官方配置（label-first）：`recipe_id = _delta.derived_from` |

判定（L2 语义）：

| 状态 | 判据 |
|---|---|
| `exact` | 形态 / 台数 / P-D 每台拓扑（tp,dp,pp,pcp）/ 后端 / 层级 / 镜像 全部一致 |
| `near` | 形态/台数/拓扑/后端一致，仅镜像 tag 或层级等允许差异不同 |
| `fail` | 拓扑/形态/台数/后端不一致 |
| `error` | plan 失败（模型别名、台数不足等） |

两个口径必须同时看：

- **exact**：标签侧拓扑未知（preset 空 point）时按通配处理，不判失败；
- **verified_exact**：只统计"标签侧拓扑完整已知且一致"的用例，是最硬的数字。

## 2. 基线（405 候选，2027-01-03）

| 模式 | exact | exact 率 | verified_exact | verified 率 | fail | error |
|---|---|---|---|---|---|---|
| free（只给参数） | 311 | **76.8%** | 178 | 44.0% | 94 | 0 |
| guided（点选官方配置） | 393 | **97.0%** | 242 | 59.8% | 12 | 0 |

分代次：

| 代次 | free exact | guided exact |
|---|---|---|
| A2（68） | 58（85.3%） | **68（100%）** |
| A3（166） | 130（78.3%） | 158（95.2%） |
| A5（171） | 123（71.9%） | 167（97.7%） |

## 3. 差异分布

| 模式 | p_topo | d_topo |
|---|---|---|
| free | 78 | 37 |
| guided | 6 | 6 |

剩余 12 个 guided 失败（全部是拓扑推导差异，不是形态/台数）：

| 用例 | 标签 | plan | 根因 |
|---|---|---|---|
| `A3/Kimi-K3.1-Pro/*_memcache_dram__ci_*` | D: tp1×dp16 | D: tp16×dp1 | 同样 16 卡，planner 选 TP 而非 DP |
| `A3/MiniMax-M3/ascend_*_dual_node_*` | P: tp8×dp2 | P: tp8×dp4 | 双机合并部署 dp 按总数而非每台 |
| `A5/DeepSeek-V4-Pro/ascend_950dt_colocated_*` | P: tp1×dp1×pcp8 | P: tp1×dp2×pcp8 | 合并部署 dp 多算一倍 |

这些是 R9/R16 的修复输入；`p_topo` 在 free 模式下的 78 次集中在"多机合并部署 dp 折算"。

## 4. 口径修正记录（本轮踩到的坑）

1. **dp 是"每台份数"**：preset 的 `dpLocal` 是每节点份数；planner 在外部 LB 下会按 rank 展开成多个进程
   （每个 `--data-parallel-size-local 1`）。逐实例比会把 16 份误判成 1 份 → 改为"总 dp ÷ 本侧台数"，
   且外部 LB 用"进程数 ÷ 台数"。
2. **台数以引擎脚本数为准**：preset 的 `prefill.nodes` 常是"每 rank 组节点数"，`node_count` 也是；
   `P0..P7`/`D0..D7` 的脚本数量才是物理台数。
3. **标签未知按通配**：preset 空 point 的 157 个用例没有拓扑信息，不能当成"不一致"，
   但也不能算作"已验证"——所以单列 `unknown_topology` 与 `verified_exact`。
4. **recipe_id 要用派生来源**：候选名带 `_memcache/_mooncake/__ci_*` 后缀，不在知识库里；
   点选必须用 `_delta.derived_from` 的基线 recipe。

## 5. 出口判据

- [x] 一条命令跑完 405（4 进程约 60s）
- [x] 两种模式都有基线数字，且给出 verified 口径
- [x] 差异按 p/d 拓扑归因，能定位到具体模型与配方
- [x] 报告落盘 `runs/labels_r3/`、`runs/labels_r3_guided/`（runs 已忽略）
