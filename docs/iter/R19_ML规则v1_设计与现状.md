# R19 ML 规则 v1（设计与现状）

> 目标：离线从 405 标签里学"同卡数下 TP/DP 怎么选""合并部署每台 dp 几份"这类规则，
> 人工审核后落 YAML，**运行时仍确定性**。

## 1. 设计（本轮未落地代码，仅定契约）

**特征**（全部来自标签向量，可离线计算）：

```
generation, model_family, npu_per_node, nodes, deploy, backend, level,
pool_side(P/D/合并), has_pcp, has_pp, image_family
```

**标签（要预测的量）**：每侧 `(tp, dp_local, pp, pcp)`。

**方法**：决策树（深度 ≤4）+ 关联规则（支持度/置信度），输出候选规则：

```yaml
- id: ML-TOPO-001
  when: {generation: A3, deploy: colocated, npu_per_node: 16, nodes: ">=2"}
  then: {tp: 8, dp_local: 2, pp: 1, pcp: 1}
  support: 0.06          # 405 中命中比例
  confidence: 0.82
  evidence: [<label_id>, ...]
  reviewed: false        # 人工审核前不得启用
```

**运行时**：只读 `rules/ml/*.yaml`，命中即用；未命中走现有模板/规则。ML 不参与在线推理。

## 2. 实测（`tools/ml_rules.py`）

| 特征集 | 组数 | 规则数 | LOO P 侧 | LOO D 侧 | 双侧同时 |
|---|---|---|---|---|---|
| generation×deploy×nodes×pool | 50 | 47 | 0.315 | 0.415 | 0.238 |
| + model | 216 | 99 | 0.358 | 0.480 | **0.415** |

产物：`kv_navigator/rules/ml/topology_v1.yaml`（99 条，`reviewed: false`，**运行时默认不启用**）。

**结论（重要）**：每侧拓扑**不能**从"代次/形态/台数/池/模型"这类粗特征可靠学出来
（双侧同时只有 41.5%）。拓扑知识主要载体是**配方本身**，这正好支持"标签优先（点选 recipe）"
作为默认路径，ML 规则只在无配方可参考时兜底。因此本轮**不把学习规则接入运行时**。

## 3. 为什么本轮不做完

- 现有 `kv_navigator/rules/` 已有 89 条手工规则与 LOO 评测框架（`tools/leave_one_out.py`）；
  新增 ML 规则必须与手工规则做**冲突裁决**（R20）和**泛化评测**（R21），否则会静默覆盖手工规则；
- 405 标签的拓扑分布极不均匀（multi-node colocated 41 例里有 9 种拓扑组合），
  深度 4 的树很容易"记住"少数样本；
- 先做 R16 的距离校准与 R17 的借用策略，收益（+6.4pp）已可量化且无新规则冲突。

## 3. 本轮可复用的数据

- `ci/07_标签/label_index.json`：405 条向量 + 新鲜度 + 分布，可直接当训练集；
- `tools/label_harness.py --auto-nearest`：留一评测框架已就绪；
- `kv_navigator/loo.py` + `tools/leave_one_out.py`：现成的 LOO 口径。

## 5. 出口判据（本轮）

- [x] 特征/标签/输出契约定义
- [x] 规则已产出（99 条，YAML，带 support/confidence/evidence）
- [x] LOO 评测完成（双侧 41.5%），并据此决定**不启用**
- [x] 与手工规则的冲突裁决要求写清（R20）
