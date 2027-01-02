# R29 CI 门禁

> 目标：标签链的每个环节都有可执行门禁，一条命令跑完。

## 1. 入口

```
python tools/label_ci.py --quick                          # baseline+index+static+harness(40)+diff(40)
python tools/label_ci.py --only baseline,index,harness    # 选跑
python tools/label_ci.py                                  # 全量（几分钟）
```

| 门禁 | 命令 | 通过判据 |
|---|---|---|
| baseline | `freeze_baseline.py --check` | `BASELINE_OK`（405/18/18） |
| index | `build_label_index.py --check` | `INDEX_OK`（计数/新鲜度/冲突/digest 一致） |
| static | `static_r0.py` | `R0_OK`（0 ERROR） |
| harness | `label_harness.py --with-recipe-id` | `HARNESS_OK`（fail=0、error=0） |
| diff | `label_diff.py --all` | `DIFF_OK`（报告，不作硬门禁） |

## 2. 本轮实测（quick）

```
baseline PASS 18.2s BASELINE_OK candidates=405 acceptance=18 verified=18
index    PASS 16.7s INDEX_OK {"silver":389,"stale":16,"gold":18,"total":405}
harness  PASS  6.4s HARNESS_OK
CI_OK
```

## 3. 与既有 CI 的关系

现有 `.github/workflows/ci.yml` 覆盖 `validate.py`、`build_template_registry --check`、
`bundle_snapshot`、单元测试。本轮新增的标签门禁可作为**第二阶段**接入：

```yaml
- run: python tools/label_ci.py --only baseline,index,static
- run: python tools/label_ci.py --only harness --quick
```

## 4. 注意

- `baseline` 门禁包含**工具哈希**：改生成器后必须重新 `freeze_baseline.py`（本轮发生过一次 `BASELINE_STALE`）；
- `harness` 全量约 60s（4 进程），`diff` 全量约 25s，`static` 约 214s；
- `diff` 的 FAIL 数不作硬门禁（语料分叉是事实，见 R5/R7），只做趋势观察。

## 5. 出口判据

- [x] 一条命令跑全部门禁，输出 PASS/FAIL
- [x] 门禁与产物一致（不改 03/04）
- [x] quick 模式可用于提交前自检
