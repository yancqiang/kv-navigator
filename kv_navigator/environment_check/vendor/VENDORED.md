# Vendored: vLLM-Ascend `examples/kvpool_envcheck`

| 项 | 值 |
|---|---|
| 上游 | https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck |
| 本地镜像 | 整理时省略；以上游仓库为准 |
| 来源 commit | `d74134525104d95262a61d1970d44152cb2c281a`（2026-12-10，`[Misc] Main2main 1210 (#25400)`） |
| 工具版本 | v1.2.0（rule catalog schema 7.1，result schema 13.1，24 条规则） |
| 许可证 | Apache-2.0，全文见同目录 `LICENSE-vllm-ascend` |
| 入库日期 | 2026-12-24 |

## 未改动声明（含一处已登记本地补丁）

`vendor/kvpool_envcheck/` 是上游目录的**原样副本**，除下述已登记的本地补丁外不做任何修改。
跳过重检查、参数预检、自补检查全部在副本之外完成：

- 跳过重检查：`heavy_skip_launcher.py` 以 import 方式加载副本并只在**运行进程内**拦截重检查的探测函数，不落盘、不改文件；
- 其余脚本只读取副本的 `rules.json` 与 `kvpool_envcheck.py`。

### 本地补丁登记

| 补丁 | 文件 | 内容 | 依据 |
|---|---|---|---|
| A2 大页兼容补丁（2026-12-25） | `kvpool_envcheck.py`、`rules.json` | A2 大页检查 MEM-001：默认池页数改读 `/proc/sys/vm/nr_hugepages`（运行时 mmap MAP_HUGETLB 真正消费的池，`/proc/meminfo HugePages_Total` 仅作回退）；默认池页大小非 2MB 时按实际页大小核算容量并报告，不再硬断言 `Hugepagesize=2048kB` 判 BLOCK | 现场 A2 默认大页为 512MB，配置 640 页（320GB）后容量满足仍被旧断言 BLOCK |

升级上游时：整目录替换 `vendor/kvpool_envcheck/`，**重放上表已登记的本地补丁**，更新本文件的 commit 与下表哈希，并重跑
`python -m unittest discover -s kv_navigator/environment_check -t .`（测试会核对哈希）。

## 文件哈希（SHA-256）

| 文件 | SHA-256 | 行数 |
|---|---|---|
| `kvpool_envcheck/kvpool_envcheck.py` | `02493ccd7714f8457e800ffc53fb7ba58276f0a117eb9f8a7a7286be000612b4` | 3723 |
| `kvpool_envcheck/rules.json` | `aad22049c02c965694c4f445a02ba2cfa17fec4f2b14f2caa2d370db71ece195` | 24 条规则 |
| `kvpool_envcheck/README.md` | `6ff1481dd403c61247f9c6f729f7cf4dd9bc7b92b2993e4bb35c6315a37d8d67` | - |
| `kvpool_envcheck/artifacts/mem_scan.py` | `d6aee6e77a9ac7f875808af55d704f7feb899ebc08b49406f055af47f461169d` | 516 |
| `kvpool_envcheck/artifacts/hccs_test_a3.py` | `27c600ecfbbbbcc15a61af184ea779ca4db558233373a14402857d49836b69c5` | 157 |
| `kvpool_envcheck/artifacts/manifest.json` | `030798f46d13abed168b5a572143cc59f543790d32a4bb86b8f8be1fbe5942a3` | - |
| `LICENSE-vllm-ascend` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | - |

## 运行前提（来自上游 README 与源码）

- 只能在 vLLM-Ascend 容器内运行（启动时检查 Docker 运行时标记），离线，默认只读。
- 入口 `kvpool_envcheck.py` 第 26 行 `import regex as re`，依赖容器内已安装第三方包 `regex`。
- 独立目录运行需同时具备 `rules.json` 与 `artifacts/`。
- 输出 `kvpool_envcheck_<run_id>.result.json` + `.report.txt`；退出码 0 / 10 / 20 / 2。
