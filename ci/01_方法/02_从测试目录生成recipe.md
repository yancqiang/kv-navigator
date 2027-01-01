# 工作流：从“已测过的脚本目录”生成新 recipe

> 以后从 `KV_NAVIGATOR V5.0\人工验收` 起会话，先读本文件。
> 输入 = 一个已经测过的目录；输出 = 本目录下的一个新 recipe 目录。

---

## 1. 输入与输出

| 项 | 说明 |
|---|---|
| 输入目录 | 用户给的“已测过”目录（含 `P*.sh` / `D*.sh` / `router.sh`、日志、结果） |
| 指定池 | 用户指定：`mooncake`（默认，standalone）/ `memcache` / `ucm` / … |
| recipes 目录 | `KV_NAVIGATOR V5.0\recipes\<模型>\<recipe>` |
| 输出目录 | `KV_NAVIGATOR V5.0\人工验收\<模型>\<新目录名>`（模型目录与 recipes 同名） |

## 2. 命名规则（强制）

| 匹配结果 | 新目录名 | 例子 |
|---|---|---|
| **匹配上**（flag 指纹 0 差异） | `<模型>/<recipe名>_<池>` | `DeepSeek-V4.1-Flash/ascend_a3_memcache_pool_mooncake`、`GLM5.3/ascend_a3_w8a8c8_pd_mooncake` |
| **没匹配上** | `<模型>/<测试目录名>_nonrecipe_<池>` | `GLM5.3/glm53_custom_nonrecipe_mooncake` |

- `<模型>` 目录与 `KV_NAVIGATOR V5.0/recipes` 下的模型目录**同名同格式**（如 `GLM5.3`、`DeepSeek-V4.1-Flash`）。
- 没匹配上时，`<模型>` 取最佳候选所属的模型目录。

- 后缀只表示“池底座”，不要另造缩写。
- 匹配上的 recipe 名原样保留，**不要**改大小写/下划线风格。
- 存量目录不改名；新一轮新建。

## 3. 步骤

### 3.1 抽取脚本

从输入目录取 `P*.sh`、`D*.sh`、`router.sh`（有的目录是 `node*.sh`、`single_node.sh`，同样取）。
只认包含 `vllm serve` 的脚本；日志/结果/bench 脚本不参与匹配。

### 3.2 匹配 recipes

```bash
cd "KV_NAVIGATOR V5.0/人工验收"
python tools/match_recipe.py \
  --test "<输入目录>" \
  --recipes "../recipes" \
  --pool mooncake
```

输出：

- `diff=0` → `MATCH`，并给出 `OUTPUT_DIR: <模型>/<recipe>_<pool>`；
- `diff>0` → `NO EXACT MATCH`，并给出 `OUTPUT_DIR: <模型>/<test_dir>_nonrecipe_<pool>`。

> 匹配依据是 **vLLM flag 指纹**（flag 名 + 取值，变量/IP/路径归一化），不是拓扑/端口。只看拓扑会选错（例如 GLM 的 memcache 版和 PD 版拓扑相同）。
>
> 两个实现细节：
> - `KV_NAVIGATOR V5.0/recipes` 里每个 recipe 可能**只有 `preset.json`**（没有 P0/D0 脚本）；匹配器会读 `points.*.prefill/decode.argv`，包括 `bash -c` 包装和 `node_commands`。完整脚本版在仓库 `recipes/A3`，同样支持。
> - 匹配时**忽略 `--kv-transfer-config`**：测试目录本来就会加池连接器，这一项允许不同；其余 flag 必须一致。

### 3.3 生成新目录

按 `_方法_在官方recipe上增加Mooncake池.md` 执行：

1. 复制基线 recipe 的 `P*/D*/router.sh`（匹配上时）或输入目录的脚本（没匹配上时）；
2. 只改 4 处：`AscendStoreConnector`、池 env、客户端 JSON、池服务；
3. 加 `README.md` / `recipe.md` / `preset.json`；
4. 加 `steps/`（建池、查池、冒烟）。

### 3.4 校验（必须做）

**匹配上**：

```bash
python tools/check_recipe_delta.py \
  --base "../recipes/<模型>/<recipe>" \
  --new  "<模型>/<新目录>"
```

**没匹配上**（用输入目录当基线，保证“只加池、没改 vLLM”）：

```bash
python tools/check_recipe_delta.py \
  --base "<输入目录>" \
  --new  "<模型>/<新目录>"
```

判据：

| 项 | 期望 |
|---|---|
| P*/D* `flag-diffs` | **0** |
| `--kv-transfer-config` kv-diffs | 只允许池相关字段（`backend` / `AscendStoreConnector` / 结构包装） |
| `router.sh` port/workers/主机数 | 与基线一致 |

再加人工 grep：

```bash
grep -rn "memcache\|MMC_" "<新目录>" | grep -v "差异\|原 recipe"   # 应只剩说明
grep -rn -- "--promotion_on_hit=true" "<新目录>"                  # 生效命令里不应有
```

### 3.5 写 README（必须包含）

- 来源测试目录（绝对路径）；
- 匹配结果：`matched <recipe>` 或 `nonrecipe`（附最佳候选与 diff）；
- 池形态（单 master / HA、节点数、容量）；
- 启动顺序 + 冒烟命令；
- 已知限制。

### 3.6 交付

- 输出目录放到 `KV_NAVIGATOR V5.0\人工验收\<模型>\<新目录名>`；
- 在本文件末尾的“已完成清单”追加一行。

---

## 4. 禁止事项

- **禁止改 vLLM 参数**：flag 指纹必须 0 差异；只允许加池。
- **禁止只凭拓扑选 recipe**：必须用 `match_recipe.py` 的 flag 指纹。
- **禁止跳过校验**：`check_recipe_delta.py` 必须 `RESULT: OK`。
- **禁止用旧命名**：容器名按 `<账号>-<模型>-<任务>-<角色><编号>`；目录名按第 2 节。
- **禁止把测试目录的临时变量/路径带进 recipe**：IP 写死为实测值，路径按共享盘规范。

---

## 5. 已完成清单

| 新目录 | 基线 recipe | 输入测试目录 | 池 | 校验 |
|---|---|---|---|---|
| `DeepSeek-V4.1-Flash/ascend_a3_memcache_pool_mooncake` | `DeepSeek-V4.1-Flash/ascend_a3_memcache_pool` | `.../SSD命中后拉回DRAM/脚本和配置/ds4.1_1214` | mooncake 单 master + 2 holder | flag 0 差异 |
| `GLM5.3/ascend_a3_w8a8c8_pd_mooncake` | `GLM5.3/ascend_a3_w8a8c8_pd` | `.../基于官方recipes_加KVpool_standalone` | mooncake HA（etcd+2 master）+ 4 holder | flag 0 差异、KV 0 差异（对实测） |
| `GLM-5.3-Flash/ascend_a3_w8a8_pd_mooncake` | `GLM-5.3-Flash/ascend_a3_w8a8_pd` | `AICoding测试数据/rp4-1224-82e/b01bt1` | mooncake 单 master + 2 holder | flag 0 差异（对 base 与实测） |
| `GLM5.3/ascend_a3_w8a8c8_memcache` | `GLM5.3/ascend_a3_w8a8c8_memcache`（官方 recipe） | 实测脚本未拿到（结果包 rar 无解压工具） | MemCache（MetaService + LocalService） | P0/P1 flag 0 差异；D0/D1 仅 header 差异 |
| `DeepSeek-V4.1-Flash/ascend_a3_memcache_dp16_mooncake` | `DeepSeek-V4.1-Flash/ascend_a3_memcache_dp16` | 官方 recipe（DP16/PCP1 臂实测脚本未拿到） | mooncake 单 master + 2 holder | P0/D0 flag 0 差异 |

---

## 6. 工具

| 工具 | 用途 |
|---|---|
| `tools/match_recipe.py` | 输入测试目录 → 匹配 recipes → 给建议目录名 |
| `tools/check_recipe_delta.py` | 基线 vs 新配方：flag/KV/router 差异检查 |
| `_方法_在官方recipe上增加Mooncake池.md` | 加池的 4 处改动、坑清单、验收顺序 |
