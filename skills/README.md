# skills（随 KV Navigator 交付的 agent skill）

一个 skill 一个目录，入口是 `SKILL.md`（frontmatter：`name` / `description` / `whenToUse`）。
skill 只写**流程与判定口径**；真正执行的代码在 `tools/` 和 `kv_navigator/`，不要在 skill 里复制脚本。

| skill | 用途 | 依赖的仓库代码 |
|---|---|---|
| `vllm-recipes-fetch/` | 从 recipes.vllm.ai 抓 recipe、按代次 A2/A3/A5 落盘、校验代次与低精度能力 | `tools/recipes_sync.py`、`kv_navigator/generation.py`、`kv_navigator/tests/test_recipe_generation.py` |

## 安装到本地 agent

skill 目录需要放到 agent 的 skills 根下才会被发现，仓库本身不改变任何全局配置：

```bash
# CodeAgent（用户级）
cp -r skills/vllm-recipes-fetch ~/.cac/skills/
# Claude Code（用户级）
cp -r skills/vllm-recipes-fetch ~/.claude/skills/
```

```powershell
# Windows PowerShell
Copy-Item -Recurse skills\vllm-recipes-fetch $env:USERPROFILE\.cac\skills\
```

安装后在仓库根工作，skill 里的命令（`python tools/recipes_sync.py ...`）即可直接执行。
更新仓库后重新执行一次复制即可同步；也可以在本地 skills 目录放一个指向本仓库的短指针文件，避免两份正文漂移。

## 新增 skill 的检查项

- frontmatter 三个字段齐全，`description` 写清触发词；
- 正文只引用**仓库相对路径**，不写本机绝对路径、内部 IP、凭据；
- 命令在仓库根可直接跑通，并给出对应的回归命令。
