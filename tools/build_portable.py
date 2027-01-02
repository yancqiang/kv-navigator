# -*- coding: utf-8 -*-
"""构建 Windows 免安装包（Portable.zip）：PyInstaller onedir + 包内只读数据。

用法（在 仓库根目录）：
    python tools/build_portable.py [--out dist] [--skip-exe]

产物：
    dist/kv-navigator/                解压即用：双击 kv-navigator.exe（本地界面 + 自动开浏览器）
    dist/kv-navigator-portable-<version>.zip
    dist/SHA256SUMS.txt

约束：禁 onefile（杀软误杀）；程序目录只读（三库一表内置）；产物写用户目录 kv-navigator-home；
      启动器强制 PYTHONUTF8=1；不联网、不动态下载。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DELIVERY = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

RUNNER = r'''# -*- coding: utf-8 -*-
# kv_navigator 便携启动器（PyInstaller 入口）：强制 UTF-8，启动本地界面。
import os, sys
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ.setdefault("KV_NAVIGATOR_HOME", os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "_data"))
from kv_navigator.cli import main  # noqa: E402
args = sys.argv[1:]
if not args:
    args = ["serve"]
elif args[0] in ("plan", "gen", "selftest", "serve"):
    pass
else:
    args = ["serve"] + args
sys.exit(main(args))
'''


def _copy_tree_pred(src, names) -> list[str]:
    """shutil.copytree 的 ignore 回调：跳过 Office 锁文件与字节码缓存。"""
    return [n for n in names if n.startswith("~$") or n == "__pycache__"]


def stage_data(root: Path) -> dict:
    """把只读数据铺进 root/_data：recipes（仅 preset.json）、版本矩阵、规则、池化策略。"""
    data = root / "_data"
    counts = {"recipes": 0, "matrix": 0, "rules": 0, "catalog": 0, "templates": 0}
    recipes_src = REPO_ROOT / "recipes" if (REPO_ROOT / "recipes").is_dir() else DELIVERY / "知识库" / "recipes"
    noise = ("官方recipes", "基于官方recipes_加KVpool", "_tools", "_sources")
    presets = sorted(recipes_src.glob("*/*/preset.json")) + sorted(recipes_src.glob("*/*/*/preset.json"))
    for preset in presets:
        rel = preset.relative_to(recipes_src)
        if rel.parts[0] in noise or "points" in rel.parts:
            continue
        dst = data / "recipes" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preset, dst)
        counts["recipes"] += 1
    catalog = recipes_src / "catalog.yaml"
    if catalog.is_file():
        (data / "recipes").mkdir(parents=True, exist_ok=True)
        shutil.copy2(catalog, data / "recipes" / "catalog.yaml")
        counts["catalog"] = 1
    matrix_src = REPO_ROOT / "01_知识库补齐" / "版本矩阵"
    for f in matrix_src.glob("*_params.yaml"):
        (data / "version_matrix").mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, data / "version_matrix" / f.name)
        counts["matrix"] += 1
    data_src = REPO_ROOT / "01_知识库补齐" / "三库一表"
    if data_src.is_dir():
        for sub in ("rules", "kb"):
            if (data_src / sub).is_dir():
                shutil.copytree(data_src / sub, data / "rules" if sub == "rules" else data / "kb",
                                ignore=_copy_tree_pred, dirs_exist_ok=True)
                counts["rules"] += len(list((data_src / sub).glob("*.yaml")))
    shutil.copy2(REPO_ROOT / "kv_navigator" / "data" / "pool_policy.json", data / "pool_policy.json")
    templates_src = REPO_ROOT / "templates"
    if templates_src.is_dir():
        shutil.copytree(templates_src, data / "templates", ignore=_copy_tree_pred, dirs_exist_ok=True)
        counts["templates"] = len(list(templates_src.glob("*.yaml")))
    return counts


def build(out: Path, skip_exe: bool) -> int:
    import subprocess
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_build"
    if work.exists():
        shutil.rmtree(work)
    pkg = work / "kv_navigator"
    shutil.copytree(REPO_ROOT / "kv_navigator", pkg, ignore=_copy_tree_pred)
    counts = stage_data(work)
    print("[build] 数据已内置：", counts)
    (work / "kv_navigator_launcher.py").write_text(RUNNER, encoding="utf-8", newline="\n")
    if not skip_exe:
        sep = ";" if os.name == "nt" else ":"
        cmd = [sys.executable, "-m", "PyInstaller", "--onedir", "--console", "--name", "kv-navigator",
               "--paths", str(work), "--distpath", str(out), "--workpath", str(work / "_pi"),
               "--specpath", str(work), "--collect-data", "yaml", "--collect-data", "kv_navigator", "--hidden-import", "unittest",
               "--add-data", f"{work / '_data'}{sep}_data",
               str(work / "kv_navigator_launcher.py"), "--noconfirm", "--clean"]
        r = subprocess.run(cmd, cwd=str(work))
        if r.returncode != 0:
            print("[build] PyInstaller 失败，退出码", r.returncode)
            return r.returncode
        # PyInstaller 不会自动带上非 Python 数据：补进去
        dist_dir = out / "kv-navigator"
        # PyInstaller 会把包内的 .py（vendor、模板脚本）当模块编译，且不带上 json/yaml/md/tmpl/sh：
        # 把源码包里的全部原始文件原样同步到 _internal/kv_navigator，保证运行时能按文件路径读取
        src_pkg = REPO_ROOT / "kv_navigator"
        dst_pkg = dist_dir / "_internal" / "kv_navigator"
        for f in src_pkg.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("~$"):
                target = dst_pkg / f.relative_to(src_pkg)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
        # 启动器按 exe 所在目录找 _data：放一份到 exe 旁
        if not (dist_dir / "_data").exists():
            shutil.copytree(work / "_data", dist_dir / "_data", dirs_exist_ok=True)
        # PyInstaller --add-data 会在 _internal/_data 再放一份；运行只认 exe 旁的 _data，删掉重复
        dup = dist_dir / "_internal" / "_data"
        if dup.is_dir():
            shutil.rmtree(dup, ignore_errors=True)
        (dist_dir / "启动说明.txt").write_text(
            "KV Navigator 免安装版\n\n"
            "1. 双击 kv-navigator.exe，会自动打开浏览器里的本地界面（仅本机可访问）。\n"
            "2. 在界面里填：服务器代次、每台 IP、模型、使用场景 → 生成方案 → 下载三件套。\n"
            "3. 把三件套 zip 拷到客户环境，解压后先跑 01_envcheck，再跑 02_deploy，最后 03_acceptance。\n"
            "4. 关闭黑色窗口即退出。本程序不联网、不写注册表；删除本目录即卸载。\n\n"
            "命令行：kv-navigator.exe plan --input 输入.json --out plan.yaml\n"
            "        kv-navigator.exe gen --plan plan.yaml --out 输出目录\n"
            "        kv-navigator.exe selftest\n", encoding="utf-8", newline="\n")
    zpath = out / f"kv-navigator-portable-{__import__('kv_navigator').__version__}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        base = out / "kv-navigator" if (out / "kv-navigator").is_dir() else work
        for f in sorted(base.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                zf.write(f, Path("kv-navigator") / f.relative_to(base))
    h = hashlib.sha256(zpath.read_bytes()).hexdigest()
    (out / "SHA256SUMS.txt").write_text(f"{h}  {zpath.name}\n", encoding="utf-8", newline="\n")
    shutil.rmtree(work, ignore_errors=True)
    print(f"[build] 完成：{zpath}  sha256={h[:16]}…")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "dist"))
    ap.add_argument("--skip-exe", action="store_true", help="只打包源码+数据，不调用 PyInstaller")
    a = ap.parse_args(argv)
    return build(Path(a.out), a.skip_exe)


if __name__ == "__main__":
    sys.exit(main())
