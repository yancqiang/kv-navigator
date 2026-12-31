# -*- coding: utf-8 -*-
"""构建三个独立 exe（KV_NAVIGATOR_1/2/3）：--onedir --noconsole，各绑独立端口。

用法（在 仓库根目录）：
    python tools/build_three.py [--out dist] [--only a|b|c]

产物：
    dist/KV_NAVIGATOR_1/  分步向导（端口 18761）  + KV_NAVIGATOR_1_portable.zip
    dist/KV_NAVIGATOR_2/  智能单页（端口 18762）  + KV_NAVIGATOR_2_portable.zip
    dist/KV_NAVIGATOR_3/  工作台   （端口 18763）  + KV_NAVIGATOR_3_portable.zip

约束：禁 onefile（杀软误杀）；--noconsole（无黑窗；界面地址落盘 _data/打开界面.url）；
      数据内置只读；产物写 _data（用户目录）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DELIVERY = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

BUILDS = [
    {"key": "a", "name": "KV_NAVIGATOR_1", "launcher": "launcher_a.py"},
    {"key": "b", "name": "KV_NAVIGATOR_2", "launcher": "launcher_b.py"},
    {"key": "c", "name": "KV_NAVIGATOR_3", "launcher": "launcher_c.py"},
]


def _copy_tree_pred(src, names) -> list[str]:
    return [n for n in names if n.startswith("~$") or n == "__pycache__"]


def stage_data(root: Path) -> dict:
    """把只读数据铺进 root/_data：recipes（仅 preset.json）、版本矩阵、规则、池化策略。"""
    data = root / "_data"
    counts = {"recipes": 0, "matrix": 0, "rules": 0, "catalog": 0}
    # 工具内 recipes 是唯一发布源；外部交付目录只作旧布局回退
    recipes_src = REPO_ROOT / "recipes" if (REPO_ROOT / "recipes").is_dir() else DELIVERY / "知识库" / "recipes"
    noise = ("官方recipes", "基于官方recipes_加KVpool", "_tools", "_sources")
    for preset in recipes_src.glob("*/*/preset.json"):
        rel = preset.relative_to(recipes_src)
        if rel.parts and rel.parts[0] in noise:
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
    return counts


def build_one(cfg: dict, out: Path) -> int:
    name = cfg["name"]
    out = out.resolve()
    work = out / f"_build_{name}"
    if work.exists():
        shutil.rmtree(work)
    pkg = work / "kv_navigator"
    shutil.copytree(REPO_ROOT / "kv_navigator", pkg, ignore=_copy_tree_pred)
    counts = stage_data(work)
    print(f"[build] {name} 数据已内置：", counts)
    shutil.copy2(REPO_ROOT / "tools" / cfg["launcher"], work / cfg["launcher"])
    sep = ";" if os.name == "nt" else ":"
    cmd = [sys.executable, "-m", "PyInstaller", "--onedir", "--noconsole", "--name", name,
           "--paths", str(work), "--distpath", str(out), "--workpath", str(work / "_pi"),
           "--specpath", str(work), "--collect-data", "yaml", "--collect-data", "kv_navigator",
           "--hidden-import", "unittest",
           "--add-data", f"{work / '_data'}{sep}_data",
           str(work / cfg["launcher"]), "--noconfirm", "--clean"]
    r = subprocess.run(cmd, cwd=str(work))
    if r.returncode != 0:
        print(f"[build] {name} PyInstaller 失败，退出码", r.returncode)
        return r.returncode
    dist_dir = out / name
    # 把源码包里的全部原始文件原样同步到 _internal/kv_navigator（json/yaml/md/tmpl/sh 按文件路径读取）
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
        "KV Navigator 免安装版（无命令行窗口）\n\n"
        "1. 双击本程序，会自动打开浏览器里的本地界面（仅本机可访问）。\n"
        "   浏览器没弹开时：双击 _data 目录里的「打开界面.url」。\n"
        "2. 在界面里填：服务器代次、每台 IP、模型、使用场景 → 生成方案 → 下载三件套。\n"
        "3. 把三件套 zip 拷到客户环境，解压后先跑 01_envcheck，再跑 02_deploy，最后 03_acceptance。\n"
        "4. 退出：直接结束本程序进程（任务管理器里的 KV_NAVIGATOR_*）。\n"
        "   本程序不联网、不写注册表；删除本目录即卸载。\n",
        encoding="utf-8", newline="\n")
    zpath = out / f"{name}_portable.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(dist_dir.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                zf.write(f, Path(name) / f.relative_to(dist_dir))
    h = hashlib.sha256(zpath.read_bytes()).hexdigest()
    # 三个 exe 逐个构建：同名 zip 覆盖旧行、其余保留（原先每次整文件覆盖，交付清单只剩最后一个）
    sums = out / "SHA256SUMS.txt"
    old = [ln for ln in (sums.read_text(encoding="utf-8").splitlines() if sums.exists() else [])
           if ln.strip() and not ln.endswith("  " + zpath.name)]
    lines = sorted(old + [f"{h}  {zpath.name}"], key=lambda ln: ln.split("  ", 1)[-1])
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    shutil.rmtree(work, ignore_errors=True)
    print(f"[build] {name} 完成：{zpath}  sha256={h[:16]}…")
    return 0


def _pe_subsystem(exe: Path) -> int:
    """读 PE 头 Subsystem：2=GUI（无控制台窗口）、3=CONSOLE。"""
    import struct
    with open(exe, "rb") as f:
        d = f.read(0x400)
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    return struct.unpack_from("<H", d, pe + 0x5C)[0]


def smoke_test(dist_dir: Path, port: int) -> str:
    """启动 exe → 等界面地址落盘 → meta/方案/三件套全链路 → 退出。返回空串=通过。"""
    import subprocess
    import time
    import urllib.request

    exe = dist_dir / (dist_dir.name + ".exe")
    proc = subprocess.Popen([str(exe)], cwd=str(dist_dir),
                            env={**os.environ, "KV_NAVIGATOR_NO_BROWSER": "1"})
    try:
        url_file = dist_dir / "_data" / "打开界面.url"
        url = None
        for _ in range(120):  # 最多等 60 秒（全新 exe 首启会被安全软件深度扫描）
            time.sleep(0.5)
            if url_file.is_file():
                for ln in url_file.read_text(encoding="utf-8").splitlines():
                    if ln.startswith("URL="):
                        url = ln[4:].strip()
                        break
                if url:
                    break
        if not url:
            return "启动 20 秒未写出界面地址"
        import json
        def call(path, raw=None, method=None):
            u = f"{url.rsplit('/?token=', 1)[0]}{path}{'&' if '?' in path else '?'}token={url.rsplit('token=', 1)[1]}"
            data = json.dumps(raw).encode() if raw is not None else None
            req = urllib.request.Request(u, data=data, method=method or ("POST" if data else "GET"),
                                         headers={"Content-Type": "application/json"} if data else {})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read() or b"{}")
        meta = call("/api/meta")
        if not meta.get("models"):
            return "meta.models 为空"
        cid = call("/api/clusters", {"name": "构建自检"})["cluster"]["id"]
        plan = call(f"/api/clusters/{cid}/plan", {
            "server_type": "A3", "nodes_text": "10.0.0.1\n10.0.0.2\n10.0.0.3",
            "deploy_mode": "pd", "model": "DeepSeek-V4.1-Flash-1017", "weight_path": "/data/weights",
            "scene": "coding", "backend": "memcache", "level": 2, "per_npu_dram_gb": 40})
        if plan.get("ok") is not True:
            return f"方案生成失败: {str(plan.get('errors'))[:120]}"
        bundle = call(f"/api/clusters/{cid}/bundle", {})
        if bundle.get("ok") is not True:
            return f"三件套/静态门禁失败: {str(bundle.get('static_gate'))[:120]}"
        call(f"/api/clusters/{cid}", method="DELETE")
        return ""
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def build_verified(cfg: dict, out: Path, retries: int = 3) -> int:
    """构建 + 验证（PE=GUI 无控制台 + 冒烟全链路 + 冒烟前后文件哈希一致）。
    今天出现过同命令产出 PYZ 损坏/子系统翻转的间歇性构建损坏，
    且构建后单次 PE 读数不可靠（文件刚写入时可能读到坏数据），
    所以：构建后 + 冒烟后各读一次 PE，且冒烟前后各算一次 md5，任一不符即重建。"""
    import hashlib
    name = cfg["name"]
    port = {"a": 18761, "b": 18762, "c": 18763}[cfg["key"]]
    exe = out / name / f"{name}.exe"
    for attempt in range(1, retries + 1):
        rc = build_one(cfg, out)
        if rc != 0:
            return rc
        md5_before = hashlib.md5(exe.read_bytes()).hexdigest()
        sub1 = _pe_subsystem(exe)
        err = smoke_test(out / name, port)
        if err:
            print(f"[verify] {name} 第 {attempt} 次冒烟失败：{err}，重建")
            continue
        md5_after = hashlib.md5(exe.read_bytes()).hexdigest()
        sub2 = _pe_subsystem(exe)
        if sub1 != 2 or sub2 != 2:
            print(f"[verify] {name} 第 {attempt} 次 PE={sub1}/{sub2}（应 2/GUI），重建")
            continue
        if md5_before != md5_after:
            print(f"[verify] {name} 第 {attempt} 次冒烟期间文件被改动（{md5_before[:12]}→{md5_after[:12]}），重建")
            continue
        print(f"[verify] {name} 验证通过（PE={sub2}/GUI 两次一致 + md5={md5_after[:12]} 稳定 + 全链路 OK）")
        return 0
    print(f"[verify] {name} 连续 {retries} 次构建验证不过，放弃")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "dist"))
    ap.add_argument("--only", choices=["a", "b", "c"], help="只构建其中一个 exe")
    ap.add_argument("--no-verify", action="store_true", help="跳过构建后验证（不推荐）")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()  # 统一绝对路径：相对路径会让 exe 的 _data 推算成嵌套目录
    out.mkdir(parents=True, exist_ok=True)
    for cfg in BUILDS:
        if a.only and cfg["key"] != a.only:
            continue
        rc = build_verified(cfg, out) if not a.no_verify else build_one(cfg, out)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
