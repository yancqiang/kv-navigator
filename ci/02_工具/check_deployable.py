#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成物可部署性预检（不依赖真机）。

目标：生成器产出的候选要能**直接部署、零手工改动**。本脚本检查的是这件事，
不是性能，也不是"跑得快不快"。

静态检查（S1–S9）：
  S1 die 数      池步骤的 --device / ASCEND_RT_VISIBLE_DEVICES 必须等于该代次（A2/A5=8，A3=16）
  S2 占位符      .sh 里不能残留 __CASE_ID__/__MODEL_PATH__ 等模板 token、00_env.sh 之外不能有 <NODEi_IP>
  S3 语法        不能有字面 \\n（脚本会不可执行）
  S4 步骤        steps/ 编号必须 1..N 连续无重复
  S5 端口        池端口与引擎 --port 不能重叠
  S6 容量        preset.pool.json 的 per_server/total/server_count 与代次容量、台数一致
  S7 一致性      台数 == 引擎脚本数 == servers；CASE_ID == 目录名；NODE_IPS 条数 == 台数
  S8 验收层      accept 若存在，必须与候选逐字节一致
  S9 接线        每个引擎脚本都必须有 --kv-transfer-config（池真的接上了）
  S10 router     有 router.sh 就必须 source 00_env.sh（否则节点 IP 为空）
  S11 模型路径   00_env.sh 的 MODEL_PATH/MODEL_SHORT 不得含变量（自引用）

确定性（--determinism）：
  同一基线连生成两次到临时目录，逐字节比对；不一致 = 生成器不确定，不能交付。

用法：
  python 02_工具/check_deployable.py                     # 全量静态检查
  python 02_工具/check_deployable.py --gen A2 --only GLM # 只看 A2 的 GLM
  python 02_工具/check_deployable.py --determinism       # 追加确定性检查（慢）
退出码：0 全绿；1 有 FAIL；2 环境/参数问题。
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent          # ci/02_工具
ROOT = HERE.parent                              # ci
CAND = ROOT / "03_候选"
ACC = ROOT / "04_验收" / "A3_recipes_accept"
GIB = 1024 ** 3

ENGINE_RE = re.compile(r"^(P\d+|D\d+|node\d+|single_node)\.sh$")
BASE_SUFFIX_RE = re.compile(r"(__ci)?_(mooncake|memcache)$")
# ENV_TMPL 里的占位符：生成后必须全部替换掉
ENV_TOKENS = ("__IPS__", "__IFACE__", "__CASE_ID__", "__MODEL_SHORT__",
              "__MODEL_PATH__", "__IMAGE__")

sys.path.insert(0, str(HERE))
from gen_a3_recipes import (GEN_CFG, SHELL_BUILTIN, defined_in_env,  # noqa: E402
                            referenced_vars)  # 代次容量/ die 数的唯一真相源 + 变量接线口径


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def labels_of(engines):
    out = []
    for e in engines:
        lab = e[:-3]
        out.append("single" if lab == "single_node" else lab)
    return out


def check_case(gen: str, model: str, name: str, d: Path):
    cfg = GEN_CFG[gen]
    dies, dram = cfg["dies"], cfg["dram_gib"] * GIB
    f = []          # (code, 说明)
    engines = sorted(x for x in os.listdir(d) if ENGINE_RE.match(x))

    if not engines:
        f.append(("S7", "没有引擎脚本（P*/D*/node*/single_node）"))
        return f

    # ---- S4 steps 编号
    steps = d / "steps"
    if not steps.is_dir():
        f.append(("S4", "缺少 steps/"))
        pool_steps = []
    else:
        nums = sorted(int(m.group(1)) for m in
                      (re.match(r"(\d+)_", x) for x in os.listdir(steps)) if m)
        if nums != list(range(1, len(nums) + 1)):
            f.append(("S4", "steps 编号不连续: %s" % nums))
        pool_steps = [p for p in steps.iterdir()
                      if p.suffix == ".sh" and re.search(r"(holder|standalone)", p.name)]

    # ---- S1 die 数
    if not pool_steps:
        f.append(("S1", "没有池服务步骤（holder / standalone）"))
    for p in sorted(pool_steps):
        t = read(p)
        devs = sorted({int(x) for x in re.findall(r"--device /dev/davinci(\d+)", t)})
        if devs != list(range(dies)):
            f.append(("S1", "%s 设备数 %d != %d（%s 应为 %d die）"
                      % (p.name, len(devs), dies, gen, dies)))
        m = re.search(r"ASCEND_RT_VISIBLE_DEVICES=([\d,]+)", t)
        if not m or m.group(1) != ",".join(map(str, range(dies))):
            f.append(("S1", "%s ASCEND_RT_VISIBLE_DEVICES 与 %d die 不一致"
                      % (p.name, dies)))

    # ---- S2 / S3
    for p in d.rglob("*"):
        if not p.is_file() or p.suffix not in (".sh", ".json", ".md"):
            continue
        rel = p.relative_to(d).as_posix()
        t = read(p)
        for tok in ENV_TOKENS:
            if tok in t:
                f.append(("S2", "%s 残留模板占位符 %s" % (rel, tok)))
        if p.suffix == ".sh":
            if "\\n" in t:
                f.append(("S3", "%s 含字面 \\n（脚本不可执行）" % rel))
            if rel != "00_env.sh" and re.search(r"<NODE\d+_IP>", t):
                f.append(("S2", "%s 残留 <NODEi_IP>（只有 00_env.sh 该留）" % rel))

    # ---- S9 池接线
    for e in engines:
        if "--kv-transfer-config" not in read(d / e):
            f.append(("S9", "%s 没有 --kv-transfer-config" % e))

    # ---- S6/S7 preset.pool.json
    pp = d / "preset.pool.json"
    if not pp.exists():
        f.append(("S6", "缺少 preset.pool.json"))
        return f
    try:
        pj = json.loads(read(pp))
    except Exception as e:
        f.append(("S6", "preset.pool.json 解析失败: %s" % e))
        return f

    # 池类型看后缀：基准名本身可能已含 memcache/mooncake（如 ..._memcache_dram__ci_memcache）
    pool = "mooncake" if name.endswith("_mooncake") else \
        "memcache" if name.endswith("_memcache") else "?"
    per = pj.get("per_server") or {}
    if per.get("dram_bytes") != dram:
        f.append(("S6", "per_server.dram_bytes=%s != %d（%d GiB）"
                  % (per.get("dram_bytes"), dram, cfg["dram_gib"])))
    if per.get("ssd_enabled") != (pool == "mooncake"):
        f.append(("S6", "ssd_enabled 与池类型不一致（%s）" % pool))
    if pj.get("server_count") != len(engines):
        f.append(("S7", "server_count=%s != 引擎脚本数 %d"
                  % (pj.get("server_count"), len(engines))))
    if sorted(pj.get("servers") or []) != sorted(labels_of(engines)):
        f.append(("S7", "servers=%s != 引擎标签 %s"
                  % (pj.get("servers"), labels_of(engines))))
    total = (pj.get("total") or {}).get("dram_bytes")
    if total != dram * len(engines):
        f.append(("S6", "total.dram_bytes=%s != %d（台数 x %d GiB）"
                  % (total, dram * len(engines), cfg["dram_gib"])))
    if pj.get("pool") != pool:
        f.append(("S6", "pool=%s 与目录名后缀 %s 不一致" % (pj.get("pool"), pool)))
    if pj.get("recipe") != "%s/%s" % (model, name):
        f.append(("S7", "recipe=%s != %s/%s" % (pj.get("recipe"), model, name)))
    base = BASE_SUFFIX_RE.sub("", name)
    if pj.get("derived_from") != "%s/%s" % (model, base):
        f.append(("S7", "derived_from=%s != %s/%s"
                  % (pj.get("derived_from"), model, base)))
    if not (ROOT.parent / "recipes" / gen / model / base).is_dir():
        f.append(("S7", "基线不存在: recipes/%s/%s/%s" % (gen, model, base)))

    # ---- S5 端口
    eng_ports = set()
    for e in engines:
        eng_ports |= {int(x) for x in re.findall(r"--port[ =](\d+)", read(d / e))}
    pool_ports = {int(v) for v in (pj.get("ports") or {}).values()
                  if isinstance(v, (int, str)) and str(v).isdigit()}
    clash = sorted(eng_ports & pool_ports)
    if clash:
        f.append(("S5", "池端口与引擎 --port 重叠: %s" % clash))

    # ---- S7 00_env.sh
    env = d / "00_env.sh"
    if not env.exists():
        f.append(("S7", "缺少 00_env.sh"))
    else:
        t = read(env)
        m = re.search(r':\s*"\$\{CASE_ID:=([^}]*)\}"', t)
        want = name.replace("_", "-").lower()[:40]
        if not m or m.group(1) != want:
            f.append(("S7", "CASE_ID=%s != %s" % (m.group(1) if m else "<缺失>", want)))
        m = re.search(r"NODE_IPS=\(([^)]*)\)", t)
        n_ips = len(re.findall(r'"<NODE\d+_IP>"', m.group(1))) if m else 0
        if n_ips != len(engines):
            f.append(("S7", "NODE_IPS 条数 %d != 台数 %d" % (n_ips, len(engines))))
        # S11 模型路径不能是变量（带池基线写 ${MODEL_PATH} 时会写出自引用）
        for var in ("MODEL_PATH", "MODEL_SHORT"):
            mv = re.search(r':\s*"\$\{%s:=([^}]*)\}"' % var, t)
            if mv and "$" in mv.group(1):
                f.append(("S11", "%s 默认值含变量（自引用）：%s" % (var, mv.group(1))))

    # ---- S10 router 接线：router.sh 用 $PREFILL_NODE_1/$DECODE_NODE_1，必须 source 00_env.sh
    rp = d / "router.sh"
    if rp.exists() and "00_env.sh" not in read(rp):
        f.append(("S10", "router.sh 未 source 00_env.sh（节点 IP 为空，代理起不来）"))

    # ---- S12 变量接线：脚本引用的变量必须在 00_env.sh 或脚本内定义
    have = set()
    for p in d.rglob("*.sh"):
        have |= defined_in_env(read(p))
    missing = sorted(referenced_vars(str(d)) - have - SHELL_BUILTIN)
    if missing:
        f.append(("S12", "未定义变量（部署时为空）：%s"
                  % " ".join("${%s}" % v for v in missing)))

    # ---- S8 验收层字节一致
    if gen == "A3":
        acc = ACC / model / name
        if acc.is_dir():
            cm = {p.relative_to(d).as_posix(): p for p in d.rglob("*") if p.is_file()}
            am = {p.relative_to(acc).as_posix(): p for p in acc.rglob("*") if p.is_file()}
            for rel in sorted(set(cm) | set(am)):
                if rel not in am:
                    f.append(("S8", "accept 缺 %s" % rel))
                elif rel not in cm:
                    f.append(("S8", "accept 多 %s" % rel))
                elif not filecmp.cmp(cm[rel], am[rel], shallow=False):
                    f.append(("S8", "accept 与候选字节不一致: %s" % rel))
    return f


def static_scan(gens, only):
    fails, warns, cases = [], [], 0
    for gen in gens:
        root = CAND / ("%s_recipes" % gen)
        if not root.is_dir():
            print("跳过（无目录）: %s" % root)
            continue
        for model in sorted(os.listdir(root)):
            md = root / model
            if not md.is_dir():
                continue
            for name in sorted(os.listdir(md)):
                d = md / name
                if not d.is_dir():
                    continue
                if only and only not in "%s/%s" % (model, name):
                    continue
                cases += 1
                for code, msg in check_case(gen, model, name, d):
                    fails.append((code, "%s/%s/%s" % (gen, model, name), msg))
    return fails, warns, cases


def tree_map(root: Path):
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def determinism(gens, only):
    """同一基线生成两次，逐字节比对。"""
    bad = []
    tmp = Path(tempfile.mkdtemp(prefix="kvn_det_"))
    outs = []
    for i in (1, 2):
        dst = tmp / ("run%d" % i)
        for gen in gens:
            env = dict(os.environ, KVN_RECIPES_DST=str(dst / ("%s_recipes" % gen)))
            cmd = [sys.executable, str(HERE / "gen_a3_recipes.py"), "--gen", gen]
            if only:
                cmd += ["--only", only]
            p = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=env, cwd=str(ROOT.parent))
            if p.returncode != 0:
                bad.append((gen, "生成失败 rc=%d: %s" % (p.returncode, (p.stdout or "")[-300:])))
        outs.append(dst)
    for gen in gens:
        a = outs[0] / ("%s_recipes" % gen)
        b = outs[1] / ("%s_recipes" % gen)
        if not a.is_dir() or not b.is_dir():
            continue
        ma, mb = tree_map(a), tree_map(b)
        for rel in sorted(set(ma) | set(mb)):
            if rel not in ma or rel not in mb:
                bad.append((gen, "两次生成文件集不同: %s" % rel))
            elif not filecmp.cmp(ma[rel], mb[rel], shallow=False):
                bad.append((gen, "两次生成字节不同: %s" % rel))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="all", choices=["A2", "A3", "A5", "all"])
    ap.add_argument("--only", default=None, help="按 模型/配方 子串过滤")
    ap.add_argument("--determinism", action="store_true", help="追加：连生成两次逐字节比对")
    a = ap.parse_args(argv)

    gens = ["A2", "A3", "A5"] if a.gen == "all" else [a.gen]
    fails, _, cases = static_scan(gens, a.only)
    for code, case, msg in fails:
        print("FAIL %s %s  %s" % (code, case, msg))
    print("\n静态检查：%d 个候选，FAIL %d 条" % (cases, len(fails)))

    rc = 1 if fails else 0
    if a.determinism:
        bad = determinism(gens, a.only)
        for gen, msg in bad[:20]:
            print("FAIL D %s  %s" % (gen, msg))
        print("确定性检查：%d 处不一致" % len(bad))
        if bad:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
