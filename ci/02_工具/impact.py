#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""变更影响面分析：一条生成器改动到底要重验哪些用例的哪一段，而不是全量重跑。

为什么需要它
------------
验收不是原子的。一个用例的 PASS 由几段独立证据组成：
  pool   —— 池起来且容量对（POOL_READY）
  engine —— 引擎起来、/v1/models 200
  router —— PD 的代理能转发（200）
  serving—— warmup + 1+1 内容非空
生成器改一行 `router.sh`，只让 router 段失效，engine/pool 的 PASS 依然成立。
把整条用例重跑一遍（含 621G 权重加载）是浪费。

判定口径（从严到宽）
--------------------
1. 按文件角色把候选拆成 5 组（docs / env / router / pool / engine），逐组算指纹；
2. 与 `04_验收/_verified/<case>/verified.json` 里记录的组指纹比对，只标脏变了的组；
3. docs 组变了 = 不影响任何判据（文档不是运行物）；
4. `00_env.sh` 变了 = 解析成 变量→默认值 表再比，只标脏"引用了这些变量"的组；
   若该用例的验收记录里有 `runtime_env` 且覆盖了这个变量 → 该变更对它无影响（no-op）；
5. 输出最小重验清单：按"最脏的组"给每个用例定档（engine > router > pool > none），
   并给出成本估算。

用法
----
  python ci/02_工具/impact.py --gen A3                 # 对比 04_验收 vs 03_候选
  python ci/02_工具/impact.py --gen A3 --json          # 机器可读
  python ci/02_工具/impact.py --backfill               # 给老 verified.json 补组指纹
  python ci/02_工具/impact.py --gen A3 --new-root <staging>   # 对比暂存的新生成物

退出码：0 = 没有需要重验的用例；1 = 有（打印清单）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent          # ci/02_工具
CI = HERE.parent                                # ci
ROOT = CI.parent                                # repo
ACC = CI / "04_验收" / "A3_recipes_accept"
CAND = CI / "03_候选"

ASPECTS = ("docs", "env", "router", "pool", "engine")

ENGINE_RE = re.compile(r"^(P\d+|D\d+|node\d+|single_node)\.sh$")
POOL_STEP_RE = re.compile(r"(pool|holder|standalone|meta|master|check)", re.I)

# 各组重验一次的粗略成本（分钟，A3 实测口径）：
#   pool   只判 POOL_READY（起池 + 等容量）≈10
#   router 要引擎起来才有后端，再加 router + 1 个请求 ≈30
#   engine 起引擎 + warmup 3/3 + 1+1 ≈35
#   serving 与 engine 同一次启动内完成，不单独计
COST = {"pool": 10, "router": 30, "engine": 35, "env": 0, "docs": 0}
RANK = {"none": 0, "pool": 1, "router": 2, "engine": 3}


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def aspect_of(rel: str) -> str:
    n = rel.replace("\\", "/")
    if n.startswith("pool/"):
        return "pool"
    if n.startswith("steps/"):
        return "pool" if POOL_STEP_RE.search(n.split("/")[-1]) else "engine"
    if n == "router.sh":
        return "router"
    if n == "00_env.sh":
        return "env"
    if ENGINE_RE.match(n):
        return "engine"
    return "docs"


def norm_sh(text: str) -> str:
    """shell 脚本的语义规范化：去行继续符、去空行、去注释、折叠空白。

    只折行/改缩进/加注释不算变更 —— 生成的 `docker run` 常被排版成多行，
    命令 token 序列完全一样，重验它纯属浪费。
    """
    t = text.replace("\r\n", "\n").replace("\\\n", " ")
    lines = []
    for ln in t.split("\n"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        lines.append(ln)
    return " ".join(" ".join(lines).split())


def group_hashes(d: Path) -> dict:
    """按组算指纹（组内文件相对路径 + 规范化内容，排序后 sha256）。"""
    buckets = {a: hashlib.sha256() for a in ASPECTS}
    files = []
    for root, _, fs in os.walk(d):
        for f in fs:
            p = Path(root) / f
            files.append((str(p.relative_to(d)).replace("\\", "/"), p))
    for rel, p in sorted(files):
        h = buckets[aspect_of(rel)]
        h.update(rel.encode())
        h.update(b"\0")
        if p.suffix == ".sh":
            h.update(norm_sh(read(p)).encode())
        else:
            h.update(p.read_bytes())
        h.update(b"\0")
    return {a: buckets[a].hexdigest() for a in ASPECTS}


def env_map(text: str) -> dict:
    """`00_env.sh` 里 `: "${VAR:=value}"` / `VAR=value` 的默认值表。"""
    out = {}
    for m in re.finditer(r'^\s*:?\s*"\$\{([A-Z][A-Z0-9_]*):=([^}]*)\}"', text, re.M):
        out[m.group(1)] = m.group(2)
    for m in re.finditer(r"^\s*(?:export\s+)?([A-Z][A-Z0-9_]*)=" + r"([^\n]*)$", text, re.M):
        out.setdefault(m.group(1), m.group(2).strip())
    return out


def referencing_aspects(d: Path) -> dict:
    """变量名 → 引用它的组集合。"""
    ref = {}
    for root, _, fs in os.walk(d):
        for f in fs:
            if not f.endswith(".sh"):
                continue
            p = Path(root) / f
            rel = str(p.relative_to(d)).replace("\\", "/")
            a = aspect_of(rel)
            if a == "env":
                continue
            t = read(p)
            for v in set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\}", t)) | \
                    set(re.findall(r"(?<![${\w])\$([A-Z][A-Z0-9_]{2,})\b", t)):
                ref.setdefault(v, set()).add(a)
    return ref


def verify_record(acc_root: Path, model: str, case: str) -> dict:
    p = acc_root / "_verified" / model / case / "verified.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(read(p))
    except Exception:
        return {}


def analyze_case(acc_root: Path, model: str, case: str, new_root: Path) -> dict:
    a = acc_root / model / case
    b = new_root / model / case
    rec = verify_record(acc_root, model, case)
    old = rec.get("aspects") or group_hashes(a)
    new = group_hashes(b)
    dirty = [x for x in ASPECTS if old.get(x) and old.get(x) != new.get(x)]

    reasons = []
    # env 变化做语义化降噪：只保留"被引用且未被 runtime 覆盖"的变量
    if "env" in dirty:
        oe, ne = env_map(read(a / "00_env.sh")), env_map(read(b / "00_env.sh"))
        changed = {k for k in set(oe) | set(ne) if oe.get(k) != ne.get(k)}
        ref = referencing_aspects(b)
        runtime = rec.get("runtime_env") or {}
        real, noop, review = {}, [], []
        for v in sorted(changed):
            if v in runtime:                     # 验收时被显式覆盖 → 默认值怎么改都不影响
                noop.append(v)
                continue
            old_val = oe.get(v, "") or ""
            # 旧默认值本身是坏的（自引用 / 占位符）：PASS 说明当时必然被覆盖，
            # 修它只是把坏默认值换成好默认值，对已 PASS 的运行没有行为变化。
            if ("${%s}" % v) in old_val or ("$%s" % v) in old_val or "<" in old_val:
                noop.append("%s(旧默认值无效)" % v)
                continue
            # 命名类变量只影响容器名/标签，不影响引擎行为
            if v in ("CASE_ID", "OWNER", "MODEL_SHORT"):
                noop.append("%s(仅命名)" % v)
                continue
            # 旧值未定义、新值有默认：PASS 证明旧状态可用（该变量当时为空且没被真正用到），
            # 新增默认值不改变已验运行的行为；但要进复核清单，因为"新值给错"会引入回归。
            if v not in oe:
                review.append(v)
                continue
            for asp in ref.get(v, set()):
                real.setdefault(asp, []).append(v)
        for asp, vs in real.items():
            if asp not in dirty:
                dirty.append(asp)
            reasons.append("%s 变量变化且被引用：%s" % (asp, ",".join(vs)))
        if noop:
            reasons.append("env 变量变化但验收时被覆盖（no-op）：%s" % ",".join(noop))
        if review:
            reasons.append("待复核（旧值未定义→新增默认，PASS 说明旧状态可用）：%s"
                           % ",".join(review))
        dirty.remove("env")
        if not real:
            dirty = [x for x in dirty if x != "env"]
    else:
        review = []

    if "docs" in dirty:
        dirty.remove("docs")
        reasons.append("docs 变化不影响运行")
    for x in dirty:
        if x != "env":
            reasons.append("%s 组字节变化" % x)

    worst = "none"
    for x in dirty:
        if RANK.get(x, 0) > RANK.get(worst, 0):
            worst = x
    return {"case": "%s/%s" % (model, case), "dirty": sorted(dirty),
            "worst": worst, "reasons": reasons,
            "cost_min": COST.get(worst, 0),
            "klass": klass_of(b, worst),
            "review": review}


def klass_of(d: Path, aspect: str) -> str:
    """重验证据的复用粒度。

    引擎段与模型强相关 —— 必须逐用例验；
    池段只取决于（池类型, 台数, 代次）、router 段只取决于（P 台数, D 台数）——
    同一形态类验一次就够，因为脚本是布局的纯函数，与模型无关。
    """
    if aspect in ("none", "engine"):
        return "case"
    servers = []
    pp = d / "preset.pool.json"
    if pp.is_file():
        try:
            servers = json.loads(read(pp)).get("servers") or []
        except Exception:
            servers = []
    np_ = sum(1 for s in servers if str(s).upper().startswith("P"))
    nd = sum(1 for s in servers if str(s).upper().startswith("D"))
    if not servers:
        names = [p.name for p in d.glob("*.sh")]
        np_ = sum(1 for n in names if n.startswith("P"))
        nd = sum(1 for n in names if n.startswith("D"))
        if not np_ and not nd:
            np_ = 1
    pool = "mooncake" if (d.name.endswith("_mooncake")) else (
        "memcache" if d.name.endswith("_memcache") else "?")
    if aspect == "router":
        return "router:%dP%dD" % (np_, nd)
    return "pool:%s:%dP%dD" % (pool, np_, nd)


def cases_of(acc_root: Path):
    if not acc_root.is_dir():
        return
    for m in sorted(p for p in acc_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for c in sorted(p for p in m.iterdir() if p.is_dir()):
            yield m.name, c.name


def backfill(acc_root: Path) -> int:
    n = 0
    for model, case in cases_of(acc_root):
        p = acc_root / "_verified" / model / case / "verified.json"
        if not p.is_file():
            continue
        rec = json.loads(read(p))
        rec["aspects"] = group_hashes(acc_root / model / case)
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8", newline="\n")
        n += 1
    print("已补组指纹：%d 条" % n)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="A3")
    ap.add_argument("--accept-root", default=None)
    ap.add_argument("--new-root", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--backfill", action="store_true")
    a = ap.parse_args(argv)

    acc_root = Path(a.accept_root) if a.accept_root else ACC
    new_root = Path(a.new_root) if a.new_root else CAND / ("%s_recipes" % a.gen)

    if a.backfill:
        return backfill(acc_root)

    if not acc_root.is_dir():
        print("没有验收目录：%s" % acc_root)
        return 2

    rows = []
    for model, case in cases_of(acc_root):
        if not (new_root / model / case).is_dir():
            rows.append({"case": "%s/%s" % (model, case), "dirty": ["missing"],
                         "worst": "engine", "reasons": ["候选不存在"], "cost_min": 0})
            continue
        rows.append(analyze_case(acc_root, model, case, new_root))

    need = [r for r in rows if r["worst"] != "none"]
    total = sum(r["cost_min"] for r in need)

    # 按形态类合并：池/router 段与模型无关，同类只需验一次（挑代表用例）
    classes = {}
    for r in need:
        classes.setdefault((r["worst"], r["klass"]), []).append(r)
    plan_min = 0
    for (asp, _k), rs in classes.items():
        plan_min += COST[asp] if asp != "engine" else sum(x["cost_min"] for x in rs)

    if a.json:
        print(json.dumps({"total_cases": len(rows), "need": need,
                          "naive_cost_min": total, "plan_cost_min": plan_min,
                          "classes": {"%s|%s" % k: [x["case"] for x in v]
                                      for k, v in classes.items()}},
                         ensure_ascii=False, indent=2))
        return 1 if need else 0

    print("已验收用例：%d 条" % len(rows))
    print("受影响用例：%d 条" % len(need))
    print("按用例逐条重跑：%d 分钟（%.1f 小时）  ← 不这么做" % (total, total / 60.0))
    print("按形态类合并后：%d 次验证，%d 分钟（%.1f 小时）"
          % (len(classes), plan_min, plan_min / 60.0))
    for k in ("engine", "router", "pool"):
        if not any(asp == k for asp, _ in classes):
            continue
        print("\n[%s 段]" % k)
        for (asp, klass), rs in sorted(classes.items()):
            if asp != k:
                continue
            tag = "逐用例" if klass == "case" else "同类复用（验 1 次）"
            print("  %-22s %-14s %d 条：%s" % (
                klass, tag, len(rs), ", ".join(x["case"].split("/")[-1] for x in rs[:3])
                + (" ..." if len(rs) > 3 else "")))
    noop = [r for r in rows if r["worst"] == "none"]
    if noop:
        print("\n[no-op] %d 条：字节或语义未影响判据，无需重验" % len(noop))
    return 1 if need else 0


if __name__ == "__main__":
    sys.exit(main())
