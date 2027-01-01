#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三层差异检查：知识库/recipes(基线) -> A3_recipes(候选) -> A3_recipes_accept(验收)。

约束（用户确认，2026-12-31）：
  L1 参数层：vllm serve 的普通 flag 与基线 0 差异；
             仅允许 --kv-transfer-config 池增量、位置参数 官方ID -> ${MODEL_PATH}。
  L2 启动层：docker run / 池脚本允许新增启动参数（-d/--name/--label/挂载/log-opt/
             memlock/HCCL env/离线开关/容器名派生），不允许删除或改既有取值。
  L3 池层：允许新增 pool/、steps/、preset.pool.json、00_env.sh，以及新增池相关行。
  accept 层：与候选 字节 0 差异（验证记录不放在配方目录内）。

用法：
  python tools/diff_chain.py --base <基线目录> --candidate <候选目录> [--accept <验收目录>]
  python 02_工具/diff_chain.py --all        # 扫描 05_历史/*/stage/*/meta.json
  python 02_工具/diff_chain.py --accept-root 04_验收/A3_recipes_accept
输出：stdout Markdown + 可选 --json <path>
退出码：0 只有声明差异；1 存在未声明差异；2 解析失败。
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

VAR_PATTERNS = [
    (r"\$\{HOST_P0\}|\$PREFILL_NODE_1|\$P_IP\b", "<P0>"),
    (r"\$\{HOST_P1\}|\$PREFILL_NODE_2", "<P1>"),
    (r"\$\{HOST_D0\}|\$DECODE_NODE_1|\$D_IP\b", "<D0>"),
    (r"\$\{HOST_D1\}|\$DECODE_NODE_2", "<D1>"),
    (r"\$\{HOST_P\}", "<P0>"),
    (r"\$\{HOST_D\}", "<D0>"),
    (r"\$\{MODEL_PATH\}|\$MODEL\b", "<MODEL>"),
    (r"\$\{IFACE_NAME\}|\$NIC\b", "<NIC>"),
]

ENGINE_RE = re.compile(r"^(P\d+|D\d+|node\d+|single_node)\.sh$")
POOL_PAT = re.compile(
    r"kv-transfer-config|AscendStoreConnector|MOONCAKE_|MC_STORE|MMC_|MEMCACHE_|"
    r"POOL_CFG_DIR|POOL_CLUSTER_ID|memfabric|store\.init|init_bm|hcom_url|"
    r"global_segment_size|local_buffer|tenant_id|PYTHONHASHSEED|"
    r"ASCEND_ENABLE_USE_FABRIC_MEM|ASCEND_GLOBAL_RESOURCE_CONFIG|"
    r"HOLDER_DIR|SSD_DEVICE_PATH|LOCAL_SERVICE_IP"
)
LAUNCH_PAT = re.compile(
    r"--ulimit\s+memlock|--log-opt|--label\b|--name\b|(?:^|\s)-d(?:\s|$)|"
    r"VLLM_USE_MODELSCOPE=False|-e\s+HCCL_|-e\s+GLOO_|-e\s+TP_SOCKET|-e\s+HCCL_IF_IP|"
    r"-v\s+/mnt/share_space|-v\s+/mnt/weight|--ipc=host|--shm-size"
)
MODEL_PAT = re.compile(r"\$\{MODEL_PATH\}|\$MODEL_PATH")
SYNTAX_PAT = re.compile(r"\\n")
SEQ_PAT = re.compile(r"seq\s+1\s+(\d+)")

SEVERITY = {
    "MISSING": "FAIL",
    "MUTATION": "FAIL",
    "SYNTAX": "FAIL",
    "ACCEPT_DRIFT": "FAIL",
    "PARSE": "FAIL",
    "POOL": "OK",
    "LAUNCH": "OK",
    "MODEL": "OK",
    "DOC": "WARN",
    "UNKNOWN_ADD": "WARN",
}


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def norm_vars(s: str) -> str:
    for pat, rep in VAR_PATTERNS:
        s = re.sub(pat, rep, s)
    return s


def join_continuations(text: str) -> str:
    return re.sub(r"\\\s*\n", " ", text)


def kv_spans(text):
    """(start, end) of every JSON object that follows --kv-transfer-config（支持嵌套）。"""
    spans = []
    i = 0
    while True:
        j = text.find("--kv-transfer-config", i)
        if j < 0:
            break
        k = text.find("{", j)
        if k < 0:
            break
        depth, m = 0, k
        while m < len(text):
            c = text[m]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        spans.append((k, m + 1))
        i = m + 1
    return spans


def parse_engine(path: Path):
    """Return dict(docker=[tokens], vllm=[tokens], model=str, flags=dict, kv=obj) or None."""
    raw = read(path)
    if "vllm serve" not in raw:
        return None
    text = join_continuations(raw)
    i = text.find("vllm serve")
    if i < 0:
        return None
    tail = text[i:]
    tail = re.split(r"2>&1\s*\|", tail)[0]
    tail = norm_vars(tail)
    kv = None
    spans = kv_spans(tail)
    if spans:
        try:
            kv = json.loads(tail[spans[0][0]:spans[0][1]])
        except Exception:
            kv = None
        for a, b in reversed(spans):
            tail = tail[:a] + "<KV>" + tail[b:]
    try:
        vtok = shlex.split(tail, posix=True)
    except ValueError:
        return None
    if len(vtok) < 2 or vtok[0] != "vllm" or vtok[1] != "serve":
        return None
    model = vtok[2] if len(vtok) > 2 and not vtok[2].startswith("-") else None
    flags = {}
    j = 2
    while j < len(vtok):
        t = vtok[j]
        if t.startswith("--"):
            if j + 1 < len(vtok) and not vtok[j + 1].startswith("--"):
                flags[t] = vtok[j + 1]
                j += 2
            else:
                flags[t] = True
                j += 1
        else:
            j += 1
    # docker part: from 'docker' before vllm to vllm
    head = text[:i]
    k = head.rfind("docker")
    dtok = []
    if k >= 0 and "run" in head[k:]:
        dpart = norm_vars(head[k:])
        try:
            dtok = shlex.split(dpart, posix=True)
        except ValueError:
            dtok = []
    return dict(docker=dtok, vllm=vtok, model=model, flags=flags, kv=kv, raw=raw)


def pair_tokens(toks):
    """把 -v/-e/--name 等与其取值合成一个单元，避免只看到裸 flag。"""
    out = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in ("-v", "-e", "--name", "--label", "--log-opt", "--ulimit",
                 "--device", "--entrypoint") and i + 1 < len(toks):
            out.append(t + " " + toks[i + 1])
            i += 2
        else:
            out.append(t)
            i += 1
    return out


def classify_pair(p: str) -> str:
    if POOL_PAT.search(p):
        return "POOL"
    if LAUNCH_PAT.search(p) or p.startswith(("-v ", "-e ", "--name ", "--label ",
                                             "--log-opt ", "--ulimit ")):
        return "LAUNCH"
    if MODEL_PAT.search(p):
        return "MODEL"
    return "UNKNOWN_ADD"


def classify_add(tok: str) -> str:
    s = tok
    if POOL_PAT.search(s):
        return "POOL"
    if LAUNCH_PAT.search(s):
        return "LAUNCH"
    if MODEL_PAT.search(s):
        return "MODEL"
    if SYNTAX_PAT.search(s):
        return "SYNTAX"
    return "UNKNOWN_ADD"


def classify_line(line: str, old: str | None = None) -> str:
    s = line.strip()
    if not s:
        return "OK"
    if SYNTAX_PAT.search(s):
        return "SYNTAX"
    if old is not None:
        if SEQ_PAT.search(old) and SEQ_PAT.search(s):
            return "MUTATION"
        if old.strip().startswith("NAME=") and s.startswith("NAME="):
            return "LAUNCH"
        if "vllm serve" in old and MODEL_PAT.search(s):
            return "MODEL"
    if POOL_PAT.search(s):
        return "POOL"
    if LAUNCH_PAT.search(s):
        return "LAUNCH"
    if MODEL_PAT.search(s):
        return "MODEL"
    return "UNKNOWN_ADD"


def line_findings(base_text: str, cand_text: str):
    out = []
    bl = base_text.splitlines()
    cl = cand_text.splitlines()
    sm = difflib.SequenceMatcher(a=bl, b=cl, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for a, b in zip(bl[i1:i2], cl[j1:j2]):
                out.append((classify_line(b, a), f"~ {a.strip()[:110]} -> {b.strip()[:110]}"))
        elif tag == "replace":
            for a in bl[i1:i2]:
                out.append(("MUTATION", f"- {a.strip()[:110]}"))
            for b in cl[j1:j2]:
                out.append((classify_line(b), f"+ {b.strip()[:110]}"))
        elif tag == "delete":
            for a in bl[i1:i2]:
                out.append(("MUTATION", f"- {a.strip()[:110]}"))
        elif tag == "insert":
            for b in cl[j1:j2]:
                out.append((classify_line(b), f"+ {b.strip()[:110]}"))
    return out


def walk_json(a, b, path=""):
    out = []
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append((path + "/" + k, "<missing>", b[k]))
            elif k not in b:
                out.append((path + "/" + k, a[k], "<missing>"))
            else:
                out += walk_json(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, f"len {len(a)}", f"len {len(b)}"))
        for idx, (x, y) in enumerate(zip(a, b)):
            out += walk_json(x, y, f"{path}[{idx}]")
    elif a != b:
        out.append((path, a, b))
    return out


def file_map(root: Path):
    return {str(p.relative_to(root)).replace("\\", "/"): p for p in root.rglob("*") if p.is_file()}


def is_pool_path(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in ("steps", "pool", "mmc_conf") for p in parts):
        return True
    low = rel.lower()
    return "mmc" in low or "pool" in low


def is_kv_value(v) -> bool:
    return isinstance(v, str) and ("kv_connector" in v or "AscendStoreConnector" in v)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compare(base: Path, cand: Path, accept: Path | None):
    findings = []  # (severity, layer, item, detail)
    bm, cm = file_map(base), file_map(cand)
    declared_removed = set()
    dp = cand / "_delta.json"
    if dp.exists():
        try:
            dd = json.loads(read(dp))
            declared_removed = {x.get("name") for x in dd.get("removed_env", [])}
        except Exception:
            declared_removed = set()

    for rel in sorted(set(bm) - set(cm)):
        if is_pool_path(rel):
            findings.append(("WARN", "L3", rel,
                             "POOL_REPLACE: 基线池层文件被替换（确认新池层完整）"))
        else:
            findings.append(("FAIL", "L1", rel, "MISSING: 基线文件在候选中不存在"))

    engine_names = [r for r in bm if ENGINE_RE.match(Path(r).name)]
    for rel in engine_names:
        if rel not in cm:
            continue
        b = parse_engine(bm[rel])
        c = parse_engine(cm[rel])
        if b is None or c is None:
            findings.append(("FAIL", "L1", rel, "PARSE: 无法解析 vllm serve"))
            continue
        if "\\n" in c["raw"]:
            findings.append(("FAIL", "L2", rel, "SYNTAX: 脚本含字面 \\n"))
        # L1 flags
        for k in sorted(set(b["flags"]) | set(c["flags"])):
            if k == "--kv-transfer-config":
                continue
            if b["flags"].get(k) != c["flags"].get(k):
                findings.append(("FAIL", "L1", f"{rel} {k}",
                                 f"FLAG: {b['flags'].get(k)!r} -> {c['flags'].get(k)!r}"))
        # model positional
        if b["model"] != c["model"]:
            if MODEL_PAT.search(str(c["model"])) or c["model"] == "<MODEL>":
                findings.append(("OK", "L1", f"{rel} model", f"MODEL: {b['model']} -> {c['model']}"))
            else:
                findings.append(("FAIL", "L1", f"{rel} model", f"MODEL: {b['model']} -> {c['model']}"))
        # kv json
        if b["kv"] or c["kv"]:
            for p, x, y in walk_json(b["kv"], c["kv"]):
                findings.append(("OK", "L3", f"{rel} kv{p}", f"KV: {x!r} -> {y!r}"))
        # L2 docker tokens（按 flag+value 配对比较）
        bc = collections.Counter(pair_tokens(b["docker"]))
        cc = collections.Counter(pair_tokens(c["docker"]))
        for tok, n in (cc - bc).items():
            if tok == "n" and "\\n" in c["raw"]:
                continue  # 字面 \n 的产物，已由 SYNTAX 报告
            kind = classify_pair(tok)
            findings.append(("OK" if kind in ("POOL", "LAUNCH") else "WARN",
                             "L2", rel, f"+ {tok}" + (f" x{n}" if n > 1 else "")))
        for tok, n in (bc - cc).items():
            m = re.match(r"-e\s+([A-Za-z0-9_]+)=", tok)
            if m and m.group(1) in declared_removed:
                findings.append(("OK", "L3", rel, f"DECLARED_REMOVE: {tok}"))
                continue
            findings.append(("FAIL", "L2", rel, f"- {tok}" + (f" x{n}" if n > 1 else "")))

    for rel in sorted(set(cm) - set(bm)):
        name = Path(rel).name
        if rel.startswith("pool/") or rel.startswith("steps/") or name in (
            "preset.pool.json", "00_env.sh", "_delta.json"
        ):
            findings.append(("OK", "L3", rel, "ADD: 池增量文件"))
        elif name in ("README.pool.md", "README.base.md", "POOL.md"):
            findings.append(("OK", "L3", rel, "ADD: 池说明文档（基线文档保持原样）"))
        elif name.endswith(".md"):
            findings.append(("WARN", "L3", rel, "ADD: 文档"))
        else:
            findings.append(("WARN", "L3", rel, "ADD: 未声明新增文件"))

    for rel in sorted(set(bm) & set(cm)):
        if rel in engine_names:
            continue
        bt, ct = read(bm[rel]), read(cm[rel])
        if bt == ct:
            continue
        if rel.endswith(".md"):
            findings.append(("WARN", "L3", rel,
                             "DOC_REWRITE: 文档被改写（建议基线文档原样保留，池说明放新增文件）"))
            continue
        if Path(rel).name == "preset.json":
            try:
                bj, cj = json.loads(bt), json.loads(ct)
            except Exception:
                findings.append(("FAIL", "L3", rel, "MUTATION: preset.json 解析失败"))
                continue
            diffs = walk_json(bj, cj)
            ident = [(p, x, y) for p, x, y in diffs
                     if p.rsplit("/", 1)[-1] in ("preset", "kv_offload")]
            other = [(p, x, y) for p, x, y in diffs
                     if p.rsplit("/", 1)[-1] not in ("preset", "kv_offload")]
            if ident:
                findings.append(("OK", "L3", rel,
                                 f"IDENTITY: {len(ident)} 处变体标识变更（preset/kv_offload）"))
            for p, x, y in other:
                if is_kv_value(x) or is_kv_value(y):
                    findings.append(("OK", "L3", f"{rel}:{p}",
                                     "POOL: kv-transfer-config 池后端变更"))
                else:
                    findings.append(("FAIL", "L3", f"{rel}:{p}",
                                     f"MUTATION: {x!r} -> {y!r}"))
            continue
        for sev, detail in line_findings(bt, ct):
            findings.append((SEVERITY.get(sev, "WARN"), "L2" if rel.endswith(".sh") else "L3",
                             rel, f"{sev}: {detail}"))

    if accept is not None:
        am = file_map(accept)
        for rel in sorted(set(cm) | set(am)):
            if rel not in am:
                findings.append(("FAIL", "ACC", rel, "ACCEPT_DRIFT: 候选有、accept 缺"))
            elif rel not in cm:
                findings.append(("FAIL", "ACC", rel, "ACCEPT_DRIFT: accept 有、候选缺"))
            elif sha(cm[rel]) != sha(am[rel]):
                findings.append(("FAIL", "ACC", rel, "ACCEPT_DRIFT: 字节不一致"))
    return findings


def render(title: str, findings, out_md: Path | None = None):
    order = {"FAIL": 0, "WARN": 1, "OK": 2}
    rows = sorted(findings, key=lambda f: (order.get(f[0], 9), f[1], f[2]))
    counts = collections.Counter(f[0] for f in rows)
    lines = [f"# {title}", "",
             f"- FAIL: **{counts.get('FAIL', 0)}** | WARN: **{counts.get('WARN', 0)}** | "
             f"OK(声明差异): **{counts.get('OK', 0)}**", "",
             "| 级别 | 层 | 文件/项 | 说明 |", "|---|---|---|---|"]
    for sev, layer, item, detail in rows:
        lines.append(f"| {sev} | {layer} | `{item}` | {detail.replace('|', '/')} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(text, encoding="utf-8")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--candidate")
    ap.add_argument("--accept")
    ap.add_argument("--all", action="store_true", help="扫描 A3_recipes_accept_*/stage/*/meta.json")
    ap.add_argument("--explain-accept", action="store_true",
                    help="对比 候选 -> accept，列出验收副本改了什么（用于回写生成器）")
    ap.add_argument("--accept-root", help="按 A3_recipes_accept 根目录批量对拍（含 base→候选）")
    ap.add_argument("--out", help="Markdown 输出路径")
    a = ap.parse_args(argv)

    if a.all:
        root = Path.cwd()
        stages = sorted(root.glob("05_历史/*/stage/*/meta.json"))
        if not stages:
            stages = sorted(root.glob("**/A3_recipes_accept_*/stage/*/meta.json"))
        recipes = root / "03_候选" / "A3_recipes"
        if not recipes.is_dir():
            recipes = root / "A3_recipes"
        kb = root / "recipes"
        if not kb.is_dir():
            kb = root / "知识库" / "recipes"
        if not kb.is_dir():
            kb = root.parent / "知识库" / "recipes"
        kb_a3 = kb / "A3" if (kb / "A3").is_dir() else kb
        bad = 0
        for meta_p in stages:
            meta = json.loads(read(meta_p))
            md, rc = meta.get("model_dir"), meta.get("recipe")
            base_name = re.sub(r"_(?:mooncake|memcache)$", "", rc)
            base = kb_a3 / md / base_name
            cand = recipes / md / rc
            acc = meta_p.parent / "recipe"
            if not base.is_dir() or not cand.is_dir():
                print(f"[SKIP] {meta_p.parent.name}: base={base.is_dir()} cand={cand.is_dir()}")
                continue
            f = compare(base, cand, acc if acc.is_dir() else None)
            c = render(f"{meta_p.parent.name}  ({md}/{rc})", f)
            if c.get("FAIL"):
                bad += 1
        return 1 if bad else 0

    if a.accept_root:
        acc_root = Path(a.accept_root).resolve()
        cwd = Path.cwd()
        recipes = cwd / "03_候选" / "A3_recipes"
        if not recipes.is_dir():
            recipes = cwd / "ci" / "03_候选" / "A3_recipes"
        if not recipes.is_dir():
            recipes = cwd / "A3_recipes"
        if not recipes.is_dir():
            recipes = cwd.parent / "03_候选" / "A3_recipes"
        kb = cwd / "recipes"
        if not kb.is_dir():
            kb = cwd / "知识库" / "recipes"
        if not kb.is_dir():
            kb = cwd.parent.parent / "知识库" / "recipes"
        kb_a3 = kb / "A3" if (kb / "A3").is_dir() else kb
        if not recipes.is_dir() or not kb.is_dir():
            print(f"找不到 A3_recipes 或 recipes（cwd={cwd}）", file=sys.stderr)
            return 2
        bad = 0
        for cand in sorted(recipes.glob("*/*")):
            if not cand.is_dir():
                continue
            model, name = cand.parent.name, cand.name
            base_name = re.sub(r"_(?:mooncake|memcache)$", "", name)
            base = kb_a3 / model / base_name
            acc = acc_root / model / name
            if not base.is_dir():
                print(f"[SKIP] {model}/{name}: base missing ({base})")
                continue
            f = compare(base, cand, acc if acc.is_dir() else None)
            c = render(f"{model}/{name}" + ("" if acc.is_dir() else "  [candidate only]"), f)
            if c.get("FAIL"):
                bad += 1
        return 1 if bad else 0

    if a.explain_accept:
        if not a.candidate or not a.accept:
            ap.error("--explain-accept 需要 --candidate 和 --accept")
        cand, acc = Path(a.candidate), Path(a.accept)
        findings = compare(cand, acc, None)
        c = render(f"验收副本改了什么: {cand.name} -> accept",
                   findings, Path(a.out) if a.out else None)
        return 1 if c.get("FAIL") else 0

    if not a.base or not a.candidate:
        ap.error("--base 和 --candidate 必填（或用 --all）")
    base, cand = Path(a.base), Path(a.candidate)
    acc = Path(a.accept) if a.accept else None
    if not base.is_dir() or not cand.is_dir():
        print(f"目录不存在: base={base} cand={cand}", file=sys.stderr)
        return 2
    if acc is not None and not acc.is_dir():
        print(f"accept 目录不存在: {acc}", file=sys.stderr)
        return 2
    findings = compare(base, cand, acc)
    c = render(f"{base.name} -> {cand.name}", findings, Path(a.out) if a.out else None)
    return 1 if c.get("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
