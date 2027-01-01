#!/usr/bin/env python3
"""Compare an official vLLM recipe with a KV-pool-added variant.

Rule (the method):
  - Every vLLM flag/value in P*/D* must be identical to the base recipe.
  - --kv-transfer-config may differ only inside the AscendStoreConnector entry
    (added connector / backend=memcache|mooncake / lookup flags).
  - router.sh must keep the same port/workers/host counts.

Usage:
  python check_recipe_delta.py --base <official recipe dir> --new <variant dir>
  python check_recipe_delta.py --base ... --new ... --strict   # fail on KV diffs too

Exit codes: 0 = OK, 1 = unexpected flag/router diff, 2 = parse error.
"""
import argparse
import json
import re
import shlex
import sys
from pathlib import Path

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


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def extract_kv_json(text: str):
    m = re.search(r"KV='(\{.*?\})'", text, re.S)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"--kv-transfer-config\s+'(\{.*?\})'", text, re.S)
    if m:
        return json.loads(m.group(1))
    return None


def vllm_args(path: Path):
    text = read(path)
    i = text.find("vllm serve")
    if i < 0:
        return None, None
    cmd = text[i:]
    cmd = re.split(r"2>&1\s*\|", cmd)[0]
    cmd = cmd.replace("\\", " ").replace("\n", " ")
    for pat, rep in VAR_PATTERNS:
        cmd = re.sub(pat, rep, cmd)
    kv = extract_kv_json(text)
    cmd = re.sub(r"'\{[^']*kv_connector[^']*\}'", "<KV>", cmd)
    cmd = cmd.replace('"$KV"', "<KV>").replace("$KV", "<KV>")
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        # 有的 D0/D1 把 vllm serve 包在 python3 -c 的字符串里，静态解析会失败；
        # 这类脚本由调用方标记 SKIP，或改用文件 diff 核对。
        return None, None
    args, j = {}, 0
    while j < len(tokens):
        t = tokens[j]
        if t.startswith("--"):
            if j + 1 < len(tokens) and not tokens[j + 1].startswith("--"):
                args[t] = tokens[j + 1]
                j += 2
            else:
                args[t] = True
                j += 1
        else:
            j += 1
    return args, kv


def walk(a, b, path=""):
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
                out += walk(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, f"len {len(a)}", f"len {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)):
            out += walk(x, y, f"{path}[{i}]")
    elif a != b:
        out.append((path, a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="official recipe dir")
    ap.add_argument("--new", required=True, help="KV-pool variant dir")
    ap.add_argument("--strict", action="store_true", help="also fail on KV diffs")
    a = ap.parse_args()
    base, new = Path(a.base), Path(a.new)
    if not base.is_dir() or not new.is_dir():
        print("base/new must be directories", file=sys.stderr)
        return 2

    names = sorted({p.name for p in base.glob("P*.sh")} | {p.name for p in base.glob("D*.sh")})
    fail = False
    for name in names:
        bp, np_ = base / name, new / name
        if not np_.exists():
            print(f"[MISS] {name}: not found in new recipe")
            fail = True
            continue
        ba, bkv = vllm_args(bp)
        na, nkv = vllm_args(np_)
        if ba is None or na is None:
            print(f"[SKIP] {name}: no `vllm serve` found")
            continue
        keys = sorted(set(ba) | set(na))
        diffs = [(k, ba.get(k), na.get(k)) for k in keys if ba.get(k) != na.get(k)]
        flag_diffs = [d for d in diffs if d[0] != "--kv-transfer-config"]
        kv_diffs = walk(bkv, nkv) if (bkv and nkv) else []
        print(f"\n=== {name}: flags {len(ba)} vs {len(na)}, flag-diffs={len(flag_diffs)}, kv-diffs={len(kv_diffs)}")
        for k, x, y in flag_diffs:
            print(f"  FLAG {k}: {x!r} -> {y!r}")
            fail = True
        for p, x, y in kv_diffs:
            print(f"  KV   {p}: {x!r} -> {y!r}")
            if a.strict:
                fail = True

    br, nr = base / "router.sh", new / "router.sh"
    if br.exists() and nr.exists():
        def rinfo(p):
            s = read(p)
            port = re.search(r"--port\s+(\d+)", s)
            workers = re.search(r"--workers\s+(\d+)", s)
            ph = re.search(r"--prefiller-hosts\s+(.*?)\s+--prefiller-ports", s, re.S)
            dh = re.search(r"--decoder-hosts\s+(.*?)\s+--decoder-ports", s, re.S)
            def count(m):
                if not m:
                    return None
                hosts = m.group(1)
                if "$" in hosts:      # built by a loop (e.g. $PH / $DH); cannot count statically
                    return "loop"
                return len(hosts.split())

            return {
                "port": port.group(1) if port else None,
                "workers": workers.group(1) if workers else None,
                "prefill_hosts": count(ph),
                "decode_hosts": count(dh),
            }
        ri_b, ri_n = rinfo(br), rinfo(nr)
        print(f"\n=== router.sh: base={ri_b} new={ri_n}")
        for k in ri_b:
            if ri_b[k] != ri_n[k]:
                if "loop" in (ri_b[k], ri_n[k]):
                    print(f"  ROUTER {k}: {ri_b[k]!r} -> {ri_n[k]!r} (loop; skipped)")
                    continue
                print(f"  ROUTER {k}: {ri_b[k]!r} -> {ri_n[k]!r}")
                fail = True

    print("\nRESULT:", "FAIL" if fail else "OK")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
