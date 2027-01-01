#!/usr/bin/env python3
"""Match a tested script directory against KV_NAVIGATOR recipes by vLLM flag fingerprint.

Supports both recipe layouts:
  - recipe dir with P*.sh / D*.sh / node*.sh (full scripts)
  - recipe dir with only preset.json (points.*.prefill/decode.argv)

`--kv-transfer-config` is ignored in scoring: the tested dir is expected to add
the KV-pool connector, so that flag is allowed to differ.

Usage:
  python match_recipe.py --test <tested dir> --recipes ../recipes --pool mooncake

Output:
  - top-N candidates with diff score (0 = exact match on all non-KV flags)
  - suggested output directory name:
      matched   : <recipe_name>_<pool>
      unmatched : <test_dir_name>_nonrecipe_<pool>

Exit code: 0 = matched, 1 = no exact match, 2 = usage/parse error.
"""
import argparse
import json
import re
import shlex
import sys
from pathlib import Path

KV_FLAG = "--kv-transfer-config"


def norm(s: str) -> str:
    # IP / path / shell variable 统一成 <VAR>，避免“字面 IP”和“$变量”被判成不同
    s = re.sub(r"10\.246\.63\.\d+", "<VAR>", s)
    s = re.sub(r"/mnt/[^\s'\"]+", "<VAR>", s)
    s = re.sub(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", "<VAR>", s)
    s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "<VAR>", s)
    return s


def tokens_to_args(tokens):
    args, j = {}, 0
    while j < len(tokens):
        t = tokens[j]
        if t.startswith("--"):
            if j + 1 < len(tokens) and not tokens[j + 1].startswith("--"):
                args[t] = norm(tokens[j + 1])
                j += 2
            else:
                args[t] = True
                j += 1
        else:
            j += 1
    return args


def parse_text(text: str):
    i = text.find("vllm serve")
    if i < 0:
        return None
    cmd = text[i:]
    cmd = re.split(r"2>&1\s*\|", cmd)[0]
    cmd = cmd.replace("\\", " ").replace("\n", " ")
    cmd = re.sub(r"'\{[^']*kv_connector[^']*\}'", "<KV>", cmd)
    cmd = cmd.replace('"$KV"', "<KV>").replace("$KV", "<KV>")
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        return None
    return tokens_to_args(tokens)


def parse_script(path: Path):
    return parse_text(path.read_text(encoding="utf-8", errors="replace"))


def argv_to_args(argv):
    # preset 里常见 argv = ["bash", "-c", "<整段脚本>"]；要拆出里面的 vllm serve
    if len(argv) >= 3 and argv[0] in ("bash", "sh") and argv[1] == "-c":
        return parse_text(argv[2])
    return tokens_to_args(argv)


def parse_preset(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []

    def add(argv):
        if isinstance(argv, list) and argv:
            a = argv_to_args(argv)
            if a:
                out.append(a)

    for point in data.get("points", {}).values():
        for role in ("prefill", "decode"):
            r = point.get(role, {}) or {}
            add(r.get("argv"))
            cmd = r.get("command")
            if isinstance(cmd, str):
                a = parse_text(cmd)
                if a:
                    out.append(a)
            for nc in r.get("node_commands", []) or []:
                add(nc.get("argv"))
                c = nc.get("command")
                if isinstance(c, str):
                    a = parse_text(c)
                    if a:
                        out.append(a)
            for inst in r.get("instances", []) or []:
                for nc in inst.get("node_commands", []) or []:
                    add(nc.get("argv"))
                    c = nc.get("command")
                    if isinstance(c, str):
                        a = parse_text(c)
                        if a:
                            out.append(a)

    # 去重（同一条命令可能同时出现在 argv / node_commands / instances）
    seen, uniq = set(), []
    for a in out:
        key = tuple(sorted((k, str(v)) for k, v in a.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(a)
    return uniq


def recipe_commands(d: Path):
    cmds = []
    for p in d.glob("*.sh"):
        a = parse_script(p)
        if a:
            cmds.append(a)
    if cmds:
        return cmds
    pj = d / "preset.json"
    if pj.exists():
        return parse_preset(pj)
    return []


def test_commands(d: Path):
    out = []
    for p in sorted(d.glob("*.sh")):
        a = parse_script(p)
        if a:
            out.append((p.name, a))
    return out


def diff_count(a, b):
    keys = (set(a) | set(b)) - {KV_FLAG}
    return sum(1 for k in keys if a.get(k) != b.get(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--recipes", required=True)
    ap.add_argument("--pool", default="mooncake")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    test_dir, recipes_dir = Path(args.test), Path(args.recipes)
    if not test_dir.is_dir() or not recipes_dir.is_dir():
        print("--test / --recipes must be directories", file=sys.stderr)
        return 2

    tests = test_commands(test_dir)
    if not tests:
        print(f"no script with `vllm serve` under {test_dir}", file=sys.stderr)
        return 2
    print("test scripts:", [n for n, _ in tests])

    candidates = []
    # 支持两种布局：recipes/<模型>/<recipe>/ 与 recipes/<A2|A3|A5>/<模型>/<recipe>/
    for model_dir in sorted(p for p in recipes_dir.iterdir() if p.is_dir()):
        if model_dir.name in ("A2", "A3", "A5"):
            pairs = [(m.name, r) for m in sorted(p for p in model_dir.iterdir() if p.is_dir())
                     for r in sorted(p for p in m.iterdir() if p.is_dir())]
        else:
            pairs = [(model_dir.name, r) for r in sorted(p for p in model_dir.iterdir() if p.is_dir())]
        for model_name, recipe_dir in pairs:
            cmds = recipe_commands(recipe_dir)
            if not cmds:
                continue
            total, details = 0, []
            for _, t in tests:
                best = min(diff_count(t, r) for r in cmds)
                total += best
                details.append(best)
            candidates.append((total, model_name, recipe_dir.name, details))

    if not candidates:
        print("no recipe command found (no *.sh with vllm serve, no preset.json argv)",
              file=sys.stderr)
        return 2

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    print(f"{'diff':>5}  model / recipe")
    for total, model, recipe, details in candidates[: args.top]:
        print(f"{total:5d}  {model}/{recipe}  per-script={details}")

    best_total, best_model, best_recipe, _ = candidates[0]
    test_name = test_dir.name
    if best_total == 0:
        print(f"\nMATCH: {best_model}/{best_recipe}")
        print(f"OUTPUT_DIR: {best_model}/{best_recipe}_{args.pool}")
        return 0
    print(f"\nNO EXACT MATCH (best diff={best_total}: {best_model}/{best_recipe})")
    print(f"OUTPUT_DIR: {best_model}/{test_name}_nonrecipe_{args.pool}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
