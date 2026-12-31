#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve 参数预检（在节点容器内运行，由 param_precheck.sh 调用）。

把 plan 期望的参数（envcheck_spec.json 的 expected_params，kind=cli）与 serve 命令行里
出现的 flags 合并，逐个对照容器内 `vllm serve --help=all` 的选项清单：

  - 选项清单里有            → PASS
  - 选项清单里没有          → BLOCK，并给出提示位：
        replaced_by = plan 的版本矩阵给出的替代参数（expected_params[].replaced_by）
        closest     = 选项清单里最接近的选项名（仅供排查，不作为结论）
  - kind=env 的期望参数      → 必须出现在启动环境（进程环境或 --env-file）中，否则 BLOCK

用法：
    python param_precheck.py --spec envcheck_spec.json [--argv "..."] [--argv-file serve_cmd.txt]
                            [--env-file serve_env.txt] [--output param_precheck.json]

退出码：20 = 有 BLOCK；10 = 只有 WARN；0 = 全部通过。
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

HELP_TIMEOUT_S = 180
# shell 层的连接符/重定向：serve 命令行到这里为止。
SHELL_STOP = {"&&", "||", ";", "|", ">", ">>", "<", "2>", "&>", "&"}

OPTION_RE = re.compile(r"^\s+(?:-[A-Za-z],\s+)?(--[A-Za-z0-9][A-Za-z0-9_-]*)")


def extract_flags(text: str) -> list[str]:
    """从 serve 命令文本提取 flags（保持出现顺序、去重、去掉 =value）。

    支持 `\\` 续行；从 `vllm serve` 或 `vllm.entrypoints.openai.api_server` 起到第一个 shell 连接符为止；无法按 shell 规则切分时退回逐行正则。
    """
    joined = text.replace("\\\n", " ")
    try:
        tokens = shlex.split(joined, posix=True)
    except ValueError:
        flags = []
        for line in joined.splitlines():
            for match in OPTION_RE.finditer(line):
                flags.append(match.group(1))
        return list(dict.fromkeys(flag.split("=", 1)[0] for flag in flags))
    start = None
    for index, token in enumerate(tokens):
        # 两种入口：`vllm serve ...` 与 `python -m vllm.entrypoints.openai.api_server ...`
        if token.endswith("vllm") and index + 1 < len(tokens) and tokens[index + 1] == "serve":
            start = index + 2
            break
        if token.startswith("vllm.entrypoints") and (
            token.endswith("api_server") or (index + 1 < len(tokens) and tokens[index + 1].endswith("api_server"))
        ):
            start = index + 1 if token.endswith("api_server") else index + 2
            break
    if start is None:
        return []
    flags = []
    for token in tokens[start:]:
        if token in SHELL_STOP:
            break
        if token.startswith("--"):
            flags.append(token.split("=", 1)[0])
    return list(dict.fromkeys(flags))


def parse_help(text: str) -> set[str]:
    """从 argparse 帮助文本提取全部长选项名。"""
    options = set()
    for line in text.splitlines():
        match = OPTION_RE.match(line)
        if match:
            options.add(match.group(1))
            # 一行里列出多个别名的情况：-h, --help / --tp TP, --tensor-parallel-size TP
            options.update(re.findall(r"(--[A-Za-z0-9][A-Za-z0-9_-]*)(?=[,\s]|$)", line))
    return options


def fetch_help_options(help_cmd: list[str]) -> tuple[set[str], str, int]:
    """运行帮助命令，返回 (选项集合, 实际使用的命令, 退出码)。--help=all 失败时退回 --help。"""
    env = dict(os.environ, COLUMNS="400")
    commands = [help_cmd, help_cmd[:-1] + ["--help"]] if help_cmd and help_cmd[-1] == "--help=all" else [help_cmd]
    last_rc = 127
    for command in commands:
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=HELP_TIMEOUT_S, env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            last_rc = 124 if isinstance(exc, subprocess.TimeoutExpired) else 127
            continue
        last_rc = proc.returncode
        options = parse_help(proc.stdout)
        if proc.returncode == 0 and options:
            return options, " ".join(command), 0
    return set(), " ".join(commands[-1]), last_rc


def check_params(expected: list[dict], argv_flags: list[str], options: set[str], environ: dict, env_file: dict) -> list[dict]:
    """逐个核对参数，返回结果条目列表。"""
    results = []
    merged_env = dict(env_file)
    merged_env.update(environ)
    hints = {str(entry.get("name", "")).strip(): entry.get("replaced_by") or "" for entry in expected}
    for entry in expected:
        name = str(entry.get("name", "")).strip()
        if entry.get("kind", "cli") != "env":
            continue
        present = bool(merged_env.get(name))
        results.append(
            {
                "name": name,
                "kind": "env",
                "status": "PASS" if present else "BLOCK",
                "msg": "启动环境中存在" if present else "启动环境中不存在（请写入 serve 环境变量后复跑）",
                "replaced_by": hints.get(name, ""),
                "closest": "",
            }
        )
    expected_cli = [name for name in hints if name not in {entry["name"] for entry in results}]
    for flag in list(dict.fromkeys(expected_cli + argv_flags)):
        known = flag in options
        closest = "" if known else ", ".join(difflib.get_close_matches(flag, sorted(options), n=1, cutoff=0.6))
        results.append(
            {
                "name": flag,
                "kind": "cli",
                "status": "PASS" if known else "BLOCK",
                "in_argv": flag in argv_flags,
                "msg": "当前镜像的 vllm serve 支持" if known else "当前镜像的 vllm serve 不认识该参数",
                "replaced_by": hints.get(flag, ""),
                "closest": closest,
            }
        )
    return results


def overall(results: list[dict]) -> str:
    statuses = {entry["status"] for entry in results}
    if "BLOCK" in statuses:
        return "BLOCK"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="serve parameter precheck against vllm serve --help")
    parser.add_argument("--spec", required=True, help="envcheck_spec.json")
    parser.add_argument("--argv", help="serve command line text (vllm serve ...)")
    parser.add_argument("--argv-file", help="file containing the serve command line")
    parser.add_argument("--env-file", help="serve environment file (KEY=VALUE per line)")
    parser.add_argument("--node", help="node name recorded in the output")
    parser.add_argument("--output", help="write JSON results here")
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    expected = list(spec.get("expected_params") or [])
    argv_text = args.argv or ""
    if args.argv_file:
        argv_text += "\n" + Path(args.argv_file).read_text(encoding="utf-8")
    argv_flags = extract_flags(argv_text)
    env_file = {}
    if args.env_file:
        env_file = parse_simple_env(Path(args.env_file).read_text(encoding="utf-8"))

    results = []
    options, used, rc = fetch_help_options(["vllm", "serve", "--help=all"])
    if not options:
        results.append(
            {
                "name": "vllm serve --help",
                "kind": "meta",
                "status": "BLOCK",
                "msg": f"容器内无法取得 vllm serve 的选项清单（命令：{used}，退出码 {rc}）",
                "replaced_by": "",
                "closest": "",
            }
        )
    else:
        results.extend(check_params(expected, argv_flags, options, dict(os.environ), env_file))
    output = {
        "node": args.node,
        "help_command": used,
        "option_count": len(options),
        "argv_flags": argv_flags,
        "items": results,
        "overall": overall(results),
    }
    for entry in results:
        extra = []
        if entry.get("replaced_by"):
            extra.append(f"replaced_by={entry['replaced_by']}")
        if entry.get("closest"):
            extra.append(f"最接近的选项：{entry['closest']}")
        suffix = f"（{'；'.join(extra)}）" if extra else ""
        print(f"[{entry['status']}] PARAM {entry['name']} {entry['msg']}{suffix}")
    if args.output:
        Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 20 if output["overall"] == "BLOCK" else (10 if output["overall"] == "WARN" else 0)


def parse_simple_env(text: str) -> dict:
    values = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


if __name__ == "__main__":
    raise SystemExit(main())
