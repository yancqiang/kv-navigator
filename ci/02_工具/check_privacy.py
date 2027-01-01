#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""隐私门禁：提交头与跟踪文件里不得出现内部邮箱/工号。

允许：容器名里的 `y00864426-...`（用户确认不算敏感）。
禁止：
  - 作者/提交者邮箱 `*@*.huawei.com`
  - 文件内容 `*@*.huawei.com` / `china.huawei`
  - `工号` 后跟 5 位以上数字（真实工号）

用法：python ci/02_工具/check_privacy.py
退出码：0 通过；1 命中。
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

BAD_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9.-]*\.)?huawei\.com", re.I)
BAD_ID = re.compile(r"工号\s*[:：]?\s*\d{5,}")
SKIP_PARTS = {".git", "__pycache__", ".codegraph", ".cac"}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True,
                                   encoding="utf-8", errors="replace")


def main() -> int:
    bad: list[str] = []
    # 1) 提交头（需要 checkout fetch-depth: 0 才能看全历史）
    for i, line in enumerate(git("log", "--format=%an <%ae>%n%cn <%ce>").splitlines(), 1):
        if BAD_EMAIL.search(line):
            bad.append(f"commit-header:{i}: {line}")
    # 2) 跟踪文件
    for f in git("ls-files").splitlines():
        p = pathlib.Path(f)
        if not p.is_file() or any(part in SKIP_PARTS for part in p.parts):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if BAD_EMAIL.search(line) or "china.huawei" in line.lower() or BAD_ID.search(line):
                bad.append(f"{f}:{n}: {line.strip()[:160]}")
    if bad:
        print("PRIVACY GATE FAILED:")
        for b in bad[:50]:
            print("  " + b)
        print(f"total {len(bad)}")
        return 1
    print("PRIVACY GATE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
