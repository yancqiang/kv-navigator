# -*- coding: utf-8 -*-
"""门禁映射：各节点的 result.json + 宿主机预检日志 → PASS / RISK / BLOCK。

输入 results（节点名 → 字典）：

    {
      "host_precheck": {"overall": "PASS|FAIL", "items": [{"id", "status", "msg"}]},   # 可选
      "<节点名>": {
        "exit_code": 0 | 10 | 20 | 2 | None,        # 上游退出码（文件 exit_code 或 result.exit_code）
        "result": {...上游 result.json...} | None,
        "extra":  {"items": [...]} | [...] | None,   # extra_checks.json
        "param":  {"items": [...]} | [...] | None,   # param_precheck.json
        "error":  "可选，未能运行的原因",
        "not_run": True,                             # 可选，容器不在本机 / 未运行
      },
    }

映射规则（按总体设计 §6 的五条，顺序即优先级）：

  1. 宿主机预检任何 BLOCK                                   → BLOCK
  2. 节点没有结果（未运行、退出码不是 0/10/20、result 缺失）  → BLOCK
     自补检查 / 参数预检任何 BLOCK                            → BLOCK
  3. 上游 exit 20 或 overall_status == BLOCK，且存在
     自动判定的 BLOCK 记录（automatic_block_count > 0）       → BLOCK
  4. 上游 exit 10，或存在 WARN / MANUAL_REQUIRED / UNKNOWN，
     或 blocking_not_executed_count > 0                      → RISK（需人工确认或复跑）
  5. 以上都不命中（全部 PASS / NOT_APPLICABLE）               → PASS

说明：上游把“blocking 且 MANUAL_REQUIRED / NOT_EXECUTED”的记录也算作 exit 20。
其中 MANUAL_REQUIRED（如 LINGQU-001 需人工确认交换机版本）无法靠复跑消除，
NOT_EXECUTED（如 HCCS-002 因 NPU 不空闲未跑、重检查按 plan 推迟）需要复跑；
两者都不是“探测到故障”，因此归入第 4 条 RISK，而不是直接 BLOCK。
只有探测到真实故障的 BLOCK 记录才判 BLOCK。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PASS = "PASS"
RISK = "RISK"
BLOCK = "BLOCK"

VENDOR_OK_EXITS = (0, 10, 20)
LINE_RE = re.compile(r"^\[(PASS|WARN|BLOCK)\]\s+(\S+)\s+(.*)$")
LEVELS = (BLOCK, RISK, PASS)


def _items_of(value) -> list[dict]:
    """extra / param 字段既可以是 {"items": [...]} 也可以直接是列表。"""
    if not value:
        return []
    if isinstance(value, dict):
        value = value.get("items", [])
    if isinstance(value, dict):
        value = [value]
    return [entry for entry in value if isinstance(entry, dict)]


def _status(entry: dict) -> str:
    return str(entry.get("status", "")).upper()


def _entry(source: str, entry: dict, kind: str, level: str) -> dict:
    return {
        "source": source,
        "kind": kind,  # vendor | extra | param | host
        "id": entry.get("id") or entry.get("name") or "",
        "status": _status(entry),
        "level": level,
        "msg": entry.get("msg") or entry.get("detail") or entry.get("problem") or "",
        "remediation": (entry.get("remediation") or {}).get("description")
        if isinstance(entry.get("remediation"), dict)
        else entry.get("replaced_by") or "",
    }


def _worst(levels: list[str]) -> str:
    for level in LEVELS:
        if level in levels:
            return level
    return PASS


def host_precheck_level(host: dict | None) -> tuple[str, list[dict]]:
    """宿主机预检：任何 BLOCK → BLOCK；只有 WARN → RISK；否则 PASS。"""
    if not host:
        return PASS, []
    items = [entry for entry in (host.get("items") or []) if isinstance(entry, dict)]
    levels = []
    entries = []
    for entry in items:
        status = _status(entry)
        if status == "BLOCK":
            level = BLOCK
        elif status in ("WARN", "RISK"):
            level = RISK
        elif status in ("PASS", "OK"):
            level = PASS
        else:
            continue
        levels.append(level)
        if level != PASS:
            entries.append(_entry("host", entry, "host", level))
    overall = str(host.get("overall", "")).upper()
    if overall in ("FAIL", "BLOCK"):
        levels.append(BLOCK)
    elif overall in ("RISK", "WARN"):
        levels.append(RISK)
    return _worst(levels), entries


def vendor_level(result: dict) -> tuple[str, list[dict], list[dict]]:
    """单个节点上游结果的级别、非 PASS 条目、未执行条目。"""
    summary = result.get("summary") or {}
    records = [entry for entry in (result.get("check_results") or []) if isinstance(entry, dict)]
    entries = []
    not_executed = []
    levels = []
    for record in records:
        status = _status(record)
        if status in ("PASS", "NOT_APPLICABLE", ""):
            continue
        blocking = bool(record.get("blocking"))
        if status == "BLOCK":
            level = BLOCK
        elif status == "MANUAL_REQUIRED":
            level = RISK
        elif status == "NOT_EXECUTED":
            level = RISK if blocking else PASS
            not_executed.append(
                {
                    "id": record.get("id"),
                    "blocking": blocking,
                    "reason": ((record.get("evidence") or {}).get("failure_kind") if isinstance(record.get("evidence"), dict) else None),
                    "detail": record.get("detail") or "",
                }
            )
        else:  # WARN / UNKNOWN
            level = RISK
        levels.append(level)
        if level != PASS:
            entries.append(_entry("vendor", record, "vendor", level))

    # summary 与逐条记录两者取更严者，防止记录被改写后 summary 没跟着变。
    automatic = int(summary.get("automatic_block_count") or 0)
    if automatic > 0 or summary.get("overall_status") == "BLOCK" and automatic == 0 and int(summary.get("blocking_count") or 0) == 0:
        levels.append(BLOCK)
    if int(summary.get("blocking_not_executed_count") or 0) > 0 or int(summary.get("manual_required_count") or 0) > 0:
        levels.append(RISK)
    if summary.get("overall_status") == "WARN":
        levels.append(RISK)
    return _worst(levels), entries, not_executed


def map_results(results: dict[str, dict]) -> dict:
    """把各节点结果映射为总体级别与条目清单。"""
    if not isinstance(results, dict):
        raise TypeError("results 必须是 dict")
    items: list[dict] = []
    all_items: list[dict] = []   # 逐项明细（含 PASS），供“一项一行 pass/fail”的打印与 MD 报告
    not_executed: list[dict] = []
    reasons: list[str] = []
    node_levels: dict[str, dict] = {}
    levels: list[str] = []

    host_level, host_items = host_precheck_level(results.get("host_precheck"))
    if host_level == BLOCK:
        reasons.append("宿主机预检存在 BLOCK")
    elif host_level == RISK:
        reasons.append("宿主机预检存在 WARN")
    items.extend(host_items)
    all_items.extend({"source": "host", "id": entry.get("id") or "",
                      "status": entry.get("status") or "", "msg": entry.get("msg") or ""}
                     for entry in (host_items or []))
    levels.append(host_level)

    node_names = [name for name in results if name != "host_precheck"]
    if not node_names:
        reasons.append("没有任何节点的环境检查结果")
        levels.append(BLOCK)

    for name in node_names:
        node = results.get(name) or {}
        if not isinstance(node, dict):
            reasons.append(f"节点 {name}：结果格式错误")
            levels.append(BLOCK)
            node_levels[name] = {"level": BLOCK, "exit_code": None, "overall_status": None}
            continue
        result = node.get("result") if isinstance(node.get("result"), dict) else None
        exit_code = node.get("exit_code")
        if exit_code is None and result is not None:
            exit_code = result.get("exit_code")
        try:
            exit_code = int(exit_code) if exit_code is not None else None
        except (TypeError, ValueError):
            exit_code = None
        node_reasons = []

        extra_entries = [(entry, "extra") for entry in _items_of(node.get("extra"))]
        param_entries = [(entry, "param") for entry in _items_of(node.get("param"))]
        own_levels = []

        if node.get("not_run") or node.get("error") or result is None or exit_code not in VENDOR_OK_EXITS:
            level = BLOCK
            if node.get("not_run"):
                node_reasons.append("节点未运行环境检查")
            elif node.get("error"):
                node_reasons.append(str(node["error"]))
            elif result is None:
                node_reasons.append("没有 result.json")
            else:
                node_reasons.append(f"上游退出码 {exit_code}（2 = 输入/规则/输出错误）")
            own_levels.append(level)

        if result is not None:
            level, entries, skipped = vendor_level(result)
            records = [entry for entry in (result.get("check_results") or []) if isinstance(entry, dict)]
            deferred = bool(skipped) or any(_status(record) == "MANUAL_REQUIRED" for record in records)
            if exit_code == 20 and level != BLOCK and not deferred:
                # exit 20 却没有逐条 BLOCK 记录可解释：按退出码从严判 BLOCK。
                level = BLOCK
            elif exit_code == 10 and level == PASS:
                level = RISK
            own_levels.append(level)
            items.extend(dict(entry, source=name) for entry in entries)
            not_executed.extend(dict(entry, source=name) for entry in skipped)
            for record in records:
                all_items.append({"source": name,
                                  "id": record.get("id") or record.get("name") or "",
                                  "status": _status(record),
                                  "msg": record.get("msg") or record.get("detail") or record.get("problem") or ""})
            if level == BLOCK:
                node_reasons.append("上游规则探测到 BLOCK")
            elif level == RISK:
                node_reasons.append("上游规则存在 WARN / 需人工确认 / 未执行")

        for entry, kind in extra_entries + param_entries:
            status = _status(entry)
            all_items.append({"source": name, "id": entry.get("id") or entry.get("name") or "",
                              "status": status, "msg": entry.get("msg") or entry.get("detail") or ""})
            if status == "BLOCK":
                own_levels.append(BLOCK)
                node_reasons.append(f"{kind} 存在 BLOCK")
            elif status in ("WARN", "NOT_EXECUTED"):
                own_levels.append(RISK)
            if status not in ("PASS", "NOT_APPLICABLE", ""):
                items.append(dict(_entry(name, entry, kind, BLOCK if status == "BLOCK" else RISK), source=name))
            if status == "NOT_EXECUTED":
                not_executed.append({"source": name, "id": entry.get("id") or entry.get("name"), "blocking": False, "reason": kind, "detail": entry.get("msg", "")})

        level = _worst(own_levels)
        node_levels[name] = {"level": level, "exit_code": exit_code, "overall_status": (result or {}).get("summary", {}).get("overall_status")}
        levels.append(level)
        reasons.extend(f"节点 {name}：{reason}" for reason in node_reasons)

    overall = _worst(levels)
    if overall == RISK and not reasons:
        reasons.append("存在需要人工确认或复跑的项")
    if overall == PASS:
        reasons = ["全部检查通过"]
    return {
        "overall": overall,
        "items": items,
        "all_items": all_items,
        "not_executed": not_executed,
        "reasons": reasons,
        "host_precheck": host_level,
        "nodes": node_levels,
    }


# ---------------------------------------------------------------------------
# 从结果目录读取
# ---------------------------------------------------------------------------


def parse_precheck_log(text: str) -> dict:
    """解析 00_host_precheck.sh 的输出或 KV_NAVIGATOR_PRECHECK_LOG 日志。"""
    items = []
    overall = None
    for line in text.splitlines():
        line = line.rstrip("\r")
        if "\t" in line and line.split("\t", 1)[0] in ("PASS", "WARN", "BLOCK"):
            status, item_id, msg = line.split("\t", 2)
            items.append({"id": item_id, "status": status, "msg": msg})
            continue
        match = LINE_RE.match(line)
        if match:
            items.append({"id": match.group(2), "status": match.group(1), "msg": match.group(3)})
        elif line.strip() == "HOST_PRECHECK_OK":
            overall = "PASS"
        elif line.strip() == "HOST_PRECHECK_FAIL":
            overall = "FAIL"
    return {"overall": overall or ("FAIL" if any(item["status"] == "BLOCK" for item in items) else "PASS"), "items": items}


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _newest(pattern: str, folder: Path) -> Path | None:
    candidates = [path for path in folder.glob(pattern) if not path.name.startswith(".")]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def load_results_dir(results_dir: str | Path, expected_nodes: list[str] | None = None) -> dict[str, dict]:
    """读取 run_envcheck.sh / param_precheck.sh 的结果目录。

    expected_nodes 给出时，没有结果目录的节点记为未运行。
    """
    folder = Path(results_dir)
    results: dict[str, dict] = {}
    for log_name in ("host_precheck.log", "host_precheck.txt"):
        log = folder / log_name
        if log.is_file():
            results["host_precheck"] = parse_precheck_log(log.read_text(encoding="utf-8"))
            break
    for node_dir in sorted(path for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else []:
        name = node_dir.name
        node: dict = {}
        result_path = _newest("*.result.json", node_dir)
        if result_path is not None:
            node["result"] = _load_json(result_path)
        exit_file = node_dir / "exit_code"
        if exit_file.is_file():
            text = exit_file.read_text(encoding="utf-8").strip()
            node["exit_code"] = int(text) if text.lstrip("-").isdigit() else None
            if node["exit_code"] is None:
                node["error"] = f"上游未运行：{text}"
        if node.get("result") is None and "error" not in node:
            node["error"] = "没有 result.json"
        for key, file_name in (("extra", "extra_checks.json"), ("param", "param_precheck.json")):
            path = node_dir / file_name
            if path.is_file():
                data = _load_json(path)
                if data is not None:
                    node[key] = data
        results[name] = node
    for name in expected_nodes or []:
        if name not in results:
            results[name] = {"not_run": True}
    return results


_APPLY_FIELDS = (("hardware", "hardware"), ("backends", "backend"),
                 ("link_types", "link_type"), ("deployment_modes", "deployment_mode"))
_FIELD_CN = {"hardware": "硬件", "backend": "后端", "link_type": "链路", "deployment_mode": "部署模式"}


def not_applicable_rules(rules_doc, spec: dict, present_ids: set) -> list[dict]:
    """按 rules.json 的适用性字段，列出「本场景不适用」的规则（含原因）。

    上游只输出适用的规则，不适用的在结果里直接消失；这里显式列出来，避免把
    「没出现」误读成「没实现、没落地」。
    """
    rules = (rules_doc or {}).get("rules") if isinstance(rules_doc, dict) else rules_doc
    out = []
    for rule in rules or []:
        rid = rule.get("id")
        if not rid or rid in present_ids:
            continue
        why = []
        for field, spec_key in _APPLY_FIELDS:
            allowed = rule.get(field)
            value = spec.get(spec_key)
            if allowed and value and value not in allowed:
                why.append(f"{_FIELD_CN[spec_key]} {value} 不在 {','.join(allowed)}")
        out.append({"id": rid, "why": "；".join(why) or "未产生记录（规则未执行或缺结果）"})
    return out


def render_markdown(gate: dict, results_dir: str) -> str:
    """把门禁结果渲染成 Markdown 报告（现场可读、可随验收件归档）。"""
    from datetime import datetime

    def cell(value) -> str:
        return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")

    lines = [
        "# 环境检查报告（容器内深度检查）",
        "",
        f"- 总体结论：**{gate.get('overall')}**",
        f"- 结果目录：`{results_dir}`",
        f"- 宿主机预检：{gate.get('host_precheck')}",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 判定依据",
        "",
    ]
    lines += [f"- {reason}" for reason in gate.get("reasons") or []] or ["- （无）"]
    nodes = gate.get("nodes") or {}
    lines += ["", "## 节点结论", ""]
    if nodes:
        lines += ["| 节点 | 结论 | 上游退出码 | 上游总体状态 |", "|---|---|---|---|"]
        for name, info in nodes.items():
            lines.append(f"| {cell(name)} | {cell(info.get('level'))} | {cell(info.get('exit_code'))} "
                         f"| {cell(info.get('overall_status'))} |")
    else:
        lines.append("（没有节点结果）")
    items = gate.get("items") or []
    lines += ["", "## 需要关注项", ""]
    if items:
        lines += ["| 级别 | 来源 | 检查项 | 说明 |", "|---|---|---|---|"]
        for entry in items:
            lines.append(f"| {cell(entry.get('level'))} | {cell(entry.get('source'))} "
                         f"| {cell(entry.get('id'))} | {cell(entry.get('msg'))} |")
    else:
        lines.append("无（全部 PASS / NOT_APPLICABLE）")
    all_items = gate.get("all_items") or []
    counts: dict[str, int] = {}
    for entry in all_items:
        counts[entry.get("status") or "?"] = counts.get(entry.get("status") or "?", 0) + 1
    lines += ["", "## 全部检查项（逐项）", ""]
    if all_items:
        lines.append("统计：" + "，".join(f"{k} {v}" for k, v in sorted(counts.items())))
        lines += ["", "| 来源 | 检查项 | 状态 | 说明 |", "|---|---|---|---|"]
        for entry in all_items:
            lines.append(f"| {cell(entry.get('source'))} | {cell(entry.get('id'))} "
                         f"| {cell(entry.get('status'))} | {cell(entry.get('msg'))} |")
    else:
        lines.append("（没有逐项结果）")
    na_rules = gate.get("not_applicable_rules") or []
    if na_rules:
        lines += ["", "## 不适用的检查项（本场景不产生记录）", "",
                  f"共 {len(na_rules)} 条：上游只对适用规则出结论，这里把不适用项显式列出。", "",
                  "| 规则 | 不适用原因 |", "|---|---|"]
        for entry in na_rules:
            lines.append(f"| {cell(entry.get('id'))} | {cell(entry.get('why'))} |")
    not_executed = gate.get("not_executed") or []
    if not_executed:
        lines += ["", "## 未执行项（需复跑或人工确认）", ""]
        for entry in not_executed:
            lines.append(f"- {cell(entry.get('source'))} {cell(entry.get('id'))}："
                         f"{cell(entry.get('detail') or entry.get('reason'))}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Map environment-check results to PASS/RISK/BLOCK")
    parser.add_argument("results_dir", help="directory written by run_envcheck.sh")
    parser.add_argument("--expect", default="", help="comma-separated node names that must have results")
    parser.add_argument("--output", help="write the gate JSON here")
    parser.add_argument("--md", help="write a Markdown report here")
    parser.add_argument("--spec", help="envcheck_spec.json（用于列出不适用的规则）")
    parser.add_argument("--rules", help="vendor/kvpool_envcheck/rules.json")
    args = parser.parse_args(argv)
    expected = [name.strip() for name in args.expect.split(",") if name.strip()]
    gate = map_results(load_results_dir(args.results_dir, expected))
    # 不适用规则清单（上游只输出适用项；显式列出避免「没出现=没落地」的误读）
    if args.spec and args.rules:
        spec_doc = _load_json(Path(args.spec)) or {}
        rules_doc = _load_json(Path(args.rules))
        # 只把「容器内规则」算已出现：宿主机预检同名项（DOCKER-001 等）不代表容器内规则跑过
        present = {e.get("id") for e in gate.get("all_items") or [] if e.get("source") != "host"}
        gate["not_applicable_rules"] = not_applicable_rules(rules_doc, spec_doc, present)
    for reason in gate["reasons"]:
        print(f"- {reason}")
    # 一项一行，逐项打印（含 PASS），最后给计数与总体结论
    all_items = gate.get("all_items") or []
    counts: dict[str, int] = {}
    for entry in all_items:
        counts[entry.get("status") or "?"] = counts.get(entry.get("status") or "?", 0) + 1
    for entry in all_items:
        print(f"[{entry.get('status') or '?'}] {entry.get('source')} {entry.get('id')} {entry.get('msg')}")
    if all_items:
        print("检查项统计：" + "，".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for entry in gate.get("not_applicable_rules") or []:
        print(f"[NOT_APPLICABLE] {entry.get('id')} {entry.get('why')}")
    print(f"ENVCHECK_GATE={gate['overall']}")
    if args.output:
        Path(args.output).write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown(gate, str(args.results_dir)), encoding="utf-8")
    return {PASS: 0, RISK: 10, BLOCK: 20}[gate["overall"]]


if __name__ == "__main__":
    raise SystemExit(main())
