# -*- coding: utf-8 -*-
"""Unit tests for kv_navigator.render.deploy (02_deploy bundle renderer).

Run from the repository root::

    python -m unittest kv_navigator.render.tests.test_deploy -v

Every bundle is rendered into a ``tempfile.TemporaryDirectory()``; nothing is
written into the repository. Pooling values are always asserted against
``kv_navigator/data/pool_policy.json`` (loaded through ``deploy.load_policy``), never
against constants written here.
"""
from __future__ import annotations

import copy
import json
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from kv_navigator.render import deploy, static_gate

# tests -> render -> kv_navigator -> repository root
ROOT = Path(__file__).resolve().parents[3]
SAMPLE_PLAN = ROOT / "kv_navigator" / "tests" / "fixtures" / "sample_plan.yaml"

GATE_CHECKS = ("bash_n", "json_parse", "yaml_parse", "encoding",
               "no_dollar_brace", "manifest_files")
POOL_SCRIPT = {"provider": "01_provider.sh", "holder": "01_holder.sh"}
SERVE_PREFIX = {"prefill": "02", "decode": "03"}
SERVE_STEP = {"prefill": "serve_prefill", "decode": "serve_decode"}
PLACEHOLDER = re.compile(r"@[A-Z][A-Z0-9_]*@")
KV_TRANSFER = re.compile(r"--kv-transfer-config\s+'(\{.*\})'")
RUN_ON = re.compile(r"^run_on (\d+) (\S+)\s*$", re.M)
NODE_IP = re.compile(r'^export NODE(\d+)_IP="([^"]+)"', re.M)
ANY_NODE = object()  # placeholder in expected step lists: "exactly one node, not fixed by policy"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def load_sample_plan() -> dict:
    with open(SAMPLE_PLAN, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_text(path: Path) -> str:
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


def render_flag(token: str) -> str:
    """policy flag ``--k=@VAR@`` -> the shell form expected in a master script."""
    key, _, value = token.partition("=")
    m = re.fullmatch(r"@([A-Z][A-Z0-9_]*)@", value)
    if m:
        return f'{key}="${m.group(1)}"'
    return token


def docker_run_command(script_text: str) -> str:
    """Join the (backslash-continued) ``docker run ...`` command of a container script."""
    lines = script_text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("docker run "))
    cmd = []
    for line in lines[start:]:
        cmd.append(line.rstrip("\\").strip())
        if not line.endswith("\\"):
            break
    return " ".join(cmd)


def exec_command_text(script_text: str) -> str:
    """The ``exec ...`` command of a generated script, continuation lines joined by spaces."""
    idx = script_text.index("\nexec ") + len("\nexec ")
    return script_text[idx:].strip().replace(" \\\n  ", " ")


def exec_command_tokens(script_text: str) -> list:
    """Shell-parsed tokens of the ``exec ...`` command of a generated script."""
    return shlex.split(exec_command_text(script_text), posix=True)


def json_from_env_export(script_text: str, name: str) -> object:
    m = re.search(rf"^export {name}=(.*)$", script_text, re.M)
    if m is None:
        raise AssertionError(f"no `export {name}=` line in script")
    value = m.group(1).strip()
    if value.startswith("'") and value.endswith("'"):
        value = value[1:-1]
    return json.loads(value)


def with_capacity_only_node(plan: dict, host: str, name: str, role: str = "capacity-only") -> dict:
    """Append a node that runs no inference instance; it only contributes pool capacity."""
    p = copy.deepcopy(plan)
    p["platform"]["nodes"] = int(p["platform"]["nodes"]) + 1
    p["platform"]["hosts"] = list(p["platform"]["hosts"]) + [host]
    p["kv_backend"]["nodes"] = list(p["kv_backend"].get("nodes") or []) + [
        {"name": name, "host": host, "role": role}]
    return p


# --------------------------------------------------------------------------
# shared bundle contract (rendered once per concrete subclass)
# --------------------------------------------------------------------------
class _BundleContract(unittest.TestCase):
    backend = None

    @classmethod
    def make_plan(cls) -> dict:
        raise NotImplementedError

    @classmethod
    def setUpClass(cls):
        cls.plan = cls.make_plan()
        cls.policy = deploy.load_policy(cls.plan)
        cls._tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_deploy_")
        cls.out_dir = Path(cls._tmp.name)
        cls.written = deploy.render_deploy_bundle(cls.plan, cls.out_dir)
        cls.root = cls.out_dir / "02_deploy"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # ---- accessors ----
    def text(self, rel: str) -> str:
        return read_text(self.root / rel)

    def exists(self, rel: str) -> bool:
        return (self.root / rel).is_file()

    def bpol(self) -> dict:
        return self.policy["backends"][self.backend]

    def node_count(self) -> int:
        return int(self.plan["platform"]["nodes"])

    def serve_instances(self) -> list:
        return [i for i in self.plan["instances"] if i["role"] in SERVE_PREFIX]

    def serve_script(self, inst: dict) -> str:
        return f"{SERVE_PREFIX[inst['role']]}_{inst['name']}.sh"

    def serve_kv_transfer(self, inst: dict) -> tuple:
        """-> (parsed outer dict, raw JSON literal) of a serve script's --kv-transfer-config."""
        script = self.serve_script(inst)
        found = KV_TRANSFER.findall(self.text(script))
        self.assertEqual(len(found), 1, f"{script}: expected one single-quoted --kv-transfer-config JSON literal")
        raw = found[0]
        self.assertNotIn("'", raw, f"{script}: JSON literal must be one single-quoted line")
        return json.loads(raw), raw

    def node_hosts(self) -> dict:
        return {int(i): h for i, h in NODE_IP.findall(self.text("00_vars.sh"))}

    def bash(self):
        found = static_gate._find_bash()
        if not found:
            self.skipTest("Git Bash (MSYS bash.exe) not available")
        return found

    def run_bash(self, args, cwd: Path) -> subprocess.CompletedProcess:
        return subprocess.run([self.bash()] + list(args), cwd=str(cwd), capture_output=True,
                              text=True, errors="replace", timeout=180)

    def prepared_copy(self, node_idx: int) -> tuple:
        """Copy the bundle to a temp dir and run 00_vars.sh + 00_prepare.sh <node_idx> there."""
        tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_prepared_")
        self.addCleanup(tmp.cleanup)
        bundle = Path(tmp.name) / "bundle"
        shutil.copytree(self.root, bundle)
        for args in (["00_vars.sh"], ["00_prepare.sh", str(node_idx)]):
            proc = self.run_bash(args, bundle)
            self.assertEqual(
                proc.returncode, 0,
                f"bash {' '.join(args)} failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        return bundle

    # ---- returned value / manifest / gate / idempotency ----
    def test_returned_paths_exist_and_equal_manifest(self):
        self.assertIsInstance(self.written, list)
        manifest = json.loads(self.text("manifest.json"))
        expected = {"02_deploy/" + entry["path"] for entry in manifest["files"]}
        self.assertEqual(set(self.written), expected)
        self.assertEqual(len(self.written), len(set(self.written)))
        for rel in self.written:
            self.assertTrue((self.out_dir / rel).is_file(), f"returned path missing on disk: {rel}")
            self.assertTrue(rel.startswith("02_deploy/"), rel)

    def test_static_gate_passes_all_six_checks(self):
        self.bash()  # bash_n cannot pass without bash
        for target in (self.out_dir, self.root):
            result = static_gate.run(target)
            self.assertEqual(sorted(result["checks"]), sorted(GATE_CHECKS), result)
            self.assertTrue(result["ok"], result["failures"])
            self.assertEqual(result["failures"], [])
            for name in GATE_CHECKS:
                self.assertTrue(result["checks"][name]["ok"], f"{name}: {result['checks'][name]}")

    def test_rerender_into_same_directory_is_idempotent(self):
        tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_rerender_")
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        first = deploy.render_deploy_bundle(self.plan, out)
        second = deploy.render_deploy_bundle(self.plan, out)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(self.written))
        on_disk = {"02_deploy/" + p.relative_to(out / "02_deploy").as_posix()
                   for p in (out / "02_deploy").rglob("*") if p.is_file()}
        self.assertEqual(on_disk, set(first), "stale leftovers after re-render")
        if static_gate._find_bash():
            result = static_gate.run(out)
            self.assertTrue(result["ok"], result["failures"])

    def test_configs_contain_no_dollar_brace(self):
        configs = sorted((self.root / "configs").glob("*"))
        self.assertTrue(configs, "no configs/ files rendered")
        for path in configs:
            self.assertNotIn("${", read_text(path), path.name)

    def test_config_files_are_verbatim_policy_texts(self):
        files = self.bpol()["files"]
        checked = 0
        for rel, content in files.items():
            if rel.startswith("configs/"):
                self.assertEqual(read_text(self.root / rel), content, rel)
                checked += 1
        self.assertGreaterEqual(checked, 2)
        on_disk = {p.relative_to(self.root).as_posix() for p in (self.root / "configs").glob("*") if p.is_file()}
        self.assertEqual(on_disk, {r for r in files if r.startswith("configs/")})

    # ---- MultiConnector in serve scripts ----
    def test_kv_transfer_config_is_valid_json_multiconnector(self):
        instances = self.serve_instances()
        self.assertTrue(instances)
        for inst in instances:
            outer, raw = self.serve_kv_transfer(inst)
            script = self.serve_script(inst)
            self.assertEqual(outer["kv_connector"], "MultiConnector", script)
            self.assertEqual(outer["kv_role"], inst["kv_before"]["kv_role"], script)
            self.assertEqual(outer["kv_port"], str(inst["kv_before"]["kv_port"]), script)
            self.assertEqual(list(outer["kv_connector_extra_config"]), ["connectors"], script)
            self.assertEqual(len(outer["kv_connector_extra_config"]["connectors"]), 2, script)
            self.assertEqual(outer, deploy.build_kv_transfer(self.plan, self.policy, inst)[0], script)

    def test_connector_order_is_original_then_ascendstore(self):
        bpol = self.bpol()
        for inst in self.serve_instances():
            outer, _ = self.serve_kv_transfer(inst)
            first, second = outer["kv_connector_extra_config"]["connectors"]
            self.assertEqual(first["kv_connector"], bpol["p2p"]["kv_connector"], inst["name"])
            self.assertEqual(first["kv_connector"], inst["kv_before"]["kv_connector"], inst["name"])
            self.assertEqual(second["kv_connector"], "AscendStoreConnector", inst["name"])

    def test_first_connector_is_original_without_policy_extra_and_no_engine_id(self):
        # 24 号第 6 项 b：官方保留的 P2P 连接器以官方为准——不再补 policy 的 p2p.extra
        # （use_layerwise 等）；engine_id 仍只写在外层
        p2p_extra = self.bpol()["p2p"].get("extra") or {}
        for inst in self.serve_instances():
            outer, _ = self.serve_kv_transfer(inst)
            first = outer["kv_connector_extra_config"]["connectors"][0]
            original = inst["kv_before"]
            expected = {k: v for k, v in original.items() if k != "engine_id"}
            expected["kv_connector_extra_config"] = dict(original.get("kv_connector_extra_config") or {})
            self.assertEqual(first, expected, inst["name"])
            self.assertNotIn("engine_id", first, inst["name"])
            self.assertNotIn("engine_id", first.get("kv_connector_extra_config") or {}, inst["name"])
            for k in p2p_extra:
                if k not in (original.get("kv_connector_extra_config") or {}):
                    self.assertNotIn(k, first.get("kv_connector_extra_config") or {},
                                    f"{inst['name']}: policy p2p.extra 的 {k} 不得补进官方连接器")

    def test_ascendstore_connector_matches_policy_for_prefill_and_decode(self):
        connector = self.bpol()["connector"]
        for inst in self.serve_instances():
            outer, _ = self.serve_kv_transfer(inst)
            side = "p" if inst["role"] == "prefill" else "d"
            self.assertEqual(deploy.connector_side(inst), side, inst["name"])
            self.assertEqual(outer["kv_connector_extra_config"]["connectors"][1],
                             connector[side], inst["name"])

    def test_engine_id_only_at_outer_level(self):
        for inst in self.serve_instances():
            outer, raw = self.serve_kv_transfer(inst)
            self.assertEqual(raw.count('"engine_id"'), 1,
                             f"{self.serve_script(inst)}: engine_id must occur exactly once")

            def keys(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        yield k
                        yield from keys(v)
                elif isinstance(obj, list):
                    for v in obj:
                        yield from keys(v)

            self.assertEqual(list(keys(outer)).count("engine_id"), 1, inst["name"])
            for sub in outer["kv_connector_extra_config"]["connectors"]:
                self.assertNotIn("engine_id", sub, inst["name"])

    def test_engine_id_values_follow_plan(self):
        for inst in self.serve_instances():
            outer, _ = self.serve_kv_transfer(inst)
            self.assertEqual(outer["engine_id"], str(inst["engine_id"]), inst["name"])

    def test_non_connector_argv_tokens_are_unchanged(self):
        for inst in self.serve_instances():
            script = self.serve_script(inst)
            _, raw = self.serve_kv_transfer(inst)
            expected = list(inst["argv"])
            self.assertIn("--kv-transfer-config", expected, inst["name"])
            idx = expected.index("--kv-transfer-config")
            expected[idx + 1] = raw
            self.assertEqual(exec_command_tokens(self.text(script)), expected, script)

    def test_serve_scripts_inject_valid_fabric_resource_config(self):
        policy_config = json.loads(self.policy["fabric_env"]["ASCEND_GLOBAL_RESOURCE_CONFIG"])
        for inst in self.serve_instances():
            obj = json_from_env_export(self.text(self.serve_script(inst)), "ASCEND_GLOBAL_RESOURCE_CONFIG")
            self.assertEqual(obj["comm_resource_config.protocol_desc"],
                             policy_config["comm_resource_config.protocol_desc"], inst["name"])

    # ---- layout: every node gets a container and a pool process ----
    def test_every_node_has_container_runner_and_pool_process(self):
        pool_script = POOL_SCRIPT[self.bpol()["capacity_owner"]]
        self.assertTrue(self.exists(pool_script), pool_script)
        for node in range(self.node_count()):
            self.assertTrue(self.exists(f"run_node{node}.sh"), f"run_node{node}.sh")
            runner = self.text(f"run_node{node}.sh")
            self.assertIn(pool_script, runner, f"run_node{node}.sh must start {pool_script}")
            self.assertIn(f'bash "$POOL_DIR/00_prepare.sh" {node}', runner)
            self.assertIn(f'bash "$POOL_DIR/00_container_{self.plan["kv_backend"]["nodes"][node]["name"]}.sh"', runner)

    def test_container_scripts_follow_rules(self):
        mounts = self.policy["fabric_env"]["docker_mounts_a3"]
        serve_nodes = {int(i["node"]) for i in self.plan["instances"]}
        for index, node in enumerate(self.plan["kv_backend"]["nodes"]):
            rel = f"00_container_{node['name']}.sh"
            self.assertTrue(self.exists(rel), rel)
            # a node without an inference instance has no recipe image: policy.tested_images
            image = (self.plan["model"]["inference_image"] if index in serve_nodes
                     else self.policy["tested_images"][self.backend])
            cmd = docker_run_command(self.text(rel))
            tokens = cmd.split()
            self.assertNotIn("--rm", tokens, rel)
            self.assertIn('-v "$POOL_DIR:$POOL_DIR"', cmd, rel)
            if self.plan["platform"]["server_type"] in self.policy["fabric_env"]["applies_to_series"]:
                for mount in mounts:
                    self.assertIn(mount, cmd, f"{rel}: missing A3 mount {mount}")
            self.assertTrue(cmd.endswith(f"{image} sleep infinity"),
                            f"{rel}: docker run must end with '<image> sleep infinity', got:\n{cmd}")
            self.assertEqual(tokens.count(image), 1, rel)

    def test_container_docker_run_is_one_uninterrupted_command(self):
        """No host-side command may sit inside the backslash-continued ``docker run`` command."""
        for node in self.plan["kv_backend"]["nodes"]:
            rel = f"00_container_{node['name']}.sh"
            lines = self.text(rel).split("\n")
            start = next(i for i, line in enumerate(lines) if line.startswith("docker run "))
            inside = [lines[start]]
            for line in lines[start + 1:]:
                if not inside[-1].endswith("\\"):
                    break
                inside.append(line)
            self.assertTrue(inside[-1].rstrip().endswith("sleep infinity"), f"{rel}: {inside[-1]!r}")
            for line in inside[:-1]:
                self.assertTrue(line.endswith("\\"), f"{rel}: broken continuation: {line!r}")
            tokens = shlex.split(" ".join(line.rstrip("\\") for line in inside))
            self.assertEqual(tokens[:3], ["docker", "run", "-d"], rel)
            self.assertNotIn("mkdir", tokens, f"{rel}: host command inside docker run")

    def test_container_script_runs_exactly_one_docker_run(self):
        """Real execution with a stub ``docker`` on PATH: one ``docker run`` ending in ``sleep infinity``."""
        self.bash()
        tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_stubdocker_")
        self.addCleanup(tmp.cleanup)
        bin_dir, bundle = Path(tmp.name) / "bin", Path(tmp.name) / "bundle"
        bin_dir.mkdir()
        shutil.copytree(self.root, bundle)
        log = Path(tmp.name) / "docker-calls.log"
        stub = ("#!/bin/bash\n"
                "echo \"$*\" >> \"$DOCKER_CALL_LOG\"\n"
                "[ \"$1\" = inspect ] && echo true\n"
                "exit 0\n")
        with open(bin_dir / "docker", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(stub)
        for node in self.plan["kv_backend"]["nodes"]:
            with open(log, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("")
            proc = self.run_bash(
                ["-c", 'bin="$(cygpath -u "$1")"; export PATH="$bin:$PATH"; export DOCKER_CALL_LOG="$1/../docker-calls.log"; '
                        'export SSD_ROOT="$1/../ssd"; bash "$2"',
                 "_", str(bin_dir), f"00_container_{node['name']}.sh"], bundle)
            with open(log, encoding="utf-8") as fh:
                calls = [line for line in fh.read().split("\n") if line]
            self.assertEqual(proc.returncode, 0, f"00_container_{node['name']}.sh\n{proc.stdout}\n{proc.stderr}")
            runs = [c for c in calls if c.startswith("run ")]
            self.assertEqual(len(runs), 1, f"00_container_{node['name']}.sh docker calls: {calls}")
            self.assertTrue(runs[0].endswith(" sleep infinity"), runs[0])
            self.assertNotIn(" mkdir ", f" {runs[0]} ", runs[0])

    def master_ha(self) -> bool:
        return bool(self.plan["kv_backend"].get("master_ha", self.policy["defaults"]["master_ha"]))

    # ---- startup orchestration ----
    def expected_steps(self) -> list:
        """One (step name, nodes) per policy.startup entry, in policy order.

        ``nodes`` is the node list the step must run on; ``None`` means "exactly one
        node" (the router node is a generator choice not fixed by the policy).
        """
        nodes_of = {"prefill": [], "decode": []}
        by_name = {}
        for inst in self.plan["instances"]:
            by_name[inst["name"]] = int(inst["node"])
            if inst["role"] in nodes_of and int(inst["node"]) not in nodes_of[inst["role"]]:
                nodes_of[inst["role"]].append(int(inst["node"]))
        single_master = self.backend == "mooncake" and not self.master_ha()
        expected = []
        for step in self.bpol()["startup"]:
            name, _, target = str(step).partition("@")
            if name == "P*":
                name, target = "serve_prefill", "P*"
            elif name == "D*":
                name, target = "serve_decode", "D*"
            if name == "router":
                expected.append((name, None))
            elif single_master and name == "etcd":
                continue  # a single-master bundle has no etcd
            elif single_master and name == "master" and target == "P1":
                continue  # a single-master bundle starts the master on one node only
            elif target == "every-node":
                expected.append((name, list(range(self.node_count()))))
            elif target == "P*":
                expected.append((name, list(nodes_of["prefill"])))
            elif target == "D*":
                expected.append((name, list(nodes_of["decode"])))
            elif re.fullmatch(r"[PD]\d+", target):
                expected.append((name, [by_name[target]]))
            else:
                self.fail(f"unsupported policy.startup entry {step!r}")
        return expected

    def run_on_steps(self) -> list:
        return [(int(n), s) for n, s in RUN_ON.findall(self.text("run_all.sh"))]

    def test_run_all_runs_every_policy_startup_step_in_order(self):
        # regression: bare "P*" / "D*" / "router" policy steps were silently dropped
        actual = [(n, s) for n, s in self.run_on_steps() if s != "container"]
        expected = self.expected_steps()
        flattened = [(n, s) for s, nodes in expected for n in (nodes if nodes is not None else [ANY_NODE])]
        self.assertEqual([s for _, s in actual], [s for _, s in flattened], actual)
        for (node_a, step_a), (node_e, step_e) in zip(actual, flattened):
            self.assertEqual(step_a, step_e, actual)
            if node_e is not ANY_NODE:
                self.assertEqual(node_a, node_e, actual)
        for step in SERVE_STEP.values():
            self.assertIn(step, [s for _, s in actual], f"run_all.sh never runs {step}")
        self.assertEqual([s for _, s in actual].count("router"), 1,
                         "run_all.sh must start the router exactly once")
        for inst in self.serve_instances():
            self.assertIn((int(inst["node"]), SERVE_STEP[inst["role"]]), actual, inst["name"])
        for n, _ in self.run_on_steps():
            self.assertTrue(0 <= n < self.node_count(), f"run_all.sh targets unknown node {n}")

    def test_run_all_starts_every_node_container_first(self):
        steps = self.run_on_steps()
        containers = [n for n, s in steps if s == "container"]
        self.assertEqual(containers, list(range(self.node_count())))
        self.assertEqual(steps[:len(containers)], [(n, "container") for n in containers])

    def test_manifest_startup_lists_policy_steps(self):
        # one manifest entry per policy step: "<step>@<host>[+<host>...]", policy order
        hosts = self.node_hosts()
        startup = json.loads(self.text("manifest.json"))["startup"]
        expected = self.expected_steps()
        self.assertEqual([entry.partition("@")[0] for entry in startup], [name for name, _ in expected])
        router_nodes = [n for n, s in self.run_on_steps() if s == "router"]
        for entry, (name, nodes) in zip(startup, expected):
            if nodes is None:
                nodes = router_nodes
            self.assertEqual(entry.partition("@")[2].split("+"), [hosts[n] for n in nodes], entry)

    def test_bundle_carries_same_source_plan_json(self):
        # I-019：随包 plan.json 的 argv 已含注入后的 --kv-transfer-config，与 serve 脚本同源
        plan = json.loads(self.text("plan.json"))
        by_name = {i["name"]: i for i in plan["instances"]}
        for inst in self.serve_instances():
            self.assertIn("--kv-transfer-config", by_name[inst["name"]]["argv"], inst["name"])
            _, raw = self.serve_kv_transfer(inst)
            idx = by_name[inst["name"]]["argv"].index("--kv-transfer-config")
            self.assertEqual(by_name[inst["name"]]["argv"][idx + 1], raw, inst["name"])

    def test_run_all_capacity_metric_follows_policy(self):
        # I-012：容量检查抓 policy 声明的指标名（MemCache 实测是 memcache_segment_capacity_bytes）
        total = self.bpol()["metrics"]["total"]
        self.assertTrue(total)
        run_all = self.text("run_all.sh")
        self.assertIn(f"awk '/^{total}[^ ]*/{{s+=$NF}}", run_all)
        self.assertIn(f"低于预期", run_all)

    def test_run_all_has_no_unresolvable_startup_gate(self):
        manifest = json.loads(self.text("manifest.json"))
        for gate in manifest.get("gates") or []:
            self.assertNotEqual(gate.get("id"), "STARTUP-TARGET", gate)


# --------------------------------------------------------------------------
# MemCache sample
# --------------------------------------------------------------------------
class TestMemCacheBundle(_BundleContract):
    backend = "memcache"

    @classmethod
    def make_plan(cls) -> dict:
        return load_sample_plan()

    def test_sample_is_memcache_level2(self):
        self.assertEqual(self.plan["kv_backend"]["type"], "memcache")
        self.assertEqual(self.plan["kv_backend"]["level"], 2)

    def test_layout_has_meta_and_provider_but_no_mooncake_scripts(self):
        for rel in ("00_vars.sh", "00_prepare.sh", "00_precheck_params.sh", "01_meta.sh",
                    "01_provider.sh", "provider/memcache-standalone.py", "configs/mmc-standalone.conf",
                    "configs/mmc-local.conf", "configs/mmc-meta.conf", "04_proxy.sh",
                    "05_start_proxy.sh", "run_all.sh", "manifest.json", "README.md",
                    "02_P0.sh", "02_P1.sh", "03_D0.sh", "03_D1.sh",
                    "00_container_N0.sh", "00_container_N1.sh", "00_container_N2.sh", "00_container_N3.sh"):
            self.assertTrue(self.exists(rel), f"{rel} missing")
        for rel in ("01_etcd.sh", "01_holder.sh", "01_master.sh", "01_master_ha.sh"):
            self.assertFalse(self.exists(rel), f"{rel} must not be generated for MemCache")

    def test_vars_do_not_reference_etcd_client_port(self):
        vars_text = self.text("00_vars.sh")
        self.assertNotIn("PORT_ETCD_CLIENT", vars_text)
        self.assertNotIn("ETCD_ENDPOINT", vars_text)
        self.assertNotIn("etcd_client", [k.lower() for k in self.bpol().get("ports", {})])

    def test_prepare_replaces_placeholders_and_sets_concrete_values(self):
        bundle = self.prepared_copy(1)
        for path in sorted((bundle / "configs").glob("*")):
            self.assertIsNone(PLACEHOLDER.search(read_text(path)), path.name)
        standalone = read_text(bundle / "configs" / "mmc-standalone.conf")
        self.assertIn("ock.mmc.local_service.dram.size = 640GB", standalone)
        self.assertIn(f"ock.mmc.local_service.protocol = "
                      f"{self.bpol()['protocol_by_series'][self.plan['platform']['server_type']]}", standalone)
        self.assertIn("device_sdma", standalone)
        self.assertIn("dram.size = 0GB", read_text(bundle / "configs" / "mmc-local.conf"))
        meta = read_text(bundle / "configs" / "mmc-meta.conf")
        self.assertIn("ock.mmc.meta.ha.enable = false", meta)
        self.assertIn(f"tcp://{self.plan['platform']['hosts'][0]}:19000", meta)

    def test_prepare_without_argument_fails_when_host_is_not_a_node(self):
        self.bash()
        ips = self.run_bash(["-c", "hostname -I"], self.root).stdout.split()
        if any(ip in self.plan["platform"]["hosts"] for ip in ips):
            self.skipTest("this machine is one of the plan nodes")
        proc = self.run_bash(["00_prepare.sh"], self.root)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_hccl_port_ranges_are_injected_and_split(self):
        # I-017：Provider 与 vLLM 同容器，HCCL 端口段按 policy 显式错开
        hccl = self.bpol()["hccl_port_range"]
        self.assertNotEqual(hccl["provider"], hccl["serve"])
        self.assertIn("export HCCL_NPU_SOCKET_PORT_RANGE=" + hccl["provider"], self.text("01_provider.sh"))
        for inst in self.serve_instances():
            self.assertIn("export HCCL_NPU_SOCKET_PORT_RANGE=" + hccl["serve"],
                          self.text(self.serve_script(inst)), inst["name"])

    def test_container_scripts_mount_weight_path_same_path(self):
        # I-016：weight_path 是服务器绝对路径，同路径挂载进容器，vLLM 才找得到权重
        weight = "/mnt/share/weight/GLM-5.3-w8a8c8"
        p = copy.deepcopy(load_sample_plan())
        p["model"]["weight_path"] = weight
        tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_weight_")
        self.addCleanup(tmp.cleanup)
        deploy.render_deploy_bundle(p, Path(tmp.name))
        root = Path(tmp.name) / "02_deploy"
        vars_text = read_text(root / "00_vars.sh")
        # 权重路径参数化：容器挂载与 serve argv 都引用 $MODEL_PATH，现场只改 00_vars.sh
        self.assertIn(f'export MODEL_PATH="${{MODEL_PATH:-{weight}}}"', vars_text)
        for node in p["kv_backend"]["nodes"]:
            cmd = docker_run_command(read_text(root / f"00_container_{node['name']}.sh"))
            self.assertIn('-v "${MODEL_PATH}:${MODEL_PATH}"', cmd, node["name"])
        manifest = json.loads(read_text(root / "manifest.json"))
        self.assertFalse([g for g in manifest["gates"] if g.get("id") == "WEIGHT-MOUNT"])

    def test_missing_weight_path_gives_risk_gate(self):
        # 样例 plan 没写 weight_path：提示容器未挂载权重（I-016 的另一半）
        manifest = json.loads(self.text("manifest.json"))
        self.assertTrue(any(g.get("id") == "WEIGHT-MOUNT" and g.get("level") == "RISK"
                            for g in manifest["gates"]), manifest["gates"])

    def test_container_uses_plan_image_not_recipe_image(self):
        # I-002：用户/plan 镜像优先；recipe docker run 里的原镜像不得进生成物
        user_image = "registry.example.com/team/vllm-ascend:v0.35.0rc1"
        p = copy.deepcopy(load_sample_plan())
        p["model"]["inference_image"] = user_image
        tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_image_")
        self.addCleanup(tmp.cleanup)
        deploy.render_deploy_bundle(p, Path(tmp.name))
        root = Path(tmp.name) / "02_deploy"
        recipe_images = {tok for inst in p["instances"] for tok in (inst.get("docker_argv") or [])
                         if deploy._IMAGE.match(str(tok))}
        self.assertTrue(recipe_images, "样例 plan 的 docker_argv 应带 recipe 镜像")
        for node in p["kv_backend"]["nodes"]:
            cmd = docker_run_command(read_text(root / f"00_container_{node['name']}.sh"))
            self.assertTrue(cmd.endswith(f"{user_image} sleep infinity"), node["name"])
            for ri in recipe_images:
                self.assertNotIn(ri, cmd, f"{node['name']}: recipe 镜像 {ri} 泄进了生成物")

    def test_provider_uses_absolute_pool_dir_paths(self):
        provider = self.text("01_provider.sh")
        standalone = next(rel for rel in self.bpol()["files"] if rel.endswith("mmc-standalone.conf"))
        entry = next(rel for rel in self.bpol()["files"] if rel.endswith(".py"))
        paths = re.findall(r"^export MMC_LOCAL_CONFIG_PATH=(\S+)$", provider, re.M)
        self.assertGreaterEqual(len(paths), 2, "provider must override the client conf")
        self.assertEqual(paths[-1], f'"$POOL_DIR/{standalone}"')
        self.assertTrue(all(p.startswith('"$POOL_DIR/') for p in paths), paths)
        # the client conf path from the policy env is still the first (overridden) assignment
        self.assertEqual(paths[0], f'"$POOL_DIR/configs/mmc-local.conf"')
        self.assertNotEqual(paths[0], paths[-1])
        # N05/解释器选择：入口用 00_vars.sh 选出的 $KV_NAVIGATOR_PY（带 memcache_hybrid 的解释器）
        self.assertRegex(provider, r'\nexec "\$KV_NAVIGATOR_PY" -u "\$POOL_DIR/' + re.escape(entry) + r'"$')


# --------------------------------------------------------------------------
# Mooncake sample (derived from the MemCache sample plan)
# --------------------------------------------------------------------------
class TestMooncakeBundle(_BundleContract):
    backend = "mooncake"

    @classmethod
    def make_plan(cls) -> dict:
        return deploy.derive_backend_variant(load_sample_plan(), "mooncake", 3)

    def test_derived_sample_is_mooncake_level3_with_ssd(self):
        kb = self.plan["kv_backend"]
        self.assertEqual((kb["type"], kb["level"]), ("mooncake", 3))
        self.assertTrue(kb.get("master_ha", self.policy["defaults"]["master_ha"]))
        self.assertGreater(int(kb.get("per_node_ssd_gib") or 0), 0)

    def test_default_variant_generates_etcd_and_two_masters(self):
        for rel in ("01_etcd.sh", "01_master_ha.sh", "01_holder.sh", "configs/mooncake_client.json",
                    "configs/mooncake_holder.json"):
            self.assertTrue(self.exists(rel), f"{rel} missing")
        self.assertFalse(self.exists("01_master.sh"), "HA bundle must not ship a single-master script")
        hosts = self.node_hosts()
        masters = [hosts[int(n)] for n, s in RUN_ON.findall(self.text("run_all.sh")) if s == "master"]
        self.assertEqual(sorted(masters), sorted({i["host"] for i in self.plan["instances"] if i["name"] in ("P0", "P1")}))
        self.assertEqual(len(masters), 2, "HA bundle must start the master on two nodes")
        runners = [n for n in range(self.node_count())
                   if "01_master_ha.sh" in self.text(f"run_node{n}.sh")]
        self.assertEqual(sorted(runners), sorted({int(i["node"]) for i in self.plan["instances"]
                                                  if i["name"] in ("P0", "P1")}))
        for n in range(self.node_count()):
            self.assertNotIn("01_master.sh", self.text(f"run_node{n}.sh"))

    def test_run_all_starts_etcd_before_any_master(self):
        steps = [(int(n), s) for n, s in RUN_ON.findall(self.text("run_all.sh"))]
        order = [s for _, s in steps]
        self.assertIn("etcd", order)
        self.assertLess(order.index("etcd"), order.index("master"))
        self.assertEqual(order.count("etcd"), 1)

    def test_master_ha_flags_follow_policy(self):
        master = self.bpol()["master"]
        script = self.text("01_master_ha.sh")
        tokens = exec_command_text(script).split()  # whitespace tokens, quotes kept
        for flag in master["ha_flags"] + master["common_flags"]:
            self.assertIn(render_flag(flag), tokens, flag)
        self.assertIn('--cluster_id="$CLUSTER_ID"', tokens)
        self.assertIn('--ha_backend_connstring="$ETCD_ENDPOINT"', tokens)
        self.assertNotIn("--offload_on_evict=true", tokens)
        self.assertIn("--offload_on_evict=true", master["non_ha_offload_flags"])  # test premise
        self.assertIn("--enable_offload=true", tokens)
        self.assertNotIn("@CLUSTER_ID@", script)
        self.assertNotIn("@ETCD_ENDPOINT@", script)

    def test_vars_define_etcd_endpoint_and_shell_expanded_master_addr(self):
        vars_text = self.text("00_vars.sh")
        etcd_port = self.bpol()["ports"]["etcd_client"]
        # regression: MASTER_ADDR must stay a shell reference, never the literal etcd://ETCD_IP:2379
        self.assertRegex(vars_text, r"(?m)^export ETCD_ENDPOINT=")
        self.assertIn(f"export PORT_ETCD_CLIENT={etcd_port}", vars_text)
        self.assertIn('export MASTER_ADDR="etcd://$ETCD_IP:2379"', vars_text)
        self.assertNotIn("etcd://ETCD_IP:2379", vars_text)
        self.assertNotRegex(vars_text, r"MASTER_ADDR=.*@[A-Z_]+@")

    def test_holder_resource_config_keeps_protocol_desc_and_adds_listen_port(self):
        holder = self.text("01_holder.sh")
        obj = json_from_env_export(holder, "ASCEND_GLOBAL_RESOURCE_CONFIG")
        self.assertEqual(obj["comm_resource_config.protocol_desc"], ["hccs:device"])
        port = obj["comm_resource_config.listen_port"]
        self.assertIsInstance(port, str)
        self.assertTrue(port.isdigit(), port)
        self.assertNotIn("comm_resource_config", obj, "listen_port must be a flat key, not a nested duplicate")

    def test_holder_enables_offload_at_level3(self):
        holder = self.text("01_holder.sh")
        self.assertIn("--enable_offload=true", holder)
        self.assertIn("--start_offload_rpc_server=true", holder)

    def test_prepare_replaces_placeholders_and_sets_concrete_values(self):
        bundle = self.prepared_copy(0)
        for path in sorted((bundle / "configs").glob("*")):
            self.assertIsNone(PLACEHOLDER.search(read_text(path)), path.name)
        p0_ip = self.plan["platform"]["hosts"][0]
        client = json.loads(read_text(bundle / "configs" / "mooncake_client.json"))
        self.assertEqual(client["master_server_address"], f"etcd://{p0_ip}:2379")
        self.assertEqual(client["global_segment_size"], "0")
        # standalone：SSD offload 只归 holder；vLLM 客户端固定 false（N05）
        self.assertIs(client["enable_ssd_offload"], False)
        holder = json.loads(read_text(bundle / "configs" / "mooncake_holder.json"))
        self.assertEqual(holder["global_segment_size"],
                         f"{self.plan['kv_backend']['per_node_dram_gib']}GB")
        self.assertEqual(holder["global_segment_size"], "640GB")

    def test_prepare_without_argument_fails_when_host_is_not_a_node(self):
        self.bash()
        ips = self.run_bash(["-c", "hostname -I"], self.root).stdout.split()
        if any(ip in self.plan["platform"]["hosts"] for ip in ips):
            self.skipTest("this machine is one of the plan nodes")
        proc = self.run_bash(["00_prepare.sh"], self.root)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)


# --------------------------------------------------------------------------
# Mooncake with master_ha: false
# --------------------------------------------------------------------------
class TestMooncakeSingleMasterBundle(_BundleContract):
    backend = "mooncake"

    @classmethod
    def make_plan(cls) -> dict:
        plan = deploy.derive_backend_variant(load_sample_plan(), "mooncake", 3)
        plan["kv_backend"]["master_ha"] = False
        return plan

    def test_layout_is_single_master_without_etcd(self):
        self.assertTrue(self.exists("01_master.sh"), "01_master.sh missing")
        self.assertFalse(self.exists("01_master_ha.sh"), "non-HA bundle must not ship the HA master script")
        self.assertFalse(self.exists("01_etcd.sh"), "non-HA bundle must not ship etcd")

    def test_master_is_started_on_exactly_one_node(self):
        steps = [(int(n), s) for n, s in RUN_ON.findall(self.text("run_all.sh"))]
        masters = [n for n, s in steps if s == "master"]
        self.assertEqual(len(masters), 1, masters)
        self.assertNotIn("etcd", [s for _, s in steps])
        runners = [n for n in range(self.node_count()) if "01_master.sh" in self.text(f"run_node{n}.sh")]
        self.assertEqual(runners, masters)
        self.assertEqual(masters, [int(i["node"]) for i in self.plan["instances"] if i["name"] == "P0"])

    def test_single_master_uses_non_ha_offload_flags(self):
        master = self.bpol()["master"]
        script = self.text("01_master.sh")
        tokens = exec_command_text(script).split()  # whitespace tokens, quotes kept
        for flag in master["common_flags"] + master["non_ha_offload_flags"]:
            self.assertIn(render_flag(flag), tokens, flag)
        self.assertIn("--offload_on_evict=true", tokens)
        self.assertIn("--enable_offload=true", tokens)
        for flag in master["ha_flags"]:
            self.assertNotIn(render_flag(flag), tokens, flag)
        self.assertNotIn("@CLUSTER_ID@", script)


# --------------------------------------------------------------------------
# A node that only contributes capacity
# --------------------------------------------------------------------------
class _CapacityOnlyNodeContract(_BundleContract):
    extra_host = "192.0.2.14"
    extra_name = "N4"

    @classmethod
    def base_plan(cls) -> dict:
        raise NotImplementedError

    @classmethod
    def make_plan(cls) -> dict:
        return with_capacity_only_node(cls.base_plan(), cls.extra_host, cls.extra_name)

    def extra_node_index(self) -> int:
        return self.node_count() - 1

    def test_extra_node_gets_container_and_pool_process_but_no_serve_script(self):
        node, name = self.extra_node_index(), self.extra_name
        pool_script = POOL_SCRIPT[self.bpol()["capacity_owner"]]
        self.assertTrue(self.exists(f"00_container_{name}.sh"))
        runner = self.text(f"run_node{node}.sh")
        self.assertIn(pool_script, runner)
        self.assertNotRegex(runner, r"\b0[23]_\w+\.sh")
        self.assertNotIn("serve_prefill", runner)
        self.assertNotIn("serve_decode", runner)
        for inst in self.plan["instances"]:
            self.assertNotEqual(int(inst["node"]), node)

    def test_extra_node_container_uses_tested_image_and_minimal_docker_run(self):
        node, name = self.extra_node_index(), self.extra_name
        cmd = docker_run_command(self.text(f"00_container_{name}.sh"))
        image = self.policy["tested_images"][self.backend]
        self.assertTrue(cmd.endswith(f"{image} sleep infinity"), cmd)
        plan_image = self.plan["model"]["inference_image"]
        # For Mooncake the tested pool image equals the recipe's inference image by coincidence; equality is allowed.
        if image != plan_image:
            # Guard that the image is taken from the policy, not copied from the plan (only meaningful when they differ).
            self.assertNotIn(plan_image, cmd)

    def test_extra_node_is_in_run_all_and_manifest(self):
        node = self.extra_node_index()
        steps = [(int(n), s) for n, s in RUN_ON.findall(self.text("run_all.sh"))]
        self.assertIn((node, "container"), steps)
        self.assertIn((node, self.bpol()["capacity_owner"]), steps)
        hosts = self.node_hosts()
        self.assertEqual(hosts[node], self.extra_host)
        manifest = json.loads(self.text("manifest.json"))
        self.assertIn(self.extra_host, " ".join(manifest["startup"]))
        self.assertEqual(manifest["platform"]["nodes"], self.node_count())


class TestMemCacheCapacityOnlyNode(_CapacityOnlyNodeContract):
    backend = "memcache"

    @classmethod
    def base_plan(cls) -> dict:
        return load_sample_plan()


class TestMooncakeCapacityOnlyNode(_CapacityOnlyNodeContract):
    backend = "mooncake"

    @classmethod
    def base_plan(cls) -> dict:
        return deploy.derive_backend_variant(load_sample_plan(), "mooncake", 3)


# --------------------------------------------------------------------------
# A2 真机轮修复：单机合并部署（single）样例（R1 场景）
# --------------------------------------------------------------------------
def colocated_plan() -> dict:
    """把 PD 样例改写成单机合并部署：1 台、1 个 single 实例（I-011/I-013）。"""
    p = copy.deepcopy(load_sample_plan())
    host = p["platform"]["hosts"][0]
    inst = copy.deepcopy(p["instances"][0])
    inst.update(role="single", name="N0", node=0, host=host)
    p["instances"] = [inst]
    p["platform"].update(nodes=1, hosts=[host], shape="colocated")
    p["kv_backend"]["nodes"] = [{"name": "N0", "host": host, "role": "single"}]
    return p


class TestColocatedMemCacheBundle(unittest.TestCase):
    backend = "memcache"

    @classmethod
    def setUpClass(cls):
        cls.plan = colocated_plan()
        cls.policy = deploy.load_policy(cls.plan)
        cls._tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_colocated_")
        cls.out_dir = Path(cls._tmp.name)
        deploy.render_deploy_bundle(cls.plan, cls.out_dir)
        cls.root = cls.out_dir / "02_deploy"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def text(self, rel: str) -> str:
        return read_text(self.root / rel)

    def test_run_all_starts_meta_before_provider_and_serve(self):
        # I-011：合并部署编排必须含 meta（MetaService），且先于 provider / serve
        steps = [(int(n), s) for n, s in RUN_ON.findall(self.text("run_all.sh"))]
        self.assertIn((0, "meta"), steps)
        self.assertIn((0, "provider"), steps)
        self.assertIn((0, "single"), steps)
        order = [s for _, s in steps]
        self.assertLess(order.index("meta"), order.index("provider"))
        self.assertLess(order.index("provider"), order.index("single"))

    def test_node_runner_starts_meta(self):
        runner = self.text("run_node0.sh")
        self.assertIn("do_meta()", runner)
        self.assertIn("01_meta.sh", runner)

    def test_readme_startup_lists_meta(self):
        self.assertRegex(self.text("README.md"), r"(?m)^1\) meta：")

    def test_no_startup_target_gate(self):
        # 修复前：meta@P0 映射不到节点 → BLOCK 门禁 + 步骤被静默丢弃
        manifest = json.loads(self.text("manifest.json"))
        self.assertFalse([g for g in manifest.get("gates") or [] if g.get("id") == "STARTUP-TARGET"])

    def test_provider_readiness_is_provider_specific(self):
        # I-013：Provider 就绪改查自身证据（初始化日志 + 进程），不再查 MetaService 的 19002
        runner = self.text("run_node0.sh")
        self.assertIn("wait_provider()", runner)
        self.assertIn('wait_provider "$NAME" "$POOL_DIR/logs/01_provider.log"', runner)
        self.assertIn("Successfully initialized Memcache", runner)
        self.assertNotIn('"MetaService metrics"', runner)

    def test_plan_json_is_same_source_as_serve_script(self):
        # I-019：随包 plan.json 的 argv 与渲染出的 serve 脚本同源
        plan = json.loads(self.text("plan.json"))
        argv = plan["instances"][0]["argv"]
        self.assertIn("--kv-transfer-config", argv)
        idx = argv.index("--kv-transfer-config")
        found = KV_TRANSFER.findall(self.text("02_N0.sh"))
        self.assertEqual(len(found), 1)
        self.assertEqual(json.loads(found[0]), json.loads(argv[idx + 1]))

    def test_rerender_is_idempotent(self):
        tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_colocated_re_")
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        first = deploy.render_deploy_bundle(self.plan, out)
        second = deploy.render_deploy_bundle(self.plan, out)
        self.assertEqual(first, second)

    def test_static_gate_passes(self):
        found = static_gate._find_bash()
        if not found:
            self.skipTest("Git Bash not available")
        result = static_gate.run(self.out_dir)
        self.assertTrue(result["ok"], result["failures"])




# --------------------------------------------------------------------------
# 24 号第 1/2/6/9 项：官方占位符赋值 / 网卡名 / 策略不覆盖官方
# --------------------------------------------------------------------------
def var_talk_plan() -> dict:
    """样例 plan 的 P0/D0 带上官方配置常见的占位符引用（网卡不填）。"""
    p = copy.deepcopy(load_sample_plan())
    by_name = {i["name"]: i for i in p["instances"]}
    by_name["P0"]["env"].update({
        "VLLM_HOST_IP": "$HOST_P0",
        "HCCL_IF_IP": "$HOST_D1",
        "GLOO_SOCKET_IFNAME": "$NIC_NAME",
        "ASCEND_RT_VISIBLE_DEVICES": "$ASCEND_RT_VISIBLE_DEVICES",
        "PYTHONPATH": "${PYTHON_LIB_DIR}:${PYTHONPATH:-}",
        "DP_RPC": "$PREFILL_DP_RPC_PORT",
        "HCCL_IF_BASE": "$NODE_IP",
        "MASTER_HINT": "$HEAD_IP",
    })
    by_name["D0"]["env"].update({"DECODE_RPC": "$DECODE_DP_RPC_PORT"})
    p["infra"]["nic"]["name"] = ""          # 不填网卡 → NIC-NAME 提示
    return p


class TestOfficialPlaceholderVars(unittest.TestCase):
    """24 号第 1/2/9 项：机器地址、RPC 端口、网卡名按用户输入赋值；自引用类保留宿主机的值。"""

    @classmethod
    def setUpClass(cls):
        cls.plan = var_talk_plan()
        cls.policy = deploy.load_policy(cls.plan)
        cls._tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_vars_")
        cls.out_dir = Path(cls._tmp.name)
        deploy.render_deploy_bundle(cls.plan, cls.out_dir)
        cls.root = cls.out_dir / "02_deploy"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def text(self, rel: str) -> str:
        return read_text(self.root / rel)

    def test_vars_assign_addresses_ports_and_nic(self):
        vars_text = self.text("00_vars.sh")
        hosts = self.plan["platform"]["hosts"]
        self.assertIn(f'export HOST_P0="{hosts[0]}"', vars_text)      # P 系列 → P 侧主机
        self.assertIn(f'export HOST_D1="{hosts[3]}"', vars_text)     # D 系列 → D 侧主机（0 基）
        self.assertIn('export HEAD_IP="$P0_IP"', vars_text)          # 首台服务主机（跟随 NODE_IPS）
        self.assertIn('export PREFILL_DP_RPC_PORT="12980"', vars_text)
        self.assertIn('export DECODE_DP_RPC_PORT="12981"', vars_text)
        self.assertIn('export NIC_NAME="${NIC_NAME:-}"', vars_text)     # 没填网卡：保留宿主机值（空）+ 提示

    def test_vars_do_not_blank_self_reference_or_node_ip(self):
        # 24 号第 9 项：自引用类不置空（沿用宿主机的值）；NODE_IP 不在 00_vars.sh 里定值
        vars_text = self.text("00_vars.sh")
        self.assertNotIn("export ASCEND_RT_VISIBLE_DEVICES=", vars_text)
        self.assertNotIn("export NODE_IP=", vars_text)
        self.assertIn('export PYTHON_LIB_DIR="${PYTHON_LIB_DIR:-}"', vars_text)  # 分配不了的保留宿主机值（24 号第 9 项）

    def test_serve_script_injects_node_ip_per_instance(self):
        p0 = self.text("02_P0.sh")
        self.assertIn('export NODE_IP="192.0.2.10"', p0)
        self.assertLess(p0.index("source \"$POOL_DIR/00_vars.sh\""), p0.index('export NODE_IP='))
        self.assertNotIn("export NODE_IP=", self.text("03_D0.sh"))   # 未引用的实例不注入

    def test_gates_report_unfillable_nic_and_vars(self):
        manifest = json.loads(self.text("manifest.json"))
        gates = {(g["id"], g["level"]) for g in manifest["gates"]}
        self.assertIn(("NIC-NAME", "RISK"), gates)
        self.assertIn(("RECIPE-VAR", "RISK"), gates)


def pooled_env_plan() -> dict:
    """已池化配置常见的官方 env：池化同名键自带取值。"""
    p = copy.deepcopy(load_sample_plan())
    for inst in p["instances"]:
        inst["env"].update({
            "LD_LIBRARY_PATH": "$MEMCACHE_INSTALL_PATH/lib:${LD_LIBRARY_PATH:-/usr/local/lib/}",
            "MMC_LOCAL_CONFIG_PATH": "/opt/memcache/mmc-local.conf",
            "HCCL_NPU_SOCKET_PORT_RANGE": "31000-31100",
        })
    return p


class TestOfficialEnvNotOverridden(unittest.TestCase):
    """24 号第 6 项 a：官方 env 里已有的键不被池化策略覆盖，策略只补官方没写的键。"""

    @classmethod
    def setUpClass(cls):
        cls.plan = pooled_env_plan()
        cls.policy = deploy.load_policy(cls.plan)
        cls._tmp = tempfile.TemporaryDirectory(prefix="kv_navigator_poolenv_")
        cls.out_dir = Path(cls._tmp.name)
        deploy.render_deploy_bundle(cls.plan, cls.out_dir)
        cls.root = cls.out_dir / "02_deploy"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def text(self, rel: str) -> str:
        return read_text(self.root / rel)

    def test_pool_env_keeps_official_values(self):
        for inst in ("02_P0.sh", "03_D0.sh"):
            script = self.text(inst)
            self.assertIn("export HCCL_NPU_SOCKET_PORT_RANGE=31000-31100", script)
            self.assertNotIn("HCCL_NPU_SOCKET_PORT_RANGE=30000-30100", script)
            self.assertIn("export MMC_LOCAL_CONFIG_PATH=/opt/memcache/mmc-local.conf", script)
            self.assertIn("$MEMCACHE_INSTALL_PATH/lib", script)      # 自引用表达式原样保留

    def test_pool_env_still_fills_missing_keys(self):
        script = self.text("02_P0.sh")
        self.assertIn("export MEMCACHE_HYBRID_HOME_PATH=", script)   # 官方没写的键照常补
        self.assertIn("export ASCEND_GLOBAL_RESOURCE_CONFIG=", script)

    def test_env_change_records_only_added_keys(self):
        manifest = json.loads(self.text("manifest.json"))
        for ch in manifest["changes"]:
            if ch.get("kind") == "env" and ch.get("file", "").startswith("02_"):
                self.assertNotIn("HCCL_NPU_SOCKET_PORT_RANGE", ch.get("added") or [],
                                 "被官方取值顶掉的键不应记成策略新增")


# The two contract classes above are abstract (no sample of their own): keep them out of discovery.
del _BundleContract, _CapacityOnlyNodeContract

if __name__ == "__main__":
    unittest.main()
