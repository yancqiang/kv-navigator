#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate A3 recipe variants with a KV pool (mooncake standalone / memcache standalone).

Rules:
  * copy the official recipe as-is
  * only touch what the pool needs: kv-transfer-config (add AscendStoreConnector),
    pool env, pool client/config files, pool steps, docs
  * every other vLLM flag stays byte-identical
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))


def _walk_dirs(root):
    for dirpath, _, _ in os.walk(root):
        yield dirpath


def _pick_src(root):
    """优先仓库 recipes（含完整脚本）；兼容本地 知识库/recipes。"""
    cands = [
        os.path.join(root, "recipes"),
        os.path.join(os.path.dirname(root), "github代码仓", "recipes"),
        os.path.join(os.path.dirname(root), "知识库", "recipes"),
    ]
    for p in cands:
        if os.path.isdir(p) and any(
            os.path.exists(os.path.join(d, "preset.json"))
            and any(f.endswith(".sh") for f in os.listdir(d))
            for d in _walk_dirs(p)
        ):
            return p
    return cands[0]


SRC = os.path.abspath(os.environ.get("KVN_RECIPES_SRC") or _pick_src(_ROOT))
# 官方 recipes 按代次分目录：recipes/<A2|A3|A5>/<model>/<recipe>
SRC_A3 = os.path.join(SRC, "A3") if os.path.isdir(os.path.join(SRC, "A3")) else SRC
DST_ROOT = os.path.abspath(os.environ.get(
    "KVN_RECIPES_DST", os.path.join(os.path.dirname(_HERE), "03_候选")))
if os.path.basename(DST_ROOT).endswith("_recipes"):
    DST_ROOT = os.path.dirname(DST_ROOT)
DST = os.path.join(DST_ROOT, "A3_recipes")

GIB = 1024 ** 3
# 每代默认池容量（GiB/台）：A2/A5 按 8 die × 40 GB = 320 GiB，A3 按 16 die × 40 GB = 640 GiB
GEN_CFG = {
    "A2": {"dram_gib": 320, "ssd_gib": 800, "die_gb": 40, "dies": 8, "mmc_proto": "device_rdma"},
    "A3": {"dram_gib": 640, "ssd_gib": 800, "die_gb": 40, "dies": 16, "mmc_proto": "device_sdma"},
    "A5": {"dram_gib": 320, "ssd_gib": 800, "die_gb": 40, "dies": 8, "mmc_proto": "device_urma"},
}
DRAM_PER_SERVER = 640 * GIB          # 687194767360
SSD_PER_SERVER = 800 * GIB           # 858993459200
STAGING_BYTES = 16 * GIB
DRAM_PER_DIE_GB = 40                 # 640 GiB / 16 die
DIES_PER_SERVER = 16
CURRENT_GEN = "A3"          # main() 每代重设；用于代次相关的默认行为
MASTER_PORT = 50099
MASTER_METRICS = 9003
HOLDER_PORT = 50052
OP_IMAGE = "quay.io/ascend/vllm-ascend:v0.34.0rc1-a3"

# 兼容开关：按标签版本关掉"标签生成之后才加入的改进"，用于逐字节复现历史标签。
#   label-20270103 : 不写 00_env.sh 的 TODO 兜底块；不改 router.sh（不注入 source 00_env.sh）；
#                    README 文件清单写"基线 router，未改动"
# 默认空集 = 当前行为（新生成用最新改进）。
COMPAT = set()

ENGINE_RE = re.compile(r"^(P\d+|D\d+|node\d+|single_node)\.sh$")


# ---------------------------------------------------------------- helpers
def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def write(p, s):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def rel(p):
    return os.path.relpath(p, SRC_A3).replace("\\", "/")


def discover(model, recipe):
    d = src_of(model, recipe)
    files = sorted(f for f in os.listdir(d) if f.endswith(".sh") and ENGINE_RE.match(f))
    hosts = []
    for f in files:
        label = f[:-3]
        if label == "single_node":
            label = "single"
        if label.startswith("P"):
            role = "P"
        elif label.startswith("D"):
            role = "D"
        else:
            role = "mixed"
        hosts.append({"file": f, "label": label, "role": role})
    order = {"P": 0, "mixed": 1, "D": 2}
    hosts.sort(key=lambda h: (order[h["role"]], h["label"]))
    return hosts


def read_preset(d):
    p = os.path.join(d, "preset.json")
    if not os.path.exists(p):
        return None
    try:
        return json.loads(read(p))
    except Exception:
        return None


# point 副本（一个 point 一份 recipe）只有 preset.json，没有引擎脚本：
# 先从 preset.points.<default_point> 渲染出脚本，再走同一套加池流程。
SRC_POINT = {}


def src_of(model, recipe):
    return SRC_POINT.get((model, recipe)) or os.path.join(SRC_A3, model, recipe)


def _q(tok):
    if tok and re.fullmatch(r"[A-Za-z0-9_@%+=:,./${}\[\]~-]+", tok):
        return tok
    return "'" + tok.replace("'", "'\"'\"'") + "'"


def render_instance_script(inst, image):
    """把一个实例渲染成官方配方风格的 bash 脚本（docker run + vllm serve）。"""
    docker = list(inst.docker_argv)
    argv = list(inst.argv)
    if argv and len(docker) >= len(argv) and docker[-len(argv):] == argv:
        docker = docker[:len(docker) - len(argv)]
    if image in docker:          # 有的 preset 把镜像也算进 docker_argv
        k = docker.index(image)
        docker = docker[:k] + docker[k + 1:]
    out = [" ".join(_q(t) for t in docker) + " \\", "  " + _q(image) + " \\"]
    if len(argv) >= 3:
        out.append("  %s %s %s \\" % tuple(_q(t) for t in argv[:3]))
        rest = argv[3:]
    else:
        rest = argv
    items = []
    i = 0
    while i < len(rest):
        t = rest[i]
        if t.startswith("--") and i + 1 < len(rest) and not rest[i + 1].startswith("--"):
            items.append((t, rest[i + 1]))
            i += 2
        else:
            items.append((t, None))
            i += 1
    for k, (flag, val) in enumerate(items):
        line = "  " + _q(flag) + ("" if val is None else " " + _q(val))
        out.append(line + (" \\" if k < len(items) - 1 else ""))
    return "\n".join(out) + "\n"


def render_point_scripts(model, recipe):
    d = os.path.join(SRC_A3, model, recipe)
    pre = read_preset(d) or {}
    if not pre.get("points"):
        return None
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from kv_navigator.recipe_io import load_recipe
    rec = load_recipe(d)
    tmp = tempfile.mkdtemp(prefix="kvn_point_")
    shutil.copy2(os.path.join(d, "preset.json"), os.path.join(tmp, "preset.json"))
    for inst in rec.instances:
        name = inst.name
        if len(rec.instances) == 1 and name == "node0":
            name = "single_node"
        write(os.path.join(tmp, name + ".sh"), render_instance_script(inst, rec.image))
    if rec.router is not None:
        env = "".join('export %s="%s"\n' % (k, str(v).replace('"', '\\"'))
                      for k, v in (rec.router.env or {}).items())
        write(os.path.join(tmp, "router.sh"),
              "#!/bin/bash\n" + env + " ".join(_q(x) for x in rec.router.argv) + "\n")
    return tmp


def engine_ports(d, hosts):
    ports = set()
    for f in os.listdir(d):
        if not f.endswith(".sh"):
            continue
        txt = read(os.path.join(d, f))
        for m in re.finditer(r"--port[ =](\d+)", txt):
            ports.add(int(m.group(1)))
    return ports


def kv_spans(text):
    """(start, end) of every JSON object that follows --kv-transfer-config."""
    spans = []
    i = 0
    while True:
        j = text.find("--kv-transfer-config", i)
        if j < 0:
            break
        k = text.find("{", j)
        if k < 0:
            break
        depth = 0
        m = k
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


def kv_objects(text):
    out = []
    for a, b in kv_spans(text):
        out.append(json.loads(text[a:b]))
    return out


def normalize_kv(text):
    spans = kv_spans(text)
    for a, b in reversed(spans):
        text = text[:a] + "<KV>" + text[b:]
    return text


def memcache_blocks(text):
    """Line ranges of the generated memcache config-validation python heredocs."""
    lines = text.splitlines(keepends=True)
    out, i = [], 0
    while i < len(lines):
        if re.match(r"\s*python3 - .*(mmc-local|MMC_LOCAL_CONFIG_PATH)", lines[i]):
            j = i
            while j < len(lines) and lines[j].strip() not in ("PY", "'\\''PY'\\''"):
                j += 1
            if j < len(lines):
                out.append((i, j + 1))
                i = j + 1
                continue
        i += 1
    return out


def strip_memcache_parts(text, changed):
    lines = text.splitlines(keepends=True)
    drop = set()
    for a, b in memcache_blocks(text):
        for k in range(a, b):
            drop.add(k)
            changed["removed"].append(lines[k].rstrip("\n"))
    for idx, line in enumerate(lines):
        if idx in drop:
            continue
        if re.search(r"MMC_LOCAL_CONFIG_PATH|memcache_hybrid/lib", line):
            drop.add(idx)
            changed["removed"].append(line.rstrip("\n"))
    return "".join(l for i, l in enumerate(lines) if i not in drop)


def store_connector(kv_role, backend, cfg=None):
    if cfg is None:
        extra = {
            "backend": backend,
            "lookup_rpc_port": "1" if kv_role == "kv_consumer" else "0",
            "use_layerwise": False,
        }
    else:
        extra = dict(cfg)
        extra["backend"] = backend
    return {"kv_connector": "AscendStoreConnector", "kv_role": kv_role, "kv_connector_extra_config": extra}


def transform_kv(obj, role, backend):
    kv_role = obj.get("kv_role") or (
        "kv_producer" if role == "P" else "kv_consumer" if role == "D" else "kv_both"
    )
    name = obj.get("kv_connector")
    if name == "MultiConnector":
        extra = obj.setdefault("kv_connector_extra_config", {})
        conns = extra.setdefault("connectors", [])
        for c in conns:
            if c.get("kv_connector") == "AscendStoreConnector":
                c.setdefault("kv_connector_extra_config", {})["backend"] = backend
                return obj
        conns.append(store_connector(kv_role, backend))
        return obj
    if name == "AscendStoreConnector":
        obj.setdefault("kv_connector_extra_config", {})["backend"] = backend
        return obj
    # single P2P connector (MooncakeConnectorV1/V2, MooncakeHybridConnector, ...)
    new = {"kv_connector": "MultiConnector", "kv_role": kv_role}
    if "kv_port" in obj:
        new["kv_port"] = obj["kv_port"]
    if "engine_id" in obj:
        # engine_id belongs to the engine (MultiConnector), not to the P2P child
        new["engine_id"] = obj.pop("engine_id")
    new["kv_connector_extra_config"] = {"connectors": [obj, store_connector(kv_role, backend)]}
    return new


def replace_kv(text, role, backend, changed):
    spans = kv_spans(text)
    for a, b in reversed(spans):
        old = text[a:b]
        new = json.dumps(transform_kv(json.loads(old), role, backend),
                         separators=(",", ":"), ensure_ascii=False)
        text = text[:a] + new + text[b:]
        if new != old:
            changed["kb_replaced"] = changed.get("kb_replaced", 0) + 1
    return text


def insert_kv_flag(text, role, backend):
    kv_role = "kv_producer" if role == "P" else "kv_consumer" if role == "D" else "kv_both"
    cfg = json.dumps(store_connector(kv_role, backend), separators=(",", ":"))
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if "vllm serve" in line and line.rstrip("\n").endswith("\\"):
            indent = re.match(r"\s*", line).group(0)
            lines.insert(i + 1, f"{indent}--kv-transfer-config '{cfg}' \\\n")
            return "".join(lines)
    # 新 CLI（A5 等）：docker run ... IMAGE MODEL --flags，没有 `vllm serve` 字样
    for i in range(len(lines) - 1, -1, -1):
        s = lines[i].rstrip("\n")
        if s.strip().startswith("--") and s.rstrip().endswith("\\"):
            indent = re.match(r"\s*", lines[i]).group(0)
            lines.insert(i + 1, f"{indent}--kv-transfer-config '{cfg}' \\\n")
            return "".join(lines)
    raise RuntimeError("cannot find a vllm command line to insert --kv-transfer-config")


# ---------------------------------------------------------------- env blocks
def env_pairs(role, pool, ctx):
    client = {"P": "client_P.json", "D": "client_D.json"}.get(role, "client_S.json")
    pairs = [
        ("HCCL_SOCKET_IFNAME", "$IFACE_NAME"),
        ("GLOO_SOCKET_IFNAME", "$IFACE_NAME"),
        ("TP_SOCKET_IFNAME", "$IFACE_NAME"),
        ("HCCL_IF_IP", "$NODE_IP"),
    ]
    if pool == "mooncake":
        pairs.append(("MOONCAKE_CONFIG_PATH", f"$POOL_CFG_DIR/{client}"))
        pairs.append(("MC_STORE_CLUSTER_ID", "$POOL_CLUSTER_ID"))
        pairs.append(("MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES", str(STAGING_BYTES)))
        pairs.append(("MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS", "2000"))
        pairs.append(("PYTHONHASHSEED", "0"))
        if ctx["fabric"]:
            pairs.append(("ASCEND_ENABLE_USE_FABRIC_MEM", "1"))
            pairs.append(("ASCEND_GLOBAL_RESOURCE_CONFIG",
                          '{"comm_resource_config.protocol_desc":["hccs:device"]}'))
    else:
        pairs.append(("MMC_LOCAL_CONFIG_PATH", "$POOL_CFG_DIR/mmc-local.conf"))
        pairs.append(("LD_LIBRARY_PATH",
                      '$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}'))
        pairs.append(("PYTHONHASHSEED", "0"))
    return pairs


def have_env(text, name):
    return re.search(r"(?:^|\s)(?:-e\s+)?" + re.escape(name) + r"=", text, re.M) is not None


def top_block(pool, ctx, role):
    lines = ["# ===== KV 池（%s）：本机参数，可用同名环境变量覆盖 =====" % ctx["pool_title"],
             ': "${POOL_CFG_DIR:=%s}"' % ctx["pool_dir"]]
    if pool == "mooncake":
        lines.append(': "${POOL_CLUSTER_ID:=%s}"' % ctx["cluster_id"])
    else:
        lines.append(': "${MEMCACHE_INSTALL_PATH:?请先 export MEMCACHE_INSTALL_PATH=<pip show memcache_hybrid 的 Location>}"')
    lines.append('test -d "$POOL_CFG_DIR" || { echo "缺少池配置目录：$POOL_CFG_DIR" >&2; exit 1; }')
    if not ctx["launcher"]:
        need = {"P": "client_P.json", "D": "client_D.json"}.get(role, "client_S.json") \
            if pool == "mooncake" else "mmc-local.conf"
        lines.append('test -r "$POOL_CFG_DIR/%s" || { echo "缺少 $POOL_CFG_DIR/%s（先跑 steps/%s）" >&2; exit 1; }'
                     % (need, need, ctx["config_step"]))
    lines.append("# =====================================================")
    return lines


def _shval(v):
    """Value placed inside shell double quotes: keep $ expansion, escape inner quotes."""
    return v.replace('"', '\\"')


def insert_env(text, role, pool, ctx, changed):
    pairs = [p for p in env_pairs(role, pool, ctx) if not have_env(text, p[0])]
    # 离线：基线那行 VLLM_USE_MODELSCOPE=True 原样保留，这里追加 False（docker 后写覆盖）
    if not re.search(r"(?:-e\s+)?VLLM_USE_MODELSCOPE=False", text):
        pairs.append(("VLLM_USE_MODELSCOPE", "False"))
    head = top_block(pool, ctx, role)

    if ctx["launcher"]:
        block = head + ['export %s="%s"' % (k, _shval(v)) for k, v in pairs]
        changed["inserted"].extend(block)
        return "\n".join(block) + "\n" + text

    if ctx["style"] == "docker":
        lines = text.splitlines(keepends=True)
        idx = [i for i, line in enumerate(lines)
               if "quay.io/ascend/" in line and line.rstrip("\n").endswith("\\")]
        for i in reversed(idx):
            indent = re.match(r"\s*", lines[i]).group(0)
            block = ['%s-v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \\\n' % indent]
            block += ['%s-e %s="%s" \\\n' % (indent, k, _shval(v)) for k, v in pairs]
            lines[i:i] = block
            changed["inserted"].extend(x.strip().rstrip("\\").strip() for x in block)
        changed["inserted"].extend(head)
        return "\n".join(head) + "\n" + "".join(lines)

    # native single-engine script: exports right before `exec vllm serve`
    lines = text.splitlines(keepends=True)
    anchor = None
    for i, line in enumerate(lines):
        if re.match(r"\s*(exec\s+)?vllm serve", line):
            anchor = i
            break
    if anchor is None:
        raise RuntimeError("no vllm serve line")
    block = head + ['export %s="%s"' % (k, _shval(v)) for k, v in pairs]
    changed["inserted"].extend(block)
    lines[anchor:anchor] = [b + "\n" for b in block]
    return "".join(lines)


# ---------------------------------------------------------------- launch form / offline / env
ENV_TMPL = """#!/usr/bin/env bash
# ===== 唯一机器相关文件：只改 NODE_IPS 和 IFACE_NAME（其余可用同名环境变量覆盖）=====
NODE_IPS=(__IPS__)            # 按 P0,D0,... 顺序填本配置用到的节点 IP；单机只填一个
: "${IFACE_NAME:=__IFACE__}"   # 本机通信网卡
: "${OWNER:=owner}"            # 容器标签 owner（共享机时区分）
: "${CASE_ID:=__CASE_ID__}"
: "${MODEL_SHORT:=__MODEL_SHORT__}"
: "${MODEL_PATH:=__MODEL_PATH__}"
: "${IMAGE:=__IMAGE__}"

# ---- 以下由 NODE_IPS 派生，一般不用改 ----
export NODE_IP="${NODE_IP:-$(ip -4 addr show "${IFACE_NAME}" 2>/dev/null | awk '/inet /{print $2}' | cut -d/ -f1 | head -1)}"
export NODE_IP="${NODE_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
export NODE_IP="${NODE_IP:-${NODE_IPS[0]}}"
export PREFILL_NODE_1="${PREFILL_NODE_1:-${NODE_IPS[0]}}"
export DECODE_NODE_1="${DECODE_NODE_1:-${NODE_IPS[1]:-${NODE_IPS[0]}}}"
export PREFILL_NODE_2="${PREFILL_NODE_2:-${NODE_IPS[2]:-${NODE_IPS[0]}}}"
export DECODE_NODE_2="${DECODE_NODE_2:-${NODE_IPS[3]:-${NODE_IPS[0]}}}"
export HEAD_IP="${HEAD_IP:-${NODE_IPS[0]}}"
export HOST_P="${HOST_P:-${NODE_IPS[0]}}"
export HOST_P0="${HOST_P0:-${NODE_IPS[0]}}"
export HOST_D="${HOST_D:-${NODE_IPS[1]:-${NODE_IPS[0]}}}"
export HOST_D0="${HOST_D0:-${HOST_D}}"
export LOCAL_SERVICE_IP="${LOCAL_SERVICE_IP:-${NODE_IP}}"
"""


def source_env(text, rel):
    if "00_env.sh" in text:
        return text
    # 兼容 Windows 编辑产生的 CRLF：source 前先剥 \r
    line = 'source <(sed \'s/\\r$//\' "$(dirname "$0")/%s")\n' % rel
    lines = text.splitlines(keepends=True)
    i = 1 if lines and lines[0].startswith("#!") else 0
    lines.insert(i, line)
    return "".join(lines)


def add_launch_form(text, ctx, role, is_step=False):
    """在 docker run 上加可无人值守/可清理的启动形态；只新增，不改既有取值。"""
    if "docker run" not in text:
        return text
    flags = []
    if not re.search(r"\bdocker run\b[^\n]*\s(?:-d|--detach)(?:\s|$)", text):
        flags.append("-d")
    if not is_step and not re.search(r"--name\s", text):
        flags.append('--name "${OWNER}-${CASE_ID}-%s"' % role)
    flags.append('--label owner="${OWNER}"')
    flags.append('--label case="${CASE_ID}"')
    flags.append("--label role=%s" % role)
    if "/mnt/share_space" not in text:
        flags.append("-v /mnt/share_space:/mnt/share_space")
    if "--log-opt" not in text:
        flags += ["--log-opt max-size=100m", "--log-opt max-file=1"]
    if "memlock" not in text:
        flags.append("--ulimit memlock=-1")
    if not is_step and "/mnt/weight" not in text:
        flags += ["-v /mnt/weight:/mnt/weight:ro", "-v /mnt/weight2:/mnt/weight2:ro"]
    f = " ".join(flags)
    if is_step and re.search(r'--name\s+"\$NAME"', text):
        return re.sub(r'(--name\s+"\$NAME")', lambda m: m.group(1) + " " + f, text, count=1)
    return re.sub(r"(\bdocker run)\b", lambda m: m.group(1) + " " + f, text, count=1)


def offline_model(text, changed):
    """位置参数 官方模型ID -> ${MODEL_PATH}（离线环境必须）。"""
    def repl(m):
        model = m.group(2)
        if model.startswith("$") or model.startswith('"$'):
            return m.group(0)
        changed["removed"].append("model %s" % model)
        return m.group(1) + '"${MODEL_PATH}"'
    if "vllm serve" in text:
        return re.sub(r"((?:exec\s+)?vllm\s+serve\s+)([^\s\\]+)", repl, text)
    # 新 CLI：docker run ... IMAGE MODEL --flags
    m = re.search(r"(quay\.io/ascend/[^\s\\]+)\s+([^\s\\]+)", text)
    if m and not m.group(2).startswith("$"):
        changed["removed"].append("model %s" % m.group(2))
        return text[:m.start(2)] + '"${MODEL_PATH}"' + text[m.end(2):]
    return text


def drop_version_envs(text, image, declared):
    """版本条件：v0.34 拒绝 VLLM_KV_CACHE_LAYOUT=HND；删除并在 _delta.json 声明。"""
    if "v0.34" not in image:
        return text
    pat = re.compile(r"^[ \t]*-e\s+VLLM_KV_CACHE_LAYOUT=HND[ \t]*\\?[ \t]*\n", re.M)
    if pat.search(text):
        text = pat.sub("", text)
        declared.append({"name": "VLLM_KV_CACHE_LAYOUT", "value": "HND",
                         "reason": "v0.34 rejects HND"})
    return text


LIB_VARS = ("MEMCACHE_INSTALL_PATH", "MEMCACHE_PACKAGE_DIR", "MEMFABRIC_LIB_DIR", "PYTHON_LIB_DIR")


def referenced_lib_vars(dst):
    """引擎脚本在 `set -u` 下引用、因此 00_env.sh 必须给出默认值的运行时库路径变量。

    与池类型无关：池是 mooncake 但基座来自 MemCache preset 时，官方引擎脚本仍会引用
    MEMFABRIC_LIB_DIR / PYTHON_LIB_DIR；缺定义会在 nounset 下直接退出。
    """
    found = set()
    for p in iter_sh(dst):
        t = read(p)
        if not re.search(r"^set -[a-z]*u", t, re.M):
            continue
        for n in LIB_VARS:
            if ("${%s}" % n) in t:
                found.add(n)
    return found


def iter_sh(dst):
    """递归列出候选目录下所有 .sh（steps/ 里的也要算，否则漏接线）。"""
    for root, _, files in os.walk(dst):
        for f in sorted(files):
            if f.endswith(".sh"):
                yield os.path.join(root, f)


def referenced_host_vars(dst):
    """引擎脚本引用、但 00_env.sh 还没派生的 ${HOST_<ROLE><i>}（P1/D1/... 第 2 台起）。

    只给真正被引用的补，未引用的用例 00_env.sh 字节保持不变。
    """
    found = set()
    for p in iter_sh(dst):
        found |= set(re.findall(r"\$\{HOST_([PD])([1-9]\d*)\}", read(p)))
    return found


def defined_in_env(text):
    out = set()
    for m in re.finditer(r'^\s*:?\s*"?\$\{([A-Z][A-Z0-9_]*):=', text, re.M):
        out.add(m.group(1))
    for m in re.finditer(r"^\s*(?:export\s+)?([A-Z][A-Z0-9_]*)=", text, re.M):
        out.add(m.group(1))
    return out


SHELL_BUILTIN = {"PATH", "HOME", "PWD", "OLDPWD", "HOSTNAME", "USER", "LANG",
                 "LD_LIBRARY_PATH", "PYTHONPATH", "BASH_SOURCE", "TMPDIR"}
# 可安全派生的变量：值只依赖 NODE_IPS / 本机 IP / 工作目录
DERIVED_VARS = {
    "LOCAL_IP": "${NODE_IP}",
    "HOST_PROXY": "${NODE_IPS[0]}",
    "HOST_PD0": "${NODE_IPS[0]}",
    "RUN_DIR": "${PWD}",
}


def referenced_vars(dst):
    """脚本里 ${VAR} / $VAR 引用到的所有大写变量。"""
    found = set()
    for p in iter_sh(dst):
        t = read(p)
        found |= set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\}", t))
        found |= set(re.findall(r"(?<![${\w])\$([A-Z][A-Z0-9_]{2,})\b", t))
    return found


def write_env_file(ctx):
    ips = " ".join('"<NODE%d_IP>"' % i for i in range(ctx["n_hosts"]))
    text = (ENV_TMPL.replace("__IPS__", ips)
            .replace("__IFACE__", ctx.get("iface", "enp162s0f0"))
            .replace("__CASE_ID__", ctx["short"])
            .replace("__MODEL_SHORT__", ctx.get("model_short", "model"))
            .replace("__MODEL_PATH__", ctx.get("model_path", "/mnt/weight2/<模型目录>"))
            .replace("__IMAGE__", ctx["image"]))
    # 第 2 台及以后的角色节点：NODE_IPS 顺序为 P0,D0,P1,D1,...（HOST_Pi=2i, HOST_Di=2i+1）
    extra_hosts = sorted(referenced_host_vars(ctx["dst"]))
    if extra_hosts:
        text += "\n# ---- 多台同角色节点（按 NODE_IPS 的 P0,D0,P1,D1... 顺序派生）----\n"
        for role, idx in extra_hosts:
            slot = 2 * int(idx) + (0 if role == "P" else 1)
            text += ('export HOST_%s%s="${HOST_%s%s:-${NODE_IPS[%d]:-${NODE_IPS[0]}}}"\n'
                     % (role, idx, role, idx, slot))
    refs = referenced_lib_vars(ctx["dst"])
    all_sh = [read(p) for p in iter_sh(ctx["dst"])]
    if any("${NIC_NAME}" in t for t in all_sh):
        text += '\n: "${NIC_NAME:=${IFACE_NAME}}"\n'
    nested = any("${IFACE_NAME}" in t and re.search(r"bash -c|python3 -c", t) for t in all_sh)
    if any("${MEMCACHE_CONFIG_DIR}" in t for t in all_sh):
        # 引擎脚本要求 LocalService 配置目录 = 池配置步骤（POOL_CFG_DIR）写出的目录
        text += ': "${MEMCACHE_CONFIG_DIR:=%s}"\n' % ctx["pool_dir"]
    if any("${MMC_LOCAL_CONFIG_PATH}" in t for t in all_sh):
        text += ': "${MMC_LOCAL_CONFIG_PATH:=%s/mmc-local.conf}"\n' % ctx["pool_dir"]
    if ctx["pool"] == "memcache" or refs:
        text += ("\n# ---- MemCache 安装路径（镜像内路径；不同镜像用同名环境变量覆盖）----\n"
                 ': "${MEMCACHE_INSTALL_PATH:=/usr/local/python3.12.13/lib/python3.12/site-packages}"\n'
                 ': "${MEMCACHE_PACKAGE_DIR:=${MEMCACHE_INSTALL_PATH}/memcache_hybrid}"\n'
                 ': "${MEMFABRIC_LIB_DIR:=${MEMCACHE_INSTALL_PATH}/memfabric_hybrid/lib}"\n')
        if "PYTHON_LIB_DIR" in refs:
            text += ': "${PYTHON_LIB_DIR:=/usr/local/python3.12.13/lib/python3.12/site-packages}"\n'
        text += ('export LD_LIBRARY_PATH="${MEMCACHE_PACKAGE_DIR}/lib:/usr/local/python3.12.13/lib'
                 '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n')
    # ---- 通用兜底：脚本引用、但 00_env.sh 与脚本自身都没定义的变量。
    # 这是「零改动可直接部署」的硬伤：变量为空会让 HCCL 绑错网卡 / 路径落到 /。
    have = defined_in_env(text)
    for t in all_sh:
        have |= defined_in_env(t)
    missing = sorted(referenced_vars(ctx["dst"]) - have - SHELL_BUILTIN)
    derived = [v for v in missing if v in DERIVED_VARS]
    todo = [v for v in missing if v not in DERIVED_VARS]
    if derived:
        text += "\n# ---- 由 NODE_IPS / 本机 IP 派生（脚本引用了就必须有值）----\n"
        for v in derived:
            text += ': "${%s:=%s}"\n' % (v, DERIVED_VARS[v])
    if todo and "label-20270103" not in COMPAT:
        text += "\n# TODO 生成器未给默认值（部署前必须 export）：%s\n" % \
                " ".join("${%s}" % v for v in todo)
    if nested:
        # 引擎脚本把子进程命令交给 `bash -c`/`python3 -c` 时，00_env.sh 里定义的所有变量
        # 必须 export 才对子 shell 可见（否则 nounset 下报 unbound variable）。
        defined = re.findall(r'^\s*:?\s*"\$\{([A-Z][A-Z0-9_]*):=', text, re.M)
        exported = set(re.findall(r"^export ([A-Z][A-Z0-9_]*)", text, re.M))
        todo = [v for v in dict.fromkeys(defined) if v not in exported]
        if todo:
            text += "export " + " ".join(todo) + "\n"
    write(os.path.join(ctx["dst"], "00_env.sh"), text)


def patch_step_file(path, ctx, role):
    if not os.path.exists(path):
        return
    text = read(path)
    text = source_env(text, "../00_env.sh")
    if re.search(r"^NAME=", text, re.M):
        text = re.sub(r"^NAME=.*$", lambda m: 'NAME="${OWNER}-${CASE_ID}-%s"' % role,
                      text, count=1, flags=re.M)
    text = add_launch_form(text, ctx, role, is_step=True)
    write(path, text)


# ---------------------------------------------------------------- pool configs
MOONCAKE_CLIENT = """{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "device_name": "",
  "master_server_address": "__MASTER_IP__:%d",
  "global_segment_size": "0",
  "local_buffer_size": "1GB",
  "enable_ssd_offload": false,
  "enable_ssd_prefetch": false
}
""" % MASTER_PORT

# holder 容器的 FabricMem 两行；行尾的 " BS" 在运行时替换成反斜杠续行符
FABRIC_ENV = '''  -e ASCEND_ENABLE_USE_FABRIC_MEM=1 BS
  -e ASCEND_GLOBAL_RESOURCE_CONFIG='{"fabric_memory.max_capacity":"32","comm_resource_config.protocol_desc":["hccs:device"],"comm_resource_config.listen_port":"16667"}' BS
'''

MMC_META = """ock.mmc.log_level = info
ock.mmc.meta_service_url = tcp://__META_IP__:__META_PORT__
ock.mmc.meta_service.config_store_url = tcp://__META_IP__:__CFG_PORT__
ock.mmc.meta_service.metrics_url = http://__META_IP__:__METRICS_PORT__
"""

MMC_LOCAL = """ock.mmc.meta_service_url = tcp://__META_IP__:__META_PORT__
ock.mmc.local_service.config_store_url = tcp://__META_IP__:__CFG_PORT__
ock.mmc.log_level = info
ock.mmc.local_service.world_size = __WORLD_SIZE__
ock.mmc.local_service.protocol = __MMC_PROTO__
ock.mmc.local_service.dram.size = 0GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = false
"""

MMC_STANDALONE = """ock.mmc.meta_service_url = tcp://__META_IP__:__META_PORT__
ock.mmc.local_service.config_store_url = tcp://__META_IP__:__CFG_PORT__
ock.mmc.log_level = info
ock.mmc.local_service.world_size = __WORLD_SIZE__
ock.mmc.local_service.protocol = __MMC_PROTO__
ock.mmc.local_service.dram.size = __DRAM_PER_DIE__GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = false
"""

MEMCACHE_STANDALONE_PY = '''#!/usr/bin/env python3
"""Standalone MemCache LocalService（二级缓存：只贡献 DRAM，不启用 SSD）。

用法（每台节点，容器内）：
  export MMC_LOCAL_CONFIG_PATH=<POOL_CFG_DIR>/mmc-local-standalone.conf
  python3 -u memcache_standalone.py
"""
import time

from memcache_hybrid import DistributedObjectStore

store = DistributedObjectStore()
result = store.init(0)
if result != 0:
    raise RuntimeError(f"Failed to initialize Memcache: {result}")
print("Successfully initialized Memcache")
while True:
    time.sleep(1)
'''


# ---------------------------------------------------------------- steps
def step_header(where, what):
    return "#!/bin/bash\n# 在 %s 执行：%s\nset -eu\n\n" % (where, what)


def mk_client_config_step(ctx):
    hosts_line = " ".join(ctx["hosts_labels"])
    s = step_header("任一能写共享目录的节点（或用 scp 分发）",
                    "生成 mooncake 客户端配置（standalone-store，master=%s:50099）" % "<MASTER_IP>")
    s += """# 用法: bash %(name)s <MASTER_IP>
MASTER_IP=${1:?用法: bash %(name)s <MASTER_IP>}
: "${POOL_CFG_DIR:=%(dir)s}"
: "${POOL_CLUSTER_ID:=%(cluster)s}"
HERE=$(cd "$(dirname "$0")/.." && pwd)      # 配方目录（模板在 $HERE/pool/）
mkdir -p "$POOL_CFG_DIR"

for f in client_P.json client_D.json client_S.json; do
  sed "s/__MASTER_IP__/$MASTER_IP/" "$HERE/pool/${f}.template" > "$POOL_CFG_DIR/$f"
done

echo "已生成:"
ls -l "$POOL_CFG_DIR"/client_*.json
echo
echo "分发的节点: %(hosts)s"
echo "下一步: 起 master（steps/%(master_step)s），再在每台起 holder。"
""" % {"name": "steps/" + ctx["config_step"], "dir": ctx["pool_dir"],
       "cluster": ctx["cluster_id"], "hosts": hosts_line,
       "master_step": ctx["master_step"]}
    return s


def mk_mooncake_master_step(ctx):
    s = step_header("%s 宿主机" % ctx["master_host_label"], "起 mooncake master（单 master：元数据 + 计数 + 淘汰 + SSD 调度）")
    s += """IMAGE=%(image)s
NAME=%(short)s-pool-master
MASTER_PORT=%(port)d
METRICS_PORT=%(metrics)d

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

# 说明：standalone 的 promotion-on-hit 在 Ascend 上有已知缺陷（EE1018），默认关闭。
docker run -d --name "$NAME" --net=host \\
  --entrypoint mooncake_master \\
  "$IMAGE" \\
  --port=$MASTER_PORT --metrics_port=$METRICS_PORT \\
  --eviction_high_watermark_ratio=0.85 --eviction_ratio=0.1 \\
  --default_kv_lease_ttl=5000 --put_start_release_timeout_sec=1800 --client_ttl=300 \\
  --enable_metric_reporting=true \\
  --enable_offload=true --offload_on_evict=true \\
  --promotion_on_hit=false

for i in $(seq 1 30); do
  if docker exec "$NAME" python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:%(metrics)d/metrics',timeout=2)" >/dev/null 2>&1; then
    echo "master OK（容器 $NAME，metrics %(metrics)d）"
    exit 0
  fi
  sleep 1
done

echo "master 启动失败，日志尾部：" >&2
docker logs --tail 30 "$NAME" >&2 || true
exit 1
""" % {"image": ctx["image"], "short": ctx["short"], "port": MASTER_PORT, "metrics": MASTER_METRICS}
    return s


def die_device_block(dies):
    """池服务容器的 --device 列表：按代次的 die 数生成（A2/A5 = 8，A3 = 16）。

    每行 4 个设备，A3 的输出与旧模板逐字节一致。
    """
    lines = []
    for i in range(0, dies, 4):
        lines.append("  " + " ".join("--device /dev/davinci%d" % k
                                     for k in range(i, min(i + 4, dies))) + " \\")
    return "\n".join(lines)


def visible_devices(dies):
    return ",".join(str(i) for i in range(dies))


def mk_mooncake_holder_step(ctx, host):
    # FabricMem 在 A2(910B4) 上会让 holder 报 "Failed to install Ascend transport"，默认只在 A3/A5 开
    fabric_env = (FABRIC_ENV.replace("BS", chr(92)) if ctx.get("fabric") else "")
    s = step_header("%s 宿主机" % host["label"],
                    "起 mooncake holder（本机 640 GiB DRAM + 800 GiB 本地 SSD）")
    s += """# 用法: bash %(name)s <本节点IP> <MASTER_IP>
NODE_IP=${1:?用法: bash %(name)s <本节点IP> <MASTER_IP>}
MASTER_IP=${2:?用法: bash %(name)s <本节点IP> <MASTER_IP>}

IMAGE=%(image)s
NAME=%(short)s-pool-holder
DRAM_BYTES=%(dram)d        # 640 GiB/台
SSD_BYTES=%(ssd)d          # 800 GiB/台
HOLDER_DIR=${HOLDER_DIR:-%(ssd_dir)s}
: "${MC_STORE_CLUSTER_ID:=%(cluster)s}"

# mooncake_client 依赖镜像内的 ascend_transport.so / libascendcl.so：
# 路径随镜像 python 版本变，不能写死；优先用环境变量，其次问镜像自己。
MOONCAKE_LIB_DIR=${MOONCAKE_LIB_DIR:-$(docker run --rm --entrypoint python3 "$IMAGE" \\
  -c 'import mooncake,os;print(os.path.dirname(mooncake.__file__))' 2>/dev/null)}
: "${ASCEND_TOOLKIT_LIB:=/usr/local/Ascend/ascend-toolkit/latest/lib64}"
# 注意：该路径在镜像内，宿主机上 test -d 必然失败，只判非空
test -n "${MOONCAKE_LIB_DIR:-}" || {
  echo "定位不到 mooncake 目录，请 export MOONCAKE_LIB_DIR=<镜像内 site-packages/mooncake>" >&2; exit 1; }
# 镜像自带的 LD_LIBRARY_PATH（含 driver/cann）必须保留，否则 libascend_hal.so 等找不到
IMG_LD=${IMG_LD:-$(docker run --rm --entrypoint bash "$IMAGE" -lc 'printf %%s "$LD_LIBRARY_PATH"' 2>/dev/null)}

mkdir -p "$HOLDER_DIR"
test -w "$HOLDER_DIR" || { echo "SSD 目录不可写：$HOLDER_DIR" >&2; exit 1; }
FSTYPE=$(stat -f -c %%T "$HOLDER_DIR" 2>/dev/null || echo unknown)
case "$FSTYPE" in nfs|nfs4) echo "SSD 目录不能放在 NFS（$FSTYPE）：$HOLDER_DIR" >&2; exit 1;; esac

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

docker run -d --name "$NAME" --net=host --ipc=host --privileged \\
%(devices)s
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \\
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \\
  -v /etc/ascend_install.info:/etc/ascend_install.info \\
  -v /usr/local/dcmi:/usr/local/dcmi \\
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \\
  -v /etc/hccn.conf:/etc/hccn.conf:ro \\
  -v "$HOLDER_DIR":"$HOLDER_DIR" \\
  -e MC_STORE_CLUSTER_ID="$MC_STORE_CLUSTER_ID" \\
  -e LD_LIBRARY_PATH="$MOONCAKE_LIB_DIR:$ASCEND_TOOLKIT_LIB${IMG_LD:+:$IMG_LD}" \\
  -e ASCEND_RT_VISIBLE_DEVICES=%(visible)s \\
%(fabric_env)s  -e HCCL_IF_IP="$NODE_IP" \\
  -e HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-${IFACE_NAME}}" \\
  -e MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=bucket_storage_backend \\
  -e MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru \\
  -e MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="$HOLDER_DIR" \\
  -e MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE="$SSD_BYTES" \\
  -e MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES="$SSD_BYTES" \\
  -e MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=17179869184 \\
  --entrypoint mooncake_client \\
  "$IMAGE" \\
  --host="$NODE_IP" --port=%(hport)d --master_server_address="$MASTER_IP":%(mport)d \\
  --metadata_server=P2PHANDSHAKE --protocol=ascend \\
  --global_segment_size="$DRAM_BYTES" --enable_offload=true \\
  --start_offload_rpc_server=true --tenant_id=default --threads=8

# %(dies)d die 逐卡建段约 3–4 分钟，端口自检给 5 分钟（原 30s 会误判失败）
for i in $(seq 1 300); do
  if python3 - "$NODE_IP" %(hport)d <<'PY'
import socket, sys
s = socket.socket(); s.settimeout(0.5)
sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)
PY
  then
    echo "holder 已启动（容器 $NAME，$NODE_IP:%(hport)d），容量由 check 步骤等待"
    exit 0
  fi
  sleep 1
done

echo "holder 启动失败，日志尾部：" >&2
docker logs --tail 30 "$NAME" >&2 || true
exit 1
""" % {"name": "steps/" + host["step"], "image": ctx["image"], "short": ctx["short"],
       "dram": DRAM_PER_SERVER, "ssd": SSD_PER_SERVER, "ssd_dir": ctx["ssd_dir"],
       "cluster": ctx["cluster_id"], "hport": HOLDER_PORT, "mport": MASTER_PORT,
       "devices": die_device_block(DIES_PER_SERVER), "visible": visible_devices(DIES_PER_SERVER),
       "dies": DIES_PER_SERVER, "fabric_env": fabric_env}
    return s


def mk_mooncake_check_step(ctx):
    n = ctx["n_hosts"]
    s = step_header("任一能访问 master metrics 的节点", "等所有 holder 挂上并核对容量")
    s += """# 用法: bash %(name)s <MASTER_IP> [holder 台数，默认 %(n)d]
MASTER_IP=${1:?用法: bash %(name)s <MASTER_IP> [台数]}
HOSTS=${2:-%(n)d}
CAP_EXPECT=$((%(dram)d * HOSTS))
FILE_CAP_EXPECT=$((%(ssd)d * HOSTS))

get() { curl -sf --noproxy '*' "http://$MASTER_IP:%(metrics)d/metrics" | awk -v k="^$1 " '$0 ~ k {print $2}' | tail -1; }

for i in $(seq 1 180); do
  CAP=$(get master_total_capacity_bytes)
  FCAP=$(get master_total_file_capacity_bytes)
  KEYS=$(get master_key_count)
  echo "  capacity=${CAP:-?} / ${CAP_EXPECT}   file_capacity=${FCAP:-?} / ${FILE_CAP_EXPECT}   keys=${KEYS:-?}"
  if [ "${CAP:-}" = "$CAP_EXPECT" ]; then
    echo "POOL_READY"
    echo "  DRAM = $CAP B ($HOSTS 台 x %(dram_gib)d GiB)"
    echo "  SSD  = ${FCAP:-?} B (期望 $FILE_CAP_EXPECT = $HOSTS 台 x %(ssd_gib)d GiB)"
    exit 0
  fi
  sleep 5
done

echo "POOL_NOT_READY（15 分钟未到容量）" >&2
echo "排查：holder 容器日志 docker logs <recipe>-pool-holder；master 容器日志 docker logs <recipe>-pool-master" >&2
exit 1
""" % {"name": "steps/" + ctx["check_step"], "n": n, "dram": DRAM_PER_SERVER,
       "ssd": SSD_PER_SERVER, "metrics": MASTER_METRICS,
       "dram_gib": DRAM_PER_SERVER // GIB, "ssd_gib": SSD_PER_SERVER // GIB}
    return s


def mk_memcache_meta_step(ctx):
    s = step_header("%s 宿主机" % ctx["master_host_label"], "起 MemCache MetaService（控制面）")
    s += """IMAGE=%(image)s
NAME=%(short)s-pool-meta
: "${POOL_CFG_DIR:=%(dir)s}"
test -r "$POOL_CFG_DIR/mmc-meta.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-meta.conf（先跑 steps/%(cfg_step)s）" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

docker run -d --name "$NAME" --net=host \\
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \\
  -e MMC_META_CONFIG_PATH="$POOL_CFG_DIR/mmc-meta.conf" \\
  --entrypoint bash "$IMAGE" \\
  -lc 'python3 -c "from memcache_hybrid import MetaService; MetaService.main()"'

for i in $(seq 1 30); do
  if python3 - "$NAME" <<'PY'
import socket, subprocess, sys
name = sys.argv[1]
out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name],
                     capture_output=True, text=True).stdout.strip()
sys.exit(0 if out == "true" else 1)
PY
  then
    if docker exec "$NAME" python3 -c "import socket;socket.create_connection(('127.0.0.1',%(mport)d),timeout=3)" >/dev/null 2>&1; then
      echo "MetaService 已就绪：$NAME（端口 %(mport)d/%(cport)d）"
      exit 0
    fi
  fi
  sleep 1
done

echo "若容器立刻退出，说明镜像内没有 memcache-hybrid：先在容器里 pip install memcache-hybrid>=1.3.0"
echo "日志: docker logs --tail 50 $NAME"
""" % {"image": ctx["image"], "short": ctx["short"], "dir": ctx["pool_dir"],
       "cfg_step": ctx["config_step"], "mport": ctx["mport"], "cport": ctx["cport"]}
    return s


def mk_memcache_standalone_step(ctx, host):
    s = step_header("%s 宿主机" % host["label"], "起 MemCache standalone LocalService（本机 640 GiB DRAM，二级缓存）")
    s += """IMAGE=%(image)s
NAME=%(short)s-pool-standalone
: "${POOL_CFG_DIR:=%(dir)s}"
test -r "$POOL_CFG_DIR/mmc-local-standalone.conf" || { echo "缺少 $POOL_CFG_DIR/mmc-local-standalone.conf（先跑 steps/%(cfg_step)s）" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "容器已存在：$NAME（确认要重建请人工 docker rm -f $NAME）" >&2
  exit 1
fi

docker run -d --name "$NAME" --net=host --ipc=host --privileged \\
%(devices)s
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \\
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \\
  -v /etc/ascend_install.info:/etc/ascend_install.info \\
  -v /usr/local/dcmi:/usr/local/dcmi \\
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \\
  -v /etc/hccn.conf:/etc/hccn.conf:ro \\
  -v "$POOL_CFG_DIR":"$POOL_CFG_DIR" \\
  -e POOL_CFG_DIR="$POOL_CFG_DIR" \\
  -e MMC_LOCAL_CONFIG_PATH="$POOL_CFG_DIR/mmc-local-standalone.conf" \\
  -e ASCEND_RT_VISIBLE_DEVICES=%(visible)s \\
  --entrypoint bash "$IMAGE" \\
  -lc 'python3 -u "$POOL_CFG_DIR/memcache_standalone.py"'

sleep 5
if docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -qx true; then
  echo "$NAME 运行中；等待日志出现 Successfully initialized Memcache："
  docker logs --tail 20 "$NAME" || true
else
  echo "$NAME 已退出，日志：" >&2
  docker logs --tail 50 "$NAME" >&2 || true
  echo "若提示导入失败，先 pip install memfabric-hybrid>=1.3.0 memcache-hybrid>=1.3.0" >&2
  exit 1
fi
""" % {"image": ctx["image"], "short": ctx["short"], "dir": ctx["pool_dir"],
       "cfg_step": ctx["config_step"],
       "devices": die_device_block(DIES_PER_SERVER), "visible": visible_devices(DIES_PER_SERVER)}
    return s


def mk_memcache_check_step(ctx):
    n = ctx["n_hosts"]
    s = step_header("%s 宿主机" % ctx["master_host_label"], "核对 MetaService 端口与池容量")
    s += """# 用法: bash %(name)s  （在 meta 节点执行）
: "${POOL_CFG_DIR:=%(dir)s}"
# 容器名由启动步骤派生（OWNER-CASE_ID-角色），不能自己拼
META_NAME="${OWNER}-${CASE_ID}-m0"
META_IP=$(grep -oE 'meta_service_url = tcp://[^:]+' "$POOL_CFG_DIR/mmc-meta.conf" | head -1 | cut -d/ -f3)

# 先确认 LocalService 都还活着：池没有 DRAM 时端口照样通，但一写 KV 就崩
for i in $(seq 0 $((%(n)d - 1))); do
  h="${OWNER}-${CASE_ID}-h$i"
  docker ps --format '{{.Names}}' | grep -qx "$h" || {
    echo "LocalService 未运行：$h（池无 DRAM，先看 docker logs $h）" >&2; exit 1; }
done

python3 - "$META_IP" %(mport)d %(cport)d <<'PY'
import socket, sys
host = sys.argv[1]
for port in sys.argv[2:]:
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
        print(f"OK  {host}:{port}")
    except OSError as e:
        sys.exit(f"FAIL {host}:{port} 不可达：{e}")
PY

echo
echo "期望池容量：%(n)d 台 x %(dram_gib)d GiB = $((%(dram)d * %(n)d)) B"
echo "在 meta 容器里核对 audit（dram_total）："
docker exec "$META_NAME" bash -lc 'tail -200 /var/log/memcache_hybrid/logs/mmc-meta-audit.log 2>/dev/null | grep -oE "dram_total[=: ]+[0-9]+" | tail -1' || true
echo "注意：mount 是首笔 put 惰性触发；health 正常但还没发过请求时 mount_req=0 属正常。"
""" % {"name": "steps/" + ctx["check_step"], "dir": ctx["pool_dir"], "short": ctx["short"],
       "mport": ctx["mport"], "cport": ctx["cport"], "n": n, "dram": DRAM_PER_SERVER,
       "dram_gib": DRAM_PER_SERVER // GIB}
    return s


def mk_memcache_config_step(ctx):
    s = step_header("任一能写共享目录的节点（或用 scp 分发）", "由模板生成 MemCache 配置（meta/local/local-standalone）")
    s += """# 用法: bash %(name)s <META_IP>
META_IP=${1:?用法: bash %(name)s <META_IP>}
: "${POOL_CFG_DIR:=%(dir)s}"
HERE=$(cd "$(dirname "$0")/.." && pwd)      # 配方目录（模板在 $HERE/pool/）
mkdir -p "$POOL_CFG_DIR"

sed -e "s/__META_IP__/$META_IP/g" -e "s/__META_PORT__/%(mport)d/g" \\
    -e "s/__CFG_PORT__/%(cport)d/g" -e "s/__METRICS_PORT__/%(metrics)d/g" \\
    -e "s/__WORLD_SIZE__/256/g" -e "s/__DRAM_PER_DIE__/%(dram_die)d/g" \\
    -e "s/__MMC_PROTO__/%(mmc_proto)s/g" \\
    "$HERE/pool/mmc-meta.conf.template"              > "$POOL_CFG_DIR/mmc-meta.conf"
sed -e "s/__META_IP__/$META_IP/g" -e "s/__META_PORT__/%(mport)d/g" \\
    -e "s/__CFG_PORT__/%(cport)d/g" -e "s/__WORLD_SIZE__/256/g" \\
    -e "s/__DRAM_PER_DIE__/%(dram_die)d/g" \\
    -e "s/__MMC_PROTO__/%(mmc_proto)s/g" \\
    "$HERE/pool/mmc-local.conf.template"             > "$POOL_CFG_DIR/mmc-local.conf"
sed -e "s/__META_IP__/$META_IP/g" -e "s/__META_PORT__/%(mport)d/g" \\
    -e "s/__CFG_PORT__/%(cport)d/g" -e "s/__WORLD_SIZE__/256/g" \\
    -e "s/__DRAM_PER_DIE__/${POOL_DRAM_GB:-%(dram_gib)d}/g" \\
    -e "s/__MMC_PROTO__/%(mmc_proto)s/g" \\
    "$HERE/pool/mmc-local-standalone.conf.template"  > "$POOL_CFG_DIR/mmc-local-standalone.conf"
cp -f "$HERE/pool/memcache_standalone.py" "$POOL_CFG_DIR/memcache_standalone.py"

echo "已生成:"
ls -l "$POOL_CFG_DIR"/mmc-*.conf "$POOL_CFG_DIR"/memcache_standalone.py
echo
echo "容量口径：standalone 每台 ${POOL_DRAM_GB:-%(dram_gib)d}GB（默认 %(dram_gib)dGB，可配）；共 %(n)d 台"
echo "下一步：起 steps/%(meta_step)s，再在每台起 steps/*_pool-standalone-*.sh"
""" % {"name": "steps/" + ctx["config_step"], "dir": ctx["pool_dir"], "mport": ctx["mport"],
       "cport": ctx["cport"], "metrics": ctx["metrics"], "dram_die": DRAM_PER_DIE_GB,
       "dram_gib": DRAM_PER_SERVER // GIB,
       "dies": DIES_PER_SERVER, "n": ctx["n_hosts"], "dram": DRAM_PER_SERVER,
       "meta_step": ctx["master_step"],
       # 协议按代次：A2 实测 `dram segment does not support sdma`，A3 超节点用 sdma，A5 用 urma
       "mmc_proto": GEN_CFG.get(CURRENT_GEN, {}).get("mmc_proto", "device_sdma")}
    return s


# ---------------------------------------------------------------- docs
README_TMPL = """# {title}

- 派生自：`{src_rel}`（**本目录只加 KV 池底座，vLLM 参数一字不改**）
- 池：**{pool_name}** · {tier}
- 容量：每台服务器 **DRAM 640 GiB + SSD {ssd_line}**（{n} 台 → 池合计 DRAM {total_dram} / SSD {total_ssd}）
- 约定：`{pool}` 后缀 = 池底座；基线原文档见 `README.base.md`、`recipe.md`（末尾追加了本目录的池增量说明）

> 本目录是**配置配方**，不是实测记录：池地址、共享目录、SSD 目录按本机实际情况 export；
> 未在本目录声明的 vLLM 参数与基线完全一致（用 `tools/check_recipe_delta.py` 校验）。
> {points_note}

## 1. 改了什么（只有 3 处）

| # | 位置 | 改动 |
|---|---|---|
| 1 | `--kv-transfer-config` | {kv_change} |
| 2 | 引擎 env | {env_change} |
| 3 | 池服务 / 配置 | {pool_change} |

其余（模型、TP/DP/PP/PCP、MTP、EPLB、graph、max-seqs、max-model-len、端口、router）**完全不动**。

{topology}

## 2. 本机参数（跑之前 export）

| 变量 | 说明 | 默认 |
|---|---|---|
| `POOL_CFG_DIR` | 池配置目录（**vLLM 容器必须挂载**） | `{pool_dir}` |
{extra_vars}
| `NIC_NAME` / 基线里的节点 IP 变量 | 见基线 README | {host_vars} |

池目录里先放：

```bash
# 1) 生成池配置（在任一能写共享目录的节点执行一次）
bash steps/{cfg_step} {cfg_arg}
# 2) 把 $POOL_CFG_DIR 同步/挂载到 {n} 台机器（容器内也要能看到）
```

## 3. 启动顺序（严格按编号）

{steps_table}

## 4. 验收

{tests}

## 5. 已知限制 / 坑

{limits}

## 6. 与基线的差异校验

```bash
cd "KV_NAVIGATOR V5.0/人工验收"
python tools/check_recipe_delta.py --base "../recipes/{src_rel}" --new "A3_recipes/{new_rel}"
```

期望：`flag-diffs=0`（`--kv-transfer-config` 的差异只来自 AscendStoreConnector / 结构包装）。

## 7. 文件清单

| 文件 | 说明 |
|---|---|
| `{engine_files}` | 基线引擎脚本（仅注入池 env + 池 connector） |
| `router.sh`（如有） | 基线 router + 首行 `source 00_env.sh`（节点 IP 接线，命令本体未改） |
| `steps/{cfg_step}` | 生成池配置 |
| `steps/*_pool-*.sh` | 起池 / 查池 |
| `pool/` | 池配置模板（{pool_files}） |
| `preset.json` | 基线机器可读全量（仅改 preset 名、KV connector、追加 `kv_offload`） |
| `preset.pool.json` | 池增量（容量/端口/角色），机器可读 |
| `recipe.md` | 站点原文档 + 末尾“KV 池底座”增量 |
| `README.base.md` | 基线 README 原样 |
"""


def build_docs(ctx):
    pool = ctx["pool"]
    if pool == "mooncake":
        tier = "三级缓存（HBM → DRAM 640 GiB/台 → SSD 800 GiB/台）"
        pool_name = "Mooncake standalone-store（1 master + 每台 1 holder）"
        ssd_line = "800 GiB"
        kv_change = ("PD 配方：把原有 P2P connector 包进 `MultiConnector` 并追加 "
                     "`AscendStoreConnector(backend=mooncake)`；PD-Mixed/单机：直接加 "
                     "`AscendStoreConnector(kv_both)`。P2P 传输链路不变")
        env_change = ("`MOONCAKE_CONFIG_PATH`、`MC_STORE_CLUSTER_ID`、"
                      "`ASCEND_ENABLE_USE_FABRIC_MEM=1`、`ASCEND_GLOBAL_RESOURCE_CONFIG`、"
                      "`MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=16GiB`、`PYTHONHASHSEED=0`")
        pool_change = ("`mooncake_master`（50099 / metrics 9003，`--enable_offload --offload_on_evict`，"
                       "`--promotion_on_hit=false`）+ 每台 `mooncake_client`（50052，640 GiB DRAM + 800 GiB 本地 SSD）")
        pool_files = "client_P/D/S.json.template"
        cfg_arg = "<MASTER_IP>"
        extra = ("| `POOL_CLUSTER_ID` | mooncake 池命名空间（P/D/holder 必须一致） | `%s` |" % ctx["cluster_id"]) \
            + "\n| `HCCL_SOCKET_IFNAME` / `HOLDER_DIR` | holder 的通信网卡 / 本地 SSD 目录（**不能是 NFS**） | `eth0` / `%s` |" % ctx["ssd_dir"]
        tests = """```bash
# 容量：DRAM = 台数 x 640 GiB，SSD = 台数 x 800 GiB
bash steps/%(check)s <MASTER_IP>
# 引擎起来后：
curl -sS --noproxy '*' http://<router_ip>:<router_port>/v1/models
# 命中：P 日志 grep 'kvpool hit tokens'；master metrics 看 mem_cache_nums_ 增长
```""" % {"check": ctx["check_step"]}
        limits = """- **promotion-on-hit（SSD→DRAM 回填）在 Ascend standalone 上有已知缺陷**：实测 `12,496/12,496` 失败、holder 报 `EE1018`。因此 master 固定 `--promotion_on_hit=false`；SSD 命中本身可用（约 1.4 s，DRAM 命中约 0.44 s）。要验证回填需单独开，并预期失败。
- **SSD 必须是本地盘，不能是 NFS**：holder 脚本会拒绝 `nfs/nfs4`。
- **holder 必须先于 vLLM 起**，且运行中不要重启 holder（重建会丢池内容）。
- **FabricMem 必开**（A3）：`ASCEND_ENABLE_USE_FABRIC_MEM=1` + `ASCEND_GLOBAL_RESOURCE_CONFIG`；不开时 put 会 `-800 TRANSFER_FAIL`。
- 池容量口径是 **GiB**：640 GiB = 687194767360 B，800 GiB = 858993459200 B。
- HA（etcd + 2 master）不在本配方范围；需要 HA 时把 master 步骤换成 etcd 选举版本，并去掉 `--offload_on_evict`（走 oplog/eager offload）。"""
        if ctx["is_memcache_base"]:
            limits += "\n- 本配方基线是 MemCache recipe：已**移除** memcache 专有的 `MMC_LOCAL_CONFIG_PATH`、`memcache_hybrid/lib` 与 mmc 配置校验步骤；池配置以 `pool/` + `steps/*_pool-*` 为准。"
    else:
        tier = "二级缓存（HBM → DRAM 640 GiB/台；SSD 800 GiB/台 本配方不启用）"
        pool_name = "MemCache standalone（MetaService + 每台 1 standalone LocalService）"
        ssd_line = "800 GiB（未启用）"
        kv_change = ("PD 配方：把原有 P2P connector 包进 `MultiConnector` 并追加 "
                     "`AscendStoreConnector(backend=memcache)`；PD-Mixed/单机：直接加 "
                     "`AscendStoreConnector(kv_both)`")
        env_change = "`MMC_LOCAL_CONFIG_PATH`（→ `mmc-local.conf`，客户端 dram=0）、`LD_LIBRARY_PATH`（memcache_hybrid/lib）、`PYTHONHASHSEED=0`"
        pool_change = ("`MetaService`（mmc-meta.conf）+ 每台 1 个 standalone LocalService"
                       "（`mmc-local-standalone.conf`，每 die 40GB × 16 die = 640 GiB/台；`storage.enabled=false`）")
        pool_files = "mmc-meta.conf.template、mmc-local.conf.template、mmc-local-standalone.conf.template、memcache_standalone.py"
        cfg_arg = "<META_IP>"
        extra = "| `MEMCACHE_INSTALL_PATH` | `pip show memcache_hybrid` 的 Location（容器内） | 必须 export |"
        tests = """```bash
bash steps/%(check)s        # 端口 + 期望容量
# 引擎起来后：/v1/models + 1+1=2；命中看 D 日志 'kvpool hit tokens' / audit 的 dram_total
```""" % {"check": ctx["check_step"]}
        limits = """- **分离部署（standalone）**：vLLM 的 `mmc-local.conf` 贡献 `dram.size=0GB`，DRAM 全部由 standalone 进程贡献；这样池在模型权重加载前就占住内存。
- **mount 是惰性的**：`health 200` 后 `mount_req=0` 属正常，必须先发一笔**写**（put/batch_alloc）再查 mount。
- **不要 SIGKILL vLLM**（HBM 不释放，驱动级泄露）。
- **SSD（L3）本配方关闭**（`storage.enabled=false`）：MemCache 的 SSD 走 UBSIO，需要独占块设备；本配方按“二级缓存”口径只做 DRAM 640 GiB/台。
- `world_size=256` 是全局 rank 空间，不是台数；池大小看 audit 的 `dram_total`（= 40 GB × 16 die × 台数）。
- `max.dram.size` 必须 ≥ 任一 LocalService 的 `dram.size`（本配方统一 1024GB）。"""
        if ctx["is_memcache_base"]:
            limits += "\n- 基线本身是 MemCache recipe：`steps/mmc_conf/` 下的基线配置与「查端点」步骤保留供对照，**生效配置以 `pool/` 为准**（容量改成 640 GiB/台）。"
        if ctx["is_memcache_base"]:
            extra += "\n| （基线是 memcache 配方） | 可直接 `export POOL_CFG_DIR=\"$MEMCACHE_CONFIG_DIR\"`（该目录已在基线容器内挂载） | — |"
    return dict(pool_name=pool_name, tier=tier, ssd_line=ssd_line, kv_change=kv_change,
                env_change=env_change, pool_change=pool_change, pool_files=pool_files,
                cfg_arg=cfg_arg, extra=extra, tests=tests, limits=limits)


# ---------------------------------------------------------------- preset
def patch_preset(path, new_name, backend, changed):
    if not os.path.exists(path):
        return False
    text = read(path)
    new_text = text
    # 1) kv json
    before = new_text
    spans = kv_spans(new_text)
    for a, b in reversed(spans):
        old = new_text[a:b]
        escaped = False
        try:
            obj = json.loads(old)
        except Exception:
            try:
                obj = json.loads(old.replace('\\"', '"'))
                escaped = True
            except Exception:
                continue
        obj = transform_kv(obj, "mixed", backend)
        new = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        if escaped:
            new = new.replace('"', '\\"')
        new_text = new_text[:a] + new + new_text[b:]
    # 2) preset names
    base_name = changed["base_recipe"]
    new_text = re.sub(r'("preset":\s*")' + re.escape(base_name) + r'(")', r"\g<1>" + new_name + r"\g<2>",
                      new_text)
    # 3) point-level kv_offload: memcache -> mooncake when baking the mooncake variant
    if backend == "mooncake":
        new_text = new_text.replace('"kv_offload": "ascend_store_memcache"',
                                    '"kv_offload": "ascend_store_mooncake"')
        new_text = new_text.replace('"kv_offload": "memcache"', '"kv_offload": "mooncake"')
    # 4) top-level kv_offload right after the first "preset" field
    head = "\n".join(new_text.splitlines()[:6])
    if '"kv_offload"' not in head:
        m = re.search(r'("preset":\s*"' + re.escape(new_name) + r'")', new_text)
        if m:
            end = m.end()
            comma = new_text[end:end + 1] == ","
            ins = '%s,\n  "kv_offload": "%s"' % (m.group(1), backend) if not comma \
                else '%s,\n  "kv_offload": "%s",' % (m.group(1), backend)
            new_text = new_text[:m.start()] + ins + new_text[end + (1 if comma else 0):]
    if new_text == text:
        return False
    json.loads(new_text)          # must stay valid
    write(path, new_text)
    return True


def write_preset_pool(ctx):
    d = {
        "recipe": ctx["new_rel"],
        "derived_from": ctx["src_rel"],
        "pool": ctx["pool"],
        "tier": "L2+L3 (HBM->DRAM->SSD)" if ctx["pool"] == "mooncake" else "L2 (HBM->DRAM)",
        "per_server": {
            "dram_bytes": DRAM_PER_SERVER,
            "dram_gib": DRAM_PER_SERVER // GIB,
            "ssd_bytes": SSD_PER_SERVER,
            "ssd_gib": SSD_PER_SERVER // GIB,
            "ssd_enabled": ctx["pool"] == "mooncake",
        },
        "servers": [h["label"] for h in ctx["hosts"]],
        "server_count": ctx["n_hosts"],
        "total": {"dram_bytes": DRAM_PER_SERVER * ctx["n_hosts"],
                  "ssd_bytes": SSD_PER_SERVER * ctx["n_hosts"] if ctx["pool"] == "mooncake" else 0},
        "where": {"master_or_meta": ctx["master_host_label"]},
        "steps": {"config": ctx["config_step"], "master_or_meta": ctx["master_step"],
                  "check": ctx["check_step"]},
    }
    if ctx["pool"] == "mooncake":
        d["ports"] = {"master": MASTER_PORT, "master_metrics": MASTER_METRICS,
                      "holder": HOLDER_PORT}
        d["client_config"] = json.loads(MOONCAKE_CLIENT.replace("__MASTER_IP__", "<MASTER_IP>"))
        d["master_flags"] = ["--enable_offload=true", "--offload_on_evict=true",
                             "--promotion_on_hit=false", "--default_kv_lease_ttl=5000"]
        d["holder"] = {"dram_bytes": DRAM_PER_SERVER, "ssd_bytes": SSD_PER_SERVER,
                       "ssd_dir": ctx["ssd_dir"], "enable_offload": True}
        d["connector"] = {
            "P": store_connector("kv_producer", "mooncake"),
            "D": store_connector("kv_consumer", "mooncake"),
            "mixed": store_connector("kv_both", "mooncake"),
        }
    else:
        d["ports"] = {"meta": ctx["mport"], "config_store": ctx["cport"],
                      "metrics": ctx["metrics"]}
        d["client_config"] = {"file": "mmc-local.conf", "dram_per_die": "0GB"}
        d["standalone"] = {"file": "mmc-local-standalone.conf",
                           "dram_per_die_gb": DRAM_PER_DIE_GB, "dies": DIES_PER_SERVER,
                           "per_server_bytes": DRAM_PER_SERVER,
                           "storage_enabled": False}
        d["connector"] = {
            "P": store_connector("kv_producer", "memcache"),
            "D": store_connector("kv_consumer", "memcache"),
            "mixed": store_connector("kv_both", "memcache"),
        }
    write(os.path.join(ctx["dst"], "preset.pool.json"),
          json.dumps(d, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- main
def step_index(d):
    mx = 0
    sd = os.path.join(d, "steps")
    if os.path.isdir(sd):
        for f in os.listdir(sd):
            m = re.match(r"(\d+)_", f)
            if m:
                mx = max(mx, int(m.group(1)))
    return mx


def existing_mmc_ports(d):
    for root, _, files in os.walk(os.path.join(d, "steps")):
        for f in files:
            if "meta" in f and f.endswith(".conf"):
                txt = read(os.path.join(root, f))
                m = re.search(r"meta_service_url\s*=\s*tcp://[^:]+:(\d+)", txt)
                c = re.search(r"config_store_url\s*=\s*tcp://[^:]+:(\d+)", txt)
                s = re.search(r"metrics_url\s*=\s*http://[^:]+:(\d+)", txt)
                if m and c:
                    return int(m.group(1)), int(c.group(1)), int(s.group(1)) if s else None
    return None


def engine_meta(d):
    img, model, served = OP_IMAGE, "", ""
    for f in sorted(os.listdir(d)):
        if not f.endswith(".sh"):
            continue
        t = read(os.path.join(d, f))
        m = re.search(r"(quay\.io/ascend/[^\s\\]+)", t)
        if m:
            img = m.group(1)
        if "vllm serve" in t:
            mm = re.search(r"vllm serve\s+([^\s\\]+)", t)
            if mm:
                model = mm.group(1)
                if model.startswith("$"):
                    # 带池基线常用 `vllm serve "${MODEL_PATH}"`：这里拿到的是变量名，
                    # 不能当模型身份（否则 00_env.sh 会写出 MODEL_PATH 自引用），
                    # 留给 generate() 用 preset 的 checkpoint_url 兜底。
                    model = ""
            sm = re.search(r"--served-model-name\s+([^\s\\]+)", t)
            if sm:
                served = sm.group(1)
            break
    return img, model, served


MEMCACHE_STEP_RE = re.compile(r"pool-config-mmc|check-existing-pool-endpoints")


def copy_base(src, dst, pool, skip_mmc):
    """Copy the recipe tree. Memcache-only steps are not inherited when the base is a memcache recipe."""
    for root, dirs, files in os.walk(src):
        r = os.path.relpath(root, src)
        out_dir = dst if r == "." else os.path.join(dst, r)
        if skip_mmc and r.replace("\\", "/").endswith("mmc_conf"):
            continue
        os.makedirs(out_dir, exist_ok=True)
        for f in files:
            if skip_mmc and MEMCACHE_STEP_RE.search(f):
                continue
            shutil.copy2(os.path.join(root, f), os.path.join(out_dir, f))
    if skip_mmc:
        for root, dirs, files in os.walk(dst, topdown=False):
            if not os.listdir(root) and root != dst:
                os.rmdir(root)


def cand_name(recipe, pool):
    """候选名：基准已带池（memcache/mooncake）时用 __ci_<pool>，避免 memcache_dram_memcache。"""
    if "memcache" in recipe or "mooncake" in recipe:
        return "%s__ci_%s" % (recipe, pool)
    return "%s_%s" % (recipe, pool)


def generate(model, recipe, pool, verify_only=False):
    src = src_of(model, recipe)
    name = cand_name(recipe, pool)
    dst = os.path.join(DST, model, name)
    hosts = discover(model, recipe)
    if not hosts:
        print("  !! no engine scripts, skip")
        return None

    pre = read_preset(src) or {}
    is_memcache_base = False
    for root, _, files in os.walk(src):
        for f in files:
            if f.endswith(".sh"):
                for obj in kv_objects(read(os.path.join(root, f))):
                    if obj.get("kv_connector") == "MultiConnector":
                        for c in (obj.get("kv_connector_extra_config") or {}).get("connectors", []):
                            if c.get("kv_connector") == "AscendStoreConnector" and \
                                    (c.get("kv_connector_extra_config") or {}).get("backend") == "memcache":
                                is_memcache_base = True
    if os.path.isdir(dst):
        import time
        for attempt in range(5):
            try:
                shutil.rmtree(dst)
                break
            except PermissionError:
                time.sleep(0.5)
        else:
            shutil.rmtree(dst, ignore_errors=True)
    copy_base(src, dst, pool, is_memcache_base)

    img, model_id, served = engine_meta(src)
    short = name.replace("_", "-").lower()[:40]
    idx = step_index(dst)          # 继承下来的步骤之后接编号
    labels = [h["label"] for h in hosts]
    n = len(hosts)
    master_host = hosts[0]

    ctx = {
        "src_rel": "%s/%s" % (model, recipe),
        "new_rel": "%s/%s" % (model, name),
        "dst": dst, "pool": pool, "short": short, "image": img,
        "hosts": hosts, "hosts_labels": labels, "n_hosts": n,
        "master_host_label": master_host["label"],
        "pool_dir": "/mnt/share_space/kvpool/%s" % name,
        "ssd_dir": "/data3/kvpool/%s/holder" % name,
        "cluster_id": name,
        "pool_title": "Mooncake standalone" if pool == "mooncake" else "MemCache standalone",
        "config_step": "%02d_pool-config.sh" % (idx + 1),
        "master_step": "%02d_pool-master-on-%s.sh" % (idx + 2, master_host["label"]) if pool == "mooncake"
        else "%02d_pool-meta-on-%s.sh" % (idx + 2, master_host["label"]),
        "check_step": "%02d_pool-check.sh" % (idx + 2 + n + 1),
        "base_recipe": recipe,
        "is_memcache_base": is_memcache_base,
    }
    model_short = (model_id or "").split("/")[-1]
    if not model_short:
        # 引擎脚本只写 "${MODEL_PATH}"（带池基线）：模型目录名取 preset 的 checkpoint_url
        for pt in (pre.get("points") or {}).values():
            ck = (pt.get("checkpoint_url") or "").rstrip("/")
            if ck:
                model_short = ck.split("/")[-1]
                break
    model_short = model_short or "model"
    ctx["model_short"] = model_short
    ctx["model_path"] = "/mnt/weight2/%s" % model_short
    if pool == "mooncake":
        # FabricMem 只在 A3/A5 默认开；A2(910B4) 实测 holder 报 "Failed to install Ascend transport"
        ctx["fabric"] = CURRENT_GEN in ("A3", "A5")

    # memcache meta endpoints
    if pool == "memcache":
        mm = existing_mmc_ports(src)
        if mm:
            ctx["mport"], ctx["cport"] = mm[0], mm[1]
            ctx["metrics"] = mm[2] or 8099
        else:
            used = engine_ports(src, hosts)
            if not any("--port" in read(os.path.join(src, f)) for f in os.listdir(src) if f.endswith(".sh")):
                used.add(8000)          # vLLM 未写 --port 时默认 8000
            ctx["mport"], ctx["cport"] = 5000, 6000
            cand = [p for p in (8000, 8008, 8097, 8098, 8099, 8997) if p not in used]
            ctx["metrics"] = cand[0]

    # ---- patch engine scripts
    all_changed = []
    declared_removals = []
    for h in hosts:
        p = os.path.join(dst, h["file"])
        base_text = read(os.path.join(src, h["file"]))
        text = base_text
        changed = {"inserted": [], "removed": []}
        launcher = text.count("vllm serve") > 1
        ctx_local = dict(ctx)
        ctx_local["launcher"] = launcher
        ctx_local["style"] = "docker" if "docker run" in text else "native"
        if pool == "mooncake" and is_memcache_base:
            text = strip_memcache_parts(text, changed)
        if kv_spans(text):
            text = replace_kv(text, h["role"], pool, changed)
        else:
            text = insert_kv_flag(text, h["role"], pool)
        text = insert_env(text, h["role"], pool, ctx_local, changed)
        text = offline_model(text, changed)
        text = drop_version_envs(text, ctx["image"], declared_removals)
        text = source_env(text, "00_env.sh")
        text = add_launch_form(text, ctx, h["label"].lower(), is_step=False)
        write(p, text)
        all_changed.append((h["file"], base_text, text, changed, ctx_local))

    # ---- pool configs
    pdir = os.path.join(dst, "pool")
    os.makedirs(pdir, exist_ok=True)
    if pool == "mooncake":
        for role in ("P", "D", "S"):
            write(os.path.join(pdir, "client_%s.json.template" % role), MOONCAKE_CLIENT)
    else:
        write(os.path.join(pdir, "mmc-meta.conf.template"), MMC_META)
        _proto = GEN_CFG.get(CURRENT_GEN, {}).get("mmc_proto", "device_sdma")
        write(os.path.join(pdir, "mmc-local.conf.template"), MMC_LOCAL.replace("__MMC_PROTO__", _proto))
        write(os.path.join(pdir, "mmc-local-standalone.conf.template"),
              MMC_STANDALONE.replace("__MMC_PROTO__", _proto))
        write(os.path.join(pdir, "memcache_standalone.py"), MEMCACHE_STANDALONE_PY)

    # ---- steps
    sdir = os.path.join(dst, "steps")
    os.makedirs(sdir, exist_ok=True)
    if pool == "mooncake":
        write(os.path.join(sdir, ctx["config_step"]),
              mk_client_config_step(ctx).replace("<MASTER_IP>", "<MASTER_IP>"))
        write(os.path.join(sdir, ctx["master_step"]), mk_mooncake_master_step(ctx))
        k = idx + 3
        for h in hosts:
            h["step"] = "%02d_pool-holder-on-%s.sh" % (k, h["label"])
            write(os.path.join(sdir, h["step"]), mk_mooncake_holder_step(ctx, h))
            k += 1
        write(os.path.join(sdir, ctx["check_step"]), mk_mooncake_check_step(ctx))
    else:
        write(os.path.join(sdir, ctx["config_step"]), mk_memcache_config_step(ctx))
        write(os.path.join(sdir, ctx["master_step"]), mk_memcache_meta_step(ctx))
        k = idx + 3
        for h in hosts:
            h["step"] = "%02d_pool-standalone-on-%s.sh" % (k, h["label"])
            write(os.path.join(sdir, h["step"]), mk_memcache_standalone_step(ctx, h))
            k += 1
        write(os.path.join(sdir, ctx["check_step"]), mk_memcache_check_step(ctx))

    # ---- 启动形态统一：00_env.sh + 步骤脚本（只新增，不改基线参数）
    write_env_file(ctx)
    # router 必须 source 00_env.sh：基线 router 用 $PREFILL_NODE_1/$DECODE_NODE_1，
    # 不接线时变量为空，代理会起在空 host 上（2 机 PD 必然 500）。
    rp = os.path.join(dst, "router.sh")
    if os.path.isfile(rp) and "label-20270103" not in COMPAT:
        write(rp, source_env(read(rp), "00_env.sh"))
    patch_step_file(os.path.join(sdir, ctx["config_step"]), ctx, "cfg")
    patch_step_file(os.path.join(sdir, ctx["master_step"]), ctx, "m0")
    for i, h in enumerate(hosts):
        patch_step_file(os.path.join(sdir, h["step"]), ctx, "h%d" % i)
    patch_step_file(os.path.join(sdir, ctx["check_step"]), ctx, "chk")

    # ---- docs（基线 README/recipe 原样保留，池说明单独成文件）
    doc = build_docs(ctx)

    steps_rows = ["| # | 步骤 | 在哪执行 | 做什么 |", "|---|---|---|---|",
                  "| 1 | `steps/%s %s` | 任一节点 | 生成池配置 |" % (ctx["config_step"], doc["cfg_arg"])]
    if pool == "mooncake":
        steps_rows.append("| 2 | `steps/%s` | %s 宿主机 | 起 mooncake master |" %
                          (ctx["master_step"], master_host["label"]))
        r = 3
        for h in hosts:
            steps_rows.append("| %d | `steps/%s <本节点IP> <MASTER_IP>` | %s 宿主机 | 起 holder（640 GiB + 800 GiB） |" %
                              (r, h["step"], h["label"]))
            r += 1
        steps_rows.append("| %d | `steps/%s <MASTER_IP>` | 任一节点 | 等容量（POOL_READY） |" % (r, ctx["check_step"]))
        r += 1
        steps_rows.append("| %d | 基线引擎脚本（+ router，如有） | 各节点 | 起 vLLM / router（顺序同基线） |" % r)
        topo = "## 拓扑与池位置\n\n| 角色 | 节点脚本 | 池内角色 |\n|---|---|---|\n" + "\n".join(
            "| %s | `%s` | %s |" % (h["label"], h["file"], "holder + vLLM" if h["label"] != master_host["label"]
                                    else "master + holder + vLLM") for h in hosts)
        topo += "\n\n池容量（%d 台全部挂上）：DRAM %d B（%.2f TiB）、SSD %d B（%.2f TiB）。\n" % (
            n, DRAM_PER_SERVER * n, DRAM_PER_SERVER * n / 1024 ** 4,
            SSD_PER_SERVER * n, SSD_PER_SERVER * n / 1024 ** 4)
    else:
        steps_rows.append("| 2 | `steps/%s` | %s 宿主机 | 起 MetaService |" %
                          (ctx["master_step"], master_host["label"]))
        r = 3
        for h in hosts:
            steps_rows.append("| %d | `steps/%s` | %s 宿主机 | 起 standalone LocalService（640 GiB/台） |" %
                              (r, h["step"], h["label"]))
            r += 1
        steps_rows.append("| %d | `steps/%s` | meta 节点 | 端口 + 容量核对 |" % (r, ctx["check_step"]))
        r += 1
        steps_rows.append("| %d | 基线引擎脚本（+ router，如有） | 各节点 | 起 vLLM / router（顺序同基线） |" % r)
        topo = "## 拓扑与池位置\n\n| 角色 | 节点脚本 | 池内角色 |\n|---|---|---|\n" + "\n".join(
            "| %s | `%s` | standalone LocalService + vLLM |" % (h["label"], h["file"]) for h in hosts)
        topo += "\n\n池容量（%d 台全部挂上）：DRAM %d B（%.2f TiB）；SSD 未启用。\n" % (
            n, DRAM_PER_SERVER * n, DRAM_PER_SERVER * n / 1024 ** 4)

    hostvars = ", ".join(sorted(set(re.findall(
        r"\$\{?(HOST_[A-Z0-9_]+|PREFILL_NODE_\d|DECODE_NODE_\d|NODE_IP|LOCAL_SERVICE_IP)\}?",
        read(os.path.join(dst, hosts[0]["file"]))))))
    readme = README_TMPL.format(
        title="%s — %s + %s KV 池" % (recipe, model, "Mooncake standalone" if pool == "mooncake" else "MemCache standalone"),
        src_rel=ctx["src_rel"], new_rel=ctx["new_rel"], pool=pool, pool_dir=ctx["pool_dir"],
        n=n, total_dram=DRAM_PER_SERVER * n, total_ssd=SSD_PER_SERVER * n if pool == "mooncake" else "未启用",
        topology=topo, pool_files=doc["pool_files"], cfg_step=ctx["config_step"],
        cfg_arg=doc["cfg_arg"], steps_table="\n".join(steps_rows), tests=doc["tests"],
        limits=doc["limits"], engine_files="、" .join(h["file"] for h in hosts),
        extra_vars=doc["extra"], host_vars=hostvars or "见基线",
        points_note=("`points/` 子目录原样继承（备用 point **未池化**，需要时按本目录同一方法自行加池）。"
                     if os.path.isdir(os.path.join(dst, "points")) else "本配方无 `points/` 备用 point。"),
        **{k: doc[k] for k in ("pool_name", "tier", "ssd_line", "kv_change", "env_change", "pool_change")})
    if "label-20270103" in COMPAT:
        readme = readme.replace(
            "基线 router + 首行 `source 00_env.sh`（节点 IP 接线，命令本体未改）",
            "基线 router，未改动")
    write(os.path.join(dst, "README.pool.md"), readme)

    # ---- preset
    patch_preset(os.path.join(dst, "preset.json"), name, pool,
                 {"base_recipe": recipe})
    write_preset_pool(ctx)

    # ---- 声明本目录相对基线的全部增量（供 diff_chain 对拍）
    write(os.path.join(dst, "_delta.json"), json.dumps({
        "derived_from": ctx["src_rel"],
        "pool": pool,
        "generator": "tools/gen_a3_recipes.py",
        "launch_form": ["00_env.sh", "-d", "--name", "--label", "-v /mnt/share_space",
                        "--log-opt", "--ulimit memlock=-1", "HCCL env",
                        "VLLM_USE_MODELSCOPE=False", "MODEL_PATH"],
        "removed_env": declared_removals,
    }, indent=2, ensure_ascii=False) + "\n")

    return dict(ctx=ctx, changed=all_changed, base=src, dst=dst)


def _norm(line):
    line = re.sub(r"\s+", " ", line).strip()
    while line.endswith("\\"):
        line = line[:-1].strip()
    return line


def verify(res):
    """Every added line must be ours; every removed line must be a memcache-only line."""
    ok = True
    for fname, base_text, new_text, changed, c in res["changed"]:
        b = normalize_kv(base_text).splitlines()
        n = normalize_kv(new_text).splitlines()
        inserted = {_norm(x) for x in changed["inserted"]}
        inserted.add("--kv-transfer-config '<KV>'")
        removed = {_norm(x) for x in changed["removed"]}
        import difflib
        for line in difflib.unified_diff(b, n, lineterm="", n=0):
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith("+"):
                body = _norm(line[1:])
                allowed = (body in inserted or body in removed
                           or body.startswith('source "$(dirname "$0")/00_env.sh"')
                           or body.startswith('source "$(dirname "$0")/../00_env.sh"')
                           or body.startswith("source <(sed 's/\\r$//'")
                           or body.startswith('vllm serve "${MODEL_PATH}"')
                           or body.startswith('exec vllm serve "${MODEL_PATH}"')
                           or re.search(r'(^|\s)vllm serve "\$\{MODEL_PATH\}"', body)
                           or (body.startswith("quay.io/ascend/") and "${MODEL_PATH}" in body)
                           or (body.startswith("docker run") and "--label case=" in body))
                if not allowed:
                    print("  !! %s: unexpected added line: %r" % (fname, body))
                    ok = False
            elif line.startswith("-"):
                body = _norm(line[1:])
                allowed = (body in removed
                           or body.startswith("vllm serve ")
                           or body.startswith("exec vllm serve ")
                           or re.search(r'(^|\s)vllm serve ', body)
                           or body.startswith("docker run")
                           or body.startswith("quay.io/ascend/")
                           or re.match(r"-e\s+VLLM_KV_CACHE_LAYOUT=HND", body))
                if not allowed:
                    print("  !! %s: unexpected removed line: %r" % (fname, body))
                    ok = False
    return ok


INDEX_HEAD = """# A3 recipes × KV 池（mooncake standalone / memcache standalone）

> 由仓库 `recipes/A3` 的官方配方派生：**vLLM 普通参数一字不改**，只加 KV 池底座与启动形态。
> 生成器：`02_工具/gen_a3_recipes.py`（可重跑，确定性）；对拍：`02_工具/diff_chain.py`（FAIL=0 才算通过）。
> 三层基准链：`recipes/A3`（唯一格式基准）→ `A3_recipes`（候选）→ `A3_recipes_accept`（字节拷贝 + 验证记录）。

## 口径（统一）

| 项 | 值 |
|---|---|
| 每台服务器 DRAM（池） | **640 GiB** = 687194767360 B |
| 每台服务器 SSD（池） | **800 GiB** = 858993459200 B |
| `_mooncake` | **三级缓存**：HBM → DRAM 640 GiB/台 → SSD 800 GiB/台；mooncake standalone（1 master 50099 / metrics 9003 + 每台 1 holder 50052） |
| `_memcache` | **二级缓存**：HBM → DRAM 640 GiB/台（SSD 不启用）；MemCache standalone（MetaService + 每台 1 standalone LocalService，40 GB/die × 16 die） |
| 不动的部分 | 模型、TP/DP/PP/PCP、MTP、EPLB、graph、max-seqs、max-model-len、端口、router |

## 每个目录改了什么（只有 4 类，全部可声明）

1. `--kv-transfer-config`：加 `AscendStoreConnector(backend=mooncake|memcache)`（PD 配方包进 `MultiConnector`，保留原 P2P connector；PD-Mixed/单机用 `kv_both`）。
2. 池 env + 离线：mooncake → `MOONCAKE_CONFIG_PATH` / `MC_STORE_CLUSTER_ID` / FabricMem；memcache → `MMC_LOCAL_CONFIG_PATH` / `LD_LIBRARY_PATH`；统一追加 `VLLM_USE_MODELSCOPE=False`（基线原行保留）。
3. 池服务：`pool/`（客户端/服务端配置模板）+ `steps/*_pool-*.sh`（生成配置、起池、查池）。
4. 启动形态：`00_env.sh`（唯一机器相关文件，只改 `NODE_IPS` / `IFACE_NAME`）+ `-d/--name/--label/挂载/--log-opt/--ulimit memlock/HCCL env`。

> `points/` 子目录原样继承（备用 point 未池化）；基线 `README.md` / `recipe.md` **原样保留**，池说明单独在 `README.pool.md`；`_delta.json` 声明本目录相对基线的全部增量。

## 清单

| 模型 | 基线 recipe | 台数 | `_mooncake`（三级） | `_memcache`（二级） |
|---|---|---|---|---|
"""


def write_index(rows, gen="A3"):
    head = INDEX_HEAD.replace("A3", gen)
    head = head.replace("640 GiB", "%d GiB" % (DRAM_PER_SERVER // GIB))
    head = head.replace("800 GiB", "%d GiB" % (SSD_PER_SERVER // GIB))
    head = head.replace("687194767360", str(DRAM_PER_SERVER))
    head = head.replace("858993459200", str(SSD_PER_SERVER))
    head = head.replace("40 GB/die × 16 die", "40 GB/die × %d die" % DIES_PER_SERVER)
    lines = [head.rstrip("\n")]
    for model, recipe, n, md, mc in sorted(rows):
        lines.append("| %s | `%s` | %d | %s | %s |" % (
            model, recipe, n,
            "`%s`" % md if md else "—",
            "`%s`" % mc if mc else "—"))
    lines.append("")
    lines.append("## 跑之前（每个配方都一样）")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1) 池配置（在任一能写共享目录的节点执行一次）")
    lines.append("bash steps/<NN>_pool-config.sh <MASTER_IP 或 META_IP>")
    lines.append("# 2) 起池：mooncake = master 1 台 + 每台 holder；memcache = meta 1 台 + 每台 standalone")
    lines.append("# 3) 查池：bash steps/<NN>_pool-check.sh <MASTER_IP>   # 期望 DRAM = 台数 x %d GiB" % (DRAM_PER_SERVER // GIB))
    lines.append("# 4) 起 vLLM / router：顺序与基线一致（池先起，引擎后起）")
    lines.append("```")
    lines.append("")
    lines.append("每个目录的 `README.md` 有该配方的节点/端口/启动顺序/验收/已知限制。")
    write(os.path.join(DST, "README.md"), "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="substring filter on model/recipe")
    ap.add_argument("--pool", default="both", choices=["mooncake", "memcache", "both"])
    ap.add_argument("--gen", default="A3", choices=["A2", "A3", "A5", "all"])
    ap.add_argument("--skip-existing", action="store_true",
                    help="目标候选已存在则跳过（只补缺失，不动已验收用例）")
    ap.add_argument("--compat", default="",
                    help="兼容标签版本（逗号分隔），如 label-20270103：关掉标签之后新增的改进")
    a = ap.parse_args()
    global COMPAT
    COMPAT = set(x.strip() for x in a.compat.split(",") if x.strip())

    pools = ["mooncake", "memcache"] if a.pool == "both" else [a.pool]
    gens = ["A2", "A3", "A5"] if a.gen == "all" else [a.gen]
    all_fails = []
    for gen in gens:
        global SRC_A3, DST, DRAM_PER_SERVER, SSD_PER_SERVER, DRAM_PER_DIE_GB, DIES_PER_SERVER, CURRENT_GEN
        CURRENT_GEN = gen
        cfg = GEN_CFG[gen]
        DRAM_PER_SERVER = cfg["dram_gib"] * GIB
        SSD_PER_SERVER = cfg["ssd_gib"] * GIB
        DRAM_PER_DIE_GB = cfg["die_gb"]
        DIES_PER_SERVER = cfg["dies"]
        gen_dir = os.path.join(SRC, gen)
        gen_mode = os.path.isdir(gen_dir)
        SRC_A3 = gen_dir if gen_mode else SRC
        DST = os.path.join(DST_ROOT, gen + "_recipes")
        recipes = []
        for model in sorted(os.listdir(SRC_A3)):
            md = os.path.join(SRC_A3, model)
            if not os.path.isdir(md):
                continue
            for r in sorted(os.listdir(md)):
                rd = os.path.join(md, r)
                if not os.path.isdir(rd):
                    continue
                pre = read_preset(rd) or {}
                hw = str(pre.get("hardware") or "")
                # 代次目录已分类：全部纳入；旧扁平布局仍按 A3 过滤
                if gen_mode or r.startswith(("ascend_a3", "a3_", "ascend_910c")) or hw == "ascend_910c":
                    recipes.append((model, r))
        # point 副本只有 preset.json：先渲染引擎脚本，再走同一套加池流程
        SRC_POINT.clear()
        for model, recipe in recipes:
            rd = os.path.join(SRC_A3, model, recipe)
            if not any(f.endswith(".sh") and ENGINE_RE.match(f) for f in os.listdir(rd)):
                tmp = render_point_scripts(model, recipe)
                if tmp:
                    SRC_POINT[(model, recipe)] = tmp
        fails = []
        rows = {}
        for model, recipe in recipes:
            if a.only and a.only not in "%s/%s" % (model, recipe):
                continue
            for pool in pools:
                if a.skip_existing and os.path.isfile(
                        os.path.join(DST, model, cand_name(recipe, pool), "preset.pool.json")):
                    print("== [%s] %s/%s (skip: exists)" % (gen, model, cand_name(recipe, pool)))
                    continue
                print("== [%s] %s/%s" % (gen, model, cand_name(recipe, pool)))
                try:
                    res = generate(model, recipe, pool)
                except Exception as e:
                    print("  !! skip:", e)
                    fails.append("%s/%s_%s: %s" % (gen, model, recipe, pool, e))
                    continue
                if not res:
                    continue
                if not verify(res):
                    fails.append("%s/%s/%s_%s" % (gen, model, recipe, pool))
                row = rows.setdefault((model, recipe), [0, None, None])
                row[0] = res["ctx"]["n_hosts"]
                row[1 if pool == "mooncake" else 2] = cand_name(recipe, pool)
        if not a.only and a.pool == "both":
            write_index([(m, r, v[0], v[1], v[2]) for (m, r), v in rows.items()], gen)
        print("FAILS[%s]:" % gen, fails if fails else "none")
        all_fails += fails
    print("\nFAILS:", all_fails if all_fails else "none")
    return 1 if all_fails else 0


if __name__ == "__main__":
    sys.exit(main())
