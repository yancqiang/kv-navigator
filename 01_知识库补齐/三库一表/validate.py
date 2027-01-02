# -*- coding: utf-8 -*-
"""Validator for the 三库一表 YAML data.

Loads every data file, checks schema / required fields / enums / counts /
cross-references / encoding, prints a summary and either DATA_OK or the list
of errors. Exit code 0 when everything passes, 1 otherwise.

Usage (from any directory):  python validate.py
Requires PyYAML. Written for Python 3.8+.
"""
import io
import os
import sys

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.stderr.write('PyYAML is required: pip install pyyaml\n')
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))

FILES = [
    'rules/params.yaml', 'rules/formulas.yaml', 'rules/constraints.yaml',
    'rules/playbook.yaml', 'rules/gates.yaml',
    'kb/scenes.yaml', 'kb/hardware.yaml', 'kb/recipe_var_map.yaml', 'kb/docs_coverage.yaml',
]
SCHEMA = {'rules': 'rules/1.0', 'kb': 'kb/1.0'}

FAMILIES = ['甲容量', '乙精度', '丙分页复用', '丁卸载分层', '戊并行拓扑', '己调度投机', '庚底座传输']
KINDS = ['cli', 'env', 'config_key', 'master_flag']
SIDES = ['引擎', 'Mooncake', '连接器', 'Memcache', '推导', 'Recipe']
RESTARTS = ['热更', '引擎', '底座', '改部署']
CONSTRAINT_KINDS = ['equality', 'mutual_exclusion', 'requires', 'alignment', 'forbidden']
LEVELS = ['BLOCK', 'RISK']
GATE_STATUS = ['not_found_in_sources', 'found_in_workspace_rule_base_outside_task_inputs']

# 指导书附录A 的编号全集：族-序
EXPECTED_PARAM_IDS = (
    ['甲-%d' % i for i in range(1, 9)] + ['乙-%d' % i for i in range(1, 6)]
    + ['丙-%d' % i for i in range(1, 8)] + ['丁-%d' % i for i in range(1, 13)]
    + ['戊-%d' % i for i in range(1, 9)] + ['己-%d' % i for i in range(1, 8)]
    + ['庚-%d' % i for i in range(1, 33)])
EXPECTED_SCENE_IDS = ['coding', 'agent', 'chat', 'rag']
WORKLOAD_KEYS = ['input_len_p90', 'input_len_max', 'output_len_p90', 'output_len_max',
                 'concurrency_normal', 'concurrency_peak']
HARDWARE_KEYS = ['physical_cards_per_node', 'logical_npus_per_node', 'default_host_mem_gb',
                 'hbm_gb_per_card']

errors = []


def err(msg):
    errors.append(msg)


def check(cond, msg):
    if not cond:
        err(msg)


def need(obj, key, where, allow_null=False):
    check(isinstance(obj, dict), '%s: not a mapping' % where)
    if not isinstance(obj, dict):
        return None
    check(key in obj, '%s: missing field "%s"' % (where, key))
    val = obj.get(key)
    if not allow_null:
        check(val is not None, '%s: field "%s" is null' % (where, key))
    return val


def choice(obj, key, allowed, where, allow_null=False):
    val = need(obj, key, where, allow_null=allow_null)
    if val is None and allow_null:
        return val
    check(val in allowed, '%s: field "%s" = %r, expected one of %s' % (where, key, val, allowed))
    return val


def load(rel):
    path = os.path.join(HERE, rel.replace('/', os.sep))
    check(os.path.isfile(path), 'missing file: %s' % rel)
    if not os.path.isfile(path):
        return None
    raw = open(path, 'rb').read()
    check(not raw.startswith(b'\xef\xbb\xbf'), '%s: has a UTF-8 BOM' % rel)
    check(b'\r' not in raw, '%s: contains CR (must be LF only)' % rel)
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        err('%s: not valid UTF-8 (%s)' % (rel, exc))
        return None
    try:
        return yaml.safe_load(io.StringIO(text))
    except yaml.YAMLError as exc:
        err('%s: YAML parse error: %s' % (rel, exc))
        return None


def check_schema(data, group, rel):
    need(data, 'schema', rel)
    check(isinstance(data, dict) and data.get('schema') == SCHEMA[group],
          '%s: schema = %r, expected %r' % (rel, data.get('schema') if isinstance(data, dict) else None,
                                            SCHEMA[group]))


# ------------------------------------------------------------------ rules/params
def check_params(data, rel):
    check_schema(data, 'rules', rel)
    params = need(data, 'params', rel)
    if not isinstance(params, list):
        return set()
    check(len(params) >= 79, '%s: %d params, expected >= 79' % (rel, len(params)))
    ids = [p.get('id') if isinstance(p, dict) else None for p in params]
    check(len(set(ids)) == len(ids), '%s: duplicate param ids' % rel)
    check(sorted(i for i in ids if i) == sorted(EXPECTED_PARAM_IDS),
          '%s: param ids differ from the 79 numbers of 附录A' % rel)
    counts = {}
    for p in params:
        where = '%s[%s]' % (rel, p.get('id') if isinstance(p, dict) else '?')
        pid = need(p, 'id', where)
        fam = choice(p, 'family', FAMILIES, where)
        need(p, 'name', where)
        choice(p, 'kind', KINDS, where, allow_null=True)
        side = choice(p, 'side', SIDES, where)
        check('default' in p, '%s: missing field "default"' % where)
        check('applies' in p, '%s: missing field "applies"' % where)
        choice(p, 'restart', RESTARTS, where, allow_null=True)
        need(p, 'doc', where)
        need(p, 'section', where)
        if pid and fam:
            counts[fam] = counts.get(fam, 0) + 1
            check(fam.startswith(pid.split('-')[0]), '%s: family "%s" does not match id' % (where, fam))
        # 推导量与 Recipe 字段不是命令行开关
        if side in ('推导', 'Recipe'):
            check(p.get('kind') is None, '%s: side %s must not carry a kind' % (where, side))
        else:
            check(p.get('kind') in KINDS, '%s: side %s needs a kind' % (where, side))
    fc = data.get('family_counts') if isinstance(data, dict) else None
    if isinstance(fc, dict):
        check(fc == counts, '%s: family_counts %r != actual %r' % (rel, fc, counts))
    return set(ids)


# ------------------------------------------------------------------ cross refs
def check_refs(items, param_ids, rel, label):
    for it in items:
        where = '%s %s %s' % (rel, label, it.get('id') if isinstance(it, dict) else '?')
        for ref in it.get('param_ids') or []:
            check(ref in param_ids, '%s: unknown param id "%s"' % (where, ref))


def check_formulas(data, rel, param_ids):
    check_schema(data, 'rules', rel)
    forms = need(data, 'formulas', rel)
    if not isinstance(forms, list):
        return
    check(len(forms) >= 3, '%s: %d formulas, expected >= 3 (the three formulas of §3.1)' % (rel, len(forms)))
    ids = [f.get('id') for f in forms if isinstance(f, dict)]
    check(len(set(ids)) == len(ids), '%s: duplicate formula ids' % rel)
    for f in forms:
        where = '%s[%s]' % (rel, f.get('id') if isinstance(f, dict) else '?')
        need(f, 'id', where)
        expr = need(f, 'expr', where)
        check(isinstance(expr, str) and expr.strip() != '', '%s: expr is empty' % where)
        inputs = need(f, 'inputs', where)
        check(isinstance(inputs, list), '%s: inputs must be a list' % where)
        check('unit' in f, '%s: missing field "unit"' % where)
        check('note' in f, '%s: missing field "note"' % where)
        need(f, 'doc', where)
        need(f, 'section', where)
    check_refs(forms, param_ids, rel, 'formula')


def check_constraints(data, rel, param_ids):
    check_schema(data, 'rules', rel)
    cons = need(data, 'constraints', rel)
    if not isinstance(cons, list):
        return
    check(len(cons) >= 11, '%s: %d constraints, expected >= 11 (表6.1)' % (rel, len(cons)))
    ids = [c.get('id') for c in cons if isinstance(c, dict)]
    check(len(set(ids)) == len(ids), '%s: duplicate constraint ids' % rel)
    for c in cons:
        where = '%s[%s]' % (rel, c.get('id') if isinstance(c, dict) else '?')
        need(c, 'id', where)
        choice(c, 'kind', CONSTRAINT_KINDS, where)
        check('expr' in c or 'fields' in c, '%s: needs "expr" or "fields"' % where)
        choice(c, 'level', LEVELS, where)
        need(c, 'msg', where)
        need(c, 'doc', where)
        need(c, 'section', where)
        for ref in c.get('fields') or []:
            check(ref in param_ids, '%s: unknown param id "%s" in fields' % (where, ref))


def check_playbook(data, rel, param_ids):
    check_schema(data, 'rules', rel)
    actions = need(data, 'actions', rel)
    if not isinstance(actions, list):
        return
    check(len(actions) == 11, '%s: %d actions, expected 11' % (rel, len(actions)))
    check([a.get('order') for a in actions if isinstance(a, dict)] == list(range(1, 12)),
          '%s: order must be 1..11' % rel)
    for a in actions:
        where = '%s action %s' % (rel, a.get('order') if isinstance(a, dict) else '?')
        need(a, 'order', where)
        need(a, 'name', where)
        params = need(a, 'params', where)
        check(isinstance(params, list) and len(params) > 0, '%s: params must be a non-empty list' % where)
        need(a, 'benefit', where)
        need(a, 'precondition', where)
        need(a, 'stop_condition', where)
        need(a, 'fallback', where)
        choice(a, 'restart', RESTARTS, where, allow_null=True)
    seqs = (data.get('metric_sequences') or {}).get('sequences')
    check(isinstance(seqs, list) and len(seqs) == 4,
          '%s: metric_sequences.sequences must have 4 rows (吞吐/TTFT/TPOT/命中率)' % rel)
    check_refs(actions, param_ids, rel, 'action')


def check_gates(data, rel):
    check_schema(data, 'rules', rel)
    need(data, 'status', rel)
    gates = need(data, 'gates', rel)
    if not isinstance(gates, list):
        return
    check([g.get('id') for g in gates if isinstance(g, dict)] == ['V%02d' % i for i in range(1, 18)],
          '%s: gates must be V01..V17 in order' % rel)
    for g in gates:
        where = '%s[%s]' % (rel, g.get('id') if isinstance(g, dict) else '?')
        status = choice(g, 'status', GATE_STATUS, where)
        for key in ('name', 'check', 'level', 'doc', 'section', 'note'):
            check(key in g, '%s: missing field "%s"' % (where, key))
        if status == 'not_found_in_sources':
            check(g.get('doc') is None and g.get('section') is None and g.get('check') is None,
                  '%s: a not_found gate must not carry a definition' % where)
        else:
            need(g, 'name', where)
            need(g, 'check', where)
            need(g, 'doc', where)
            need(g, 'section', where)
    searched = need(data, 'searched_files', rel)
    check(isinstance(searched, list) and len(searched) > 0, '%s: searched_files must be a non-empty list' % rel)


# ------------------------------------------------------------------ kb
def check_scenes(data, rel):
    check_schema(data, 'kb', rel)
    scenes = need(data, 'scenes', rel)
    if not isinstance(scenes, list):
        return
    check([s.get('id') for s in scenes] == EXPECTED_SCENE_IDS,
          '%s: scene ids must be %s' % (rel, EXPECTED_SCENE_IDS))
    for s in scenes:
        where = '%s[%s]' % (rel, s.get('id'))
        for key in ('name', 'io', 'conc', 'opt', 'tier', 'max_seq_len', 'reuse', 'bench'):
            need(s, key, where, allow_null=True)
        for key in ('avg', 'p90', 'max', 'out'):
            need(s.get('io'), key, where + '.io')
        for key in ('num_prompts', 'num_prefixes', 'cc'):
            need(s.get('bench'), key, where + '.bench')
    mapping = (data.get('defaults') or {}).get('workload_mapping') or {}
    for key in WORKLOAD_KEYS:
        check(key in mapping, '%s: defaults.workload_mapping missing "%s"' % (rel, key))
    per = (data.get('defaults') or {}).get('per_scene')
    check(isinstance(per, list) and len(per) == len(scenes), '%s: defaults.per_scene must cover all scenes' % rel)


def check_hardware(data, rel):
    check_schema(data, 'kb', rel)
    hw = need(data, 'hardware', rel)
    if not isinstance(hw, list):
        return
    check([h.get('id') for h in hw] == ['A2', 'A3', 'A5'], '%s: hardware ids must be A2/A3/A5' % rel)
    for h in hw:
        where = '%s[%s]' % (rel, h.get('id'))
        for key in HARDWARE_KEYS:
            check(key in h, '%s: missing field "%s"' % (where, key))
        check('source' in h, '%s: missing field "source"' % where)
        for key in HARDWARE_KEYS:
            if h.get(key) is not None:
                check(not any(key == u for u in h.get('unverified') or []),
                      '%s: "%s" has a value but is also listed as unverified' % (where, key))
        if h.get('id') == 'A3':
            # 口径：A3 单机 8 物理卡 = 16 逻辑 NPU
            check(h.get('physical_cards_per_node') == 8 and h.get('logical_npus_per_node') == 16,
                  '%s: A3 must be 8 physical cards / 16 logical NPUs' % where)


def check_recipe_vars(data, rel):
    check_schema(data, 'kb', rel)
    variables = need(data, 'variables', rel)
    if not isinstance(variables, dict):
        return
    check(len(variables) > 0, '%s: no variables' % rel)
    for name, v in variables.items():
        where = '%s[%s]' % (rel, name)
        choice(v, 'role_hint', ['P', 'D', 'common'], where)
        need(v, 'example_recipe', where)
        check('example_value' in v, '%s: missing field "example_value"' % where)
        need(v, 'example_usage', where)
        choice(v, 'definition', ['external_input', 'assigned_in_preset', 'default_in_preset', 'system_env'], where)
    src = data.get('source') or {}
    check(src.get('preset_count') == 173, '%s: source.preset_count must be 173' % rel)
    check(src.get('recipe_count') == 202, '%s: source.recipe_count must be 202（一个 point 一份 recipe）' % rel)
    for key in ('PREFILL_NODE_1', 'DECODE_NODE_1', 'HEAD_IP', 'IFACE_NAME', 'LOCAL_SERVICE_IP', 'SERVICE_NIC'):
        check(key in variables, '%s: expected variable "%s" not found' % (rel, key))


def check_docs(data, rel):
    check_schema(data, 'kb', rel)
    docs = need(data, 'docs', rel)
    if not isinstance(docs, list):
        return
    check(len(docs) == 59, '%s: %d docs, expected 59' % (rel, len(docs)))
    files = [d.get('file') for d in docs if isinstance(d, dict)]
    check(len(set(files)) == len(files), '%s: duplicate file names' % rel)
    with_cmd = 0
    for d in docs:
        where = '%s[%s]' % (rel, d.get('file') if isinstance(d, dict) else '?')
        need(d, 'file', where)
        check(isinstance(d.get('has_command'), bool), '%s: has_command must be a bool' % where)
        engines = need(d, 'engines', where)
        check(isinstance(engines, list), '%s: engines must be a list' % where)
        flags = need(d, 'flags_count', where)
        check(isinstance(flags, int) and not isinstance(flags, bool) and flags >= 0,
              '%s: flags_count must be an int >= 0' % where)
        with_cmd += 1 if d.get('has_command') else 0
    summary = data.get('summary') or {}
    check(summary.get('total') == len(docs) and summary.get('with_command') == with_cmd,
          '%s: summary does not match the per-file rows' % rel)


def main():
    loaded = {}
    for rel in FILES:
        data = load(rel)
        loaded[rel] = data
    param_ids = set()
    if loaded.get('rules/params.yaml') is not None:
        param_ids = check_params(loaded['rules/params.yaml'], 'rules/params.yaml')
        # 表1.1 的「连接器 10 / 推导 6 / Recipe 2 / Memcache 8」是文档给出的小计，逐项核对
        sides = {}
        for p in loaded['rules/params.yaml']['params']:
            sides[p['side']] = sides.get(p['side'], 0) + 1
        for side, n in (('连接器', 10), ('推导', 6), ('Recipe', 2), ('Memcache', 8)):
            check(sides.get(side) == n, 'rules/params.yaml: side "%s" has %d params, 表1.1 says %d'
                  % (side, sides.get(side), n))
    for rel, fn in (('rules/formulas.yaml', check_formulas), ('rules/constraints.yaml', check_constraints),
                    ('rules/playbook.yaml', check_playbook)):
        if loaded.get(rel) is not None:
            fn(loaded[rel], rel, param_ids)
    for rel, fn in (('rules/gates.yaml', check_gates), ('kb/scenes.yaml', check_scenes),
                    ('kb/hardware.yaml', check_hardware), ('kb/recipe_var_map.yaml', check_recipe_vars),
                    ('kb/docs_coverage.yaml', check_docs)):
        if loaded.get(rel) is not None:
            fn(loaded[rel], rel)

    if not errors:
        counts = []
        p = loaded['rules/params.yaml']
        counts.append('params=%d' % len(p['params']))
        counts.append('formulas=%d' % len(loaded['rules/formulas.yaml']['formulas']))
        counts.append('constraints=%d' % len(loaded['rules/constraints.yaml']['constraints']))
        counts.append('playbook_actions=%d' % len(loaded['rules/playbook.yaml']['actions']))
        gates = loaded['rules/gates.yaml']['gates']
        counts.append('gates=%d' % len(gates))
        counts.append('scenes=%d' % len(loaded['kb/scenes.yaml']['scenes']))
        counts.append('hardware=%d' % len(loaded['kb/hardware.yaml']['hardware']))
        counts.append('recipe_vars=%d' % len(loaded['kb/recipe_var_map.yaml']['variables']))
        counts.append('docs=%d' % len(loaded['kb/docs_coverage.yaml']['docs']))
        print('files=%d %s' % (len(FILES), ' '.join(counts)))
        print('DATA_OK')
        return 0
    print('DATA_ERRORS=%d' % len(errors))
    for e in errors:
        print('ERROR ' + e)
    return 1


if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.exit(main())
