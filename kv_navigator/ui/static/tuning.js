/*! tuning.js — 性能高级参数共享脚本（22 号 §4.2 共用部分、§4.3 代码落点"共享脚本"）。
 * 三个页面（A 分步向导 / B 智能单页 / C 工作台）共用：页面不写任何调优参数的输入框，
 * 分组、控件、读取、回填、差异都在这里完成；页面之间的差别只在呈现方式（opts.mode）。
 *
 * 用法（页面脚本内，取得 /api/meta 之后）：
 *   const KT = TuningPanel.create({
 *     mode:'wizard'|'smart'|'workbench', mount:document.getElementById('kv-navigator-tuning'),
 *     api, paramMeta:META.param_meta, paramMetaVersion:META.param_meta_version, dpModes:META.dp_modes,
 *     baseBody:()=>planBody(),            // 不含 tuning / raw_args 的基础请求体
 *     onChange:()=>{...},                  // 调优区的值变了
 *     onBlockChange:blocked=>{...},        // 是否存在拦截级问题（不能继续生成）
 *     applyBaseContext:ctx=>{...},         // 导入后回填机型、每台卡数（可选）
 *     issueBar:el                          // 页面顶部的"校验结果"栏（可选，B 用）
 *   });
 *   KT.enter()        调优区出现时调用：基础信息变了就重新预览命中（保留已改过的值）
 *   KT.baseChanged()  基础信息变化后调用
 *   KT.read()         → {tuning, raw_args}，并入生成方案的请求体
 *   KT.applyInput(inp) / KT.reset() / KT.setMode('expert'|'standard')
 *   KT.exportProfile() / KT.importProfile(file)   （C 工作台的导入导出）
 *   KT.blocked() / KT.ensureValidated() / KT.locate(key) / KT.locateFirstBlock()
 *   KT.renderDiffHtml(plan)             结果页"与官方配置的差异项"（三组）
 */
(function (global) {
  'use strict';
  // 与 kv_navigator/data/param_meta.json 的 param_meta_version 一致；不一致时页面提示刷新（20 号 §6.2 第 S8 条）
  const PARAM_META_VERSION = '1.1.0';
  const GROUP_ORDER = 'ABCDEFGHIJKL';
  const GROUP_NAMES = {
    A: '长度与并发', B: '显存预算', C: '图模式与投机解码', D: 'KV 精度', E: '拓扑并行', F: '专家并行与负载均衡',
    G: '池行为', H: '池容量与层级', I: '引擎附加开关', J: '运行环境', K: '只读展示区', L: '其他参数'
  };
  // 改动后会影响其它参数是否出现的两个键（level == 3、engine.pp > 1）：改了要重新预览
  const CONTEXT_KEYS = ['pool.level', 'engine.pp'];
  const TOPO_RULES = ['L02', 'L03', 'L04', 'L05', 'L09', 'L10'];
  const SCOPES = [['p', 'P 侧'], ['d', 'D 侧'], ['all', '全部'], ['router', '路由进程']];
  const OPS = [['set', '设置'], ['append', '追加'], ['remove', '移除'], ['env', '环境变量']];
  // 只读字段的取值来源（22 号 §4.2：取自官方配置 / 随拓扑重新计算 / 随节点重新计算 / 由工具分配）
  const SOURCE_DERIVED = {
    'env.ASCEND_RT_VISIBLE_DEVICES': '随拓扑重新计算', 'env.VLLM_PP_LAYER_PARTITION': '随拓扑重新计算',
    'env.CPU_AFFINITY_CONF': '随节点重新计算', 'kv.port': '由工具分配', 'kv.lookup_port': '由工具分配',
    'kv.engine_id': '由工具分配', 'kv.role': '由工具按角色给出'
  };
  const INVALID = { __invalid: true };
  const STYLES = `
.kt{font-size:12.5px;line-height:1.5}
.kt .kt-banner{color:var(--muted);margin:2px 0 6px}
.kt .kt-banner b{color:var(--txt)}
.kt .kt-tied{display:flex;align-items:center;gap:6px;margin:2px 0 6px;color:var(--muted);font-size:12px;flex-wrap:wrap}
.kt .kt-tied select{width:auto;max-width:440px}
.kt .kt-tools{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 6px}
.kt button.ktb{font:inherit;font-size:11.5px;padding:3px 10px;color:var(--txt);background:var(--panel2);border:1px solid var(--line);border-radius:6px;cursor:pointer}
.kt button.ktb:hover{border-color:var(--line2)}
.kt .kt-note{color:var(--muted);font-size:11.5px;margin-top:2px}
.kt .kt-eff{color:var(--dim)}
.kt .kt-tag{display:inline-block;padding:0 7px;border-radius:9px;font-size:10.5px;border:1px solid var(--line);color:var(--muted);background:var(--panel2)}
.kt .kt-tag.chg{color:var(--acc2);border-color:var(--acc2)}
.kt .kt-tag.blk{color:var(--block);border-color:#7a3b3b;background:#2c1a1a}
.kt .kt-tag.wrn{color:var(--warn);border-color:#6d5518;background:#292215}
.kt .kt-tag.ok{color:var(--pass);border-color:#2f5d3f;background:#15241b}
.kt .kt-box{border-radius:6px;padding:6px 10px;margin:6px 0}
.kt .kt-box.blk{border:1px solid #7a3b3b;background:#2c1a1a;color:#f3b8b4}
.kt .kt-box.wrn{border:1px solid #6d5518;background:#292215;color:#e7c979}
.kt .kt-box ul{margin:3px 0 0;padding-left:16px}
.kt .kt-box li{margin:2px 0}
.kt details.hints>summary{cursor:pointer;user-select:none;color:var(--muted);font-size:12px;padding:3px 0}
.kt details.hints ul{margin:2px 0 6px;padding-left:18px;color:var(--warn);font-size:12px}
.kt details.hints li{margin:3px 0}
.kt details.hints li.k{color:var(--dim)}
.kt details.hints li a{cursor:pointer;margin-left:6px}
.kt .kt-group{border:1px solid var(--line);border-radius:8px;margin:6px 0;background:var(--bg2)}
.kt .kt-group.na{opacity:.55}
.kt .kt-ghead{display:flex;align-items:center;gap:8px;padding:6px 10px;cursor:pointer;user-select:none;flex-wrap:wrap}
.kt .kt-group.na .kt-ghead{cursor:default}
.kt .kt-caret{display:inline-block;width:10px;color:var(--dim)}
.kt .kt-cnt{color:var(--dim);font-size:11px}
.kt .kt-gstate{margin-left:auto;font-size:11.5px}
.kt .kt-gstate .b{color:var(--block);font-weight:600}
.kt .kt-gstate .w{color:var(--warn)}
.kt .kt-gbody{padding:2px 12px 8px;border-top:1px solid var(--line)}
.kt .kt-field{padding:7px 0 6px;border-top:1px dashed var(--line)}
.kt .kt-field:first-child{border-top:none}
.kt .kt-field.mod{border-left:3px solid var(--acc2);padding-left:8px;margin-left:-11px}
.kt .kt-field.flash{background:#22314a;transition:background .6s}
.kt .kt-flabel{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:3px}
.kt .kt-name{font-weight:600}
.kt .kt-one{max-width:260px}
.kt .kt-two{max-width:520px}
.kt .kt-colhd{font-size:11px;color:var(--muted);margin-bottom:2px}
.kt .kt-cols{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}
.kt .kt-same{display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted);margin-top:4px;cursor:pointer}
.kt .kt-same input{width:auto}
.kt input,.kt select{width:100%;font:inherit;font-size:12.5px;color:var(--txt);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:3px 7px;outline:none}
.kt input:focus,.kt select:focus{border-color:var(--acc)}
.kt .kt-field.ro .kt-roval{color:var(--muted)}
.kt .kt-roval .kt-src{margin-left:8px;color:var(--dim);font-size:11px}
.kt .kt-diff{color:var(--acc2);font-size:11.5px}
.kt .kt-diff:empty{display:none}
.kt .kt-iss{font-size:11.5px}
.kt .kt-iss:empty{display:none}
.kt .kt-iss .b{color:var(--block);margin-top:2px}
.kt .kt-iss .w{color:var(--warn);margin-top:2px}
.kt .kt-iss .k{color:var(--dim);margin-top:2px}
.kt .kt-field.bad input,.kt .kt-field.bad select{border-color:var(--block)!important}
.kt .kt-rawrow{display:grid;grid-template-columns:92px 96px 1fr 1fr 26px;gap:6px;align-items:center;margin:6px 0}
.kt .kt-rawrow .kt-iss{grid-column:1/-1}
.kt .kt-rawrow.bad input[data-rf=flag]{border-color:var(--block)!important}
.kt .kt-rawrow .kt-x{color:var(--block);padding:3px 0}
.kt .kt-diffsum{color:var(--muted);font-size:11.5px;margin:4px 0}
.kt .kt-diffsum b{color:var(--acc2)}
.kt .kt-empty{color:var(--dim);padding:14px 8px;text-align:center}
.kt .kt-modal{position:fixed;inset:0;background:rgba(5,8,12,.72);display:flex;align-items:center;justify-content:center;z-index:60}
.kt .kt-mdlg{width:min(960px,94vw);max-height:86vh;overflow:auto;background:var(--panel);border:1px solid var(--line2);border-radius:10px;padding:14px 18px;color:var(--txt);font-size:12.5px}
.kt .kt-mdlg h3{font-size:14px;margin:0 0 8px}
.kt .kt-cols3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}
.kt .kt-cols3 .kt-box{margin:4px 0;max-height:44vh;overflow:auto}
.kt .kt-mdft{display:flex;gap:10px;justify-content:flex-end;margin-top:12px}
.kt-vbar{position:sticky;top:0;z-index:5;background:var(--bg2);border:1px solid var(--line);border-radius:7px;padding:5px 10px;margin:0 0 10px;font-size:12px}
.kt-vbar .b{color:var(--block);font-weight:600;margin-right:10px}
.kt-vbar .w{color:var(--warn);font-weight:600;margin-right:10px}
.kt-vbar a{margin-right:10px;cursor:pointer}
.kt-vbar .ok{color:var(--pass)}
`;

  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const isObj = v => v !== null && typeof v === 'object' && !Array.isArray(v);
  const cssId = key => 'kt-' + String(key).replace(/[^a-zA-Z0-9]/g, '_');
  const sideName = s => (s === 'd' ? 'D 侧' : 'P 侧');
  function fmt(v) {
    if (v === null || v === undefined) return '（未设置）';
    if (v === true) return '开';
    if (v === false) return '关';
    if (Array.isArray(v)) return v.join(',');
    if (isObj(v)) {
      const out = [];
      if (v.p !== undefined && v.p !== null) out.push('P 侧 ' + fmt(v.p));
      if (v.d !== undefined && v.d !== null) out.push('D 侧 ' + fmt(v.d));
      return out.join(' / ') || '（未设置）';
    }
    return String(v);
  }

  function create(opts) {
    const S = {
      mode: opts.mode || 'wizard', mount: opts.mount, api: opts.api, expert: false,
      byKey: {}, regFlags: {}, regEnvs: {}, preview: null, baseSig: null, stale: true, prevParams: null,
      ov: {}, same: {}, raw: [], open: {}, dropped: [], issues: [], auto: [], autoMap: {}, base: new Set(),
      kernelBlocked: false, localBad: {}, vTimer: null, rTimer: null, seq: 0, vseq: 0, dirty: false, validating: null,
      emptyMsg: '', recipeSel: null, importMerge: false
    };
    (opts.paramMeta && opts.paramMeta.records || []).forEach(r => { S.byKey[r.key] = r; });
    Object.values(S.byKey).forEach(r => (r.target || []).forEach(t => {
      if (t.flag) S.regFlags[t.flag] = r.key;
      if (t.kind === 'env' && t.env) S.regEnvs[t.env] = r.key;
    }));
    if (!document.getElementById('kv-navigator-tuning-css')) {
      const st = document.createElement('style');
      st.id = 'kv-navigator-tuning-css';
      st.textContent = STYLES;
      document.head.appendChild(st);
    }
    const rec = key => S.byKey[key] || {};
    const param = key => (S.preview ? S.preview.params.find(p => p.key === key) : null);
    const blocked = () => S.kernelBlocked || Object.keys(S.localBad).length > 0;
    // 调接口：超过 12 秒没有返回就放弃这一次并重试一次（浏览器偶发地把请求压在队列里不发出，不能让界面一直停在"正在生成"）
    const call = async (path, body) => {
        let lastErr = null;
        for (let attempt = 0; attempt < 2; attempt++) {
          try {
            return await Promise.race([
              S.api(path, body),
              new Promise((_, rej) => setTimeout(() => rej(new Error('接口 12 秒内没有返回')), 12000))
            ]);
          } catch (e) { lastErr = e; }
        }
        throw lastErr;
    };

    // ------------------------------------------------------------ 取值形态
    // 一个参数默认只显示一个值；只有命中的官方配置里两侧取值本来就不同，才展开成 P、D 两列（22 号 §2.4）
    const rvOf = p => (isObj(p.recipe_value) ? p.recipe_value : (isObj(p.value) ? p.value : null));
    const presentSides = p => {
      const rv = rvOf(p);
      return rv ? ['p', 'd'].filter(s => rv[s] !== null && rv[s] !== undefined) : null;
    };
    const isTwoCol = p => {
      const rv = rvOf(p);
      return p.pd === 'split' && !!rv && rv.p !== null && rv.p !== undefined && rv.d !== null && rv.d !== undefined && !same(rv.p, rv.d);
    };
    const oneSide = p => {
      const ps = presentSides(p);
      return ps && ps.length === 1 ? ps[0] : 'p';
    };
    // 该参数在官方配置里真实存在的侧（D10：只在一侧存在的参数，另一侧是幻影侧，改回原值时要一并清掉）
    const valSides = p => { const ps = presentSides(p); return ps && ps.length ? ps : ['p', 'd']; };
    // 外部负载均衡下每节点 DP 固定为 1（L04）：预览接口仍标为可改，这里按侧只读显示
    const extLb = side => !!(S.preview && S.preview.dp_mode && S.preview.dp_mode[side] === 'external_lb');
    const sideRO = (p, side) => p.tier !== 'editable' || (p.key === 'engine.dp_local' && extLb(side));
    const isRO = p => p.tier !== 'editable' || (p.key === 'engine.dp_local' && (presentSides(p) || ['p', 'd']).some(extLb));
    // 界面上显示的取值：用户改过的值 → 内核自动改写的值 → 预览命中的取值
    const dispVal = (key, side) => {
      if (S.ov[key] && S.ov[key][side] !== undefined) return S.ov[key][side];
      if (S.autoMap[key] && S.autoMap[key][side] !== undefined) return S.autoMap[key][side];
      const p = param(key);
      if (!p) return null;
      return isObj(p.value) ? (p.value[side] === undefined ? null : p.value[side]) : p.value;
    };
    const recipeSide = (p, s) => (isObj(p.recipe_value) ? p.recipe_value[s] : p.recipe_value);
    const modSides = key => {
      const p = param(key), o = S.ov[key];
      if (!p || !o) return [];
      return Object.keys(o).filter(s => o[s] !== undefined && !same(o[s], recipeSide(p, s)));
    };
    const isMod = key => modSides(key).length > 0;
    const modKeys = () => Object.keys(S.ov).filter(isMod);

    // ------------------------------------------------------------ 读取：界面 → tuning / raw_args
    function readOne(key) {
      const o = S.ov[key], p = param(key);
      if (!o || !p || p.tier !== 'editable' || S.localBad[key]) return undefined;
      const sides = ['p', 'd'].filter(s => o[s] !== undefined);
      if (!sides.length) return undefined;
      if (!(isTwoCol(p) && !S.same[key])) {          // 单个值：两侧同一个值；只有一侧存在时只写那一侧
        const ps = presentSides(p);
        if (ps && ps.length === 1) return { [ps[0]]: o[ps[0]] !== undefined ? o[ps[0]] : o[ps[0] === 'p' ? 'd' : 'p'] };
        return o.p !== undefined ? o.p : o.d;
      }
      if (o.p === undefined) return { d: o.d };       // 两列：只写用户改过的那一侧
      if (o.d === undefined) return { p: o.p };
      return same(o.p, o.d) ? o.p : { p: o.p, d: o.d };
    }
    function read() {
      const tuning = {};
      Object.keys(S.ov).forEach(k => { const v = readOne(k); if (v !== undefined) tuning[k] = v; });
      const raw_args = S.raw.filter(r => r.flag && String(r.flag).trim()).map(r => ({
        scope: r.scope || 'all', op: r.op || 'set', flag: String(r.flag).trim(), value: r.value === '' ? null : r.value
      }));
      const out = { tuning, raw_args };
      // 并列的官方配置里用户选中的那条（无并列 / 未切换时为空，按默认命中生成）
      if (S.recipeSel) out.recipe_id = S.recipeSel;
      return out;
    }
    function setOverride(key, side, v) {
      const p = param(key);
      if (!p) return;
      if (isTwoCol(p) && !S.same[key]) S.ov[key] = Object.assign({}, S.ov[key], { [side]: v });
      else {
        // 单值参数只写真实存在的一侧：只在一侧存在的参数写两侧会留下幻影侧，改回原值也清不掉（D10）
        const ps = presentSides(p);
        S.ov[key] = (ps && ps.length === 1) ? Object.assign({}, S.ov[key], { [ps[0]]: v }) : { p: v, d: v };
      }
    }

    // ------------------------------------------------------------ 解析输入框
    const domain = p => Object.assign({}, rec(p.key).value_domain || {});
    const optionList = p => { const d = domain(p); return Array.isArray(p.options) && p.options.length ? p.options.slice() : (d.values || []).slice(); };
    const optLabel = (x, p) => (p.key === 'pool.level' ? (Number(x) === 3 ? '三级（显存 + 内存 + 固态盘）' : '二级（显存 + 内存）') : String(x));
    function parse(p, ctl) {
      const d = domain(p), type = d.type || 'str';
      let v;
      if (ctl.tagName === 'SELECT') {
        if (ctl.value === '') v = null;
        else if (type === 'bool') v = ctl.value === '1';
        else v = optionList(p)[+ctl.value];
      } else {
        const t = String(ctl.value || '').trim();
        if (t === '') return { v: INVALID, msg: '请填写取值' };
        if (type === 'int' || type === 'float') {
          v = Number(t);
          if (!isFinite(v) || (type === 'int' && !Number.isInteger(v))) return { v: INVALID, msg: type === 'int' ? '应为整数' : '应为数值' };
        } else if (type === 'int_list') {
          v = t.split(/[,，\s]+/).filter(Boolean).map(Number);
          if (!v.length || v.some(x => !Number.isInteger(x))) return { v: INVALID, msg: '应为逗号分隔的整数列表' };
        } else v = t;
      }
      if ((type === 'int' || type === 'float') && typeof v === 'number') {
        if (d.min !== null && d.min !== undefined && v < d.min) return { v: INVALID, msg: '不能小于 ' + d.min };
        if (d.max !== null && d.max !== undefined && v > d.max) return { v: INVALID, msg: '不能大于 ' + d.max };
        if (d.multiple_of && v % d.multiple_of !== 0) return { v: INVALID, msg: '须为 ' + d.multiple_of + ' 的整数倍' };
      }
      return { v, msg: '' };
    }
    function controlHtml(p, side) {
      const d = domain(p), type = d.type || 'str', list = optionList(p), cur = dispVal(p.key, side);
      const attr = `data-key="${esc(p.key)}" data-side="${side}" id="${cssId(p.key)}-${side}"`;
      const tri = ((rec(p.key).target || [{}])[0] || {}).tri_state;
      const unset = cur === null || cur === undefined;
      if (type === 'enum') {
        const opts = list.slice();
        if (!unset && !opts.some(x => same(x, cur))) opts.unshift(cur);
        let h = `<select ${attr}>`;
        if (unset || tri) h += '<option value="">（未设置）</option>';
        opts.forEach((x, i) => { h += `<option value="${i}"${!unset && same(x, cur) ? ' selected' : ''}>${esc(optLabel(x, p))}</option>`; });
        return h + '</select>';
      }
      if (type === 'bool') {
        return `<select ${attr}>${unset || tri ? '<option value="">（未设置）</option>' : ''}` +
          `<option value="1"${cur === true ? ' selected' : ''}>开</option><option value="0"${cur === false ? ' selected' : ''}>关</option></select>`;
      }
      if (type === 'int' || type === 'float') {
        const dl = list.length ? ` list="${cssId(p.key)}-dl"` : '';
        // float 的方向键步进按取值范围给（D12）：范围跨度 ≤10 时 0.01 可微调，否则 any（手输不受影响）
        const span = (d.min !== null && d.min !== undefined && d.max !== null && d.max !== undefined) ? d.max - d.min : null;
        const step = type === 'int' ? '1' : (span !== null && span <= 10 ? '0.01' : 'any');
        return `<input type="number" ${attr}${d.min !== null && d.min !== undefined ? ` min="${d.min}"` : ''}${d.max !== null && d.max !== undefined ? ` max="${d.max}"` : ''} step="${step}" value="${unset ? '' : esc(cur)}"${dl}>` +
          (dl ? `<datalist id="${cssId(p.key)}-dl">${list.map(x => `<option value="${esc(x)}">`).join('')}</datalist>` : '');
      }
      if (type === 'int_list') return `<input type="text" ${attr} class="mono" value="${esc(Array.isArray(cur) ? cur.join(',') : (unset ? '' : cur))}" placeholder="逗号分隔，如 1,2,4">`;
      return `<input type="text" ${attr} class="mono" value="${unset ? '' : esc(cur)}">`;
    }
    function rangeText(p) {
      const d = domain(p), type = d.type || 'str', list = optionList(p);
      if (type === 'enum') return list.map(x => String(x)).join(' / ') || '见取值';
      if (type === 'bool') return '开 / 关';
      if (type === 'int' || type === 'float') {
        return `${d.min === undefined || d.min === null ? '不限' : d.min} – ${d.max === undefined || d.max === null ? '不限' : d.max}` +
          (list.length ? '；官方配置实测取值：' + list.slice(0, 12).join('、') + (list.length > 12 ? ' 等' : '') : '') +
          (d.multiple_of ? '；须为 ' + d.multiple_of + ' 的整数倍' : '');
      }
      return type === 'int_list' ? '整数列表' : '文本';
    }

    // ------------------------------------------------------------ 问题归属
    const rawRowOf = i => { const m = /^raw_args 第 (\d+) 项/.exec(i.msg || ''); return m ? +m[1] - 1 : null; };
    const fieldKeyOf = i => (i.keys || []).find(k => !!param(k)) || (i.keys || [])[0] || null;
    const groupOf = i => {
      const k = (i.keys || []).find(x => !!param(x));
      if (k) return param(k).group;
      return (i.rules || []).some(r => TOPO_RULES.includes(r)) ? 'E' : null;
    };
    const sig = i => `${i.id}|${(i.keys || []).join(',')}|${i.msg}`;
    // "官方配置自带"的提示：不改任何值时也在（基线），且不涉及用户改过的参数
    const touchesModified = i => (i.keys || []).some(k => isMod(k));
    const isBase = i => S.base.has(sig(i)) && !touchesModified(i);
    const li = (i, withLoc) => {
      const k = (i.keys || []).find(x => !!param(x));
      return `<li class="${i.level === 'BLOCK' ? 'b' : 'w'}">${i.level === 'BLOCK' ? '【拦截】' : '【提示】'}${esc(i.id)}${k ? ' · ' + esc(param(k).label) : ''}：${esc(i.msg)}` +
        (withLoc && k ? ` <a data-loc="${esc(k)}">定位</a>` : '') + '</li>';
    };

    // ------------------------------------------------------------ 渲染
    function initOpen() {
      const g = id => S.preview.groups.find(x => x.id === id);
      GROUP_ORDER.split('').forEach(id => {
        if (S.open[id] === undefined) {
          // A、C 标准模式：按参数表的默认展开（A、B、C、D、K 展开）；B：全部折叠，K 例外；C 专家模式：全部展开
          S.open[id] = S.expert ? true : (S.mode === 'smart' ? id === 'K' : id === 'L' ? false : !!(g(id) && g(id).open));
        }
      });
    }
    const sourceLabel = p => (p.tier === 'derived' ? (SOURCE_DERIVED[p.key] || '由工具自动给出') : '取自官方配置');
    const diffLine = p => modSides(p.key).map(s => `与官方配置不同（官方配置${isObj(p.recipe_value) ? ' ' + sideName(s) : ''}为 ${esc(fmt(recipeSide(p, s)))}）`).join('；');
    function fieldHtml(p) {
      const key = p.key, r = rec(key), mod = isMod(key), ro = isRO(p), two = isTwoCol(p) && !S.same[key];
      const roVal = side => `<div class="kt-roval">${esc(fmt(dispVal(key, side)))}<span class="kt-src">外部负载均衡下每节点 DP 固定为 1</span></div>`;
      let h = `<div class="kt-field${mod ? ' mod' : ''}${ro ? ' ro' : ''}" data-key="${esc(key)}" id="f-${cssId(key)}">`;
      h += `<div class="kt-flabel"><span class="kt-name">${esc(p.label)}</span>${mod ? '<span class="kt-tag chg">已修改</span>' : ''}` +
        `${ro ? `<span class="kt-tag">${esc(sourceLabel(p))}</span>` : ''}<span class="kt-vb" data-vb="${esc(key)}"></span></div>`;
      if (ro) h += `<div class="kt-roval">${esc(fmt(p.value))}<span class="kt-src">${esc(r.readonly_reason || '')}</span></div>`;
      else if (two) {
        h += `<div class="kt-two"><div class="kt-cols"><div><div class="kt-colhd">P 侧</div>${sideRO(p, 'p') ? roVal('p') : controlHtml(p, 'p')}</div>` +
          `<div><div class="kt-colhd">D 侧</div>${sideRO(p, 'd') ? roVal('d') : controlHtml(p, 'd')}</div></div>` +
          `<label class="kt-same"><input type="checkbox" data-same="${esc(key)}"${S.same[key] ? ' checked' : ''}>两侧改为相同</label></div>`;
      } else {
        const side = oneSide(p);
        h += `<div class="kt-one">${sideRO(p, side) ? roVal(side) : controlHtml(p, side)}</div>`;
        // 勾了「两侧改为相同」并成单列后仍保留该开关（D7）：取消勾选恢复两列、两侧各取当前单值
        if (isTwoCol(p)) h += `<label class="kt-same"><input type="checkbox" data-same="${esc(key)}"${S.same[key] ? ' checked' : ''}>${S.same[key] ? '两侧已改为相同（取消勾选恢复两列各改）' : '两侧改为相同'}</label>`;
      }
      if (r.perf_note) h += `<div class="kt-note">${esc(r.perf_note)}</div>`;
      if (!ro && r.change_effect) h += `<div class="kt-note kt-eff">修改后果：${esc(r.change_effect)}</div>`;
      h += `<div class="kt-diff" data-diff="${esc(key)}">${diffLine(p)}</div>`;
      if (S.expert && !ro) h += `<div class="kt-note">取值范围：${esc(rangeText(p))}${r.rules && r.rules.length ? '；相关规则：' + esc(r.rules.join('、')) : ''}</div>`;
      return h + `<div class="kt-iss" data-iss="${esc(key)}"></div></div>`;
    }
    function rawRowHtml(row, i) {
      const cur = f => (row[f] === undefined ? (f === 'scope' ? 'all' : 'set') : row[f]);
      const sel = (f, pairs) => `<select data-rf="${f}">${pairs.map(([v, l]) => `<option value="${v}"${cur(f) === v ? ' selected' : ''}>${l}</option>`).join('')}</select>`;
      return `<div class="kt-rawrow" data-row="${i}"><div>${sel('scope', SCOPES)}</div><div>${sel('op', OPS)}</div>` +
        `<input data-rf="flag" class="mono" placeholder="--参数名 或 环境变量名" value="${esc(row.flag || '')}">` +
        `<input data-rf="value" class="mono" placeholder="值（可留空）" value="${esc(row.value === null || row.value === undefined ? '' : row.value)}">` +
        `<button type="button" class="kt-x" data-act="delraw" title="删除这一行">×</button><div class="kt-iss" data-issrow="${i}"></div></div>`;
    }
    function groupHtml(id) {
      const ps = S.preview.params.filter(p => p.group === id);
      if (!ps.length && id !== 'L') {
        // 没有参数的分组：A 页不显示；B/C 页（含 C 专家模式）灰显「本场景不涉及」，12 个分组始终都在（D15）
        return S.mode === 'wizard' ? '' : `<div class="kt-group na" data-g="${id}"><div class="kt-ghead"><b>${id} · ${esc(GROUP_NAMES[id])}</b><span class="kt-cnt">本场景不涉及</span></div></div>`;
      }
      const editable = ps.filter(p => !isRO(p)).length;
      const allRecipe = !ps.some(p => isMod(p.key)) && (id !== 'L' || !S.raw.length);
      const open = S.expert || !!S.open[id];
      let h = `<div class="kt-group" data-g="${id}"><div class="kt-ghead" data-gt="${id}"><span class="kt-caret">${open ? '▾' : '▸'}</span><b>${id} · ${esc(GROUP_NAMES[id])}</b>` +
        `<span class="kt-cnt">${id === 'L' && !ps.length ? S.raw.length + ' 条' : `${editable} 项可改${ps.length - editable ? ' · ' + (ps.length - editable) + ' 项只读' : ''}`}</span>` +
        `${allRecipe ? '<span class="kt-tag">取自官方配置</span>' : ''}<span class="kt-gstate" data-gs="${id}"></span></div>`;
      h += `<div class="kt-gbody"${open ? '' : ' hidden'}>`;
      h += ps.map(fieldHtml).join('');
      if (id === 'L') {
        h += `<div class="kt-raw">${S.raw.map(rawRowHtml).join('')}</div><button type="button" class="ktb" data-act="addraw">添加其他参数（未经本工具校验的参数）</button>` +
          `<div class="kt-note">参数表里没有登记的启动参数或环境变量写在这里：选作用范围和操作，再填参数名和值。已登记的参数、并行度、端口、节点地址、负载均衡方式开关、权重路径和 KV 传输配置不能从这里修改，内核会给出拦截原因。</div>`;
      }
      return h + '</div></div>';
    }
    function headHtml() {
      const r = S.preview.recipe, dm = S.preview.dp_mode || {}, name = m => (opts.dpModes || {})[m] || m || '无';
      const banner = r
        ? `已匹配官方配置：<b>${esc(r.recipe_id)}</b>；该配置 P 侧需要 ${r.need_nodes.p} 台、D 侧需要 ${r.need_nodes.d} 台 · 负载均衡方式：P 侧${esc(name(dm.p))}、D 侧${esc(name(dm.d))} · 引擎版本 ${esc(r.engine_version || '')}`
        : '<b>未匹配到官方配置</b>，以下参数由工具推导，仅 TP 和 DP 可修改';
      let h = `<div class="kt-banner">${banner}</div>`;
      // 并列候选（24 号比对第 7 项）：几条官方配置完全同分时让用户在并列里点选，选中的 recipe_id 随生成请求提交
      if (r && r.tied && r.tied.length) {
        const cur = S.recipeSel || r.recipe_id, tiedOpts = [r.recipe_id].concat(r.tied);
        h += `<div class="kt-tied">有 ${r.tied.length} 条并列的官方配置，已选 <select data-tied="1">` +
          tiedOpts.map(x => `<option value="${esc(x)}"${x === cur ? ' selected' : ''}>${esc(x)}</option>`).join('') +
          `</select>（切换后按所选配置重新预览，并随生成请求提交）</div>`;
      }
      if (opts.paramMetaVersion && opts.paramMetaVersion !== PARAM_META_VERSION) {
        h += `<div class="kt-box wrn">参数表版本已更新（页面缓存的脚本对应 ${esc(PARAM_META_VERSION)}，服务端为 ${esc(opts.paramMetaVersion)}），请按 Ctrl+F5 刷新页面。</div>`;
      }
      if (S.dropped.length) {
        h += `<div class="kt-box wrn" data-kt="dropped"><b>以下你改过的参数在当前场景下不再出现，已不生效：</b><ul>${S.dropped.map(d => `<li>${esc(d.label)}（原填写值 ${esc(fmt(d.value))}）</li>`).join('')}</ul></div>`;
      }
      h += `<div class="kt-tools"><button type="button" class="ktb" data-act="reset">恢复官方配置推荐值</button>`;
      if (S.mode === 'workbench') h += `<button type="button" class="ktb" data-act="import">导入配置</button><button type="button" class="ktb" data-act="export">导出配置</button>`;
      h += `</div><div class="kt-diffsum" data-kt="diffsum"></div><div class="kt-box blk" data-kt="blocks" hidden></div><div class="kt-box wrn" data-kt="auto" hidden></div>` +
        `<details class="hints" data-kt="hints" hidden><summary data-kt="hintsum"></summary><ul data-kt="hintlist"></ul></details>`;
      return h;
    }
    function render() {
      const m = S.mount;
      if (!S.preview) {
        m.innerHTML = `<div class="kt"><div class="kt-empty">${esc(S.emptyMsg || '填完基础信息后，这里按分组显示可以调整的性能参数。')}</div></div>`;
        if (opts.issueBar) { opts.issueBar.hidden = true; opts.issueBar.innerHTML = ''; }
        return;
      }
      initOpen();
      // 重新渲染不打断正在编辑的输入框：记住焦点，渲染后还回去
      const ae = document.activeElement, hadFocus = !!(ae && m.contains(ae) && ae.dataset && ae.dataset.key);
      const fk = hadFocus ? { key: ae.dataset.key, side: ae.dataset.side } : null;
      m.innerHTML = `<div class="kt">${headHtml()}${GROUP_ORDER.split('').map(groupHtml).join('')}</div>`;
      if (fk) {
        const ctl = m.querySelector(`[data-key="${CSS.escape(fk.key)}"][data-side="${fk.side}"]`);
        if (ctl) ctl.focus();
      }
      renderIssues();
    }
    // 校验结果：拦截级醒目常驻；提示级折叠成一个计数；与用户改过的参数相关的排最前
    function renderIssues() {
      const m = S.mount;
      if (!S.preview) return;
      const q = s => m.querySelector(`[data-kt="${s}"]`);
      const iss = S.issues, blocks = iss.filter(i => i.level === 'BLOCK'), risks = iss.filter(i => i.level !== 'BLOCK');
      const userR = risks.filter(i => !isBase(i)), baseR = risks.filter(isBase), local = Object.keys(S.localBad);
      const bt = q('blocks');
      if (bt) {
        bt.hidden = !blocks.length && !local.length;
        bt.innerHTML = (blocks.length ? `<b>有 ${blocks.length} 个拦截级问题，修正后才能继续生成：</b><ul>${blocks.map(i => li(i, true)).join('')}</ul>` : '') +
          (local.length ? `<b>以下参数的填写值不合法：</b><ul>${local.map(k => `<li class="b">${esc(rec(k).label || k)}：${esc(S.localBad[k])}</li>`).join('')}</ul>` : '');
      }
      const hz = q('hints'), wasOpen = hz ? hz.open : false;
      if (hz) {
        hz.hidden = !risks.length;
        hz.open = wasOpen;
        q('hintsum').textContent = `提示 ${risks.length} 条（与你修改的参数相关 ${userR.length} 条，命中官方配置自带 ${baseR.length} 条），点击展开`;
        q('hintlist').innerHTML = userR.map(i => li(i, true)).join('') + baseR.map(i => `<li class="k">${esc(i.id)}：${esc(i.msg)}</li>`).join('');
      }
      m.querySelectorAll('[data-iss]').forEach(el => {
        const key = el.dataset.iss;
        const list = iss.filter(i => rawRowOf(i) === null && fieldKeyOf(i) === key);
        const show = list.filter(i => i.level === 'BLOCK' || !isBase(i) || S.expert);
        el.innerHTML = show.map(i => `<div class="${i.level === 'BLOCK' ? 'b' : (isBase(i) ? 'k' : 'w')}">${i.level === 'BLOCK' ? '【拦截】' : '【提示】'}${esc(i.id)}：${esc(i.msg)}</div>`).join('');
        const f = el.closest('.kt-field');
        if (f) f.classList.toggle('bad', !!(S.localBad[key] || list.some(i => i.level === 'BLOCK')));
        const vb = m.querySelector(`[data-vb="${CSS.escape(key)}"]`);
        if (vb) {
          const nb = list.filter(i => i.level === 'BLOCK').length, nr = list.filter(i => i.level !== 'BLOCK').length;
          vb.innerHTML = !S.expert ? '' : (nb ? `<span class="kt-tag blk">拦截 ${nb}</span>` : nr ? `<span class="kt-tag wrn">提示 ${nr}</span>` : `<span class="kt-tag ok">通过</span>`);
        }
      });
      // "其他参数"每一行：内核的拦截原因原样显示
      S.raw.forEach((row, i) => {
        const el = m.querySelector(`[data-issrow="${i}"]`);
        if (el) el.innerHTML = iss.filter(x => rawRowOf(x) === i).map(x => `<div class="${x.level === 'BLOCK' ? 'b' : 'w'}">${x.level === 'BLOCK' ? '【拦截】' : '【提示】'}${esc(x.msg)}</div>`).join('');
      });
      // 组头右侧：拓扑两层核对等不属于单个字段的结果
      m.querySelectorAll('[data-gs]').forEach(el => {
        const g = el.dataset.gs;
        const inG = x => rawRowOf(x) === null && groupOf(x) === g && !(x.keys || []).some(k => !!param(k));
        const nb = iss.filter(x => x.level === 'BLOCK' && inG(x)).length;
        const nr = iss.filter(x => x.level !== 'BLOCK' && inG(x) && (!isBase(x) || S.expert)).length;
        el.innerHTML = (nb ? `<span class="b">${nb} 个拦截</span>` : '') + (nb && nr ? ' · ' : '') + (nr ? `<span class="w">${nr} 条提示</span>` : '');
      });
      const at = q('auto');
      if (at) {
        at.hidden = !S.auto.length;
        const seen = new Map();     // 同一项内核按实例各记一条，这里合并显示
        S.auto.forEach(a => { const k = `${a.key}|${a.target}|${JSON.stringify(a.from)}|${JSON.stringify(a.to)}|${a.reason}`; seen.set(k, (seen.get(k) || 0) + 1); });
        const items = [...seen.entries()].map(([k, n]) => { const [key, target, from, to, reason] = k.split('|'); return { key, target, from, to, reason, n }; });
        at.innerHTML = items.length ? `<b>修改并行度后，内核已自动改写以下 ${items.length} 项：</b><ul>${items.map(a => {
          const name = a.key && S.byKey[a.key] ? rec(a.key).label : (a.key || a.target || '');
          return `<li>${esc(name)}：${esc(fmt(JSON.parse(a.from)))} → <b>${esc(fmt(JSON.parse(a.to)))}</b>${a.reason && a.reason !== 'undefined' ? '（' + esc(a.reason) + '）' : ''}${a.n > 1 ? '（' + a.n + ' 个实例）' : ''}</li>`;
        }).join('')}</ul>` : '';
      }
      const ds = q('diffsum'), mk = modKeys();
      if (ds) {
        const items = mk.map(k => `${esc(param(k).label)}${modSides(k).map(s => ' ' + sideName(s) + ' ' + fmt(dispVal(k, s))).join('、')}`);
        ds.innerHTML = (mk.length ? `已修改 <b>${mk.length}</b> 个参数：${items.join('；')}` : '所有参数均与命中的官方配置相同') + (S.raw.length ? `；另追加了 ${S.raw.length} 条其他参数` : '');
      }
      if (opts.issueBar) renderIssueBar();
      opts.onBlockChange && opts.onBlockChange(blocked());
    }
    function renderIssueBar() {
      const el = opts.issueBar, iss = S.issues;
      const blocks = iss.filter(i => i.level === 'BLOCK'), userR = iss.filter(i => i.level !== 'BLOCK' && !isBase(i));
      const link = i => { const k = (i.keys || []).find(x => !!param(x)); return `<a class="${i.level === 'BLOCK' ? 'b' : 'w'}"${k ? ` data-loc="${esc(k)}"` : ''}>${esc(i.msg)}</a>`; };
      el.hidden = !S.preview;
      el.classList.add('kt-vbar');
      el.innerHTML = !iss.length && !blocked() ? '<span class="ok">校验通过：没有拦截和提示</span>' :
        (blocks.length ? `<span class="b">拦截 ${blocks.length}</span>` : '<span class="ok">无拦截</span>') +
        `<span class="w">提示 ${iss.filter(i => i.level !== 'BLOCK').length} 条（与你修改的参数相关 ${userR.length}）</span>` +
        blocks.slice(0, 3).map(link).join('') + userR.slice(0, 3).map(link).join('');
    }
    function updateFieldMeta(key) {
      const f = S.mount.querySelector(`.kt-field[data-key="${CSS.escape(key)}"]`), p = param(key);
      if (!f || !p) return;
      f.classList.toggle('mod', isMod(key));
      let tag = f.querySelector('.kt-tag.chg');
      if (isMod(key) && !tag) { tag = document.createElement('span'); tag.className = 'kt-tag chg'; tag.textContent = '已修改'; f.querySelector('.kt-name').after(tag); }
      if (!isMod(key) && tag) tag.remove();
      const d = f.querySelector('[data-diff]');
      if (d) d.innerHTML = diffLine(p);
      renderIssues();
    }
    function locate(key) {
      const p = param(key);
      if (!p) return false;
      S.open[p.group] = true;
      const g = S.mount.querySelector(`.kt-group[data-g="${p.group}"]`);
      if (g) { g.querySelector('.kt-gbody').hidden = false; g.querySelector('.kt-caret').textContent = '▾'; }
      const f = S.mount.querySelector(`.kt-field[data-key="${CSS.escape(key)}"]`);
      if (f) { f.scrollIntoView({ block: 'center', behavior: 'smooth' }); f.classList.add('flash'); setTimeout(() => f.classList.remove('flash'), 900); }
      return true;
    }

    // ------------------------------------------------------------ 接口：预览命中、校验
    function reconcile(importMerge) {
      // 新场景下不再出现（或变成只读）的已改参数：明确告知已不生效；与新官方配置相同的改动不再算修改
      // 「已不生效」提示每次预览重建（D13）：只保留当前仍不出现的，参数重新出现时提示消失
      S.dropped = S.dropped.filter(d => { const q = param(d.key); return !q || q.tier !== 'editable' || isRO(q); });
      Object.keys(S.ov).forEach(k => {
        const o = S.ov[k], p = param(k), old = S.prevParams && S.prevParams[k];
        const wasMod = !old || Object.keys(o).some(s => !same(o[s], recipeSide(old, s)));
        if (!p || p.tier !== 'editable' || isRO(p)) {
          if (wasMod) S.dropped.push({ key: k, label: rec(k).label || k, value: o.p !== undefined ? o.p : o.d });
          delete S.ov[k]; delete S.same[k];
          return;
        }
        const ps = valSides(p);
        Object.keys(o).forEach(s => { if (!ps.includes(s) || same(o[s], recipeSide(p, s))) delete o[s]; });
        if (!Object.keys(o).length) { delete S.ov[k]; delete S.same[k]; }
        // 并成单值只在导入应用路径做（导入的单值 = 两侧相同）；refresh 重取值时不再合并（D8：两侧各改各的会被并掉）
        else if (importMerge && isTwoCol(p) && S.same[k] === undefined && o.p !== undefined && o.d !== undefined) S.same[k] = true;
      });
      S.dropped = S.dropped.filter((d, i, a) => a.findIndex(x => x.key === d.key) === i);
    }
    async function refresh(force) {
      let body;
      try { body = opts.baseBody(); } catch (e) { return false; }
      const sigB = JSON.stringify(body);
      if (!force && !S.stale && S.preview && sigB === S.baseSig) return true;
      const my = ++S.seq;
      S.stale = false;
      S.prevParams = {};
      (S.preview ? S.preview.params : []).forEach(p => { S.prevParams[p.key] = p; });
      // 预览：基础信息 + 只影响其它参数是否出现的两个键；其余已改的值由界面保留
      const t = read().tuning, ctxT = {};
      CONTEXT_KEYS.forEach(k => { if (t[k] !== undefined) ctxT[k] = t[k]; });
      let r;
      try { r = await call('/api/tuning/preview', Object.assign({}, body, { tuning: ctxT })); }
      catch (e) { r = { ok: false, errors: [e.message] }; }
      if (my !== S.seq) return false;
      const importMerge = S.importMerge;
      S.importMerge = false;
      S.baseSig = sigB;
      if (!r.ok) {
        S.preview = null; S.issues = []; S.auto = []; S.autoMap = {}; S.kernelBlocked = false;
        S.emptyMsg = r.errors && r.errors.length ? '调优参数需要先填完基础信息：' + r.errors.join('；') : '';
        render();
        return false;
      }
      S.preview = r;
      // 并列候选：用户选中的那条还在并列集合里才继续生效（随请求提交），否则回到默认命中
      if (r.recipe && r.recipe.recipe_id) {
        const pool = [r.recipe.recipe_id].concat(r.recipe.tied || []);
        if (!S.recipeSel || !pool.includes(S.recipeSel)) S.recipeSel = null;
      } else S.recipeSel = null;
      S.base = new Set((r.issues || []).map(sig));     // 基线：不改任何值时官方配置自己带来的提示
      reconcile(importMerge);
      render();
      if (!Object.keys(S.ov).length && !S.raw.length) {   // 没有任何改动：预览已带校验结果，不必再调校验接口
        // 没有用户改动时也要认预览里的拦截级问题（D2：旧镜像下连接器名不存在的 PARAM-ABSENT 是拦截级，
        // 不能因为"没有改动"就当作可生成）
        S.issues = r.issues || []; S.auto = []; S.autoMap = {};
        S.kernelBlocked = (r.issues || []).some(i => i.level === 'BLOCK'); S.dirty = false;
        renderIssues();
      } else await validate(true);
      opts.onChange && opts.onChange();
      return true;
    }
    async function validate(now) {
      if (!S.preview) return true;
      if (!now) { S.dirty = true; await new Promise(res => { clearTimeout(S.vTimer); S.vTimer = setTimeout(res, 300); }); }
      if (!S.preview) return true;
      const body = Object.assign({}, opts.baseBody(), read());
      const my = ++S.vseq;
      const pr = (async () => {
        let r;
        try { r = await call('/api/tuning/validate', body); }
        catch (e) { r = { ok: false, issues: [{ id: 'VALIDATE', layer: 1, level: 'BLOCK', keys: [], rules: [], msg: '校验接口调用失败：' + e.message }], auto_applied: [] }; }
        if (my !== S.vseq) return;
        S.issues = r.issues || [];
        S.kernelBlocked = !r.ok || S.issues.some(i => i.level === 'BLOCK');
        S.auto = r.auto_applied || [];
        S.autoMap = {};
        S.auto.forEach(a => {
          if (!a.key || !S.byKey[a.key]) return;
          const p = param(a.key);
          // 内核的自动改写记录不带侧别时：按参数在哪一侧存在来定（每节点 DP 改了，DP 总数就是那一侧重算的）
          const sides = a.side ? [a.side] : ((p && presentSides(p)) || ['p']).filter(x => !!x);
          const to = isObj(a.to) ? a.to : {};
          if (!isObj(a.to)) sides.forEach(sd => { to[sd] = a.to; });
          S.autoMap[a.key] = Object.assign({}, S.autoMap[a.key] || {}, to);
        });
        syncAutoInputs();
        renderIssues();
        S.dirty = false;
      })();
      S.validating = pr;
      return pr;
    }
    // 内核自动改写的值回显到输入框（22 号 §4.3：界面据此更新输入框）
    function syncAutoInputs() {
      Object.keys(S.autoMap).forEach(key => {
        const p = param(key);
        if (!p || p.tier !== 'editable') return;
        Object.keys(S.autoMap[key]).forEach(side => {
          const ctl = S.mount.querySelector(`[data-key="${CSS.escape(key)}"][data-side="${side}"]`);
          if (!ctl || document.activeElement === ctl || (S.ov[key] && S.ov[key][side] !== undefined)) return;
          const v = S.autoMap[key][side];
          if (ctl.tagName === 'SELECT') { const i = optionList(p).findIndex(x => same(x, v)); if (i >= 0) ctl.value = String(i); }
          else ctl.value = Array.isArray(v) ? v.join(',') : (v === null || v === undefined ? '' : v);
        });
      });
    }
    async function ensureValidated() {
      if (S.validating) await S.validating;
      if (S.dirty) await validate(true);
      return !blocked();
    }

    // ------------------------------------------------------------ 回填
    function tuningToOv(tuning) {
      const ov = {};
      Object.keys(tuning || {}).forEach(k => {
        const v = tuning[k];
        if (isObj(v)) {
          const o = {};
          ['p', 'd'].forEach(s => { if (v[s] !== undefined && v[s] !== null) o[s] = v[s]; });
          if (Object.keys(o).length) ov[k] = o;
        } else if (v !== undefined && v !== null) ov[k] = { p: v, d: v };
      });
      return ov;
    }
    function applyInput(inp) {
      S.ov = tuningToOv((inp || {}).tuning || {});
      S.same = {}; S.raw = JSON.parse(JSON.stringify((inp || {}).raw_args || [])); S.dropped = []; S.localBad = {};
      S.importMerge = true;   // 导入的单值 = 两侧相同：只在这条路径并成单列，refresh 重取值时不再合并（D8）
      return refresh(true);
    }
    function reset() {
      S.ov = {}; S.same = {}; S.raw = []; S.dropped = []; S.localBad = {}; S.autoMap = {}; S.auto = [];
      return refresh(true);
    }
    function setMode(mode) {
      S.expert = mode === 'expert';
      S.open = {};
      if (S.preview) { render(); opts.onChange && opts.onChange(); }
    }
    function baseChanged() {
      S.stale = true;
      clearTimeout(S.rTimer);
      if (S.preview) S.rTimer = setTimeout(() => refresh(), 400);
    }
    function enter() { return (!S.preview || S.stale) ? refresh(true) : Promise.resolve(true); }

    // ------------------------------------------------------------ 导出 / 导入（C 工作台）
    function download(name, text) {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    }
    async function exportProfile() {
      const body = Object.assign({}, opts.baseBody(), read());
      const r = await S.api('/api/tuning/export', body);
      const d = new Date(), p = n => String(n).padStart(2, '0');
      const model = String(body.model || 'model').replace(/[\\/:*?"<>|]/g, '_');
      download(`${model}_调优配置_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}.json`, JSON.stringify(r, null, 2));
      return r;
    }
    function closeModal() { const el = document.querySelector('.kt-modal'); if (el) el.remove(); }
    function importDialog(res) {
      closeModal();
      const name = k => (S.byKey[k] ? rec(k).label : k);
      const box = (title, n, rows) => `<div class="kt-box wrn"><b>${title}（${n}）</b>${n ? `<ul>${rows}</ul>` : '<div class="kt-note">无</div>'}</div>`;
      const el = document.createElement('div');
      el.className = 'kt-modal kt';
      el.innerHTML = `<div class="kt-mdlg"><h3>导入调优配置：先核对，再应用</h3>` +
        (res.warnings && res.warnings.length ? `<div class="kt-box wrn"><ul>${res.warnings.map(w => `<li>${esc(w)}</li>`).join('')}</ul></div>` : '') +
        `<div class="kt-cols3">` +
        box('与官方配置相同', res.same.length, res.same.map(k => `<li>${esc(name(k))}</li>`)) +
        box('与官方配置不同', res.diff.length, res.diff.map(d => `<li>${esc(name(d.key))}：官方配置为 ${esc(fmt(d.recipe_value))}，导入值为 ${esc(fmt(d.value))}</li>`)) +
        box('已拒绝', res.rejected.length, res.rejected.map(d => `<li>${esc(name(d.key))}：${esc(d.reason)}</li>`)) +
        `</div><div class="kt-note" style="margin-top:6px">导入的"其他参数" ${(res.input && res.input.raw_args || []).length} 条会一并应用；点"应用"后重新预览命中并校验。</div>` +
        `<div class="kt-mdft"><button type="button" class="ktb" data-act="apply">应用</button><button type="button" class="ktb" data-act="cancel">取消</button></div></div>`;
      document.body.appendChild(el);
      el.addEventListener('click', ev => {
        const b = ev.target.closest('[data-act]');
        if (!b) return;
        closeModal();
        if (b.dataset.act !== 'apply') return;
        S.ov = tuningToOv((res.input && res.input.tuning) || {});
        S.same = {}; S.raw = JSON.parse(JSON.stringify((res.input && res.input.raw_args) || [])); S.dropped = []; S.localBad = {}; S.autoMap = {};
        S.importMerge = true;   // 导入的单值 = 两侧相同：只在这条路径并成单列，refresh 重取值时不再合并（D8）
        if (opts.applyBaseContext) opts.applyBaseContext({ machine_model: res.input.machine_model, cards_per_node: res.input.cards_per_node });
        refresh(true);
      });
    }
    async function importProfile(file) {
      let profile;
      try { profile = JSON.parse(await file.text()); }
      catch (e) { alert('不是本工具导出的调优配置：文件不是合法的 JSON'); return null; }
      const r = await S.api('/api/tuning/import', { profile, input: opts.baseBody() });
      if (!r.ok) { alert(r.error || '不是本工具导出的调优配置'); return r; }
      importDialog(r);
      return r;
    }

    // ------------------------------------------------------------ 事件
    S.mount.addEventListener('click', ev => {
      const gt = ev.target.closest('[data-gt]');
      if (gt) {
        if (S.expert) return;                         // 专家模式：12 个分组全部展开
        const id = gt.dataset.gt, g = S.mount.querySelector(`.kt-group[data-g="${id}"]`);
        if (!g || g.classList.contains('na')) return;
        S.open[id] = !S.open[id];
        g.querySelector('.kt-gbody').hidden = !S.open[id];
        g.querySelector('.kt-caret').textContent = S.open[id] ? '▾' : '▸';
        return;
      }
      const loc = ev.target.closest('[data-loc]');
      if (loc) { ev.preventDefault(); locate(loc.dataset.loc); return; }
      const t = ev.target.closest('[data-act]');
      if (!t) return;
      const act = t.dataset.act;
      if (act === 'addraw') { S.raw.push({ scope: 'all', op: 'set', flag: '', value: '' }); render(); const f = S.mount.querySelector(`[data-row="${S.raw.length - 1}"] [data-rf=flag]`); if (f) f.focus(); return; }
      if (act === 'delraw') { S.raw.splice(+t.closest('[data-row]').dataset.row, 1); render(); opts.onChange && opts.onChange(); validate(); return; }
      if (act === 'reset') { reset(); return; }
      if (act === 'export') { exportProfile().catch(e => alert('导出失败：' + e.message)); return; }
      if (act === 'import') {
        const fi = document.createElement('input');
        fi.type = 'file'; fi.accept = '.json,application/json';
        fi.onchange = () => { if (fi.files && fi.files[0]) importProfile(fi.files[0]).catch(e => alert('导入失败：' + e.message)); };
        fi.click();
      }
    });
    S.mount.addEventListener('change', ev => {
      const t = ev.target;
      if (t.dataset.tied !== undefined) {           // 并列的官方配置：切换后按所选配置重新预览（recipe_id 随生成请求提交）
        if (t.value) { S.recipeSel = t.value; refresh(true); }
        return;
      }
      if (t.dataset.same !== undefined) {           // "两侧改为相同"：勾选把当前单值写给两侧；取消勾选恢复两列、两侧各取当前单值（D7）
        const key = t.dataset.same, v = dispVal(key, 'p');
        if (t.checked) S.same[key] = true;
        else delete S.same[key];
        S.ov[key] = { p: v, d: v };
        const p2 = param(key), ps2 = valSides(p2);   // 改回与官方配置相同的值不再算修改（D10）
        Object.keys(S.ov[key]).forEach(s => { if (!ps2.includes(s) || same(S.ov[key][s], recipeSide(p2, s))) delete S.ov[key][s]; });
        if (!Object.keys(S.ov[key]).length) delete S.ov[key];
        render(); opts.onChange && opts.onChange(); validate(true);
      }
    });
    S.mount.addEventListener('input', ev => {
      const t = ev.target;
      if (t.dataset.rf) onRawInput(t);
      else if (t.dataset.key) onParamInput(t);
    });
    function onParamInput(t) {
      const key = t.dataset.key, side = t.dataset.side, p = param(key);
      if (!p) return;
      const r = parse(p, t);
      if (r.v === INVALID) { S.localBad[key] = r.msg; delete S.ov[key]; }
      else {
        delete S.localBad[key]; setOverride(key, side, r.v);
        // 改回与官方配置相同的值（以及该参数不存在的一侧）不再算修改（D10）
        const p2 = param(key), ps2 = valSides(p2);
        Object.keys(S.ov[key] || {}).forEach(s2 => { if (!ps2.includes(s2) || same(S.ov[key][s2], recipeSide(p2, s2))) delete S.ov[key][s2]; });
        if (!Object.keys(S.ov[key] || {}).length) delete S.ov[key];
      }
      updateFieldMeta(key);
      opts.onChange && opts.onChange();
      if (CONTEXT_KEYS.includes(key)) { refresh(true); return; }    // 改了缓存层级 / 流水线并行度：其它参数是否出现会变
      validate();
    }
    function onRawInput(t) {
      const row = S.raw[+t.closest('[data-row]').dataset.row], f = t.dataset.rf;
      row[f] = f === 'flag' ? t.value.trim() : t.value;
      const el = t.closest('.kt-rawrow');
      if (f === 'flag' || f === 'op') {                // 已登记的参数：立即提示改用对应字段；禁改名单由内核校验后原样显示
        const bad = (row.op || 'set') !== 'env' ? S.regFlags[row.flag] : S.regEnvs[row.flag];
        el.classList.toggle('bad', !!(row.flag && bad));
        el.querySelector('[data-issrow]').innerHTML = row.flag && bad ? `<div class="b">该参数已在参数表登记，请改用「${esc(rec(bad).label || bad)}」的字段修改</div>` : '';
      }
      opts.onChange && opts.onChange();
      validate();
    }
    if (opts.issueBar) opts.issueBar.addEventListener('click', ev => {
      const a = ev.target.closest('[data-loc]');
      if (a) locate(a.dataset.loc);
    });

    // ------------------------------------------------------------ 结果页：与官方配置的差异项（分三组）
    function renderDiffHtml(plan) {
      const d = plan && plan.diff;
      if (!d) return '';
      const uniq = (arr, keyFn, html) => {
        const m = new Map();
        (arr || []).forEach(x => { const k = keyFn(x); if (!m.has(k)) m.set(k, { n: 0, x }); m.get(k).n++; });
        return [...m.values()].map(e => html(e.x, e.n)).join('');
      };
      const grp = (title, arr, keyFn, html) => `<div class="kt-box ${arr && arr.length ? '' : 'wrn'}"><b>${title}（${arr ? arr.length : 0}）</b>` +
        (arr && arr.length ? `<ul>${uniq(arr, keyFn, html)}</ul>` : '<div class="kt-note">无</div>') + '</div>';
      const name = k => (k && S.byKey[k] ? rec(k).label : k);
      const user = d.user || [];
      return `<div class="kt"><div class="kt-cols3 kt-diffbox">` +
        `<div class="kt-box ${user.length ? '' : 'wrn'}"><b>用户修改（${user.length}）</b>${user.length ? `<ul>${uniq(user, x => `${x.key}|${x.side}|${JSON.stringify(x.from)}|${JSON.stringify(x.to)}`,
          (x, n) => `<li>${esc(x.label || name(x.key))}${x.side ? '（' + sideName(x.side) + (n > 1 ? '，' + n + ' 个实例' : '') + '）' : ''}：${esc(fmt(x.from))} → <b>${esc(fmt(x.to))}</b></li>`)}</ul>` : '<div class="kt-note">无</div>'}</div>` +
        grp('原始命令行追加', d['user-raw'], x => `${x.scope}|${x.op}|${x.flag}|${x.value}`,
          (x, n) => `<li>${esc((SCOPES.find(s => s[0] === x.scope) || [x.scope])[1])} ${esc((OPS.find(o => o[0] === x.op) || [x.op])[1])} <span class="mono">${esc(x.flag)}</span>${x.value !== null && x.value !== undefined ? ' = ' + esc(x.value) : ''}${n > 1 ? '（' + n + ' 个实例）' : ''}</li>`) +
        grp('工具自动调整', d.auto, x => `${x.key}|${x.target}|${JSON.stringify(x.from)}|${JSON.stringify(x.to)}|${x.reason}`,
          (x, n) => `<li>${esc(name(x.key) || x.target || x.key)}：${esc(fmt(x.from))} → <b>${esc(fmt(x.to))}</b>${x.reason ? '（' + esc(x.reason) + '）' : ''}${n > 1 ? '（' + n + ' 处）' : ''}</li>`) +
        `</div></div>`;
    }

    render();
    return {
      read, refresh, validate, ensureValidated, applyInput, reset, setMode, baseChanged, enter,
      exportProfile, importProfile, locate, renderDiffHtml, blocked,
      isExpert: () => S.expert,
      modifiedCount: () => modKeys().length,
      hasPreview: () => !!S.preview,
      locateFirstBlock: () => { const b = S.issues.find(i => i.level === 'BLOCK' && (i.keys || []).some(k => !!param(k))); return b ? locate((b.keys || []).find(k => !!param(k))) : false; }
    };
  }

  global.TuningPanel = { create, PARAM_META_VERSION, GROUP_NAMES, fmt };
})(window);
