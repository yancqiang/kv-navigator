/* model_picker.js — 三级模型/量化 + recipe 候选（三页共享，一份实现）。
 *
 * 三个 UI 只传不同的默认模式：
 *   wizard  : mode='cards'  （推荐）
 *   smart   : mode='cards'  （推荐）
 *   workbench: mode='table'  （高级）
 * 每个页面都可在组件内切换 快速 / 推荐 / 高级 三档；不是三套代码。
 *
 * 依赖页面已有的 id：f_model、f_weight、f_server_type、f_nodes、f_p、f_d、f_cards、
 * f_machine、f_deploy、f_backend、f_image；新增隐藏字段 f_recipe_id、f_quant_tag。
 */
(function (global) {
  'use strict';

  var MODES = [['quick', '快速'], ['cards', '推荐'], ['table', '高级']];
  var DEPLOY = {single: '单机', multi_node: '多节点', pd: 'PD 分离'};
  var CSS_ID = 'kmp-style';

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
    });
  }
  function $(id) { return document.getElementById(id); }
  function val(id) { var e = $(id); return e ? String(e.value || '').trim() : ''; }
  function setVal(id, v) { var e = $(id); if (e) e.value = v == null ? '' : v; }
  function css() {
    if ($(CSS_ID)) return;
    var st = document.createElement('style');
    st.id = CSS_ID;
    st.textContent = [
      '.kmp{border:1px solid var(--line);border-radius:8px;padding:10px;background:var(--bg2);margin-top:6px}',
      '.kmp-head{display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:8px}',
      '.kmp-modes{display:flex;gap:2px;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:2px}',
      '.kmp-mode{border:0;background:transparent;color:var(--muted);font:inherit;font-size:11.5px;padding:3px 8px;border-radius:4px;cursor:pointer}',
      '.kmp-mode.on{background:var(--acc);color:#fff}',
      '.kmp-manual{font-size:11.5px;color:var(--muted);display:flex;gap:5px;align-items:center}',
      '.kmp-cascade{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px}',
      '.kmp-cascade select{width:100%}',
      '.kmp-status{font-size:11.5px;color:var(--muted);margin:6px 0}',
      '.kmp-list{display:grid;grid-template-columns:1fr 1fr;gap:6px;max-height:340px;overflow:auto}',
      '.kmp-card{border:1px solid var(--line);border-radius:7px;padding:8px;background:var(--panel);font-size:11.5px}',
      '.kmp-card.off{opacity:.55}',
      '.kmp-card h4{margin:0 0 4px;font-size:12.5px;display:flex;gap:5px;align-items:center;flex-wrap:wrap}',
      '.kmp-tag{font-size:10px;border:1px solid var(--line2);border-radius:9px;padding:0 5px;color:var(--muted)}',
      '.kmp-tag.ok{color:var(--pass);border-color:var(--pass)}',
      '.kmp-tag.warn{color:var(--warn);border-color:var(--warn)}',
      '.kmp-tag.bad{color:var(--fail);border-color:var(--fail)}',
      '.kmp-why{color:var(--warn);font-size:10.5px;margin:3px 0}',
      '.kmp-actions{display:flex;gap:5px;margin-top:6px}',
      '.kmp-actions button{font-size:11px;padding:3px 8px}',
      '.kmp-table{width:100%;border-collapse:collapse;font-size:11px}',
      '.kmp-table th,.kmp-table td{border-bottom:1px solid var(--line);padding:4px 5px;text-align:left;white-space:nowrap}',
      '.kmp-empty{grid-column:1/-1;color:var(--muted);padding:10px;font-size:11.5px}',
      '.kmp-ov{position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:9999;display:flex;align-items:center;justify-content:center}',
      '.kmp-modal{background:var(--panel);border:1px solid var(--line2);border-radius:9px;max-width:760px;width:92%;max-height:86vh;overflow:auto;padding:14px}',
      '.kmp-modal h3{margin:0 0 8px;font-size:14px}',
      '.kmp-modal table{width:100%;border-collapse:collapse;font-size:11.5px}',
      '.kmp-modal td,.kmp-modal th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}',
      '.kmp-modal pre{white-space:pre-wrap;word-break:break-all;font-size:10.5px;background:var(--bg2);border:1px solid var(--line);border-radius:6px;padding:6px;max-height:220px;overflow:auto}',
      '.kmp-modal .row{display:flex;gap:8px;justify-content:flex-end;margin-top:10px}'
    ].join('');
    document.head.appendChild(st);
  }

  function indexCatalog(catalog) {
    var byRecipe = {}, byModel = {};
    (catalog || []).forEach(function (fam) {
      (fam.models || []).forEach(function (m) {
        m.family = fam.key;
        var recs = [];
        (m.quants || []).forEach(function (q) {
          (q.recipes || []).forEach(function (r) {
            var row = Object.assign({}, r, {
              family: fam.key, family_label: fam.label, model_key: m.key,
              model_label: m.label, quant_key: q.key, quant_base: q.base,
              canonical_model_string: m.canonical_model_string
            });
            byRecipe[row.recipe_id] = row;
            recs.push(row);
          });
        });
        (m.model_strings || []).forEach(function (s) { byModel[String(s).toLowerCase()] = m; });
        byModel[String(m.key).toLowerCase()] = m;
      });
    });
    return {byRecipe: byRecipe, byModel: byModel};
  }

  function create(opts) {
    css();
    var mount = opts.mount;
    if (!mount) throw new Error('ModelPicker: mount missing');
    var catalog = opts.meta && opts.meta.recipe_catalog || [];
    var idx = indexCatalog(catalog);
    var mode = opts.mode || 'cards';
    try { mode = localStorage.getItem('model_picker_mode') || mode; } catch (e) { /* ignore */ }
    var S = {family: '', model: '', base: '', manual: !catalog.length, candidates: [],
             selected: null, loading: false, error: '', ctx: {}};
    var timer = null;

    if (!$('f_recipe_id')) {
      var h1 = document.createElement('input'); h1.type = 'hidden'; h1.id = 'f_recipe_id';
      (mount.parentNode || mount).appendChild(h1);
    }
    if (!$('f_quant_tag')) {
      var h2 = document.createElement('input'); h2.type = 'hidden'; h2.id = 'f_quant_tag';
      (mount.parentNode || mount).appendChild(h2);
    }

    function fams() { return catalog; }
    function famObj(key) { return catalog.find(function (f) { return f.key === key; }); }
    function modelObj() { var f = famObj(S.family); return f && (f.models || []).find(function (m) { return m.key === S.model; }); }
    function bases() {
      var m = modelObj();
      return m ? (m.bases || []) : [];
    }
    function countNodes() {
      var n = 0;
      var t = $('f_nodes');
      if (t) n = String(t.value || '').split(/\r?\n/).filter(function (x) { return x.trim(); }).length;
      if (val('f_deploy') === 'pd') {
        var p = $('f_p'), d = $('f_d');
        var pn = p ? String(p.value || '').split(/\r?\n/).filter(function (x) { return x.trim(); }).length : 0;
        var dn = d ? String(d.value || '').split(/\r?\n/).filter(function (x) { return x.trim(); }).length : 0;
        if (pn || dn) n = pn + dn;
      }
      return n || null;
    }
    function context() {
      return {
        series: val('f_server_type') || null,
        nodes: countNodes(),
        cards_per_node: parseInt(val('f_cards'), 10) || null,
        machine_model: val('f_machine') || null,
        backend: val('f_backend') || null,
        deploy: val('f_deploy') === 'pd' ? 'pd' : null
      };
    }

    function renderShell() {
      mount.innerHTML = '<div class="kmp">' + [
        '<div class="kmp-head">',
        '  <div class="kmp-modes">' + MODES.map(function (m) {
          return '<button type="button" class="kmp-mode' + (mode === m[0] ? ' on' : '') + '" data-mode="' + m[0] + '">' + m[1] + '</button>';
        }).join('') + '</div>',
        '  <label class="kmp-manual"><input type="checkbox" data-manual' + (S.manual ? ' checked' : '') + '>手动输入模型</label>',
        '</div>',
        '<div class="kmp-cascade" ' + (S.manual ? 'hidden' : '') + '>',
        '  <select data-k="family"></select><select data-k="model"></select><select data-k="base"></select>',
        '</div>',
        '<div class="kmp-status" data-status></div>',
        '<div class="kmp-list" data-list></div>'
      ].join('') + '</div>';
      var fm = $('f_model');
      if (fm) fm.style.display = S.manual ? '' : 'none';
      mount.querySelectorAll('[data-mode]').forEach(function (b) {
        b.addEventListener('click', function () {
          mode = b.getAttribute('data-mode');
          try { localStorage.setItem('model_picker_mode', mode); } catch (e) { /* ignore */ }
          renderShell();
        });
      });
      var man = mount.querySelector('[data-manual]');
      if (man) man.addEventListener('change', function () { setManual(man.checked); });
      ['family', 'model', 'base'].forEach(function (k) {
        var el = mount.querySelector('[data-k="' + k + '"]');
        el.addEventListener('change', function () {
          if (k === 'family') { S.family = el.value; S.model = ''; S.base = ''; }
          if (k === 'model') { S.model = el.value; S.base = ''; }
          if (k === 'base') { S.base = el.value; }
          S.selected = null;
          setVal('f_recipe_id', ''); setVal('f_quant_tag', S.base || '');
          var m = modelObj();
          if (m && m.canonical_model_string) setVal('f_model', m.canonical_model_string);
          renderShell();
          load();
          if (opts.onChange) opts.onChange(null);
        });
      });
      renderSelects();
      renderStatus();
      renderList();
    }

    function renderSelects() {
      var fs = mount.querySelector('[data-k="family"]');
      var ms = mount.querySelector('[data-k="model"]');
      var bs = mount.querySelector('[data-k="base"]');
      if (!fs) return;
      fs.innerHTML = fams().map(function (f) {
        return '<option value="' + esc(f.key) + '">' + esc(f.label || f.key) + '</option>';
      }).join('') || '<option value="">（无 catalog）</option>';
      if (!S.family && fams().length) S.family = fams()[0].key;
      fs.value = S.family;
      var f = famObj(S.family);
      var models = f ? (f.models || []) : [];
      ms.innerHTML = models.map(function (m) {
        return '<option value="' + esc(m.key) + '">' + esc(m.label || m.key) + '</option>';
      }).join('') || '<option value="">（无模型）</option>';
      if (!S.model && models.length) S.model = models[0].key;
      ms.value = S.model;
      var bsList = bases();
      bs.innerHTML = bsList.map(function (b) {
        var n = ((modelObj() || {}).quants || []).filter(function (q) { return q.base === b; })
          .reduce(function (a, q) { return a + (q.recipes || []).length; }, 0);
        return '<option value="' + esc(b) + '">' + esc(b) + '（' + n + '）</option>';
      }).join('') || '<option value="">（无量化档）</option>';
      if (!S.base && bsList.length) S.base = bsList[0];
      bs.value = S.base;
      if (!S.manual) {
        if (!val('f_quant_tag')) setVal('f_quant_tag', S.base || '');
        if (!val('f_model')) setVal('f_model', (modelObj() || {}).canonical_model_string || '');
      }
    }

    function setManual(on) {
      S.manual = !!on;
      if (S.manual) {
        S.selected = null;
        setVal('f_recipe_id', ''); setVal('f_quant_tag', '');
      }
      var cas = mount.querySelector('.kmp-cascade');
      if (cas) cas.hidden = S.manual;
      renderShell();
      if (!S.manual) load();
      if (opts.onChange) opts.onChange(null);
    }

    function renderStatus() {
      var st = mount.querySelector('[data-status]');
      if (!st) return;
      if (S.manual) { st.textContent = '手动输入模式：在下方模型名/权重路径直接填写；不再按知识库配方筛选。'; return; }
      if (S.loading) { st.textContent = '正在匹配 recipe…'; return; }
      if (S.error) { st.textContent = '候选加载失败：' + S.error; return; }
      var c = S.candidates || [];
      var direct = c.filter(function (x) { return x.direct_usable; }).length;
      var eligible = c.filter(function (x) { return x.eligible; }).length;
      st.textContent = '候选 ' + c.length + ' 条：可直接选用 ' + direct + ' 条，可调整后选用 ' + eligible + ' 条。' +
        (S.selected ? ' 已选：' + S.selected.recipe_id : '');
    }

    function badges(r) {
      var out = [];
      out.push('<span class="kmp-tag">' + esc(DEPLOY[r.deploy] || r.deploy || '—') + '</span>');
      out.push('<span class="kmp-tag">' + esc(r.nodes) + ' 台</span>');
      if (r.backend) out.push('<span class="kmp-tag">' + esc(r.backend) + '</span>');
      if (r.pooled) out.push('<span class="kmp-tag ok">已池化</span>');
      out.push('<span class="kmp-tag">' + esc(r.series || '') + '</span>');
      if (r.checkpoint && r.checkpoint !== 'default') out.push('<span class="kmp-tag">' + esc(r.checkpoint) + '</span>');
      return out.join('');
    }

    function reasons(r) {
      if (!r.reasons || !r.reasons.length) return '';
      return '<div class="kmp-why">' + esc(r.reasons.map(function (x) { return x.msg || x.code; }).join('；')) + '</div>';
    }

    function renderList() {
      var box = mount.querySelector('[data-list]');
      if (!box) return;
      if (S.manual) { box.innerHTML = ''; return; }
      var c = (S.candidates || []);
      if (!c.length) {
        box.innerHTML = '<div class="kmp-empty">当前模型/代次/台数下没有 recipe。' +
          '可尝试：放宽量化档、切换代次、或手动输入模型。</div>';
        return;
      }
      if (mode === 'quick') return renderQuick(box, c);
      if (mode === 'table') return renderTable(box, c);
      return renderCards(box, c);
    }

    function actionBtns(r) {
      var use = r.direct_usable ? '' : ' disabled';
      return '<div class="kmp-actions"><button type="button" data-use="' + esc(r.recipe_id) + '"' + use + '>选用此配方</button>' +
        '<button type="button" data-detail="' + esc(r.recipe_id) + '">详情</button></div>';
    }

    function renderCards(box, c) {
      box.innerHTML = c.map(function (r) {
        var cls = 'kmp-card' + (r.eligible ? '' : ' off');
        return '<div class="' + cls + '"><h4>' + esc(r.model_key || '') + ' · ' + esc(r.quant_base || '') +
          (r.checkpoint && r.checkpoint !== 'default' ? ' <span class="kmp-tag">' + esc(r.checkpoint) + '</span>' : '') +
          '</h4><div>' + badges(r) + '</div>' + reasons(r) +
          '<div class="mono" style="font-size:10px;opacity:.7;margin-top:3px">' + esc(r.recipe_id) + '</div>' +
          actionBtns(r) + '</div>';
      }).join('');
      bindActions(box);
    }

    function renderQuick(box, c) {
      var eligible = c.filter(function (r) { return r.eligible; });
      var opts = eligible.map(function (r) {
        return '<option value="' + esc(r.recipe_id) + '">' + esc(r.model_key + ' · ' + r.quant_base +
          ' · ' + (DEPLOY[r.deploy] || r.deploy) + ' · ' + r.nodes + '台' +
          (r.backend ? ' · ' + r.backend : '') + (r.direct_usable ? '' : '（需调整）')) + '</option>';
      }).join('');
      box.innerHTML = '<div class="kmp-empty" style="padding:0">' +
        (opts ? '<select data-quick>' + opts + '</select><div class="kmp-actions"><button type="button" data-quick-use>选用此配方</button><button type="button" data-quick-detail>详情</button></div>'
              : '没有可用的 recipe；可切换到“推荐/高级”或手动输入。') + '</div>';
      var sel = box.querySelector('[data-quick]');
      var use = box.querySelector('[data-quick-use]');
      if (use) use.addEventListener('click', function () {
        var r = (S.candidates || []).find(function (x) { return x.recipe_id === (sel && sel.value); });
        if (r) choose(r);
      });
      var det = box.querySelector('[data-quick-detail]');
      if (det) det.addEventListener('click', function () {
        var r = (S.candidates || []).find(function (x) { return x.recipe_id === (sel && sel.value); });
        if (r) detail(r);
      });
    }

    function renderTable(box, c) {
      box.innerHTML = '<table class="kmp-table"><thead><tr><th>recipe</th><th>模型</th><th>量化</th><th>形态</th><th>台数</th><th>后端</th><th>池</th><th>状态</th><th></th></tr></thead><tbody>' +
        c.map(function (r) {
          var state = r.direct_usable ? '<span class="kmp-tag ok">可选用</span>' :
            (r.eligible ? '<span class="kmp-tag warn">需调整</span>' : '<span class="kmp-tag bad">不适用</span>');
          return '<tr><td class="mono">' + esc(r.recipe_id) + '</td><td>' + esc(r.model_key || '') + '</td><td>' + esc(r.quant_base || '') +
            (r.checkpoint && r.checkpoint !== 'default' ? ' · ' + esc(r.checkpoint) : '') + '</td><td>' + esc(DEPLOY[r.deploy] || r.deploy || '') +
            '</td><td>' + esc(r.nodes) + '</td><td>' + esc(r.backend || '—') + '</td><td>' + (r.pooled ? '是' : '否') + '</td><td>' + state +
            (reasons(r) ? '<div class="kmp-why">' + esc(r.reasons.map(function (x) { return x.msg || x.code; }).join('；')) + '</div>' : '') +
            '</td><td>' + actionBtns(r) + '</td></tr>';
        }).join('') + '</tbody></table>';
      bindActions(box);
    }

    function bindActions(box) {
      box.querySelectorAll('[data-use]').forEach(function (b) {
        b.addEventListener('click', function () {
          var r = (S.candidates || []).find(function (x) { return x.recipe_id === b.getAttribute('data-use'); });
          if (r) choose(r);
        });
      });
      box.querySelectorAll('[data-detail]').forEach(function (b) {
        b.addEventListener('click', function () {
          var r = (S.candidates || []).find(function (x) { return x.recipe_id === b.getAttribute('data-detail'); });
          if (r) detail(r);
        });
      });
    }

    function load() {
      if (S.manual) return;
      if (timer) clearTimeout(timer);
      timer = setTimeout(async function () {
        var ctx = context(); S.ctx = ctx;
        var q = new URLSearchParams();
        if (S.family) q.set('family', S.family);
        if (S.model) q.set('model', S.model);
        if (S.base) q.set('base', S.base);
        if (ctx.series) q.set('series', ctx.series);
        if (ctx.nodes) q.set('nodes', ctx.nodes);
        if (ctx.cards_per_node) q.set('cards_per_node', ctx.cards_per_node);
        if (ctx.machine_model) q.set('machine_model', ctx.machine_model);
        if (ctx.backend) q.set('backend', ctx.backend);
        if (ctx.deploy) q.set('deploy', ctx.deploy);
        S.loading = true; S.error = ''; renderStatus();
        try {
          var res = await opts.api('/api/recipes/candidates?' + q.toString());
          S.candidates = (res && res.candidates) || [];
          if (res && res.ok === false) S.error = res.error || '接口返回失败';
        } catch (e) {
          S.error = e && e.message ? e.message : String(e);
          S.candidates = [];
        } finally {
          S.loading = false;
          renderStatus(); renderList();
        }
      }, 180);
    }

    function overlay(html) {
      var ov = document.createElement('div'); ov.className = 'kmp-ov';
      ov.innerHTML = '<div class="kmp-modal">' + html + '</div>';
      ov.addEventListener('click', function (e) { if (e.target === ov) ov.remove(); });
      document.body.appendChild(ov);
      return ov;
    }

    function choose(r) {
      if (!r) return;
      if (!r.eligible) { alert('该配方与当前输入不匹配：' + (r.reasons || []).map(function (x) { return x.msg || x.code; }).join('；')); return; }
      if (!r.direct_usable) {
        alert('该配方不能直接选用：' + (r.reasons || []).map(function (x) { return x.msg || x.code; }).join('；') +
          '\n请先调整服务器数量/部署形态，或选择其他配方。');
        return;
      }
      var curDeploy = val('f_deploy') === 'pd' ? 'pd' : 'colocated';
      var targetDeploy = r.deploy === 'pd' ? 'pd' : 'colocated';
      var curBackend = val('f_backend');
      var curImage = val('f_image');
      var keepBackend = !r.backend || r.backend === curBackend;
      var rows = [];
      rows.push(['部署形态', curDeploy, targetDeploy]);
      rows.push(['池后端', curBackend || '—', (keepBackend ? curBackend || '—' : r.backend)]);
      rows.push(['镜像', curImage || '—', r.image || '—']);
      rows.push(['权重路径', val('f_weight') || '—', '保持不变；请确认与该配方 checkpoint 一致']);
      rows.push(['台数', String(context().nodes || '—'), String(r.nodes)]);
      var html = '<h3>选用配方：' + esc(r.recipe_id) + '</h3>' +
        '<div style="font-size:11.5px;color:var(--muted);margin-bottom:6px">确认后将应用以下变更；取消则零改动。</div>' +
        '<table><thead><tr><th>项</th><th>当前</th><th>选用后</th></tr></thead><tbody>' +
        rows.map(function (x) { return '<tr><td>' + esc(x[0]) + '</td><td>' + esc(x[1]) + '</td><td>' + esc(x[2]) + '</td></tr>'; }).join('') +
        '</tbody></table>' +
        (r.backend && r.backend !== curBackend ? '<label style="display:block;margin-top:8px;font-size:11.5px"><input type="checkbox" data-keep-backend> 保留我填的池后端（可能与该配方不一致）</label>' : '') +
        '<div class="row"><button type="button" data-cancel>取消</button><button type="button" data-ok>应用</button></div>';
      var ov = overlay(html);
      ov.querySelector('[data-cancel]').addEventListener('click', function () { ov.remove(); });
      var keep = ov.querySelector('[data-keep-backend]');
      ov.querySelector('[data-ok]').addEventListener('click', function () {
        setVal('f_recipe_id', r.recipe_id);
        setVal('f_quant_tag', r.quant_base || '');
        setVal('f_model', r.model_string || r.canonical_model_string || '');
        setVal('f_model_sel', r.model_string || '');
        setVal('f_deploy', targetDeploy);
        if (!keep || !keep.checked) {
          if (r.backend) setVal('f_backend', r.backend);
        }
        if (r.image) setVal('f_image', r.image);
        S.selected = r;
        ov.remove();
        renderStatus();
        if (opts.onChange) opts.onChange(r);
      });
    }

    function detail(r) {
      opts.api('/api/recipes/detail?recipe_id=' + encodeURIComponent(r.recipe_id)).then(function (d) {
        if (!d || d.ok === false) { alert((d && d.error) || '详情读取失败'); return; }
        var inst = (d.instances || []).map(function (i) {
          return '<tr><td>' + esc(i.name) + '</td><td>' + esc(i.role) + '</td><td>' + esc(i.node) + '</td><td><pre>' +
            esc((i.argv || []).join(' ')) + '</pre><pre>' + esc(JSON.stringify(i.env || {}, null, 2)) + '</pre></td></tr>';
        }).join('');
        var html = '<h3>' + esc(r.recipe_id) + '</h3>' +
          '<div style="font-size:11.5px;color:var(--muted)">模型 ' + esc(d.model) + ' · 镜像 ' + esc(d.image) + ' · 代次 ' + esc(d.series) +
          ' · 形态 ' + esc(DEPLOY[d.deploy] || d.deploy) + '</div>' +
          '<div style="font-size:11px;margin:6px 0">出处：' + esc((d.source && (d.source.href || d.source.label)) || '未标注') + '</div>' +
          '<table><thead><tr><th>实例</th><th>角色</th><th>节点</th><th>argv / env</th></tr></thead><tbody>' + inst + '</tbody></table>' +
          '<div class="row"><button type="button" data-close>关闭</button></div>';
        var ov = overlay(html);
        ov.querySelector('[data-close]').addEventListener('click', function () { ov.remove(); });
      }).catch(function (e) { alert('详情读取失败：' + (e.message || e)); });
    }

    function applyInput(inp) {
      inp = inp || {};
      var rid = String(inp.recipe_id || '').trim();
      var qt = String(inp.quant_tag || '').trim();
      var model = String(inp.model || '').trim();
      if (rid && idx.byRecipe[rid]) {
        var r = idx.byRecipe[rid];
        S.family = r.family; S.model = r.model_key; S.base = r.quant_base;
        S.manual = false; S.selected = r;
        setVal('f_recipe_id', rid); setVal('f_quant_tag', qt || r.quant_base || '');
        if (!model) setVal('f_model', r.model_string || '');
      } else if (model) {
        var m = idx.byModel[model.toLowerCase()] ||
          idx.byModel[model.split('/').pop().toLowerCase()];
        if (m) {
          S.family = m.family; S.model = m.key; S.base = qt || (m.bases || [])[0] || '';
          S.manual = false; S.selected = null;
          setVal('f_recipe_id', ''); setVal('f_quant_tag', qt || S.base);
        } else {
          S.manual = true; S.selected = null;
          setVal('f_recipe_id', ''); setVal('f_quant_tag', '');
        }
      } else {
        S.manual = !catalog.length;
      }
      renderShell();
      if (!S.manual) load();
      if (opts.onChange) opts.onChange(null);
    }

    function clear() {
      S.family = ''; S.model = ''; S.base = ''; S.selected = null; S.candidates = []; S.error = '';
      setVal('f_recipe_id', ''); setVal('f_quant_tag', '');
      S.manual = !catalog.length;
      renderShell();
      if (!S.manual) load();
      if (opts.onChange) opts.onChange(null);
    }

    // 基础信息变化 → 重新算候选（节点/代次/卡数/机型/后端）
    ['f_server_type', 'f_cards', 'f_machine', 'f_nodes', 'f_p', 'f_d', 'f_backend', 'f_deploy'].forEach(function (id) {
      var el = $(id); if (!el) return;
      el.addEventListener(el.tagName === 'SELECT' ? 'change' : 'input', function () { if (!S.manual) load(); });
    });
    // 手输模型 → 退出三级，避免“三级空 + 模型有值”的幽灵态
    var mi = $('f_model');
    if (mi) mi.addEventListener('input', function () {
      if (!mi.value) return;
      if (!S.manual) { S.manual = true; S.selected = null; setVal('f_recipe_id', ''); setVal('f_quant_tag', ''); renderShell(); }
    });

    renderShell();
    if (!S.manual) load();

    return {applyInput: applyInput, clear: clear, refresh: load,
            state: function () { return {recipe_id: val('f_recipe_id'), quant_tag: val('f_quant_tag'), selected: S.selected}; }};
  }

  global.ModelPicker = {create: create};
})(window);
