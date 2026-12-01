/* 封样工业试件检验面板：原证、处置状态机、拆封回证合查。 */
(function () {
  const $ = (id) => document.getElementById(id);
  let activeInspection = null;

  const DEFAULT_BOXES = {
    left: { bounds: [2, 6, 2, 8, 1, 4], label: '左腔原位框' },
    right: { bounds: [2, 6, 2, 8, 10, 14], label: '右腔原位框' },
    marker1: { bounds: [0, 2, 0, 2, 0, 2], label: '外标1' },
    marker2: { bounds: [10, 12, 12, 14, 14, 16], label: '外标2' },
  };

  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text !== undefined && text !== null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }

  async function postSealed(suffix, data) {
    const response = await fetch('/core/projects/' + project.id + suffix, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revision: project.revision, ...data }),
    });
    const value = await response.json();
    if (!response.ok) throw Error(value.error || response.statusText);
    project = value.project;
    render();
    return value.result;
  }

  function busy(fn) {
    return action(async () => {
      try { await fn(); } catch (error) { notify(error.message, true); }
    });
  }

  const STATUS_TEXT = {
    determined: '唯一确证（原片即可定）',
    ambiguous_discrete: '多解：存在多个离散解释',
    ambiguous_continuous: '连续不唯一：粉比例仍有连续区间',
    infeasible: '联合无解',
  };
  const KIND_LABEL = { low: '低档', high: '高档' };
  const CAVITY_LABEL = { left: '左腔', right: '右腔' };

  function renderReadings(insp) {
    const wrap = el('div', undefined, 'sealed-block');
    wrap.append(el('h3', '两档实读与原框'));
    const table = el('table');
    const head = el('tr');
    ['档位', '框', '完整', '有效/总体素', '原强度均值（实码）', '台架读数（/100）'].forEach((h) => head.append(el('th', h)));
    const thead = el('thead');
    thead.append(head);
    table.append(thead);
    const body = el('tbody');
    for (const level of ['low', 'high']) {
      for (const kind of ['left', 'right', 'marker1', 'marker2']) {
        const rec = insp.box_readings[level][kind];
        const tr = el('tr');
        tr.append(el('td', KIND_LABEL[level]));
        tr.append(el('td', rec.label || kind));
        tr.append(el('td', rec.complete ? '是' : '否（留缺）'));
        tr.append(el('td', rec.valid_voxels + '/' + rec.total_voxels));
        tr.append(el('td', rec.raw_code === null ? '—' : Number(rec.raw_code).toFixed(6)));
        tr.append(el('td', rec.reading === null ? '—' : Number(rec.reading).toFixed(6)));
        body.append(tr);
      }
    }
    table.append(body);
    wrap.append(table);
    return wrap;
  }

  function renderAnalysis(insp) {
    const a = insp.analysis;
    const wrap = el('div', undefined, 'sealed-block');
    wrap.append(el('h3', '联合解释（共用 p，t_L+t_R=1）'));
    const banner = el('p', STATUS_TEXT[a.status] || a.status, 'sealed-status ' + a.status);
    wrap.append(banner);

    if (a.single_level_plausible_but_joint_impossible) {
      wrap.append(el('p', '⚠ 单看各档都合理，但合起来不可能：没有任何 (p,t_L,t_R) 能同时解释两档读数。', 'sealed-warn'));
    }
    const j = a.joint;
    if (j.reason) wrap.append(el('p', '判定说明：' + j.reason, 'sealed-note'));

    if (j.solutions && j.solutions.length) {
      const table = el('table');
      const hr = el('tr');
      ['粉比例 p', '左腔装填率 t_L', '右腔装填率 t_R'].forEach((h) => hr.append(el('th', h)));
      table.append(el('thead')).querySelector('thead').append(hr);
      const tb = el('tbody');
      j.solutions.forEach((s) => {
        const tr = el('tr');
        tr.append(el('td', Number(s.p).toFixed(6)), el('td', Number(s.t_left).toFixed(6)), el('td', Number(s.t_right).toFixed(6)));
        tb.append(tr);
      });
      table.append(tb);
      wrap.append(table);
    }
    if (j.continuous) {
      const c = j.continuous;
      wrap.append(el('p', 'p 连续区间：[' + c.p_interval.map((v) => Number(v).toFixed(6)).join(', ') + ']'));
      const table = el('table');
      const hr = el('tr');
      ['端点', 'p', 't_L', 't_R'].forEach((h) => hr.append(el('th', h)));
      table.append(el('thead')).querySelector('thead').append(hr);
      const tb = el('tbody');
      c.endpoint_solutions.forEach((s, i) => {
        const tr = el('tr');
        tr.append(el('td', i === 0 ? '区间起点' : '区间终点'), el('td', Number(s.p).toFixed(6)),
          el('td', s.t_left === null ? '自由' : Number(s.t_left).toFixed(6)),
          el('td', s.t_right === null ? '自由' : Number(s.t_right).toFixed(6)));
        tb.append(tr);
      });
      table.append(tb);
      wrap.append(table);
    }

    const lv = el('div', undefined, 'sealed-block');
    lv.append(el('h3', '单档核验'));
    for (const level of ['low', 'high']) {
      const item = a.per_level[level];
      const text = KIND_LABEL[level] + '：' + ({
        plausible: '单档自洽 ' + JSON.stringify(item.implied && {
          p: Number(item.implied.p).toFixed(4), t_L: Number(item.implied.t_left).toFixed(4), t_R: Number(item.implied.t_right).toFixed(4),
        }),
        infeasible: '单档即不合理：' + item.reason,
        incomplete: '留缺：' + item.reason,
      }[item.status]);
      lv.append(el('p', text, 'sealed-note'));
    }
    wrap.append(lv);
    return wrap;
  }

  function renderDisposition(insp) {
    const wrap = el('div', undefined, 'sealed-block');
    wrap.append(el('h3', '真实处置（计划拆不等于已拆）'));
    wrap.append(el('p', '当前状态：' + ({
      sealed: '原封 sealed', planned_break: '计划拆封 planned_break（仍按原封对待）', broken: '已实际拆封 broken（原封状态不可再交）',
    }[insp.disposition.state]), 'sealed-status ' + insp.disposition.state));
    const history = el('ul');
    insp.disposition.history.forEach((h) => {
      history.append(el('li', h.state + ' · ' + new Date(h.time * 1000).toLocaleString() + (h.note ? ' · ' + h.note : '')));
    });
    wrap.append(history);

    const row = el('div', undefined, 'sealed-actions');
    const snapBtn = el('button', '保存检查快照（固定两档实读与原框）');
    snapBtn.onclick = busy(() => postSealed('/sealed/inspections/' + insp.id + '/snapshot', { name: '封样原证快照 ' + new Date().toLocaleTimeString() }));
    row.append(snapBtn);
    if (insp.original_snapshot_id) row.append(el('span', '已固定快照 ' + insp.original_snapshot_id.slice(0, 8), 'sealed-note'));

    if (insp.disposition.state !== 'broken') {
      const hand = el('button', '原封交接下一班（配方待查）');
      hand.onclick = busy(() => postSealed('/sealed/inspections/' + insp.id + '/handover', { note: '整件原封，待查原配方' }));
      row.append(hand);
      if (insp.disposition.state === 'sealed') {
        const plan = el('button', '登记计划拆封（不改变原封）');
        plan.onclick = busy(() => postSealed('/sealed/inspections/' + insp.id + '/plan-break', { note: '拟用原夹具复拍' }));
        row.append(plan);
      }
      const brk = el('button', '确认实际拆封（一次性封片已拆）');
      brk.className = 'danger';
      brk.onclick = busy(() => postSealed('/sealed/inspections/' + insp.id + '/mark-broken', { note: '实际拆封登记' }));
      row.append(brk);
    }
    wrap.append(row);
    return wrap;
  }

  function renderReturn(insp) {
    const wrap = el('div', undefined, 'sealed-block');
    wrap.append(el('h3', '拆封回证（独立新体，原夹具校准档）'));
    if (insp.disposition.state !== 'broken') {
      wrap.append(el('p', '仅在实际拆封后开放；当前未拆，不能登记回体。', 'sealed-note'));
      return wrap;
    }
    const select = el('select');
    project.volumes.forEach((v) => {
      const opt = el('option', v.name + ' · ' + v.id.slice(0, 8));
      opt.value = v.id;
      select.append(opt);
    });
    const btn = el('button', '登记回体并合查');
    btn.onclick = busy(async () => {
      await postSealed('/sealed/inspections/' + insp.id + '/return', { return_volume_id: select.value });
    });
    const row = el('div', undefined, 'sealed-actions');
    row.append(select, btn);
    wrap.append(row);

    const ev = insp.return_evidence;
    if (!ev) return wrap;
    const mk = el('div');
    mk.append(el('p', '两处外标原位核实：' + (ev.markers_verified ? '通过' : '未通过'), 'sealed-status ' + (ev.markers_verified ? 'confirmed' : 'infeasible')));
    ['marker1', 'marker2'].forEach((m) => {
      const r = ev.marker_checks[m];
      mk.append(el('p', (r.label || m) + '：' + (r.marker_verified ? '同一原位置核实通过' : '未通过 ' + (r.reason || '')), 'sealed-note'));
    });
    mk.append(el('p', '两腔装填率实读：' + (ev.both_cavities_read ? '齐全' : '缺腔/小框不完整'), 'sealed-note'));
    wrap.append(mk);

    const chk = ev.joint_check;
    const outcomeText = {
      confirmed: '✔ 确证：两份证据共用唯一粉比例，签字',
      pending: '待证：共用粉比例仍有多个或连续可能，不签',
      rejected: '✘ 拒收：无共同原解释/总和不符，不签，旧原证不改写',
      blocked: '资格不齐：不合查、不签，旧原证不改写',
    }[chk.outcome];
    wrap.append(el('p', outcomeText, 'sealed-status ' + (chk.signed ? 'confirmed' : chk.outcome)));
    if (chk.reason) wrap.append(el('p', chk.reason, 'sealed-note'));
    if (chk.shared_p !== null && chk.shared_p !== undefined) wrap.append(el('p', '共用粉比例 p=' + Number(chk.shared_p).toFixed(6)));
    if (chk.blockers && chk.blockers.length) {
      const ul = el('ul');
      chk.blockers.forEach((b) => ul.append(el('li', b)));
      wrap.append(ul);
    }
    return wrap;
  }

  function renderDetail() {
    const host = $('sealedDetail');
    host.replaceChildren();
    const insp = (project.sealed_inspections || []).find((i) => i.id === activeInspection);
    if (!insp) return;
    host.append(renderReadings(insp), renderAnalysis(insp), renderDisposition(insp), renderReturn(insp));
  }

  function renderList() {
    const list = $('sealedList');
    list.replaceChildren();
    const items = project.sealed_inspections || [];
    if (!items.length) {
      list.append(el('p', '本项目尚无封样检验记录。', 'sealed-note'));
      return;
    }
    items.forEach((insp) => {
      const b = el('button', insp.name + ' · ' + (STATUS_TEXT[insp.analysis.status] || insp.analysis.status) + ' · ' + insp.disposition.state);
      if (insp.id === activeInspection) b.className = 'active';
      b.onclick = () => { activeInspection = insp.id; sealedRender(); };
      list.append(b);
    });
  }

  function sealedRender() {
    if (!project || !$('sealedPanel')) return;
    if (!activeInspection && (project.sealed_inspections || []).length) {
      activeInspection = project.sealed_inspections[0].id;
    }
    if (activeInspection && !(project.sealed_inspections || []).some((i) => i.id === activeInspection)) {
      activeInspection = null;
    }
    if (!$('sealedBoxes').value) $('sealedBoxes').value = JSON.stringify(DEFAULT_BOXES, null, 2);
    renderList();
    renderDetail();
  }

  $('sealedCreate').onclick = busy(async () => {
    if (selected.length !== 2) throw Error('请恰好勾选两档体数据：第1个为低档 low，第2个为高档 high');
    let boxes;
    try { boxes = JSON.parse($('sealedBoxes').value); } catch (error) { throw Error('小框JSON无效：' + error.message); }
    const result = await postSealed('/sealed/inspections', {
      name: $('sealedName').value || '封样工业试件检验',
      level_volume_ids: { low: selected[0], high: selected[1] },
      boxes,
      tolerance: Number($('sealedTol').value),
    });
    activeInspection = result.id;
    sealedRender();
    notify('封样原证已建立；原片解释与实读已存档');
  });

  // 挂接既有渲染循环。
  const coreRender = render;
  render = function () {
    coreRender();
    sealedRender();
  };
  sealedRender();
})();
