const $ = id => document.getElementById(id);
let project = null, card = null;

function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function notify(text, error = false) {
  $('notice').textContent = text;
  $('notice').className = error ? 'error' : '';
}
async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...(options.headers || {}) } });
  const value = await response.json();
  if (!response.ok) throw Error(value.error || response.statusText);
  return value;
}
async function action(fn) {
  const buttons = [...document.querySelectorAll('button')];
  buttons.forEach(b => b.disabled = true);
  try { await fn(); } catch (error) { notify(error.message, true); }
  finally { buttons.forEach(b => b.disabled = false); }
}
function ppath(s = '') {
  if (!project) throw Error('请先创建或选择检查项目');
  return '/core/projects/' + project.id + s;
}
async function post(s, data) {
  const out = await api(ppath(s), { method: 'POST', body: JSON.stringify({ revision: project.revision, ...data }) });
  project = out.project;
  return out.result;
}
function numList(text, label) {
  const parts = text.split(',').map(s => s.trim()).filter(Boolean).map(Number);
  if (parts.some(v => !Number.isFinite(v))) throw Error(label + '需要逗号分隔的数字');
  return parts;
}
function parsePolylines(text, label) {
  const lines = text.split('\n').map(s => s.trim()).filter(Boolean);
  if (!lines.length) throw Error(label + '至少需要一条候选折线');
  return lines.map((line, i) => {
    const points = line.split(';').map(s => s.trim()).filter(Boolean);
    if (points.length < 2) throw Error(label + '第' + (i + 1) + '条折线至少需要两个点');
    return points.map(p => {
      const coords = numList(p, label + '折线点');
      if (coords.length !== 3) throw Error(label + '折线点必须是 z,y,x 三个毫米坐标');
      return coords;
    });
  });
}
async function listProjects() {
  const docs = await api('/core/projects');
  $('projects').replaceChildren();
  for (const d of docs) {
    const option = node('option', d.name + ' · ' + d.volumes + '体');
    option.value = d.id;
    $('projects').append(option);
  }
  if (project) $('projects').value = project.id;
  return docs;
}
async function loadProject(id) {
  project = await api('/core/projects/' + id);
  card = (project.probe_cards || []).at(-1) || null;
  renderVolumes();
  renderCards();
  renderCard();
  notify('已打开 ' + project.name + '；版本 ' + project.revision);
}
function renderVolumes() {
  $('volumes').replaceChildren();
  $('originalVolume').replaceChildren();
  $('repeatVolume').replaceChildren();
  for (const v of project.volumes) {
    const row = node('div', undefined, 'volume');
    row.append(node('button', v.name));
    row.querySelector('button').append(node('small', v.shape.join(' × ') + ' · ' + v.meta.unit));
    $('volumes').append(row);
    for (const select of [$('originalVolume'), $('repeatVolume')]) {
      const opt = node('option', v.name);
      opt.value = v.id;
      select.append(opt);
    }
  }
}
function renderCards() {
  $('cards').replaceChildren();
  for (const c of project.probe_cards || []) {
    const div = node('div', undefined, 'cardline' + (card && c.id === card.id ? ' active' : ''));
    div.append(node('div', c.name));
    div.append(node('small', '状态：' + c.status + ' · ' + new Date(c.created * 1000).toLocaleString()));
    div.onclick = () => { card = c; renderCards(); renderCard(); };
    $('cards').append(div);
  }
}
function reportLine(r) {
  return '长 ' + r.path_length_mm.toFixed(2) + ' mm · 横移 ' + r.lateral_motion_mm.toFixed(2) +
    ' mm · 碰壁样本 ' + r.solid_contact_samples + ' · 缺证样本 ' + r.missing_evidence_samples +
    ' · 扫掠体素 ' + r.swept_voxels + '（实体 ' + r.solid_voxels_in_sweep + ' / 缺证 ' + r.missing_voxels_in_sweep + '）';
}
function renderComparison() {
  const box = $('comparison');
  box.replaceChildren();
  if (!card) { box.append(node('p', '建卡后在此对比两套方案。', 'hint')); return; }
  for (const key of ['axial', 'articulated']) {
    const setup = card.evaluation[key];
    const card2 = node('div', undefined, 'setup-card ' + (setup.feasible ? 'usable' : 'unusable'));
    card2.append(node('h3', setup.label + ' · 半径 ' + setup.radius_mm + ' mm · ' + (setup.feasible ? '存在可发出候选' : '全部碰壁')));
    for (const candidate of setup.candidates) {
      const r = candidate.report;
      const blocked = r.verdict === 'blocked';
      const row = node('div', undefined, 'candidate ' + (blocked ? 'blocked' : 'clear'));
      const info = node('div');
      info.append(node('div', '候选 ' + (candidate.index + 1) + (candidate.travel_axis ? '（进给轴 ' + candidate.travel_axis.toUpperCase() + '）' : '')));
      info.append(node('div', reportLine(r), 'mini'));
      if (r.min_clearance_mm !== null) info.append(node('div', '中心线最小实体余量 ' + r.min_clearance_mm.toFixed(3) + ' mm', 'mini'));
      if (r.solid_intervals_mm.length) info.append(node('div', '碰壁弧段 mm：' + JSON.stringify(r.solid_intervals_mm.slice(0, 8)), 'mini'));
      if (r.missing_intervals_mm.length) info.append(node('div', '缺证弧段 mm：' + JSON.stringify(r.missing_intervals_mm.slice(0, 8)), 'mini'));
      row.append(info);
      if (blocked) {
        row.append(node('span', '实体碰壁 · 不可发出', 'badge blocked'));
      } else {
        const btn = node('button', '选择并发出这一套');
        btn.onclick = () => action(async () => {
          await post('/probe/cards/' + card.id + '/select', { setup: key, candidate_index: candidate.index });
          card = project.probe_cards.find(c => c.id === card.id);
          renderCards(); renderCard();
          notify('已发出：' + setup.label + ' 候选 ' + (candidate.index + 1));
        });
        row.append(btn);
      }
      card2.append(row);
    }
    box.append(card2);
  }
}
function renderVerifications() {
  if (!card || !card.verifications || !card.verifications.length) return;
  const latest = card.verifications.at(-1);
  const block = node('div');
  block.append(node('h3', '复验 ' + new Date(latest.created * 1000).toLocaleString() + ' · 实际半径 ' + latest.actual_radius_mm + ' mm · 偏移 ' + JSON.stringify(latest.offset_mm)));
  for (const scan of latest.scans) {
    const r = scan.report;
    const pill = r.solid_contact_samples > 0 ? node('span', '碰壁 ' + r.solid_contact_samples + ' 样本', 'badge blocked')
      : r.has_missing_evidence ? node('span', '无碰壁 · 缺证待补', 'badge pending')
        : node('span', '无碰壁 · 证据完整', 'badge clear');
    const line = node('div', undefined, 'candidate ' + (r.solid_contact_samples ? 'blocked' : 'clear'));
    const info = node('div');
    info.append(node('div', scan.scan_role === 'original' ? '原始扫描（零偏移）' : '重复扫描（已知偏移）' + '：' + scan.volume_name));
    info.append(node('div', reportLine(r), 'mini'));
    info.append(node('div', '核实偏移 mm：' + JSON.stringify(r.offset_mm) + '；碰壁弧段 ' + JSON.stringify(r.solid_intervals_mm.slice(0, 8)) + '；缺证弧段 ' + JSON.stringify(r.missing_intervals_mm.slice(0, 8)), 'mini'));
    line.append(info, pill);
    block.append(line);
  }
  return block;
}
function renderCard() {
  renderComparison();
  const detail = $('cardDetail');
  detail.replaceChildren();
  $('verificationViews').replaceChildren();
  $('maskViews').replaceChildren();
  if (!card) { detail.textContent = '尚未建卡'; return; }
  const summary = {
    id: card.id, name: card.name, status: card.status,
    gray_threshold: card.gray_threshold, entry_window: card.entry_window, exit_window: card.exit_window,
    selection: card.selection ? { setup: card.selection.setup, candidate_index: card.selection.candidate_index, radius_mm: card.selection.radius_mm } : null,
    signoff: card.signoff, verification_count: card.verifications.length
  };
  detail.textContent = JSON.stringify(summary, null, 2);
  const verifications = renderVerifications();
  if (verifications) $('verificationViews').append(verifications);
  const maskNames = ['swept', 'solid_in_sweep', 'missing_in_sweep'];
  const maskLabels = { swept: '扫掠范围', solid_in_sweep: '碰壁实体', missing_in_sweep: '缺证体素' };
  if (card.selection) {
    for (const name of maskNames) {
      const fig = node('figure', undefined, 'mask-figure');
      const img = node('img');
      img.src = ppath('/probe/cards/' + card.id + '/mask/' + name + '?scope=selection');
      fig.append(img, node('figcaption', '原卡 · ' + maskLabels[name]));
      $('maskViews').append(fig);
    }
  }
  const latest = card.verifications && card.verifications.at(-1);
  if (latest) {
    for (const scan of latest.scans) {
      for (const name of maskNames) {
        const fig = node('figure', undefined, 'mask-figure');
        const img = node('img');
        img.src = ppath('/probe/cards/' + card.id + '/mask/' + name + '?scope=verification&scan_role=' + scan.scan_role);
        const roleLabel = scan.scan_role === 'original' ? '原始扫描' : '重复扫描';
        fig.append(img, node('figcaption', roleLabel + ' · ' + maskLabels[name]));
        $('maskViews').append(fig);
      }
    }
  }
}
function collectCardPayload() {
  const name = '探头巡检 ' + new Date().toLocaleTimeString();
  return {
    name,
    volume_id: $('originalVolume').value,
    card: {
      name,
      gray_threshold: Number($('threshold').value),
      entry_window: numList($('entryWindow').value, '入口范围'),
      exit_window: numList($('exitWindow').value, '出口范围'),
      sample_step_mm: $('stepMm').value === '' ? null : Number($('stepMm').value),
      setups: {
        axial: { radius_mm: Number($('axialRadius').value), candidates: parsePolylines($('axialCandidates').value, '轴向夹具') },
        articulated: { radius_mm: Number($('articulatedRadius').value), candidates: parsePolylines($('articulatedCandidates').value, '横移夹具') }
      }
    }
  };
}
$('new').onclick = () => action(async () => {
  project = await api('/core/projects', { method: 'POST', body: JSON.stringify({ name: '探头巡检 ' + new Date().toLocaleString() }) });
  card = null;
  await listProjects();
  renderVolumes(); renderCards(); renderCard();
  notify('新项目已创建，可先到三维检查台载入合成铸件');
});
$('projects').onchange = () => action(() => loadProject($('projects').value));
$('reload').onclick = () => action(async () => { await listProjects(); if (project) await loadProject(project.id); });
$('loadDemo').onclick = () => action(async () => {
  if (!project) throw Error('请先选择项目（可在三维检查台载入合成铸件）');
  const out = await post('/probe/demo-template', {});
  const t = out.template;
  $('threshold').value = t.gray_threshold;
  $('entryWindow').value = t.entry_window.join(',');
  $('exitWindow').value = t.exit_window.join(',');
  $('axialRadius').value = t.setups.axial.radius_mm;
  $('articulatedRadius').value = t.setups.articulated.radius_mm;
  const fmt = candidates => candidates.map(points => points.map(p => p.join(',')).join('; ')).join('\n');
  $('axialCandidates').value = fmt(t.setups.axial.candidates);
  $('articulatedCandidates').value = fmt(t.setups.articulated.candidates);
  $('originalVolume').value = out.volume_id;
  notify('已填入示例装夹卡，可直接评估；重复扫描偏移示例 0.33,-0.33,0.21');
});
$('createCard').onclick = () => action(async () => {
  const created = await post('/probe/cards', collectCardPayload());
  card = project.probe_cards.find(c => c.id === created.id);
  renderCards(); renderCard();
  notify('装夹卡已建立：两套候选评估完成，请在对比区实际选择一套发出');
});
$('verify').onclick = () => action(async () => {
  if (!card) throw Error('请先建卡并选择发出一套方案');
  const payload = {
    repeat_volume_id: $('repeatVolume').value,
    offset_mm: numList($('offsetMm').value || '0,0,0', '复验偏移'),
    note: $('verifyNote').value
  };
  if ($('actualRadius').value !== '') payload.actual_radius_mm = Number($('actualRadius').value);
  await post('/probe/cards/' + card.id + '/verify', payload);
  card = project.probe_cards.find(c => c.id === card.id);
  renderCard();
  notify('复验完成：原卡折线与实际头尺寸已在两份扫描上分别核实');
});
$('signoff').onclick = () => action(async () => {
  if (!card) throw Error('请先建卡');
  const result = await post('/probe/cards/' + card.id + '/signoff', {});
  card = project.probe_cards.find(c => c.id === card.id);
  renderCards(); renderCard();
  notify(result.decision === 'signed' ? '签收通过：两份扫描均无碰壁、证据完整' : '有条件签收：无碰壁，但存在待补缺证，记录在案');
});
$('downloadCard').onclick = () => action(async () => {
  if (!card) throw Error('请先建卡');
  window.location.href = ppath('/probe/cards/' + card.id + '/download');
});
$('snapshot').onclick = () => action(async () => {
  if (!project) throw Error('请先选择项目');
  await post('/snapshot', { name: '探头巡检快照 ' + new Date().toLocaleTimeString() });
  if (card) card = project.probe_cards.find(c => c.id === card.id);
  renderCard();
  notify('检查快照已保存，含全部装夹卡的实际选择、核实位置、缺证与碰壁范围');
});
$('exportProject').onclick = () => action(() => { window.location.href = ppath('/download'); });
(async () => {
  try {
    const docs = await listProjects();
    if (docs.length) await loadProject(docs[0].id);
  } catch (error) { notify(error.message, true); }
})();
