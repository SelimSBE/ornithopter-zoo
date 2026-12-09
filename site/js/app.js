// ornithopter-zoo site: routing, leaderboards, replay controls and HUD.
// The 3D viewer (three.js) is imported lazily, so the leaderboards work even
// when the library cannot be loaded.
import { fetchJSON, fetchContainer, Replay } from './data.js';

const DATA = 'data/';
const $ = (id) => document.getElementById(id);
const state = {
  index: null, route: null, viewer: null, viewerError: null, viewerPromise: null,
  main: null, ghost: null, key: '', t: 0, playing: false, speed: 1, cam: 'chase',
  token: 0, raf: 0, last: 0, hudAt: 0,
};
window.ornizoo = state;   // for debugging from the console

// ---------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const fin = (x) => typeof x === 'number' && Number.isFinite(x);
function fmt(x, d = 2) { return fin(x) ? x.toFixed(d) : '–'; }
function fmtSigned(x, d = 1) { return fin(x) ? (x >= 0 ? '+' : '') + x.toFixed(d) : '–'; }

function showBanner(msg, kind = 'error') {
  const b = $('banner');
  b.textContent = msg;
  b.className = `banner${kind === 'warn' ? ' warn' : ''}`;
  b.hidden = false;
}

function watchHash(challenge, model, seed, ghost) {
  let s = `#/watch/${challenge}/${model}`;
  if (seed !== undefined && seed !== null) s += `/s${seed}`;
  if (ghost) s += `?vs=${encodeURIComponent(ghost)}`;
  return s;
}

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, '');
  const [path, query = ''] = raw.split('?');
  const parts = path.split('/').filter(Boolean).map(decodeURIComponent);
  const q = new URLSearchParams(query);
  if (parts[0] === 'watch') {
    const seed = parts[3] ? parseInt(parts[3].replace(/^s/, ''), 10) : undefined;
    return { view: 'watch', challenge: parts[1], model: parts[2], seed: Number.isFinite(seed) ? seed : undefined, ghost: q.get('vs') || '' };
  }
  return { view: 'leaderboard', tab: parts[1] || 'overall' };
}

// ---------------------------------------------------------------------------------
// leaderboards
// ---------------------------------------------------------------------------------

const seedOf = (row, s) => (row.details?.per_seed || []).find((x) => x.seed === s);

function endText(d) {
  return d.crashed ? `crashed @ ${fmt(d.t_end, 1)} s` : 'no crash';
}

/** Key metrics per challenge (straight from the results details). */
const COLUMNS = {
  gust: (index) => [
    ...index.gust_seeds.map((s) => ({
      head: `Seed ${s}`, title: `Intensity reached in seed ${s} (m/s), and why the run ended`,
      cell: (r) => { const x = seedOf(r, s); return x ? `${fmt(x.score, 2)} · ${x.reason} @ ${fmt(x.t_end, 1)} s` : '–'; },
    })),
    { head: 'Fail radius (m)', num: true, cell: (r) => fmt(r.details.fail_radius_m, 2) },
    { head: 'Pace (m/s)', num: true, cell: (r) => fmt(r.details.cruise_speed, 1) },
  ],
  soaring: () => [
    { head: 'Max alt. (m)', num: true, cell: (r) => fmt(r.details.max_altitude, 1) },
    { head: 'Final alt. (m)', num: true, cell: (r) => fmt(r.details.final_altitude, 1) },
    { head: 'In ribbon', num: true, cell: (r) => fin(r.details.in_ribbon_frac) ? `${(100 * r.details.in_ribbon_frac).toFixed(0)} %` : '–' },
    { head: 'Energy / battery (J)', num: true, cell: (r) => `${fmt(r.details.energy_used_J, 1)} / ${fmt(r.details.battery_J, 1)}` },
    { head: 'End', cell: (r) => endText(r.details) },
  ],
  agility: () => [
    { head: 'Cleared', num: true, cell: (r) => String(r.details.cleared ?? '–') },
    { head: 'Missed', num: true, cell: (r) => String(r.details.missed ?? '–') },
    { head: 'Gate radius (m)', num: true, cell: (r) => fmt(r.details.gate_radius_m, 3) },
    { head: 'End', cell: (r) => endText(r.details) },
  ],
  efficiency: () => [
    { head: 'Distance (m)', num: true, cell: (r) => fmt(r.details.distance_m, 0) },
    { head: 'Mean speed (m/s)', num: true, cell: (r) => fmt(r.details.mean_speed, 1) },
    { head: 'Energy (J)', num: true, cell: (r) => fmt(r.details.energy_used_J, 0) },
    { head: 'Power (W/kg)', num: true, cell: (r) => fmt(r.details.mean_power_W_per_kg, 0) },
    { head: 'Δ altitude (m)', num: true, cell: (r) => fmtSigned(r.details.altitude_change_m, 1) },
  ],
  featherweight: () => [
    { head: 'Gust calm phase', cell: (r) => (r.details.qualified ? 'survived (all seeds)' : 'not survived') },
  ],
};

function outcome(name, r) {
  if (r.error) return h('span', { class: 'fail' }, 'error');
  if (r.ok) return h('span', { class: 'ok' }, '✓ completed');
  const d = r.details || {};
  let why = 'failed';
  if (name === 'gust' || name === 'featherweight') why = 'not qualified';
  else if (d.crashed) why = `crashed @ ${fmt(d.t_end, 1)} s`;
  else if (name === 'efficiency') why = 'scored 0';
  return h('span', { class: 'fail' }, `✗ ${why}`);
}

function watchCell(name, r) {
  const replays = state.index.replays[name]?.[r.model] || [];
  if (!replays.length) return '–';
  if (name === 'gust') {
    return h('span', { class: 'seed-links' },
      h('a', { class: 'btn small', href: watchHash(name, r.model, replays[0].seed), 'aria-label': `Watch ${r.model} in ${name}, seed ${replays[0].seed}` }, 'Watch'),
      ...replays.slice(1).map((x) => h('a', { href: watchHash(name, r.model, x.seed), 'aria-label': `Watch seed ${x.seed}` }, `s${x.seed}`)));
  }
  return h('a', { class: 'btn small', href: watchHash(name, r.model), 'aria-label': `Watch ${r.model} in ${name}` }, 'Watch');
}

function challengePanel(name) {
  const idx = state.index;
  const c = idx.challenges[name];
  const rows = idx.leaderboard[name];
  const cols = COLUMNS[name](idx);
  const thead = h('tr', {},
    h('th', { class: 'num', scope: 'col' }, 'Rank'), h('th', { scope: 'col' }, 'Model'),
    h('th', { class: 'num', scope: 'col' }, 'Mass (g)'),
    h('th', { class: 'num', scope: 'col' }, `Score (${c.unit})`),
    ...cols.map((col) => h('th', { class: col.num ? 'num' : '', scope: 'col', title: col.title }, col.head)),
    h('th', { scope: 'col' }, 'Outcome'),
    h('th', { scope: 'col', title: 'The details column of leaderboards/*.md' }, 'Leaderboard note'),
    h('th', { scope: 'col' }, 'Replay'));
  const body = rows.map((r) => h('tr', {},
    h('td', { class: 'num' }, r.rank ?? '–'),
    h('td', { class: 'model' }, h('a', { href: watchHash(name, r.model, name === 'gust' ? idx.gust_seeds[0] : undefined) }, r.model)),
    h('td', { class: 'num' }, fmt(r.mass_g, 1)),
    h('td', { class: 'num score' }, r.rank === null ? 'not qualified' : r.score_text),
    ...cols.map((col) => h('td', { class: col.num ? 'num' : '' }, col.cell(r))),
    h('td', {}, outcome(name, r)),
    h('td', { class: 'note' }, r.note),
    h('td', {}, watchCell(name, r))));
  return [
    h('h2', {}, c.title),
    h('p', { class: 'question' }, c.question),
    h('p', {}, c.measures, ' ', h('strong', {}, 'Score: '), c.score),
    h('div', { class: 'table-wrap' }, h('table', {},
      h('caption', {}, `${c.higher_is_better ? 'Higher' : 'Lower'} is better. Ranking and notes as produced by `, h('code', {}, 'ornizoo leaderboard'), '.'),
      h('thead', {}, thead), h('tbody', {}, body))),
    h('p', { class: 'meta-line' }, c.replay_note),
    h('details', { class: 'rules' }, h('summary', {}, `Official rules (docstring of ${c.source})`), h('pre', {}, c.rules)),
  ];
}

function overallPanel() {
  const idx = state.index;
  const names = Object.keys(idx.challenges);
  const models = Object.keys(idx.models).sort();
  const rankOf = (name, model) => idx.leaderboard[name].find((r) => r.model === model);
  const table = h('table', {},
    h('caption', {}, 'Each challenge is ranked on its own: the project defines no combined score. Click a score to watch that flight.'),
    h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Model'), h('th', { class: 'num', scope: 'col' }, 'Mass (g)'),
      h('th', { class: 'num', scope: 'col' }, 'Wingspan (m)'),
      ...names.map((n) => h('th', { class: 'num', scope: 'col' }, `${idx.challenges[n].title} (${idx.challenges[n].unit})`)))),
    h('tbody', {}, models.map((m) => h('tr', {},
      h('td', { class: 'model' }, h('a', { href: watchHash(names[0], m, names[0] === 'gust' ? idx.gust_seeds[0] : undefined) }, m)),
      h('td', { class: 'num' }, fmt(idx.models[m].mass_g, 1)),
      h('td', { class: 'num' }, fmt(idx.models[m].wingspan_m, 2)),
      ...names.map((n) => {
        const r = rankOf(n, m);
        if (!r) return h('td', { class: 'num' }, '–');
        const label = r.rank === null ? 'n.q.' : `${r.score_text}`;
        return h('td', { class: 'num' },
          h('a', { href: watchHash(n, m, n === 'gust' ? idx.gust_seeds[0] : undefined), title: r.note }, label),
          ' ', h('span', { class: r.rank === 1 ? 'chip ok' : 'chip' }, r.rank === null ? '–' : `#${r.rank}`));
      })))));
  const fair = h('table', {},
    h('caption', {}, 'Values the fairness rules limit (ornizoo/spec.py), per model.'),
    h('thead', {}, h('tr', {}, ...['Model', 'Mass / floor (g)', 'Wing loading (kg/m², ≥ 0.3)', 'Peak tip speed (m/s, ≤ 30)',
      'Launch / limit (m/s)', 'Power limit (W)', 'Soaring battery (J)', 'Wing pairs', 'Mechanisms']
      .map((x, i) => h('th', { scope: 'col', class: i && i < 7 ? 'num' : '' }, x)))),
    h('tbody', {}, models.map((m) => {
      const s = idx.models[m]; const f = s.fairness;
      return h('tr', {},
        h('td', { class: 'model' }, m),
        h('td', { class: 'num' }, `${fmt(f.mass_g.value, 1)} / ${fmt(f.min_mass_g.value, 1)}`),
        h('td', { class: 'num' }, fmt(f.wing_loading.value, 2)),
        h('td', { class: 'num' }, fmt(f.tip_speed.value, 1)),
        h('td', { class: 'num' }, `${fmt(f.launch_speed.value, 1)} / ${fmt(f.launch_speed.max, 1)}`),
        h('td', { class: 'num' }, fmt(f.power_limit_W.value, 1)),
        h('td', { class: 'num' }, fmt(f.soaring_battery_J.value, 1)),
        h('td', { class: 'num' }, s.n_wing_pairs),
        h('td', {}, [s.surfaces.join(' + '), s.folding ? 'folding hand' : '', s.fanning_tail ? 'fanning tail' : ''].filter(Boolean).join(', ')));
    })));
  return [
    h('h2', {}, 'All challenges'),
    h('p', {}, `${models.length} models, ${names.length} challenges. Every score below was produced by the simulator when this page's data was built; every flight can be replayed in 3D.`),
    h('div', { class: 'table-wrap' }, table),
    h('h2', {}, 'Models and fairness limits'),
    h('div', { class: 'table-wrap' }, fair),
  ];
}

function renderLeaderboard(tab) {
  const idx = state.index;
  const names = ['overall', ...Object.keys(idx.challenges)];
  if (!names.includes(tab)) tab = 'overall';
  const tabs = $('lb-tabs');
  tabs.replaceChildren(...names.map((n) => h('button', {
    role: 'tab', id: `tab-${n}`, type: 'button', 'aria-selected': String(n === tab), 'aria-controls': 'lb-panel',
    tabindex: n === tab ? '0' : '-1', onclick: () => { location.hash = `#/leaderboard/${n}`; },
  }, n === 'overall' ? 'Overview' : idx.challenges[n].title)));
  tabs.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    const i = names.indexOf(tab);
    const j = e.key === 'Home' ? 0 : e.key === 'End' ? names.length - 1 : (i + (e.key === 'ArrowRight' ? 1 : -1) + names.length) % names.length;
    location.hash = `#/leaderboard/${names[j]}`;
    requestAnimationFrame(() => $(`tab-${names[j]}`)?.focus());
    e.preventDefault();
  };
  const panel = $('lb-panel');
  panel.setAttribute('aria-labelledby', `tab-${tab}`);
  panel.replaceChildren(...(tab === 'overall' ? overallPanel() : challengePanel(tab)));
}

// ---------------------------------------------------------------------------------
// replay view
// ---------------------------------------------------------------------------------

function fillSelect(sel, items, value) {
  sel.replaceChildren(...items.map(([v, label]) => h('option', { value: v }, label)));
  if (value !== undefined) sel.value = String(value);
}

function setupPickers(route) {
  const idx = state.index;
  fillSelect($('pick-challenge'), Object.values(idx.challenges).map((c) => [c.name, c.title]), route.challenge);
  const models = Object.keys(idx.models).sort();
  fillSelect($('pick-model'), models.map((m) => [m, `${m} (${fmt(idx.models[m].mass_g, 0)} g)`]), route.model);
  const isGust = route.challenge === 'gust';
  $('pick-seed-wrap').hidden = !isGust;
  if (isGust) fillSelect($('pick-seed'), (idx.replays.gust?.[route.model] || []).map((r) => [r.seed, `seed ${r.seed}`]), route.seed);
  fillSelect($('pick-ghost'), [['', 'no ghost'], ...models.filter((m) => m !== route.model).map((m) => [m, `ghost: ${m}`])], route.ghost || '');
}

function pickersChanged() {
  const c = $('pick-challenge').value;
  const m = $('pick-model').value;
  const seed = c === 'gust' ? ($('pick-seed').value || state.index.gust_seeds[0]) : undefined;
  location.hash = watchHash(c, m, seed, $('pick-ghost').value);
}

function replayEntry(challenge, model, seed) {
  const list = state.index.replays[challenge]?.[model] || [];
  return (seed !== undefined ? list.find((r) => r.seed === seed) : null) || list[0] || null;
}

async function ensureViewer() {
  if (state.viewer || state.viewerError) return state.viewer;
  if (!state.viewerPromise) {
    state.viewerPromise = import('./viewer.js').then((mod) => {
      state.viewer = new mod.Viewer($('viewport'));
      state.viewer.setMode(state.cam);
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
        if (state.main) state.viewer.load(state.main, state.ghost);
      });
      return state.viewer;
    }).catch((err) => {
      let lib = 'three.js';
      try { lib = JSON.parse(document.querySelector('script[type="importmap"]').textContent).imports.three; } catch { /* ignore */ }
      state.viewerError = `The 3D view is unavailable: the 3D library could not be loaded (${lib}): ${err.message}. ` +
        'Telemetry, scores and the leaderboards still work. Check your network connection or content blocker.';
      return null;
    });
  }
  return state.viewerPromise;
}

async function loadReplayData(challenge, model, seed) {
  const entry = replayEntry(challenge, model, seed);
  if (!entry) throw new Error(`no replay of ${model} in ${challenge} in this build`);
  const [geometry, container] = await Promise.all([
    fetchContainer(DATA + state.index.models[model].geometry),
    fetchContainer(DATA + entry.file),
  ]);
  return { geometry, replay: new Replay(container), entry };
}

async function showWatch(route) {
  const idx = state.index;
  const names = Object.keys(idx.challenges);
  const models = Object.keys(idx.models).sort();
  if (!names.includes(route.challenge)) route.challenge = names.includes('agility') ? 'agility' : names[0];
  if (!models.includes(route.model)) route.model = models[0];
  if (route.challenge === 'gust' && route.seed === undefined) route.seed = idx.gust_seeds[0];
  if (route.challenge !== 'gust') route.seed = undefined;
  if (route.ghost === route.model || !models.includes(route.ghost)) route.ghost = '';
  setupPickers(route);
  const key = `${route.challenge}/${route.model}/${route.seed}/${route.ghost}`;
  startLoop();
  if (key === state.key && state.main) return;
  const token = ++state.token;
  const msg = $('stage-msg');
  msg.className = 'stage-msg';
  msg.textContent = 'Loading replay…';
  try {
    const ghostSeed = route.challenge === 'gust' ? route.seed : undefined;
    const [viewer, main, ghost] = await Promise.all([
      ensureViewer(),
      loadReplayData(route.challenge, route.model, route.seed),
      route.ghost ? loadReplayData(route.challenge, route.ghost, ghostSeed) : null,
    ]);
    if (token !== state.token) return;
    const keepTime = state.main && state.main.replay.h.challenge === route.challenge && state.key.split('/')[1] === route.model;
    state.main = main; state.ghost = ghost; state.key = key;
    state.t = keepTime ? Math.min(state.t, main.replay.tEnd) : 0;
    if (!keepTime) setPlaying(true);
    if (viewer) {
      viewer.load(main, ghost);
      msg.textContent = '';
    } else {
      msg.className = 'stage-msg error';
      msg.textContent = state.viewerError;
    }
    renderInfo();
    updateHud(true);
  } catch (err) {
    if (token !== state.token) return;
    state.main = null; state.key = '';
    msg.className = 'stage-msg error';
    msg.textContent = err.message;
    $('hud-left').replaceChildren(); $('hud-right').replaceChildren();
  }
}

function leaderRow(challenge, model) {
  return state.index.leaderboard[challenge]?.find((r) => r.model === model);
}

function renderInfo() {
  const idx = state.index;
  const { replay } = state.main;
  const hd = replay.h;
  const c = idx.challenges[hd.challenge];
  const m = idx.models[hd.model];
  const row = leaderRow(hd.challenge, hd.model);
  const seedInfo = hd.challenge === 'gust' && row ? seedOf(row, hd.seed) : null;
  const result = [];
  if (row) {
    result.push(h('p', {}, h('strong', {}, 'Challenge score: '),
      row.rank === null ? 'not qualified' : `${row.score_text} ${c.unit}`,
      row.rank ? ` (rank ${row.rank} of ${idx.leaderboard[hd.challenge].filter((r) => r.rank).length})` : ''));
    if (seedInfo) result.push(h('p', {}, `This seed: ${fmt(seedInfo.score, 2)} m/s (${seedInfo.reason} @ ${fmt(seedInfo.t_end, 2)} s). The score is the mean of the ${idx.gust_seeds.length} seeds.`));
    result.push(h('p', { class: 'meta-line' }, `Leaderboard note: ${row.note}`));
  }
  const replayEnd = `${hd.reason} at ${fmt(hd.t_end, 2)} s${hd.duration > hd.t_end + 1e-6 ? ` (of ${fmt(hd.duration, 0)} s)` : ''}`;
  $('sim-info').replaceChildren(
    h('h2', {}, `${c.title}: ${hd.model}${hd.seed !== null && hd.challenge === 'gust' ? `, seed ${hd.seed}` : ''}`),
    h('p', { class: 'question' }, c.question),
    h('p', {}, c.measures),
    h('p', {}, h('strong', {}, 'Scoring: '), c.score),
    h('div', { class: 'result-box' }, h('p', {}, h('strong', {}, 'This flight: '), replayEnd), ...result),
    h('p', { class: 'meta-line' }, c.replay_note),
    sceneNote(hd),
    h('h3', {}, 'Model'),
    h('dl', {},
      h('dt', {}, 'Mass'), h('dd', {}, `${fmt(m.mass_g, 1)} g`),
      h('dt', {}, 'Wingspan'), h('dd', {}, `${fmt(m.wingspan_m, 3)} m`),
      h('dt', {}, 'Wing pairs'), h('dd', {}, `${m.n_wing_pairs} (${m.surfaces.join(', ')})`),
      h('dt', {}, 'Max wingbeat'), h('dd', {}, `${fmt(m.f_max_hz, 0)} Hz`),
      h('dt', {}, 'Power limit'), h('dd', {}, `${fmt(m.fairness.power_limit_W.value, 1)} W`),
      h('dt', {}, 'Cruise speed'), h('dd', {}, `${fmt(m.cruise_speed, 1)} m/s`),
      h('dt', {}, 'Pose samples'), h('dd', {}, `${fmt(hd.pose_rate, 0)} /s`)),
    h('details', { class: 'rules' }, h('summary', {}, 'Official rules'), h('pre', {}, c.rules)),
    h('p', {}, h('a', { href: `#/leaderboard/${hd.challenge}` }, `← ${c.title} leaderboard`)),
  );
}

function sceneNote(hd) {
  const sc = hd.scene;
  const parts = [];
  if (sc.gates) parts.push(`Gates: rings of radius ${fmt(sc.gate_radius, 2)} m (grey upcoming, orange active, green cleared, red missed). Gates scale with each model's wingspan.`);
  if (sc.pace) parts.push(`Orange dot: the pace target (${fmt(sc.pace.speed, 1)} m/s); blue ring and sphere: the fail radius ${fmt(sc.pace.fail_radius, 2)} m. Arrow: the wind, uniform in space, calm for the first ${fmt(sc.pace.calm_time, 0)} s.`);
  if (sc.ribbon) parts.push(`Blue band: the updraft ribbon (centreline amplitude ${sc.ribbon.amplitude} m, wavelength ${sc.ribbon.wavelength} m, width ${sc.ribbon.width} m, peak ${sc.ribbon.peak} m/s); arrows show the local lift, which does not depend on altitude.`);
  if (sc.altitude_tolerance !== undefined) parts.push(`Planes: the ±${sc.altitude_tolerance} m altitude window the flight must end in; orange ground line: the horizontal distance that counts.`);
  parts.push('Line: the flight path (faint: the whole flight). Dashed line: drop to the ground.');
  if (state.ghost) parts.push(`Ghost (translucent, orange path): ${state.ghost.replay.h.model}, its own flight in this challenge; the scene drawn is the main model's.`);
  return h('p', { class: 'meta-line' }, parts.join(' '));
}

function hudRow(k, v, minor = false) {
  return h('div', { class: minor ? 'row minor' : 'row' }, h('span', { class: 'k' }, k), h('span', { class: 'v' }, v));
}

function runningScore(rp, t) {
  const hd = rp.h;
  switch (hd.challenge) {
    case 'gust': return { label: 'Wind intensity I(t)', value: `${fmt(rp.value('intensity', t), 2)} m/s` };
    case 'soaring': return { label: 'Mean altitude so far', value: `${fmt(rp.value('score', t), 2)} m` };
    case 'agility': return { label: 'Gates cleared', value: `${rp.step('cleared', t)} (missed ${rp.step('missed', t)})` };
    case 'efficiency': return { label: 'm·g·d / E so far', value: fmt(rp.value('score', t), 2) };
    case 'featherweight': return { label: 'Calm phase', value: `${fmt(Math.min(t, hd.scene.pace.calm_time), 2)} / ${fmt(hd.scene.pace.calm_time, 0)} s` };
    default: return { label: 'Score', value: '–' };
  }
}

function updateHud(force = false) {
  if (!state.main) return;
  const now = performance.now();
  if (!force && now - state.hudAt < 60) return;
  state.hudAt = now;
  const rp = state.main.replay;
  const hd = rp.h;
  const t = Math.min(state.t, rp.tEnd);
  const m = state.index.models[hd.model];
  const L = [];
  L.push(hudRow('time', `${fmt(t, 2)} s`));
  L.push(hudRow('altitude', `${fmt(rp.value('z', t), 2)} m`));
  L.push(hudRow('speed', `${fmt(rp.value('speed', t), 2)} m/s`));
  L.push(hudRow('airspeed', `${fmt(rp.value('airspeed', t), 2)} m/s`, true));
  L.push(hudRow('climb', `${fmtSigned(rp.value('climb', t), 2)} m/s`, true));
  const pw = rp.value('power', t);
  L.push(hudRow('power', `${fmt(pw, 2)} W (${fmt(pw / (m.mass_g / 1000), 0)} W/kg)`));
  L.push(hudRow('wingbeat', `${fmt(rp.value('freq', t), 1)} Hz`));
  if (m.folding) L.push(hudRow('hand fold', `${fmt(100 * rp.value('fold', t), 0)} %`));
  if (m.fanning_tail) L.push(hudRow('tail fan', `${fmt(rp.value('tail_fan', t), 2)}`, true));
  if (rp.has('battery')) L.push(hudRow('battery', `${fmt(100 * rp.value('battery', t), 1)} %`));
  const wind = Math.hypot(rp.value('wind_x', t), rp.value('wind_y', t), rp.value('wind_z', t));
  if (hd.challenge === 'soaring') L.push(hudRow('updraft', `${fmt(rp.value('wind_z', t), 2)} m/s`));
  else if (hd.scene.pace) L.push(hudRow('wind', `${fmt(wind, 2)} m/s`));
  if (rp.has('target_dist') && hd.scene.pace) L.push(hudRow('to target', `${fmt(rp.value('target_dist', t), 2)} / ${fmt(hd.scene.pace.fail_radius, 2)} m`));
  if (hd.challenge === 'efficiency') {
    L.push(hudRow('distance', `${fmt(Math.hypot(rp.value('x', t) - hd.scene.start[0], rp.value('y', t) - hd.scene.start[1]), 1)} m`));
    L.push(hudRow('energy', `${fmt(rp.value('energy', t), 1)} J`, true));
  }
  $('hud-left').replaceChildren(...L);

  const c = state.index.challenges[hd.challenge];
  const rs = runningScore(rp, t);
  const R = [h('div', { class: 'k' }, `${c.title} · ${hd.model}${hd.challenge === 'gust' ? ` · seed ${hd.seed}` : ''}`),
    h('div', { class: 'k' }, rs.label), h('div', { class: 'big' }, rs.value)];
  const row = leaderRow(hd.challenge, hd.model);
  if (state.t >= rp.tEnd - 1e-9) {
    R.push(h('div', {}, `END: ${hd.reason} @ ${fmt(rp.tEnd, 2)} s`));
    if (hd.challenge === 'gust') R.push(h('div', {}, `seed score ${fmt(rp.value('intensity', rp.tEnd), 2)} m/s`));
  }
  if (row) R.push(h('div', { class: 'k' }, `challenge score: ${row.rank === null ? 'not qualified' : `${row.score_text} ${c.unit}`}${row.rank ? ` (#${row.rank})` : ''}`));
  if (state.ghost) {
    const g = state.ghost.replay;
    const gs = runningScore(g, Math.min(t, g.tEnd));
    R.push(h('div', { class: 'ghost-line' }, `ghost ${g.h.model}: ${gs.value}${t >= g.tEnd ? ` (ended ${fmt(g.tEnd, 1)} s)` : ''}`));
  }
  $('hud-right').replaceChildren(...R);
}

function setPlaying(p) {
  state.playing = p;
  const b = $('btn-play');
  b.setAttribute('aria-label', p ? 'Pause' : 'Play');
  b.firstElementChild.textContent = p ? '❚❚' : '▶';
}

function setTime(t) {
  if (!state.main) return;
  state.t = Math.min(Math.max(t, 0), state.main.replay.tEnd);
  updateHud(true);
}

function syncControls() {
  if (!state.main) return;
  const tEnd = state.main.replay.tEnd;
  const scrub = $('scrub');
  if (document.activeElement !== scrub || !state.scrubbing) scrub.value = String(Math.round((1000 * state.t) / tEnd));
  scrub.setAttribute('aria-valuetext', `${fmt(state.t, 2)} of ${fmt(tEnd, 2)} seconds`);
  $('time-out').textContent = `${fmt(state.t, 2)} / ${fmt(tEnd, 2)} s`;
}

function tick(now) {
  state.raf = 0;
  if (state.route?.view !== 'watch') return;
  const dt = state.last ? Math.min((now - state.last) / 1000, 0.1) : 0;
  state.last = now;
  if (state.main) {
    if (state.playing) {
      state.t += dt * state.speed;
      if (state.t >= state.main.replay.tEnd) { state.t = state.main.replay.tEnd; setPlaying(false); updateHud(true); }
    }
    if (state.viewer) state.viewer.frame(state.t, dt);
    updateHud();
    syncControls();
  }
  state.raf = requestAnimationFrame(tick);
}

function startLoop() {
  if (!state.raf) { state.last = 0; state.raf = requestAnimationFrame(tick); }
}

function setCam(mode) {
  state.cam = mode;
  document.querySelectorAll('[data-cam]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.cam === mode)));
  state.viewer?.setMode(mode);
}

function setSpeed(v) {
  state.speed = v;
  $('speed').value = String(v);
}

function bindControls() {
  $('btn-play').addEventListener('click', () => {
    if (!state.main) return;
    if (!state.playing && state.t >= state.main.replay.tEnd) state.t = 0;
    setPlaying(!state.playing);
  });
  $('btn-restart').addEventListener('click', () => { setTime(0); setPlaying(true); });
  const scrub = $('scrub');
  scrub.addEventListener('input', () => { state.scrubbing = true; if (state.main) setTime((scrub.value / 1000) * state.main.replay.tEnd); });
  scrub.addEventListener('change', () => { state.scrubbing = false; });
  $('speed').addEventListener('change', (e) => setSpeed(parseFloat(e.target.value)));
  document.querySelectorAll('[data-cam]').forEach((b) => b.addEventListener('click', () => setCam(b.dataset.cam)));
  for (const id of ['pick-challenge', 'pick-model', 'pick-seed', 'pick-ghost']) $(id).addEventListener('change', pickersChanged);
  document.addEventListener('keydown', (e) => {
    if (state.route?.view !== 'watch' || !state.main) return;
    const tag = e.target.tagName;
    if (tag === 'SELECT' || tag === 'TEXTAREA' || (tag === 'INPUT' && e.target.type !== 'range') || e.ctrlKey || e.metaKey || e.altKey) return;
    const speeds = [0.1, 0.25, 0.5, 1, 2];
    const stepT = e.shiftKey ? 1 : 1 / state.main.replay.rate;
    let handled = true;
    if (e.key === ' ' && tag !== 'BUTTON') $('btn-play').click();
    else if (e.key === 'ArrowRight' && tag !== 'INPUT') { setPlaying(false); setTime(state.t + stepT); }
    else if (e.key === 'ArrowLeft' && tag !== 'INPUT') { setPlaying(false); setTime(state.t - stepT); }
    else if (e.key === 'Home' && tag !== 'INPUT') { setTime(0); }
    else if (e.key === '1') setCam('chase');
    else if (e.key === '2') setCam('orbit');
    else if (e.key === '3') setCam('side');
    else if (e.key === '[' || e.key === ']') {
      const i = speeds.indexOf(state.speed);
      setSpeed(speeds[Math.min(speeds.length - 1, Math.max(0, (i < 0 ? 3 : i) + (e.key === ']' ? 1 : -1)))]);
    } else handled = false;
    if (handled) e.preventDefault();
  });
}

// ---------------------------------------------------------------------------------
// routing
// ---------------------------------------------------------------------------------

function route() {
  if (!state.index) return;
  const r = parseHash();
  state.route = r;
  $('view-leaderboard').hidden = r.view !== 'leaderboard';
  $('view-watch').hidden = r.view !== 'watch';
  document.querySelectorAll('[data-nav]').forEach((a) => {
    if (a.dataset.nav === r.view) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  if (r.view === 'leaderboard') {
    setPlaying(false);
    renderLeaderboard(r.tab);
    document.title = 'ornithopter-zoo: leaderboards';
  } else {
    document.title = `ornithopter-zoo: ${r.challenge || 'replay'} ${r.model || ''}`.trim();
    showWatch(r);
  }
}

async function main() {
  bindControls();
  try {
    state.index = await fetchJSON(DATA + 'index.json');
  } catch (err) {
    showBanner(`${err.message}. The site data has not been built or could not be fetched.`);
    return;
  }
  const idx = state.index;
  if (idx.quick) showBanner('Preview data from a quick build (shortened episodes, one gust seed): these are NOT the official scores. Run `ornizoo site build` for the real ones.', 'warn');
  const match = Object.entries(idx.results_match_committed || {});
  const differ = match.filter(([, v]) => v === false).map(([k]) => k);
  $('footer-note').append(' ', differ.length
    ? `Note: scores of ${differ.join(', ')} differ from the committed results/*.json.`
    : match.length && match.every(([, v]) => v === true) ? 'Scores matched results/*.json when this data was built. The official leaderboards/ are recomputed on the CI machines and can differ in the last digit.' : '',
  ` Built with ornizoo ${idx.ornizoo_version}.`);
  window.addEventListener('hashchange', route);
  route();
}

main();
