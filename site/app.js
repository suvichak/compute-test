import { webgpuSuite, webglSuite, webgpuInfo, webglInfo } from './gpu.js?v=__V__';

// Score = geometric mean of (measured / reference) x 1000 for the tests in a category.
// References are fixed forever (changing them would make old leaderboard rows incomparable).
const REF = {
  int: 600, float: 250, hash: 150, sort: 15,          // CPU: M iter/s, M iter/s, MB/s, M elem/s
  write: 20, read: 6, copy: 20,                        // memory GB/s
  simd: 25, scalar: 8,                                 // WASM GFLOPS
  fma: 2000, matmul: 300, alu: 1500, fill: 15,         // GPU GFLOPS / Gpixel/s
};
const CAT = {
  cpu_single: { label: 'CPU single-core', keys: ['int', 'float', 'hash', 'sort'] },
  cpu_multi: { label: 'CPU multi-core', keys: ['int', 'float', 'hash', 'sort'] },
  memory: { label: 'Memory', keys: ['write', 'read', 'copy'] },
  wasm: { label: 'WASM SIMD', keys: ['simd'] },
  gpu: { label: 'GPU', keys: ['fma', 'matmul', 'alu', 'fill'] },
};
const UNIT = { int: 'M ops/s', float: 'M iter/s', hash: 'MB/s', sort: 'M elem/s', write: 'GB/s', read: 'GB/s', copy: 'GB/s',
  simd: 'GFLOPS', scalar: 'GFLOPS', fma: 'GFLOPS', matmul: 'GFLOPS', alu: 'GFLOPS', fill: 'Gpix/s' };
const NAME = { int: 'Integer (xorshift)', float: 'Float (Mandelbrot)', hash: 'SHA-256', sort: 'Sort 100k doubles',
  write: 'Write', read: 'Read', copy: 'Copy', simd: 'f32x4 SIMD', scalar: 'f32 scalar',
  fma: 'WebGPU FMA peak', matmul: 'WebGPU matmul 1024²', alu: 'WebGL2 shader ALU', fill: 'WebGL2 fill rate' };

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const geo = (xs) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length);
const fmt = (v) => v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? v.toFixed(1) : v.toFixed(2);
// Run length is chosen by the user (30 s - 5 min). Each step gets a share of the time left, so overshoot self-corrects.
const STEP_UNITS = { cpu_single: 4, cpu_multi: 4, memory: 1, wasm: 2, webgpu: 2, webgl: 2 }; // timed tests per step
const OVERHEAD_MS = 250;  // calibration + setup per timed test
const MIN_MS = 300;
const SINGLE_CAP_MS = 30000; // single-core never gets more than 30 s; what it would have had goes to multi-core
const fmtDur = (s) => (s < 60 ? `${s} s` : s % 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s / 60} min`);
const clock = (ms) => { const t = Math.max(0, Math.round(ms / 1000)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`; };

// ---------- device ----------
function detectDevice() {
  const ua = navigator.userAgent;
  let device = /iPhone/.test(ua) ? 'iPhone' : /iPad/.test(ua) ? 'iPad'
    : /Macintosh/.test(ua) ? (navigator.maxTouchPoints > 1 ? 'iPad' : 'Mac')
    : /Android/.test(ua) ? 'Android' : /Windows/.test(ua) ? 'Windows' : /CrOS/.test(ua) ? 'ChromeOS' : /Linux/.test(ua) ? 'Linux' : 'unknown';
  let m, browser = 'unknown';
  if ((m = ua.match(/Edg\/(\d+)/))) browser = 'Edge ' + m[1];
  else if ((m = ua.match(/(?:Chrome|CriOS)\/(\d+)/))) browser = 'Chrome ' + m[1];
  else if ((m = ua.match(/(?:Firefox|FxiOS)\/(\d+)/))) browser = 'Firefox ' + m[1];
  else if ((m = ua.match(/Version\/([\d.]+).*Safari/))) browser = 'Safari ' + m[1];
  const isSafari = browser.startsWith('Safari');
  return { device, browser, isSafari };
}
const dev = detectDevice();
const cores = navigator.hardwareConcurrency || 4;

// ---------- workers ----------
function worker() {
  const w = new Worker('cpu-worker.js?v=__V__');
  const call = (msg) => new Promise((res, rej) => {
    w.onmessage = (e) => (e.data.ok ? res(e.data.result) : rej(new Error(e.data.error)));
    w.onerror = (e) => rej(new Error(e.message || 'worker error'));
    w.postMessage(msg);
  });
  return { call, terminate: () => w.terminate() };
}

// Safari reports a clamped navigator.hardwareConcurrency (4 or 8), so find the real parallelism: run the integer kernel
// on r, 2r and 4r workers at once and take the smallest count within 10 % of the best total throughput.
async function detectThreads() {
  const cands = [...new Set([cores, cores * 2, cores * 4].map((n) => Math.min(32, n)))];
  const ws = Array.from({ length: cands[cands.length - 1] }, worker);
  try {
    await Promise.all(ws.map((w) => w.call({ cmd: 'ready' })));
    const res = [];
    for (const n of cands) {
      const startAt = Date.now() + 100;
      const rs = await Promise.all(ws.slice(0, n).map((w) => w.call({ cmd: 'probe', ms: 400, startAt })));
      res.push([n, rs.reduce((a, b) => a + b, 0)]);
    }
    const top = Math.max(...res.map((x) => x[1]));
    return res.find(([, v]) => v >= 0.9 * top)[0];
  } finally { ws.forEach((w) => w.terminate()); }
}

// A GPU driver that never answers must not stall the whole run.
const withTimeout = (p, ms, what) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error(`${what} timed out`)), ms))]);

// ---------- UI: progress rows ----------
const rows = {};
function addRow(key, label) {
  const r = el('div', 'row pending');
  r.append(el('span', 'rname', label), el('span', 'rval', '—'));
  $('#progress').append(r); rows[key] = r;
}
function setRow(key, state, text) {
  const r = rows[key]; if (!r) return;
  r.className = 'row ' + state; r.querySelector('.rval').textContent = text;
}

function catScore(cat, raw, scale = 1) {
  const keys = CAT[cat].keys.filter((k) => raw[k] > 0);
  if (!keys.length) return null;
  return Math.round(geo(keys.map((k) => raw[k] / (REF[k] * scale))) * 10000) / 10;
}

let lastRun = null;

async function run() {
  const sel = Object.fromEntries([...document.querySelectorAll('#tests input')].map((i) => [i.value, i.checked]));
  const fixedThreads = parseInt($('#threads').value, 10);
  let threads = fixedThreads >= 1 ? Math.min(64, fixedThreads) : 0; // 0 = auto-detect in the multi-core step
  $('#run').disabled = true; $('#duration').disabled = true; $('#submit-box').hidden = true; $('#submit-msg').className = 'small muted'; $('#summary').replaceChildren(); $('#progress').replaceChildren();
  for (const k of Object.keys(rows)) delete rows[k];
  const steps = [];
  if (sel.cpu_single) steps.push('cpu_single');
  if (sel.cpu_multi) steps.push('cpu_multi');
  if (sel.memory) steps.push('memory');
  if (sel.wasm) steps.push('wasm');
  if (sel.gpu) steps.push('webgpu', 'webgl');
  for (const s of steps) addRow(s, { cpu_single: 'CPU single-core', cpu_multi: threads ? `CPU multi-core (${threads} threads)` : 'CPU multi-core', memory: 'Memory bandwidth', wasm: 'WebAssembly SIMD', webgpu: 'GPU — WebGPU compute', webgl: 'GPU — WebGL2' }[s]);

  const duration = Math.max(30, Math.min(300, parseInt($('#duration').value, 10) || 30));
  const raw = {}, details = { threads, duration };
  const scores = {};
  const t0 = performance.now(), deadline = t0 + duration * 1000;
  // Time plan: each step's share of the run by its number of timed tests, single-core capped at 30 s (rest -> multi-core).
  const unitsTotal = steps.reduce((a, s) => a + STEP_UNITS[s], 0);
  const plan = Object.fromEntries(steps.map((s) => [s, duration * 1000 * STEP_UNITS[s] / unitsTotal]));
  if (plan.cpu_single > SINGLE_CAP_MS) {
    const extra = plan.cpu_single - SINGLE_CAP_MS; plan.cpu_single = SINGLE_CAP_MS;
    const others = plan.cpu_multi ? ['cpu_multi'] : steps.filter((s) => s !== 'cpu_single');
    const sum = others.reduce((a, s) => a + plan[s], 0);
    for (const s of others) plan[s] += extra * plan[s] / sum;
  }
  // Budget for one timed test of step i, rescaled to the time actually left (absorbs earlier overshoot).
  const perTest = (i) => {
    const s = steps[i], left = steps.slice(i).reduce((a, x) => a + plan[x], 0);
    let budget = plan[s] * Math.max(0, deadline - performance.now()) / left;
    if (s === 'cpu_single') budget = Math.min(budget, SINGLE_CAP_MS);
    return Math.max(MIN_MS, budget / STEP_UNITS[s] - OVERHEAD_MS);
  };
  details.plan_s = Object.fromEntries(steps.map((s) => [s, Math.round(plan[s] / 1000)]));
  let hidden = document.hidden;
  const onVis = () => { if (document.hidden) hidden = true; };
  document.addEventListener('visibilitychange', onVis);
  let lock = null;
  try { navigator.wakeLock?.request('screen').then((l) => { lock = l; }, () => {}); } catch { /* unsupported */ } // never await: must not stall the run
  let label = '';
  const status = (t) => { label = t; tick(); };
  const tick = () => {
    const el2 = performance.now() - t0;
    $('#status').textContent = `${label} ${clock(el2)} / ${clock(duration * 1000)}`;
    $('#runbar').style.width = Math.min(100, el2 / (duration * 10)) + '%';
  };
  $('#runbar-wrap').hidden = false;
  const timer = setInterval(tick, 500);
  try {
    for (const [i, s] of steps.entries()) {
      let ms = perTest(i);
      setRow(s, 'running', 'running…');
      try {
        if (s === 'cpu_single') {
          status('CPU single-core…');
          const w = worker(); const r = await w.call({ cmd: 'cpu', ms }); w.terminate();
          details.cpu_single = r; Object.assign(raw, r);
          scores.cpu_single = catScore('cpu_single', r);
          setRow(s, 'done', `${fmt(scores.cpu_single)} pts`);
        } else if (s === 'cpu_multi') {
          if (!threads) {
            status('Finding how many threads run in parallel…');
            threads = await detectThreads();
            ms = perTest(i); // detection used some of this step's time
          }
          details.threads = threads;
          rows.cpu_multi.querySelector('.rname').textContent = `CPU multi-core (${threads} threads${fixedThreads >= 1 ? '' : ', auto'})`;
          status(`CPU multi-core, ${threads} threads…`);
          const ws = Array.from({ length: threads }, worker);
          await Promise.all(ws.map((w) => w.call({ cmd: 'ready' })));
          const startAt = Date.now() + 150;
          const rs = await Promise.all(ws.map((w) => w.call({ cmd: 'cpu', ms, startAt })));
          ws.forEach((w) => w.terminate());
          const sum = {}; for (const k of CAT.cpu_multi.keys) sum[k] = rs.reduce((a, r) => a + r[k], 0);
          details.cpu_multi = sum;
          scores.cpu_multi = catScore('cpu_multi', sum);
          const scale = scores.cpu_single ? ` · ${(scores.cpu_multi / scores.cpu_single).toFixed(1)}× single` : '';
          setRow(s, 'done', `${fmt(scores.cpu_multi)} pts${scale}`);
        } else if (s === 'memory') {
          status('Memory bandwidth…');
          const w = worker(); const r = await w.call({ cmd: 'mem', ms }); w.terminate();
          details.memory = r;
          scores.memory = catScore('memory', r);
          setRow(s, 'done', `${fmt(scores.memory)} pts · copy ${fmt(r.copy)} GB/s`);
        } else if (s === 'wasm') {
          status('WebAssembly SIMD…');
          const w = worker(); const r = await w.call({ cmd: 'wasm', ms }); w.terminate();
          if (r.error) throw new Error(r.error);
          details.wasm = r;
          scores.wasm = catScore('wasm', r);
          setRow(s, 'done', `${fmt(scores.wasm)} pts · ${fmt(r.simd)} GFLOPS (${(r.simd / r.scalar).toFixed(1)}× scalar)`);
        } else if (s === 'webgpu') {
          const r = await withTimeout(webgpuSuite(ms, status), ms * 8 + 30000, 'WebGPU');
          if (r.error) { details.webgpu = { error: r.error }; setRow(s, 'skip', r.error); continue; }
          details.webgpu = r;
          setRow(s, 'done', `FMA ${fmt(r.fma)} GFLOPS · matmul ${fmt(r.matmul)} GFLOPS`);
        } else if (s === 'webgl') {
          const r = await withTimeout(webglSuite(ms, status), ms * 8 + 30000, 'WebGL2');
          if (r.error) { details.webgl = { error: r.error }; setRow(s, 'skip', r.error); continue; }
          details.webgl = r;
          setRow(s, 'done', `ALU ${fmt(r.alu)} GFLOPS · fill ${fmt(r.fill)} Gpix/s`);
        }
      } catch (err) {
        details[s] = { error: String(err.message || err) };
        setRow(s, 'fail', 'failed: ' + (err.message || err));
      }
    }
    if (sel.gpu) {
      const g = {};
      if (details.webgpu && !details.webgpu.error) Object.assign(g, { fma: details.webgpu.fma, matmul: details.webgpu.matmul });
      if (details.webgl && !details.webgl.error) Object.assign(g, { alu: details.webgl.alu, fill: details.webgl.fill });
      const sc = catScore('gpu', g);
      if (sc) scores.gpu = sc;
    }
  } finally {
    clearInterval(timer);
    document.removeEventListener('visibilitychange', onVis);
    try { lock?.release(); } catch { /* ignore */ }
    $('#run').disabled = false; $('#duration').disabled = false;
  }
  $('#runbar').style.width = '100%';
  const secs = ((performance.now() - t0) / 1000).toFixed(0);
  const present = Object.values(scores).filter((v) => v > 0);
  const overall = present.length ? Math.round(geo(present) * 10) / 10 : null;
  $('#status').textContent = `Done in ${clock(secs * 1000)} (target ${fmtDur(duration)}).`;
  showSummary(scores, overall, details);
  for (const v of Object.values(details)) if (v && typeof v === 'object') for (const k of Object.keys(v)) if (typeof v[k] === 'number') v[k] = Math.round(v[k] * 1000) / 1000;
  lastRun = { scores, overall, details, duration };
  saveHistory(lastRun);
  const box = $('#submit-box'), msg = $('#submit-msg');
  box.hidden = false; $('#submit').hidden = true;
  if (hidden) {
    msg.className = 'note';
    msg.textContent = 'Not submitted: this page was hidden during the run (another tab or app covered it, or the screen locked). Browsers slow down hidden pages, so the numbers are too low. Run again and keep this tab visible until it finishes.';
  } else if (present.length < 3) {
    msg.textContent = 'Not submitted: the leaderboard needs at least 3 categories.';
  } else if ($('#autosubmit').checked) {
    submit();
  } else {
    msg.textContent = ''; $('#submit').hidden = false; $('#submit').disabled = false;
  }
}

function showSummary(scores, overall, details) {
  const box = $('#summary'); box.replaceChildren();
  const big = el('div', 'card overall');
  big.append(el('div', 'clabel', 'Overall'), el('div', 'cval', overall ? fmt(overall) : '—'));
  box.append(big);
  for (const [cat, c] of Object.entries(CAT)) {
    if (!(cat in scores)) continue;
    const card = el('div', 'card');
    card.append(el('div', 'clabel', c.label), el('div', 'cval', fmt(scores[cat])));
    const bar = el('div', 'bar'); const fill = el('div', 'fill');
    fill.style.width = Math.min(100, scores[cat] / 30) + '%'; bar.append(fill); card.append(bar);
    box.append(card);
  }
  const tbl = el('table', 'raw');
  const add = (k, v) => { const tr = el('tr'); tr.append(el('td', null, NAME[k] || k), el('td', 'num', `${fmt(v)} ${UNIT[k] || ''}`)); tbl.append(tr); };
  const sect = (t) => { const tr = el('tr', 'sect'); const td = el('td', null, t); td.colSpan = 2; tr.append(td); tbl.append(tr); };
  if (details.cpu_single) { sect('CPU single-core'); for (const k of CAT.cpu_single.keys) add(k, details.cpu_single[k]); }
  if (details.cpu_multi) { sect(`CPU multi-core (${details.threads} threads)`); for (const k of CAT.cpu_multi.keys) add(k, details.cpu_multi[k]); }
  if (details.memory) { sect('Memory (32 MB arrays)'); for (const k of CAT.memory.keys) add(k, details.memory[k]); }
  if (details.wasm) { sect('WebAssembly'); add('simd', details.wasm.simd); add('scalar', details.wasm.scalar); }
  if (details.webgpu && !details.webgpu.error) { sect('WebGPU'); add('fma', details.webgpu.fma); add('matmul', details.webgpu.matmul); }
  if (details.webgl && !details.webgl.error) { sect('WebGL2'); add('alu', details.webgl.alu); add('fill', details.webgl.fill); }
  box.append(tbl);
}

// ---------- history (this browser only) ----------
function saveHistory(r) {
  try {
    const h = JSON.parse(localStorage.getItem('compute-history') || '[]');
    h.unshift({ at: new Date().toISOString(), overall: r.overall, scores: r.scores, duration: r.duration });
    localStorage.setItem('compute-history', JSON.stringify(h.slice(0, 20)));
  } catch { /* private mode */ }
  renderHistory();
}
function renderHistory() {
  let h = [];
  try { h = JSON.parse(localStorage.getItem('compute-history') || '[]'); } catch { /* ignore */ }
  const box = $('#history'); box.replaceChildren();
  $('#history-wrap').hidden = !h.length;
  for (const r of h) {
    const li = el('li');
    const parts = Object.entries(r.scores).map(([k, v]) => `${CAT[k]?.label || k} ${fmt(v)}`).join(' · ');
    li.append(el('b', null, r.overall ? fmt(r.overall) : '—'), el('span', 'muted', ` ${new Date(r.at).toLocaleString()}${r.duration ? ' · ' + fmtDur(r.duration) + ' run' : ''} — ${parts}`));
    box.append(li);
  }
}

// ---------- submit + leaderboard ----------
async function submit() {
  if (!lastRun) return;
  $('#submit').disabled = true; $('#submit-msg').textContent = 'Sending…';
  const body = {
    name: $('#name').value, device: $('#device').value, browser: dev.browser, cores: lastRun.details.threads || cores,
    gpu_name: [lastRun.details.webgpu?.name, webglInfo().name].filter(Boolean).join(' / ').slice(0, 80),
    duration: lastRun.duration, scores: lastRun.scores, details: lastRun.details,
  };
  try {
    localStorage.setItem('compute-name', body.name); localStorage.setItem('compute-device', body.device);
  } catch { /* ignore */ }
  try {
    const r = await fetch('/api/results', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    $('#submit-msg').textContent = `Saved to the leaderboard — rank ${j.rank} of ${j.total} overall.`;
    myId = j.id;
    loadBoard();
  } catch (err) {
    $('#submit-msg').className = 'note';
    $('#submit-msg').textContent = 'Not saved: ' + err.message;
    $('#submit').hidden = false; $('#submit').disabled = false;
  }
}

let sortBy = 'overall', myId = null;
async function loadBoard() {
  const q = new URLSearchParams({ sort: sortBy, limit: '100' });
  if ($('#dur-filter').value) q.set('duration', $('#dur-filter').value);
  const f = $('#filter').value.trim(); if (f) q.set('device', f);
  const tb = $('#board tbody');
  try {
    const r = await fetch('/api/results?' + q); const j = await r.json();
    tb.replaceChildren();
    $('#board-total').textContent = `${j.total} runs saved`;
    j.results.forEach((x, i) => {
      const tr = el('tr'); if (x.id === myId) tr.className = 'mine';
      tr.append(el('td', 'num', String(i + 1)), el('td', null, x.name), el('td', null, x.device),
        el('td', 'hide-s', x.browser), el('td', 'hide-s gpu', x.gpu_name || ''), el('td', 'num hide-s', x.cores || ''));
      for (const k of ['overall', ...Object.keys(CAT)]) {
        const td = el('td', 'num' + (k === sortBy ? ' sorted' : '') + (k === 'overall' ? '' : ' hide-xs'), x[k] == null ? '—' : fmt(x[k]));
        tr.append(td);
      }
      tr.append(el('td', 'num hide-xs', x.duration ? fmtDur(x.duration) : '—'), el('td', 'hide-s muted', x.created));
      tb.append(tr);
    });
    if (!j.results.length) { const tr = el('tr'); const td = el('td', 'muted', 'No results yet — be the first.'); td.colSpan = 14; tr.append(td); tb.append(tr); }
  } catch (err) {
    tb.replaceChildren(); const tr = el('tr'); const td = el('td', 'muted', 'Could not load the leaderboard.'); td.colSpan = 14; tr.append(td); tb.append(tr);
  }
  document.querySelectorAll('#board th[data-sort]').forEach((th) => th.classList.toggle('sorted', th.dataset.sort === sortBy));
}

// ---------- init ----------
async function init() {
  $('#env').textContent = `${dev.device} · ${dev.browser} · ${cores} logical cores reported` + (dev.isSafari ? ' (Safari rounds this; the multi-core test measures the real number)' : '');
  if (!dev.isSafari) $('#not-safari').hidden = false;
  $('#threads').placeholder = 'auto';
  try { $('#autosubmit').checked = localStorage.getItem('compute-autosubmit') !== '0'; } catch { /* ignore */ }
  $('#autosubmit').addEventListener('change', () => { try { localStorage.setItem('compute-autosubmit', $('#autosubmit').checked ? '1' : '0'); } catch { /* ignore */ } });
  for (const id of ['name', 'device']) $('#' + id).addEventListener('change', () => { try { localStorage.setItem('compute-' + id, $('#' + id).value); } catch { /* ignore */ } });
  try {
    $('#name').value = localStorage.getItem('compute-name') || '';
    $('#device').value = localStorage.getItem('compute-device') || dev.device;
  } catch { $('#device').value = dev.device; }
  const gl = webglInfo();
  let gpu = 'WebGL2: ' + (gl.available ? gl.name : 'not available');
  try { const g = await webgpuInfo(); gpu += ' · WebGPU: ' + (g.available ? (g.name || 'available') : 'not available'); } catch { gpu += ' · WebGPU: error'; }
  $('#gpuinfo').textContent = gpu;
  $('#run').addEventListener('click', run);
  $('#submit').addEventListener('click', submit);
  document.querySelectorAll('#board th[data-sort]').forEach((th) => th.addEventListener('click', () => { sortBy = th.dataset.sort; loadBoard(); }));
  const durLabel = () => { $('#duration-label').textContent = fmtDur(+$('#duration').value); };
  $('#duration').addEventListener('input', () => { durLabel(); try { localStorage.setItem('compute-duration', $('#duration').value); } catch { /* ignore */ } });
  try { const d = localStorage.getItem('compute-duration'); if (d) $('#duration').value = d; } catch { /* ignore */ }
  durLabel();
  $('#dur-filter').addEventListener('change', loadBoard);
  let ft; $('#filter').addEventListener('input', () => { clearTimeout(ft); ft = setTimeout(loadBoard, 300); });
  renderHistory();
  loadBoard();
}
init();
