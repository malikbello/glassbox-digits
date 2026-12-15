/* Glassbox Digits: the page. Needs nn.js (window.NN) and the embedded data. */
{
'use strict';
const $ = s => document.querySelector(s);
const D = JSON.parse($('#gb-data').textContent);
const M = D.model;
const BG = [3, 17, 11], EM = [16, 185, 129], EMD = [11, 107, 74], LEM = [216, 247, 74], VIO = [166, 140, 255], INK = [238, 251, 233];
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const div = v => v >= 0 ? (v < 0.5 ? mix(BG, EM, v * 2) : mix(EM, LEM, (v - 0.5) * 2)) : mix(BG, VIO, Math.min(1, -v));
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const dpr = () => Math.min(2, window.devicePixelRatio || 1);
const pct = p => p >= 0.9995 ? '>99.9%' : p < 0.001 ? '<0.1%' : (p * 100).toFixed(1) + '%';
const fmt = n => n.toLocaleString('en-GB');
const esc = v => String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const top2 = p => { let a = 0, b = 1; if (p[b] > p[a]) { a = 1; b = 0; } for (let i = 2; i < 10; i++) { if (p[i] > p[a]) { b = a; a = i; } else if (p[i] > p[b]) b = i; } return [a, b]; };

function b64(s) { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; }
function sprite(src, n) {
  return new Promise((ok, fail) => {
    const im = new Image();
    im.onload = () => {
      const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
      const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0);
      const d = x.getImageData(0, 0, c.width, c.height).data, out = new Uint8Array(n * 784), cols = im.width / 28;
      for (let k = 0; k < n; k++) {
        const r0 = Math.floor(k / cols) * 28, c0 = (k % cols) * 28;
        for (let y = 0; y < 28; y++) for (let q = 0; q < 28; q++) out[k * 784 + y * 28 + q] = d[((r0 + y) * im.width + c0 + q) * 4];
      }
      ok(out);
    };
    im.onerror = fail;
    im.src = 'data:image/png;base64,' + src;
  });
}
function sizeCanvas(c, h) {
  const w = c.clientWidth, H = h || c.clientHeight, r = dpr();
  if (c.width !== Math.round(w * r) || c.height !== Math.round(H * r)) { c.width = Math.round(w * r); c.height = Math.round(H * r); }
  const ctx = c.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0);
  return [ctx, w, H];
}

/* ------------------------------------------------------------ state */
const finalP = new Float32Array(b64(M.final).buffer);
const replay = M.snaps.map((s, i, all) => ({ step: s.step, epoch: s.epoch, loss: s.loss, acc: s.acc,
  T: i === all.length - 1 ? M.temperature : 1, final: i === all.length - 1, q: s.q, scales: s.scales,
  P: i === all.length - 1 ? finalP : null }));
const S = { mode: 'replay', ti: replay.length - 1, P: finalP, T: M.temperature, x: null, map: null, f: null, ev: null, pair: [-1, -1],
  evOn: true, source: 'draw', label: null, sample: -1, focus: null, hover: null, sel: null, tests: [], demo: 0,
  mistakes: [], mi: 0, live: null, follow: true, play: 0, test: null, train: null, inkDirty: false };
const params = e => e.P || (e.P = NN.dequant(new Int8Array(b64(e.q).buffer), e.scales));
const timeline = () => S.mode === 'live' && S.live ? S.live.snaps.concat(S.live.head ? [S.live.head] : []) : replay;

/* ------------------------------------------------------------ prediction */
function recompute() {
  if (S.x) {
    S.f = NN.forward(S.P, S.x, S.T);
    const [a, b] = top2(S.f.probs);
    S.pair = [a, S.f.probs[b] >= 0.05 ? b : -1];
    S.ev = NN.evidence(S.P, S.f, S.pair[0], S.pair[1]);
  } else { S.f = null; S.ev = null; S.pair = [-1, -1]; }
  renderPred(); drawPad(); netDirty = true; drawFields();
}

const barsEl = $('#bars');
barsEl.innerHTML = Array.from({ length: 10 }, (_, d) => `<div class="bar" id="bar${d}"><span>${d}</span><i></i><span>–</span></div>`).join('');
function renderPred() {
  const f = S.f, e = timeline()[S.ti];
  for (let d = 0; d < 10; d++) {
    const row = $('#bar' + d), p = f ? f.probs[d] : 0;
    row.className = 'bar' + (f && d === S.pair[0] ? ' top' : f && d === S.pair[1] ? ' two' : '');
    row.children[1].style.width = (p * 100).toFixed(1) + '%';
    row.children[2].textContent = f ? pct(p) : '–';
  }
  const say = $('#say'), warn = $('#warn');
  warn.textContent = '';
  if (!f) {
    $('#digit').textContent = '·';
    $('#conf').innerHTML = '–<small>confidence</small>';
    say.textContent = 'Draw a digit from 0 to 9 and watch the network decide.';
    $('#active').innerHTML = '&nbsp;';
    return;
  }
  const [a] = S.pair, sorted = top2(f.probs), b = sorted[1], pa = f.probs[a], pb = f.probs[b];
  $('#digit').textContent = a;
  $('#conf').innerHTML = `${pct(pa)}<small>confidence</small>`;
  say.innerHTML = pa >= 0.9
    ? `Sure it is a <em>${a}</em>. Its next best guess, ${b}, gets ${pct(pb)}.`
    : pa >= 0.6
      ? `Leaning towards <em>${a}</em>, with ${b} as the runner-up at ${pct(pb)}. Lemon pixels argue for ${a}, violet ones for ${b}.`
      : `Torn between <em>${a}</em> (${pct(pa)}) and ${b} (${pct(pb)}). Lemon pixels make it a ${a}; violet pixels make it a ${b}.`;
  if (e && e.final && NN.energy(f.logits, S.T) > M.energyP99) warn.textContent = 'This looks unlike the digits it learned from, so treat the answer with care.';
  else if (e && !e.final && S.mode === 'replay') warn.textContent = 'You are looking at the network part way through training.';
  else if (S.mode === 'live') warn.textContent = 'Live network: raw softmax, not yet calibrated.';
  let a1 = 0, a2 = 0; for (const v of f.h1) if (v > 0) a1++; for (const v of f.h2) if (v > 0) a2++;
  $('#active').innerHTML = `<b>${a1}</b> / 64 active · <b>${a2}</b> / 32 active`;
  if (S.source === 'sample' && S.label !== null) {
    $('#hint').textContent = a === S.label ? `Test digit ${fmt(S.sample)}, labelled ${S.label}. The network agrees.` : `Test digit ${fmt(S.sample)}, labelled ${S.label}. The network says ${a}: a mistake.`;
  }
}

/* ------------------------------------------------------------ drawing pad */
const pad = $('#pad'), ink = document.createElement('canvas');
ink.width = ink.height = 560;
const ictx = ink.getContext('2d', { willReadFrequently: true });
let drawing = false, last = null, hasInk = false, pending = false;
const evc = document.createElement('canvas'); evc.width = evc.height = 28;
function padXY(e) { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * 560, (e.clientY - r.top) / r.height * 560]; }
function seg(a, b) {
  ictx.strokeStyle = rgba(INK, 1); ictx.lineWidth = 40; ictx.lineCap = 'round'; ictx.lineJoin = 'round';
  ictx.beginPath(); ictx.moveTo(a[0], a[1]); ictx.lineTo(b[0], b[1]); ictx.stroke();
}
function readInk() {
  const d = ictx.getImageData(0, 0, 560, 560).data, A = new Float32Array(560 * 560);
  for (let i = 0; i < A.length; i++) A[i] = d[i * 4 + 3] / 255;
  S.x = NN.preprocess(A, 560, 560); S.map = S.x ? S.x.map : null;
  recompute();
}
function schedule() { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; readInk(); }); } }
pad.addEventListener('pointerdown', e => {
  stopDemo();
  if (S.source !== 'draw') clearInk(false);
  S.source = 'draw'; S.label = null; drawing = true; hasInk = true;
  pad.setPointerCapture(e.pointerId); last = padXY(e); seg(last, last); schedule();
  $('#hint').textContent = 'Keep going. The answer updates as you draw.';
});
pad.addEventListener('pointermove', e => {
  if (!drawing) return;
  const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const ev of evs.length ? evs : [e]) { const p = padXY(ev); seg(last, p); last = p; }
  schedule();
});
const endStroke = () => { if (drawing) { drawing = false; schedule(); $('#hint').textContent = 'Add strokes, or press C to clear and save it to My tests.'; } };
pad.addEventListener('pointerup', endStroke);
pad.addEventListener('pointercancel', endStroke);

function clearInk(save = true) {
  if (save && hasInk && S.source === 'draw' && S.x && S.f) saveTest();
  ictx.clearRect(0, 0, 560, 560); hasInk = false;
  S.x = null; S.map = null; S.source = 'draw'; S.label = null;
  $('#hint').textContent = 'Draw with a mouse, finger or pen. Press C to clear.';
  recompute();
}

function drawPad() {
  const [c, w, h] = sizeCanvas(pad);
  c.fillStyle = '#020c07'; c.fillRect(0, 0, w, h);
  c.fillStyle = rgba(EM, 0.16);
  for (let i = 1; i < 14; i++) for (let j = 1; j < 14; j++) c.fillRect(i * w / 14 - 0.75, j * h / 14 - 0.75, 1.5, 1.5);
  c.imageSmoothingEnabled = true;
  c.drawImage(ink, 0, 0, w, h);
  if (S.evOn && S.ev && S.x) {
    let m = 1e-9; for (const v of S.ev) m = Math.max(m, Math.abs(v));
    const g = evc.getContext('2d'), img = g.createImageData(28, 28);
    for (let p = 0; p < 784; p++) {
      const v = S.ev[p] / m, col = v >= 0 ? LEM : VIO, a = Math.min(1, Math.abs(v) * 1.3);
      img.data[p * 4] = col[0]; img.data[p * 4 + 1] = col[1]; img.data[p * 4 + 2] = col[2]; img.data[p * 4 + 3] = a * 235;
    }
    g.putImageData(img, 0, 0);
    let L = 0, T = 0, W = 560, H = 560;
    if (S.map) { const k = S.map; L = k.cx + (-14 - k.dx) / k.s; T = k.cy + (-14 - k.dy) / k.s; W = H = 28 / k.s; }
    const sc = w / 560;
    c.globalAlpha = 0.92; c.drawImage(evc, L * sc, T * sc, W * sc, H * sc); c.globalAlpha = 1;
  }
}

/* ------------------------------------------------------------ samples, mistakes, demo */
let order = null;
function loadSample(k, note) {
  S.source = 'sample'; S.sample = k; S.label = D.testLabels[k]; hasInk = false;
  const x = new Float32Array(784), img = ictx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = S.test[k * 784 + i] / 255; x[i] = v;
    img.data[i * 4] = INK[0]; img.data[i * 4 + 1] = INK[1]; img.data[i * 4 + 2] = INK[2]; img.data[i * 4 + 3] = v * 255;
  }
  const t = document.createElement('canvas'); t.width = t.height = 28; t.getContext('2d').putImageData(img, 0, 0);
  ictx.clearRect(0, 0, 560, 560); ictx.imageSmoothingEnabled = true; ictx.drawImage(t, 0, 0, 560, 560);
  S.x = x; S.map = null; recompute();
  if (note) $('#hint').textContent = note;
}
function nextSample() { const r = Math.floor(Math.random() * D.testLabels.length); loadSample(r); }
function nextMistake() {
  if (!S.mistakes.length) return;
  const k = S.mistakes[S.mi++ % S.mistakes.length];
  goFinal(); loadSample(k);
}
function stopDemo() { if (S.demo) { clearInterval(S.demo); S.demo = 0; $('#bDemo').setAttribute('aria-pressed', 'false'); $('#bDemo').textContent = '▷ Play demo'; } }
function toggleDemo() {
  if (S.demo) return stopDemo();
  let n = 0;
  const go = () => { n++; (n % 4 === 0 && S.mistakes.length) ? nextMistake() : nextSample(); };
  go(); S.demo = setInterval(go, still ? 3500 : 2200);
  $('#bDemo').setAttribute('aria-pressed', 'true'); $('#bDemo').textContent = '❚❚ Stop demo';
}

/* ------------------------------------------------------------ my tests */
function thumb(x, c) {
  c.width = c.height = 28; const g = c.getContext('2d'), img = g.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { img.data[i * 4] = INK[0]; img.data[i * 4 + 1] = INK[1]; img.data[i * 4 + 2] = INK[2]; img.data[i * 4 + 3] = x[i] * 255; }
  g.putImageData(img, 0, 0);
}
function saveTest() {
  S.tests.unshift({ x: S.x.slice(), url: ink.toDataURL(), pred: S.pair[0], p: S.f.probs[S.pair[0]] });
  S.tests = S.tests.slice(0, 12); renderTests();
}
function renderTests() {
  const box = $('#tests'); box.textContent = '';
  S.tests.forEach((t, i) => {
    const b = document.createElement('button'), c = document.createElement('canvas'), s = document.createElement('span');
    thumb(t.x, c); s.textContent = '→ ' + t.pred; s.className = 'ok';
    b.title = `Read as ${t.pred} at ${pct(t.p)}. Click to load it again.`;
    b.append(c, s); b.addEventListener('click', () => restoreTest(i)); box.append(b);
  });
}
function restoreTest(i) {
  const t = S.tests[i], im = new Image();
  im.onload = () => { stopDemo(); ictx.clearRect(0, 0, 560, 560); ictx.drawImage(im, 0, 0); S.source = 'draw'; S.label = null; hasInk = false; readInk(); };
  im.src = t.url;
}

/* ------------------------------------------------------------ network diagram */
const net = $('#net'), tip = $('#tip');
const cache = document.createElement('canvas');
let netDirty = true, geo = null, edges = [], sparks = [], lastT = 0;
function layout(w, h) {
  const g = Math.min(w * 0.2, h * 0.6), cell = g / 28, gx = w * 0.11 - g / 2, gy = (h - g) / 2;
  const col = (n, x, y0, y1, r) => Array.from({ length: n }, (_, i) => ({ x, y: n === 1 ? (y0 + y1) / 2 : y0 + (y1 - y0) * i / (n - 1), r }));
  return { w, h, g, cell, gx, gy,
    L: [null, col(64, w * 0.35, 10, h - 10, Math.max(2.2, h / 200)), col(32, w * 0.61, 18, h - 18, Math.max(3.4, h / 125)), col(10, w * 0.86, h * 0.07, h * 0.93, Math.max(7, h / 52))] };
}
const pix = p => [geo.gx + (p % 28 + 0.5) * geo.cell, geo.gy + (Math.floor(p / 28) + 0.5) * geo.cell];
function buildEdges() {
  const v = NN.views(S.P), f = S.f, E = [];
  const pushTop = (arr, k, key) => arr.sort((a, b) => Math.abs(b[key]) - Math.abs(a[key])).slice(0, k);
  if (f) {
    for (let j = 0; j < 64; j++) {
      if (f.h1[j] <= 0) continue;
      const cs = f.nz.map(p => ({ p, c: v.w1[j * 784 + p] * f.x[p] }));
      const pos = cs.filter(o => o.c > 0).sort((a, b) => b.c - a.c).slice(0, 3);
      const neg = cs.filter(o => o.c < 0).sort((a, b) => a.c - b.c).slice(0, 1);
      for (const o of pos.concat(neg)) E.push({ l: 1, i: o.p, j, c: o.c });
    }
    for (let j = 0; j < 32; j++) for (let i = 0; i < 64; i++) { const c = v.w2[j * 64 + i] * f.h1[i]; if (c) E.push({ l: 2, i, j, c }); }
    for (let k = 0; k < 10; k++) for (let j = 0; j < 32; j++) { const c = v.w3[k * 32 + j] * f.h2[j]; if (c) E.push({ l: 3, i: j, j: k, c }); }
  } else {
    for (let j = 0; j < 64; j++) {
      const cs = []; for (let p = 0; p < 784; p++) cs.push({ p, c: v.w1[j * 784 + p] });
      for (const o of pushTop(cs, 2, 'c')) E.push({ l: 1, i: o.p, j, c: o.c * 0.35 });
    }
    const w2 = []; for (let j = 0; j < 32; j++) for (let i = 0; i < 64; i++) w2.push({ l: 2, i, j, c: v.w2[j * 64 + i] * 0.5 });
    E.push(...pushTop(w2, 320, 'c'));
    for (let k = 0; k < 10; k++) for (let j = 0; j < 32; j++) E.push({ l: 3, i: j, j: k, c: v.w3[k * 32 + j] * 0.6 });
  }
  // normalise within each layer, keep the meaningful ones
  for (const l of [1, 2, 3]) {
    const es = E.filter(e => e.l === l); let m = 1e-9; for (const e of es) m = Math.max(m, Math.abs(e.c));
    for (const e of es) e.s = Math.abs(e.c) / m;
  }
  edges = E.filter(e => e.s > (e.l === 1 ? 0.04 : 0.07)).sort((a, b) => a.s - b.s);
  if (edges.length > 1400) edges = edges.slice(edges.length - 1400);
  const ends = e => {
    const a = e.l === 1 ? pix(e.i) : [geo.L[e.l - 1][e.i].x, geo.L[e.l - 1][e.i].y];
    const b = geo.L[e.l][e.j];
    return [a[0], a[1], b.x, b.y];
  };
  for (const e of edges) e.p = ends(e);
  const strong = edges.filter(e => e.c > 0 && f).slice(-60);
  sparks = strong.map(e => ({ e, t: Math.random(), v: 0.22 + Math.random() * 0.3 }));
}
const touches = (e, F) => F && ((e.l === F.L && e.j === F.i) || (e.l === F.L + 1 && e.i === F.i) || (F.L === 0 && e.l === 1 && e.i === F.i));
function drawCache() {
  const r = dpr(); cache.width = net.width; cache.height = net.height;
  const c = cache.getContext('2d'); c.setTransform(r, 0, 0, r, 0, 0);
  const { g, cell, gx, gy, L } = geo, f = S.f, F = S.focus;
  // input grid
  for (let p = 0; p < 784; p++) {
    const v = S.x ? S.x[p] : 0, x = gx + (p % 28) * cell, y = gy + Math.floor(p / 28) * cell;
    c.fillStyle = v > 0.02 ? rgba(mix(EMD, LEM, v), 0.25 + 0.75 * v) : rgba(EM, 0.07);
    c.fillRect(x + 0.4, y + 0.4, cell - 0.8, cell - 0.8);
  }
  c.strokeStyle = rgba(EM, 0.25); c.lineWidth = 1; c.strokeRect(gx - 3, gy - 3, g + 6, g + 6);
  // connections
  for (const e of edges) {
    const [x1, y1, x2, y2] = e.p, dx = (x2 - x1) * 0.5;
    let a = 0.05 + 0.75 * e.s ** 1.3;
    if (F) a = touches(e, F) ? Math.min(1, a * 2 + 0.25) : a * 0.15;
    c.strokeStyle = e.c >= 0 ? rgba(mix(EM, LEM, e.s), a) : rgba(VIO, a * 0.9);
    c.lineWidth = 0.45 + 1.7 * e.s;
    c.beginPath(); c.moveTo(x1, y1); c.bezierCurveTo(x1 + dx, y1, x2 - dx, y2, x2, y2); c.stroke();
  }
  // neurons
  const acts = [null, f && f.h1, f && f.h2, f && f.probs];
  for (let l = 1; l <= 3; l++) {
    const A = acts[l]; let m = 1e-9; if (A) for (const v of A) m = Math.max(m, v);
    L[l].forEach((n, i) => {
      const a = A ? A[i] / (l === 3 ? 1 : m) : 0, top = l === 3 && f && i === S.pair[0], focus = F && F.L === l && F.i === i;
      if (a > 0.02) {
        c.fillStyle = rgba(top ? LEM : mix(EM, LEM, a), 0.13 * a + 0.05);
        c.beginPath(); c.arc(n.x, n.y, n.r * (2.2 + 1.2 * a), 0, 7); c.fill();
      }
      c.beginPath(); c.arc(n.x, n.y, n.r * (a > 0.02 ? 0.85 + 0.45 * a : 0.85), 0, 7);
      c.fillStyle = a > 0.02 ? rgba(mix(EM, LEM, a), 1) : '#061a11'; c.fill();
      c.strokeStyle = focus ? rgba(LEM, 1) : a > 0.02 ? rgba(LEM, 0.4 * a) : rgba(EM, 0.45); c.lineWidth = focus ? 2 : 1; c.stroke();
      if (l === 3) {
        c.font = `500 ${Math.max(13, n.r * 1.3)}px "JetBrains Mono", monospace`; c.textBaseline = 'middle';
        c.fillStyle = top ? rgba(LEM, 1) : rgba([138, 172, 155], 1); c.fillText(String(i), n.x + n.r + 12, n.y);
      }
    });
  }
}
function bez(p, t) {
  const [x1, y1, x2, y2] = p, dx = (x2 - x1) * 0.5, u = 1 - t;
  return [u * u * u * x1 + 3 * u * u * t * (x1 + dx) + 3 * u * t * t * (x2 - dx) + t * t * t * x2, u * u * u * y1 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y2];
}
function frame(now) {
  if (document.body.dataset.mode === 'sketch') { requestAnimationFrame(frame); return; }
  const dt = Math.min(0.05, (now - lastT) / 1000 || 0); lastT = now;
  const [c, w, h] = sizeCanvas(net);
  if (!geo || geo.w !== w || geo.h !== h) { geo = layout(w, h); netDirty = true; }
  if (netDirty) { buildEdges(); drawCache(); netDirty = false; }
  c.clearRect(0, 0, w, h); c.drawImage(cache, 0, 0, w, h);
  if (!still && S.f) {
    for (const s of sparks) {
      s.t += s.v * dt; if (s.t > 1) s.t -= 1;
      const [x, y] = bez(s.e.p, s.t);
      c.fillStyle = rgba(LEM, 0.22); c.beginPath(); c.arc(x, y, 3.6, 0, 7); c.fill();
      c.fillStyle = rgba([245, 255, 200], 0.95); c.beginPath(); c.arc(x, y, 1.4, 0, 7); c.fill();
    }
  }
  requestAnimationFrame(frame);
}
net.addEventListener('pointermove', e => {
  if (!geo) return;
  const r = net.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  let best = null, bd = 14;
  for (let l = 1; l <= 3; l++) geo.L[l].forEach((n, i) => { const d = Math.hypot(n.x - x, n.y - y); if (d < Math.max(bd, n.r + 4) && (!best || d < best.d)) best = { L: l, i, d }; });
  const was = S.hover; S.hover = best;
  if ((was && was.L) !== (best && best.L) || (was && was.i) !== (best && best.i)) { S.focus = best || selFocus(); netDirty = true; showTip(best, x, y); }
});
net.addEventListener('pointerleave', () => { S.hover = null; S.focus = selFocus(); netDirty = true; tip.style.display = 'none'; });
net.addEventListener('click', () => { if (S.hover) select(S.hover.L === 1 ? { layer: 1, r: S.hover.i } : S.hover.L === 2 ? { layer: 2, r: S.hover.i, c: strongestIn(2, S.hover.i) } : { layer: 3, r: S.hover.i, c: strongestIn(3, S.hover.i) }); });
function strongestIn(layer, r) { const v = NN.views(S.P), w = layer === 2 ? v.w2 : v.w3, n = layer === 2 ? 64 : 32; let b = 0; for (let i = 1; i < n; i++) if (Math.abs(w[r * n + i]) > Math.abs(w[r * n + b])) b = i; return b; }
function showTip(n, x, y) {
  if (!n) { tip.style.display = 'none'; return; }
  const f = S.f, v = NN.views(S.P);
  let html = '';
  if (n.L === 1) html = `<b>Layer 1 · neuron ${n.i}</b><br><span class="mono">${f ? 'activation ' + f.h1[n.i].toFixed(3) : 'no input yet'}</span><canvas id="tipc"></canvas>`;
  else if (n.L === 2) {
    const votes = Array.from({ length: 10 }, (_, k) => [k, v.w3[k * 32 + n.i]]).sort((a, b) => b[1] - a[1]).slice(0, 3).map(o => o[0]).join(', ');
    html = `<b>Layer 2 · neuron ${n.i}</b><br><span class="mono">${f ? 'activation ' + f.h2[n.i].toFixed(3) : 'no input yet'}</span><br>Votes most for ${votes}`;
  } else html = `<b>Output · digit ${n.i}</b><br><span class="mono">${f ? 'probability ' + pct(f.probs[n.i]) + '<br>score ' + f.logits[n.i].toFixed(2) : 'no input yet'}</span>`;
  tip.innerHTML = html; tip.style.display = 'block';
  const box = net.getBoundingClientRect();
  tip.style.left = Math.min(x + 18, box.width - 200) + 'px'; tip.style.top = Math.max(0, Math.min(y - 20, box.height - 240)) + 'px';
  if (n.L === 1) fieldTo($('#tipc'), n.i, 1);
}

/* ------------------------------------------------------------ weight views */
const fields = $('#fields'), mats = $('#mats'), traj = $('#traj');
const tile = document.createElement('canvas'); tile.width = tile.height = 28;
function fieldImg(P, j) {
  const w = NN.views(P).w1, g = tile.getContext('2d'), img = g.createImageData(28, 28);
  let m = 1e-9; for (let p = 0; p < 784; p++) m = Math.max(m, Math.abs(w[j * 784 + p]));
  for (let p = 0; p < 784; p++) { const c = div(w[j * 784 + p] / m); img.data[p * 4] = c[0]; img.data[p * 4 + 1] = c[1]; img.data[p * 4 + 2] = c[2]; img.data[p * 4 + 3] = 255; }
  g.putImageData(img, 0, 0); return tile;
}
function fieldTo(c, j, scale) {
  c.width = c.height = 28 * 4; const g = c.getContext('2d'); g.imageSmoothingEnabled = false;
  g.drawImage(fieldImg(S.P, j), 0, 0, 112, 112);
}
function drawFields() {
  const [c, w] = sizeCanvas(fields, fields.clientWidth);
  const gap = 3, t = (w - gap * 7) / 8, f = S.f;
  let m = 1e-9; if (f) for (const v of f.h1) m = Math.max(m, v);
  c.fillStyle = '#03110b'; c.fillRect(0, 0, w, w); c.imageSmoothingEnabled = true;
  for (let j = 0; j < 64; j++) {
    const x = (j % 8) * (t + gap), y = Math.floor(j / 8) * (t + gap);
    c.drawImage(fieldImg(S.P, j), x, y, t, t);
    const a = f ? f.h1[j] / m : 0, sel = S.sel && S.sel.layer === 1 && S.sel.r === j;
    if (f && a <= 0) { c.fillStyle = 'rgba(3,17,11,0.55)'; c.fillRect(x, y, t, t); }
    if (a > 0 || sel) { c.strokeStyle = sel ? rgba(LEM, 1) : rgba(LEM, 0.25 + 0.75 * a); c.lineWidth = sel ? 2.5 : 1 + 1.5 * a; c.strokeRect(x + 0.5, y + 0.5, t - 1, t - 1); }
  }
}
fields.addEventListener('click', e => {
  const r = fields.getBoundingClientRect(), t = r.width / 8;
  const j = Math.min(7, Math.floor((e.clientY - r.top) / t)) * 8 + Math.min(7, Math.floor((e.clientX - r.left) / t));
  select({ layer: 1, r: j });
});
let matGeo = null;
function drawMats() {
  const w = mats.clientWidth, c2 = w / 64, c3 = w / 32, lab = 26;
  const h = lab + 32 * c2 + 14 + lab + 10 * c3;
  const [c] = sizeCanvas(mats, h); mats.style.height = h + 'px';
  const v = NN.views(S.P);
  matGeo = { c2, c3, y2: lab, y3: lab + 32 * c2 + 14 + lab };
  c.clearRect(0, 0, w, h);
  c.font = '13px Inter, system-ui, sans-serif'; c.textBaseline = 'alphabetic'; c.fillStyle = '#8aac9b';
  c.fillText('Layer 2 · 32 neurons × 64 inputs', 0, lab - 9);
  c.fillText('Output · 10 digits × 32 inputs', 0, matGeo.y3 - 9);
  const grid = (W, rows, cols, y0, cs) => {
    let m = 1e-9; for (const x of W) m = Math.max(m, Math.abs(x));
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) { c.fillStyle = rgba(div(W[r * cols + q] / m), 1); c.fillRect(q * cs, y0 + r * cs, cs - 0.6, cs - 0.6); }
  };
  grid(v.w2, 32, 64, matGeo.y2, c2); grid(v.w3, 10, 32, matGeo.y3, c3);
  if (S.sel && S.sel.layer > 1) {
    const cs = S.sel.layer === 2 ? c2 : c3, y0 = S.sel.layer === 2 ? matGeo.y2 : matGeo.y3;
    c.strokeStyle = rgba(LEM, 1); c.lineWidth = 2; c.strokeRect(S.sel.c * cs - 1, y0 + S.sel.r * cs - 1, cs + 1.4, cs + 1.4);
  }
}
mats.addEventListener('click', e => {
  if (!matGeo) return;
  const r = mats.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, g = matGeo;
  if (y >= g.y2 && y < g.y2 + 32 * g.c2) select({ layer: 2, r: Math.floor((y - g.y2) / g.c2), c: Math.min(63, Math.floor(x / g.c2)) });
  else if (y >= g.y3 && y < g.y3 + 10 * g.c3) select({ layer: 3, r: Math.floor((y - g.y3) / g.c3), c: Math.min(31, Math.floor(x / g.c3)) });
});
const selFocus = () => S.sel ? { L: S.sel.layer, i: S.sel.r } : null;
function select(sel) { S.sel = sel; S.focus = S.hover || selFocus(); netDirty = true; drawFields(); drawMats(); drawTraj(); }
function weightAt(P, sel) { const v = NN.views(P); return sel.layer === 2 ? v.w2[sel.r * 64 + sel.c] : v.w3[sel.r * 32 + sel.c]; }
function drawTraj() {
  const [c, w, h] = sizeCanvas(traj, 110), tl = timeline(), sel = S.sel;
  c.clearRect(0, 0, w, h);
  if (!sel || !tl.length) return;
  if (sel.layer === 1) {
    $('#selName').textContent = `Layer 1 · neuron ${sel.r}, learning to see`;
    const n = Math.min(tl.length, 8), gap = 4, t = Math.min(h - 22, (w - gap * (n - 1)) / n);
    c.imageSmoothingEnabled = true;
    for (let k = 0; k < n; k++) {
      const idx = n === 1 ? 0 : Math.round(k * (tl.length - 1) / (n - 1)), x = k * (t + gap);
      c.drawImage(fieldImg(params(tl[idx]), sel.r), x, 0, t, t);
      if (idx === S.ti) { c.strokeStyle = rgba(LEM, 1); c.lineWidth = 2; c.strokeRect(x + 1, 1, t - 2, t - 2); }
    }
    c.font = '13px "JetBrains Mono", monospace'; c.fillStyle = '#8aac9b'; c.textBaseline = 'top';
    c.fillText('random start', 0, t + 6); const lbl = 'trained'; c.fillText(lbl, (n - 1) * (t + gap) + t - c.measureText(lbl).width, t + 6);
    const f = S.f; $('#selVal').innerHTML = f ? `${f.h1[sel.r].toFixed(3)}<small>activation now</small>` : '–';
    $('#selNote').textContent = 'Lemon areas are where ink excites this neuron. Watch them sharpen from noise.';
    return;
  }
  const vals = tl.map(e => weightAt(params(e), sel)), cur = vals[S.ti], prev = vals[Math.max(0, S.ti - 1)];
  $('#selName').textContent = sel.layer === 2 ? `W₂: layer 1 neuron ${sel.c} → layer 2 neuron ${sel.r}` : `W₃: layer 2 neuron ${sel.c} → digit ${sel.r}`;
  $('#selVal').innerHTML = `${cur >= 0 ? '+' : '−'}${Math.abs(cur).toFixed(4)}<small>Δ ${(cur - prev >= 0 ? '+' : '−') + Math.abs(cur - prev).toFixed(4)}</small>`;
  $('#selNote').textContent = 'This weight across every saved moment of training. The lemon dot is where you are.';
  let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals); if (hi - lo < 1e-6) hi = lo + 1;
  const X = i => 6 + (w - 12) * (tl.length === 1 ? 1 : i / (tl.length - 1)), Y = v => 8 + (h - 16) * (1 - (v - lo) / (hi - lo));
  c.strokeStyle = 'rgba(138,172,155,0.25)'; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.stroke(); c.setLineDash([]);
  c.strokeStyle = rgba(cur >= 0 ? EM : VIO, 1); c.lineWidth = 2; c.beginPath();
  vals.forEach((v, i) => i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))); c.stroke();
  c.fillStyle = rgba(LEM, 1); c.beginPath(); c.arc(X(S.ti), Y(cur), 4.5, 0, 7); c.fill();
}

/* ------------------------------------------------------------ training panel */
const scrub = $('#scrub'), curves = $('#curves');
function setTi(i, keepFollow) {
  const tl = timeline(); i = Math.max(0, Math.min(tl.length - 1, i));
  S.ti = i; const e = tl[i]; S.P = params(e); S.T = e.T;
  scrub.max = tl.length - 1; scrub.value = i;
  if (!keepFollow) S.follow = i === tl.length - 1;
  renderEpoch(); recompute(); drawMats(); drawTraj(); drawCurves();
}
function renderEpoch() {
  const e = timeline()[S.ti], ep = $('#ep');
  if (!e) { ep.innerHTML = 'Random start<small>Press start to train</small>'; return; }
  if (S.mode === 'replay') {
    const title = e.step === 0 ? 'Random start' : e.epoch < 1 ? `Step ${fmt(e.step)}` : `Epoch ${Math.round(e.epoch)} / ${M.epochs}`;
    ep.innerHTML = `${esc(title)}<small>${e.step ? esc(fmt(e.step * M.batch)) + ' digits seen · ' : ''}validation ${esc(pct(e.acc))} · recorded run, AdamW</small>`;
  } else {
    const L = S.live, rate = L.rate ? ` · ${fmt(Math.round(L.rate / 100) * 100)} digits a second` : '';
    ep.innerHTML = `Epoch ${e.epoch.toFixed(2)} / ${L.epochs}<small>test ${e.acc != null ? pct(e.acc) : pct(L.acc || 0)} on 2,000 digits${rate}</small>`;
  }
}
scrub.addEventListener('input', () => { stopPlay(); setTi(+scrub.value); });
function drawCurves() {
  const [c, w, h] = sizeCanvas(curves, 150), tl = timeline();
  c.clearRect(0, 0, w, h);
  const pts = S.mode === 'replay' ? [[0, replay[0].loss]].concat(M.curve) : (S.live ? S.live.curve : []);
  const maxStep = S.mode === 'replay' ? replay[replay.length - 1].step : Math.max(1, ...pts.map(p => p[0]), ...tl.map(e => e.step));
  const X = s => 4 + (w - 8) * Math.log1p(s) / Math.log1p(maxStep), maxL = Math.max(0.5, ...pts.map(p => p[1]));
  const YL = v => 6 + (h - 12) * (1 - v / maxL), YA = v => 6 + (h - 12) * (1 - v);
  c.strokeStyle = 'rgba(138,172,155,0.15)'; c.lineWidth = 1;
  for (const v of [0, 0.5, 1]) { c.beginPath(); c.moveTo(0, YA(v)); c.lineTo(w, YA(v)); c.stroke(); }
  const cur = tl[S.ti], cs = cur ? cur.step : 0;
  const line = (arr, Y, col, upto) => { c.strokeStyle = col; c.lineWidth = 2; c.beginPath(); let k = 0; for (const p of arr) { if (upto != null && p[0] > upto) break; k++ ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1])); } c.stroke(); };
  line(pts, YL, rgba(EM, 0.18)); line(pts, YL, rgba(EM, 1), cs);
  const acc = tl.filter(e => e.acc != null).map(e => [e.step, e.acc]);
  line(acc, YA, rgba(LEM, 0.2)); line(acc, YA, rgba(LEM, 1), cs);
  c.strokeStyle = rgba(LEM, 0.5); c.setLineDash([2, 3]); c.beginPath(); c.moveTo(X(cs), 0); c.lineTo(X(cs), h); c.stroke(); c.setLineDash([]);
  if (cur && cur.acc != null) { c.fillStyle = rgba(LEM, 1); c.beginPath(); c.arc(X(cs), YA(cur.acc), 4, 0, 7); c.fill(); }
  $('#curveNote').textContent = 'steps on a log scale';
}
function stopPlay() { if (S.play) { clearInterval(S.play); S.play = 0; $('#bPlay').textContent = '▷ Replay training'; } }
function togglePlay() {
  if (S.mode !== 'replay') return;
  if (S.play) return stopPlay();
  if (S.ti >= replay.length - 1) setTi(0);
  $('#bPlay').textContent = '❚❚ Pause';
  S.play = setInterval(() => { if (S.ti >= replay.length - 1) return stopPlay(); setTi(S.ti + 1); }, still ? 900 : 650);
}
function goFinal() { if (S.mode !== 'replay') setMode('replay'); stopPlay(); setTi(replay.length - 1); }

/* live training in a worker */
function startLive() {
  const src = $('#nn-src').textContent + '\n' + $('#wk-src').textContent;
  const wk = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
  S.live = { wk, snaps: [], head: null, curve: [], epochs: 8, rate: 0, acc: null, running: false, done: false };
  wk.onmessage = ev => {
    const m = ev.data, L = S.live, e = { step: m.step, epoch: m.epoch, loss: m.loss, acc: m.acc, P: m.P, T: 1 };
    L.rate = m.rate; if (m.loss != null) L.curve.push([m.step, m.loss]);
    if (m.type === 'snap') { L.snaps.push(e); L.acc = m.acc; L.head = null; } else { e.acc = null; L.head = e; }
    if (m.done && m.type === 'snap') { L.running = false; L.done = true; liveButtons(); }
    if (S.mode === 'live') {
      const tl = timeline();
      if (S.follow) liveSync(tl.length - 1); else { scrub.max = tl.length - 1; renderEpoch(); }
    }
  };
  const n = D.trainLabels.length, nt = 2000;
  wk.postMessage({ type: 'init', seed: 2026, epochs: 8, imgs: S.train, labels: D.trainLabels, tx: S.test.slice(0, nt * 784), ty: D.testLabels.slice(0, nt) });
}
let liveQueued = false;
function liveSync(i) {
  if (liveQueued) return; liveQueued = true;
  requestAnimationFrame(() => { liveQueued = false; if (S.mode === 'live' && S.follow) setTi(timeline().length - 1, true); });
}
function liveButtons() {
  const L = S.live, b = $('#bRun');
  b.textContent = !L || (!L.running && !L.snaps.length) ? '▷ Start from random' : L.done ? '↺ Train again' : L.running ? '❚❚ Pause' : '▷ Resume';
}
$('#bRun').addEventListener('click', () => {
  let L = S.live;
  if (L && L.done) { L.wk.terminate(); S.live = null; L = null; }
  if (!L) { startLive(); L = S.live; S.follow = true; }
  if (L.running) { L.wk.postMessage({ type: 'pause' }); L.running = false; }
  else { L.wk.postMessage({ type: 'slow', on: $('#bSlow').getAttribute('aria-pressed') === 'true' }); L.wk.postMessage({ type: 'run' }); L.running = true; S.follow = true; }
  liveButtons();
});
$('#bSlow').addEventListener('click', e => {
  const on = e.currentTarget.getAttribute('aria-pressed') !== 'true';
  e.currentTarget.setAttribute('aria-pressed', String(on));
  if (S.live) S.live.wk.postMessage({ type: 'slow', on });
});
function setMode(m) {
  stopPlay(); S.mode = m;
  $('#tReplay').setAttribute('aria-pressed', String(m === 'replay')); $('#tLive').setAttribute('aria-pressed', String(m === 'live'));
  $('#replayCtl').hidden = m !== 'replay'; $('#liveCtl').hidden = m !== 'live';
  if (m === 'replay') {
    if (S.live && S.live.running) { S.live.wk.postMessage({ type: 'pause' }); S.live.running = false; liveButtons(); }
    setTi(replay.length - 1);
  } else {
    if (!S.live) { startLive(); }
    S.follow = true; liveButtons();
    if (timeline().length) setTi(timeline().length - 1); else renderEpoch();
  }
}
$('#tReplay').addEventListener('click', () => setMode('replay'));
$('#tLive').addEventListener('click', () => setMode('live'));
$('#bPlay').addEventListener('click', togglePlay);

/* ------------------------------------------------------------ header, keys, resize */
$('#bClear').addEventListener('click', () => { stopDemo(); clearInk(); });
$('#bNext').addEventListener('click', () => { stopDemo(); nextSample(); });
$('#bMistake').addEventListener('click', () => { stopDemo(); nextMistake(); });
$('#bDemo').addEventListener('click', toggleDemo);
$('#bEv').addEventListener('click', e => { S.evOn = !S.evOn; e.currentTarget.setAttribute('aria-pressed', String(S.evOn)); drawPad(); });
function full() {
  try {
    if (document.fullscreenElement) document.exitFullscreen();
    else { const r = document.documentElement.requestFullscreen && document.documentElement.requestFullscreen(); if (r && r.catch) r.catch(() => {}); }
  } catch (err) { /* the frame may not allow full screen */ }
}
$('#bFull').addEventListener('click', full);
addEventListener('keydown', e => {
  if (e.target.closest && e.target.closest('input,textarea,select') || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'f') return full();
  if (document.body.dataset.mode === 'sketch') return;
  if (k === 'c') { stopDemo(); clearInk(); }
  else if (k === 'n') { stopDemo(); nextSample(); }
  else if (k === 'm') { stopDemo(); nextMistake(); }
  else if (k === 'e') $('#bEv').click();
  else if (k === ' ' && !(e.target.closest && e.target.closest('button,summary'))) { e.preventDefault(); togglePlay(); }
});
const ro = new ResizeObserver(() => { drawPad(); drawFields(); drawMats(); drawTraj(); drawCurves(); netDirty = true; });

/* ------------------------------------------------------------ details */
function details() {
  const rows = [['Input', '28 × 28 pixels', '784', '0'], ['Dense + ReLU', '784 → 64', '64', fmt(784 * 64 + 64)], ['Dense + ReLU', '64 → 32', '32', fmt(64 * 32 + 32)], ['Dense + softmax', '32 → 10', '10', fmt(32 * 10 + 10)], ['Total', '', '', fmt(M.params)]];
  $('#archTable').innerHTML = '<tr><th>Layer</th><th>Shape</th><th>Units</th><th>Parameters</th></tr>' + rows.map(r => '<tr>' + r.map(x => `<td>${x}</td>`).join('') + '</tr>').join('');
  $('#trainNote').textContent = `Trained for ${M.epochs} epochs on ${fmt(M.trainSize)} MNIST digits with AdamW (learning rate ${M.lr[0]} falling to ${M.lr[1]} on a cosine, weight decay ${M.weightDecay}), batches of ${M.batch}, and random rotations, scaling, shear, shifts and thicker strokes. Validation accuracy ${pct(M.valAcc)}. Test accuracy ${pct(M.testAcc)} on all 10,000 MNIST test digits. Calibration error on the test set is ${pct(M.eceCal)}; temperature scaling fitted T = ${M.temperature}, confirming the raw confidences were already honest.`;
}

/* ------------------------------------------------------------ start */
(async () => {
  S.test = await sprite(D.testPng, D.testLabels.length);
  S.train = await sprite(D.trainPng, D.trainLabels.length);
  details();
  [pad, net, fields, mats, traj, curves].forEach(el => ro.observe(el));
  const v = NN.views(finalP); let best = 0; for (let j = 1; j < 32; j++) if (v.w3[6 * 32 + j] > v.w3[6 * 32 + best]) best = j;
  S.sel = { layer: 3, r: 6, c: best };
  setTi(replay.length - 1);
  const six = D.testLabels.indexOf(6, 40);
  loadSample(six >= 0 ? six : 0, 'A test digit to start. Draw over the pad to try your own.');
  $('#loading').remove();
  requestAnimationFrame(frame);
  setTimeout(() => {
    const x = new Float32Array(784); let ok = 0; const n = D.testLabels.length;
    for (let k = 0; k < n; k++) {
      for (let i = 0; i < 784; i++) x[i] = S.test[k * 784 + i] / 255;
      const p = NN.forward(finalP, x, 1).logits; let b = 0; for (let d = 1; d < 10; d++) if (p[d] > p[b]) b = d;
      if (b === D.testLabels[k]) ok++; else S.mistakes.push(k);
    }
    for (let i = S.mistakes.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [S.mistakes[i], S.mistakes[j]] = [S.mistakes[j], S.mistakes[i]]; }
    $('#score').innerHTML = `<b>${pct(ok / n)}</b> on ${fmt(n)} held-out digits, checked in your browser just now`;
    $('#bMistake').title = `${S.mistakes.length} of ${fmt(n)} test digits are misread. Shortcut M`;
  }, 400);
})();
}
