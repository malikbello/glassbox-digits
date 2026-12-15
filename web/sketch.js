/* Glassbox sketches: the page for the 50-category convolutional network. Needs cnn.js (window.CNN). */
{
'use strict';
const $ = s => document.querySelector(s);
const SD = JSON.parse($('#sk-data').textContent), SM = SD.model;
const BG = [3, 17, 11], EM = [16, 185, 129], EMD = [11, 107, 74], LEM = [216, 247, 74], VIO = [166, 140, 255], INK = [238, 251, 233], MUTE = [138, 172, 155];
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const heat = v => v < 0.5 ? mix(BG, EM, v * 2) : mix(EM, LEM, (v - 0.5) * 2);
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const dpr = () => Math.min(2, window.devicePixelRatio || 1);
const pct = p => p >= 0.9995 ? '>99.9%' : p < 0.001 ? '<0.1%' : (p * 100).toFixed(1) + '%';
const fmt = n => n.toLocaleString('en-GB');
const esc = v => String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const P = CNN.load(SM), NAMES = SM.classes.map(n => esc(n)), T = SM.temperature; /* names are escaped once, here, before any HTML use */
const PAIRS = { eyeglasses: 'a pair of eyeglasses', headphones: 'a pair of headphones', scissors: 'a pair of scissors' };
const an = w => PAIRS[w] || (/^[aeiou]/.test(w) ? 'an ' : 'a ') + w;
const order = p => Array.from(p.keys()).sort((a, b) => p[b] - p[a]);

function sizeCanvas(c, h) {
  const w = c.clientWidth, H = h || c.clientHeight, r = dpr();
  if (c.width !== Math.round(w * r) || c.height !== Math.round(H * r)) { c.width = Math.round(w * r); c.height = Math.round(H * r); }
  const ctx = c.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0);
  return [ctx, w, H];
}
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
    im.onerror = fail; im.src = 'data:image/png;base64,' + src;
  });
}

/* ------------------------------------------------------------ state */
const S = { x: null, f: null, ev: null, top: [], evOn: true, strokes: [], source: 'draw', label: null, sample: -1,
  test: null, mistakes: [], mi: 0, demo: 0, hover: null, ready: false };

function recompute() {
  if (S.x) {
    S.f = CNN.forward(P, S.x, T);
    S.top = order(S.f.probs);
    const [a, b] = S.top;
    S.ev = CNN.evidence(P, S.f, a, S.f.probs[b] >= 0.05 ? b : -1);
  } else { S.f = null; S.ev = null; S.top = []; }
  renderPred(); drawPad(); dirty = true; markKnown();
}

/* ------------------------------------------------------------ prediction */
const bars = $('#sBars');
function renderPred() {
  const f = S.f, say = $('#sSay'), warn = $('#sWarn');
  warn.textContent = '';
  if (!f) {
    $('#sWord').textContent = '·'; $('#sConf').innerHTML = '–<small>confidence</small>';
    say.textContent = 'Draw one of the 50 things below and watch the network name it.';
    bars.innerHTML = ''; $('#sActive').innerHTML = '&nbsp;';
    return;
  }
  const [a, b] = S.top, pa = f.probs[a], pb = f.probs[b];
  $('#sWord').textContent = SM.classes[a];
  $('#sWord').style.fontSize = (NAMES[a].length <= 6 ? 60 : NAMES[a].length <= 9 ? 48 : 40) + 'px';
  $('#sConf').innerHTML = `${esc(pct(pa))}<small>confidence</small>`;
  bars.innerHTML = S.top.slice(0, 8).map((k, i) => `<div class="bar${i === 0 ? ' top' : i === 1 && pb >= 0.05 ? ' two' : ''}"><span>${NAMES[k]}</span><i></i><span>${esc(pct(f.probs[k]))}</span></div>`).join('');
  bars.querySelectorAll('i').forEach((el, i) => { el.style.width = (f.probs[S.top[i]] * 100).toFixed(1) + '%'; });
  say.innerHTML = pa >= 0.9
    ? `Sure it is ${an(`<em>${NAMES[a]}</em>`)}. Its next best guess, ${NAMES[b]}, gets ${esc(pct(pb))}.`
    : pa >= 0.6
      ? `Leaning towards ${an(`<em>${NAMES[a]}</em>`)}, with ${NAMES[b]} as the runner-up at ${esc(pct(pb))}. Lemon pixels argue for ${NAMES[a]}, violet ones for ${NAMES[b]}.`
      : `Torn between ${an(`<em>${NAMES[a]}</em>`)} (${esc(pct(pa))}) and ${an(NAMES[b])} (${esc(pct(pb))}). Lemon pixels make it ${an(NAMES[a])}; violet pixels make it ${an(NAMES[b])}.`;
  if (CNN.energy(f.logits, T) > SM.energyP99) warn.textContent = 'This looks unlike the 50 things it learned, so treat the answer with care.';
  let n1 = 0, n2 = 0, n3 = 0;
  for (let c = 0; c < 16; c++) if (chanMax(f.a1, 16, c) > 0) n1++;
  for (let c = 0; c < 32; c++) if (chanMax(f.a2, 32, c) > 0) n2++;
  for (const v of f.h3) if (v > 0) n3++;
  $('#sActive').innerHTML = `<b>${n1}</b> / 16 filters · <b>${n2}</b> / 32 filters · <b>${n3}</b> / 128 neurons active`;
  if (S.source === 'sample' && S.label !== null) {
    $('#shint').textContent = a === S.label ? `Test drawing of ${an(NAMES[S.label])}. The network agrees.` : `Test drawing of ${an(NAMES[S.label])}. The network says ${NAMES[a]}: a mistake.`;
  }
}
function chanMax(a, C, c) { let m = 0; for (let i = c; i < a.length; i += C) if (a[i] > m) m = a[i]; return m; }
function chanSum(a, C, c) { let s = 0; for (let i = c; i < a.length; i += C) s += a[i]; return s; }

/* ------------------------------------------------------------ drawing pad (vector strokes) */
const pad = $('#spad'), ink = document.createElement('canvas'), evc = document.createElement('canvas');
ink.width = ink.height = 560; evc.width = evc.height = 28;
const ictx = ink.getContext('2d');
let drawing = false, pending = false;
function padXY(e) { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * 560, (e.clientY - r.top) / r.height * 560]; }
function seg(a, b) {
  ictx.strokeStyle = rgba(INK, 1); ictx.lineWidth = 11; ictx.lineCap = 'round'; ictx.lineJoin = 'round';
  ictx.beginPath(); ictx.moveTo(a[0], a[1]); ictx.lineTo(b[0], b[1]); ictx.stroke();
}
function readStrokes() { S.x = CNN.rasterize(S.strokes); recompute(); }
function schedule() { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; readStrokes(); }); } }
function addPoint(p) {
  const s = S.strokes[S.strokes.length - 1], n = s[0].length;
  if (n && Math.hypot(p[0] - s[0][n - 1], p[1] - s[1][n - 1]) < 2) return;
  if (n) seg([s[0][n - 1], s[1][n - 1]], p); else seg(p, p);
  s[0].push(p[0]); s[1].push(p[1]);
}
pad.addEventListener('pointerdown', e => {
  stopDemo();
  if (S.source !== 'draw') clear();
  S.source = 'draw'; S.label = null; drawing = true;
  pad.setPointerCapture(e.pointerId); S.strokes.push([[], []]); addPoint(padXY(e)); schedule();
  $('#shint').textContent = 'Keep going. The answer updates as you draw.';
});
pad.addEventListener('pointermove', e => {
  if (!drawing) return;
  const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const ev of evs.length ? evs : [e]) addPoint(padXY(ev));
  schedule();
});
const endStroke = () => { if (drawing) { drawing = false; schedule(); $('#shint').textContent = 'Add strokes, or press C to clear.'; } };
pad.addEventListener('pointerup', endStroke);
pad.addEventListener('pointercancel', endStroke);
function clear() {
  ictx.clearRect(0, 0, 560, 560); S.strokes = []; S.x = null; S.source = 'draw'; S.label = null;
  $('#shint').textContent = 'Draw with a mouse, finger or pen. Quick doodles work best.';
  recompute();
}
function drawPad() {
  const [c, w, h] = sizeCanvas(pad);
  c.fillStyle = '#020c07'; c.fillRect(0, 0, w, h);
  c.fillStyle = rgba(EM, 0.16);
  for (let i = 1; i < 14; i++) for (let j = 1; j < 14; j++) c.fillRect(i * w / 14 - 0.75, j * h / 14 - 0.75, 1.5, 1.5);
  c.imageSmoothingEnabled = true; c.drawImage(ink, 0, 0, w, h);
  if (S.evOn && S.ev && S.x) {
    let m = 1e-9; for (const v of S.ev) m = Math.max(m, Math.abs(v));
    const g = evc.getContext('2d'), img = g.createImageData(28, 28);
    for (let p = 0; p < 784; p++) {
      const v = S.ev[p] / m, col = v >= 0 ? LEM : VIO, a = Math.min(1, Math.abs(v) * 1.4);
      img.data[p * 4] = col[0]; img.data[p * 4 + 1] = col[1]; img.data[p * 4 + 2] = col[2]; img.data[p * 4 + 3] = a * 235;
    }
    g.putImageData(img, 0, 0);
    let L = 0, Tp = 0, W = 560;
    if (S.x.map) { const k = S.x.map; L = k.cx - 14 / k.sc; Tp = k.cy - 14 / k.sc; W = 28 / k.sc; }
    const sc = w / 560;
    c.globalAlpha = 0.9; c.drawImage(evc, L * sc, Tp * sc, W * sc, W * sc); c.globalAlpha = 1;
  }
}

/* ------------------------------------------------------------ samples, mistakes, demo */
function loadSample(k) {
  S.source = 'sample'; S.sample = k; S.label = SD.testLabels[k]; S.strokes = [];
  const x = new Float32Array(784), img = ictx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = S.test[k * 784 + i] / 255; x[i] = v;
    img.data[i * 4] = INK[0]; img.data[i * 4 + 1] = INK[1]; img.data[i * 4 + 2] = INK[2]; img.data[i * 4 + 3] = v * 255;
  }
  const t = document.createElement('canvas'); t.width = t.height = 28; t.getContext('2d').putImageData(img, 0, 0);
  ictx.clearRect(0, 0, 560, 560); ictx.imageSmoothingEnabled = true; ictx.drawImage(t, 0, 0, 560, 560);
  S.x = x; recompute();
}
const perClass = SD.testLabels.length / 50;
function sampleOf(c) { return c * perClass + Math.floor(Math.random() * perClass); }
function nextSample() { loadSample(Math.floor(Math.random() * SD.testLabels.length)); }
function nextMistake() { if (S.mistakes.length) loadSample(S.mistakes[S.mi++ % S.mistakes.length]); }
function stopDemo() { if (S.demo) { clearInterval(S.demo); S.demo = 0; $('#sDemo').setAttribute('aria-pressed', 'false'); $('#sDemo').textContent = '▷ Play demo'; } }
function toggleDemo() {
  if (S.demo) return stopDemo();
  let n = 0;
  const go = () => { n++; (n % 5 === 0 && S.mistakes.length) ? nextMistake() : loadSample(sampleOf((n * 17) % 50)); };
  go(); S.demo = setInterval(go, still ? 3500 : 2200);
  $('#sDemo').setAttribute('aria-pressed', 'true'); $('#sDemo').textContent = '❚❚ Stop demo';
}

/* ------------------------------------------------------------ the 50 things it knows */
function buildKnown() {
  const box = $('#known');
  NAMES.forEach((name, c) => {
    const b = document.createElement('button'), cv = document.createElement('canvas'), s = document.createElement('span');
    cv.width = cv.height = 28; const g = cv.getContext('2d'), img = g.createImageData(28, 28), k = c * perClass;
    for (let i = 0; i < 784; i++) { const v = S.test[k * 784 + i]; img.data[i * 4] = INK[0]; img.data[i * 4 + 1] = INK[1]; img.data[i * 4 + 2] = INK[2]; img.data[i * 4 + 3] = v; }
    g.putImageData(img, 0, 0);
    s.textContent = SM.classes[c]; b.append(cv, s); b.id = 'k' + c;
    b.title = `${pct(SM.perClass[c])} of test drawings of ${an(name)} are named correctly`;
    b.addEventListener('click', () => { stopDemo(); loadSample(sampleOf(c)); });
    box.append(b);
  });
}
function markKnown() {
  if (!S.ready) return;
  for (let c = 0; c < 50; c++) $('#k' + c).className = '';
  if (S.f) { $('#k' + S.top[0]).className = 'on'; if (S.f.probs[S.top[1]] >= 0.05) $('#k' + S.top[1]).className = 'two'; }
}

/* ------------------------------------------------------------ first-layer filters */
function drawKern() {
  const cv = $('#kern'), [c, w, h] = sizeCanvas(cv, cv.clientWidth);
  c.clearRect(0, 0, w, h);
  const gap = 10, t = (w - gap * 3) / 4;
  for (let o = 0; o < 16; o++) {
    let m = 1e-9; for (let i = 0; i < 9; i++) m = Math.max(m, Math.abs(P.k1[o * 9 + i]));
    const x0 = (o % 4) * (t + gap) + 2, y0 = Math.floor(o / 4) * (t + gap) + 2, cs = (t - 4) / 3;
    const act = S.f ? chanMax(S.f.a1, 16, o) : 0;
    for (let i = 0; i < 9; i++) {
      const v = P.k1[o * 9 + i] / m;
      c.fillStyle = rgba(v >= 0 ? mix(BG, LEM, v) : mix(BG, VIO, -v), 1);
      c.fillRect(x0 + (i % 3) * cs, y0 + Math.floor(i / 3) * cs, cs - 1, cs - 1);
    }
    c.strokeStyle = act > 0 ? rgba(LEM, 0.7) : rgba(EM, 0.25); c.lineWidth = 1; c.strokeRect(x0 - 2, y0 - 2, t + 3, t + 3);
  }
}

/* ------------------------------------------------------------ network diagram */
const net = $('#cnn'), cache = document.createElement('canvas'), tile = document.createElement('canvas');
let dirty = true, geo = null, edges = [], sparks = [], lastT = 0;
function layout(w, h) {
  const g = Math.min(w * 0.15, h * 0.42), cell = g / 28;
  const t1 = Math.min((h - 7 * 6) / 8, w * 0.075), t2 = Math.min((h - 7 * 5) / 8, w * 0.055);
  const c1 = Array.from({ length: 16 }, (_, i) => ({ x: w * 0.205 + (i % 2) * (t1 + 6), y: (h - (8 * t1 + 7 * 6)) / 2 + Math.floor(i / 2) * (t1 + 6), s: t1 }));
  const c2x = w * 0.39, c2 = Array.from({ length: 32 }, (_, i) => ({ x: c2x + (i % 4) * (t2 + 5), y: (h - (8 * t2 + 7 * 5)) / 2 + Math.floor(i / 4) * (t2 + 5), s: t2 }));
  const dn = Array.from({ length: 128 }, (_, i) => ({ x: w * 0.71 + (i % 2) * 7, y: 8 + (h - 16) * i / 127, r: 2.1 }));
  const out = Array.from({ length: 10 }, (_, i) => ({ x: w * 0.81, y: h * 0.06 + (h * 0.88) * i / 9, r: Math.max(6, h / 70) }));
  return { w, h, g, cell, gx: w * 0.085 - g / 2, gy: (h - g) / 2, c1, c2, dn, out };
}
function mapTile(a, W, C, c, m) {
  tile.width = tile.height = W; const g = tile.getContext('2d'), img = g.createImageData(W, W);
  for (let p = 0; p < W * W; p++) {
    const v = m > 0 ? a[p * C + c] / m : 0, col = v > 0.02 ? heat(0.25 + 0.75 * v) : [6, 26, 17];
    img.data[p * 4] = col[0]; img.data[p * 4 + 1] = col[1]; img.data[p * 4 + 2] = col[2]; img.data[p * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0); return tile;
}
function buildEdges() {
  const f = S.f, E = [];
  const R = geo;
  if (f) {
    const m1 = Array.from({ length: 16 }, (_, c) => chanSum(f.p1, 16, c));
    const m2 = Array.from({ length: 32 }, (_, c) => chanSum(f.p2, 32, c));
    const inR = [R.gx + R.g, R.gy + R.g / 2];
    for (let c = 0; c < 16; c++) if (m1[c] > 0) E.push({ l: 1, a: inR, b: [R.c1[c].x, R.c1[c].y + R.c1[c].s / 2], c: m1[c] });
    for (let o = 0; o < 32; o++) {
      const cs = [];
      for (let c = 0; c < 16; c++) { let k = 0; for (let i = 0; i < 9; i++) k += P.k2[(o * 16 + c) * 9 + i]; cs.push({ c, v: k * m1[c] }); }
      cs.sort((x, y) => Math.abs(y.v) - Math.abs(x.v));
      for (const q of cs.slice(0, 3)) if (q.v) E.push({ l: 2, a: [R.c1[q.c].x + R.c1[q.c].s, R.c1[q.c].y + R.c1[q.c].s / 2], b: [R.c2[o].x, R.c2[o].y + R.c2[o].s / 2], c: q.v });
    }
    const act = Array.from(f.h3.keys()).filter(j => f.h3[j] > 0).sort((x, y) => f.h3[y] - f.h3[x]).slice(0, 40);
    for (const j of act) {
      const cs = [];
      for (let c = 0; c < 32; c++) { let s = 0; for (let p = 0; p < 49; p++) s += P.w3[j * 1568 + p * 32 + c] * f.p2[p * 32 + c]; cs.push({ c, v: s }); }
      cs.sort((x, y) => Math.abs(y.v) - Math.abs(x.v));
      for (const q of cs.slice(0, 2)) E.push({ l: 3, a: [R.c2[q.c].x + R.c2[q.c].s, R.c2[q.c].y + R.c2[q.c].s / 2], b: [R.dn[j].x, R.dn[j].y], c: q.v });
    }
    S.top.slice(0, 10).forEach((k, i) => {
      const cs = []; for (let j = 0; j < 128; j++) if (f.h3[j] > 0) cs.push({ j, v: P.w4[k * 128 + j] * f.h3[j] });
      cs.sort((x, y) => Math.abs(y.v) - Math.abs(x.v));
      for (const q of cs.slice(0, i === 0 ? 18 : 6)) E.push({ l: 4, a: [R.dn[q.j].x, R.dn[q.j].y], b: [R.out[i].x, R.out[i].y], c: q.v * (i === 0 ? 1 : 0.6) });
    });
  }
  for (const l of [1, 2, 3, 4]) {
    const es = E.filter(e => e.l === l); let m = 1e-9; for (const e of es) m = Math.max(m, Math.abs(e.c));
    for (const e of es) e.s = Math.abs(e.c) / m;
  }
  edges = E.filter(e => e.s > 0.05).sort((a, b) => a.s - b.s);
  sparks = edges.filter(e => e.c > 0).slice(-50).map(e => ({ e, t: Math.random(), v: 0.25 + Math.random() * 0.3 }));
}
function drawCache() {
  const r = dpr(); cache.width = net.width; cache.height = net.height;
  const c = cache.getContext('2d'); c.setTransform(r, 0, 0, r, 0, 0);
  const R = geo, f = S.f;
  for (let p = 0; p < 784; p++) {
    const v = S.x ? S.x[p] : 0, x = R.gx + (p % 28) * R.cell, y = R.gy + Math.floor(p / 28) * R.cell;
    c.fillStyle = v > 0.02 ? rgba(mix(EMD, LEM, v), 0.25 + 0.75 * v) : rgba(EM, 0.07);
    c.fillRect(x + 0.3, y + 0.3, R.cell - 0.6, R.cell - 0.6);
  }
  c.strokeStyle = rgba(EM, 0.25); c.lineWidth = 1; c.strokeRect(R.gx - 3, R.gy - 3, R.g + 6, R.g + 6);
  for (const e of edges) {
    const [x1, y1] = e.a, [x2, y2] = e.b, dx = (x2 - x1) * 0.5, a = 0.06 + 0.7 * e.s ** 1.3;
    c.strokeStyle = e.c >= 0 ? rgba(mix(EM, LEM, e.s), a) : rgba(VIO, a * 0.9);
    c.lineWidth = 0.5 + 1.6 * e.s;
    c.beginPath(); c.moveTo(x1, y1); c.bezierCurveTo(x1 + dx, y1, x2 - dx, y2, x2, y2); c.stroke();
  }
  c.imageSmoothingEnabled = false;
  const tileSet = (list, a, W, C) => list.forEach((t, k) => {
    const m = f ? chanMax(a, C, k) : 0;
    c.drawImage(mapTile(f ? a : new Float32Array(W * W * C), W, C, k, m), t.x, t.y, t.s, t.s);
    c.strokeStyle = m > 0 ? rgba(LEM, 0.35) : rgba(EM, 0.2); c.lineWidth = 1; c.strokeRect(t.x - 0.5, t.y - 0.5, t.s + 1, t.s + 1);
  });
  let m1 = 1e-9, m2 = 1e-9;
  if (f) { for (const v of f.a1) m1 = Math.max(m1, v); for (const v of f.a2) m2 = Math.max(m2, v); }
  tileSet(R.c1, f ? f.a1 : null, 28, 16);
  tileSet(R.c2, f ? f.a2 : null, 14, 32);
  let m3 = 1e-9; if (f) for (const v of f.h3) m3 = Math.max(m3, v);
  R.dn.forEach((n, j) => {
    const a = f ? f.h3[j] / m3 : 0;
    c.beginPath(); c.arc(n.x, n.y, n.r * (a > 0.02 ? 1 + 0.6 * a : 0.9), 0, 7);
    c.fillStyle = a > 0.02 ? rgba(mix(EM, LEM, a), 1) : '#0b3324'; c.fill();
  });
  R.out.forEach((n, i) => {
    const k = S.top[i], p = f ? f.probs[k] : 0, top = f && i === 0;
    if (p > 0.02) { c.fillStyle = rgba(top ? LEM : EM, 0.12 + 0.2 * p); c.beginPath(); c.arc(n.x, n.y, n.r * (2 + 1.4 * p), 0, 7); c.fill(); }
    c.beginPath(); c.arc(n.x, n.y, n.r * (0.85 + 0.5 * p), 0, 7);
    c.fillStyle = p > 0.02 ? rgba(mix(EM, LEM, p), 1) : '#061a11'; c.fill();
    c.strokeStyle = top ? rgba(LEM, 0.9) : rgba(EM, 0.45); c.lineWidth = 1; c.stroke();
    c.font = `500 ${Math.max(13, n.r * 1.15)}px "JetBrains Mono", monospace`; c.textBaseline = 'middle';
    c.fillStyle = top ? rgba(LEM, 1) : rgba(MUTE, 1);
    c.fillText(f ? SM.classes[k] : '', n.x + n.r + 12, n.y - 1);
    if (f) { c.font = `${Math.max(11, n.r)}px "JetBrains Mono", monospace`; c.fillStyle = rgba(top ? LEM : MUTE, 0.8); c.fillText(pct(p), n.x + n.r + 12, n.y + n.r + 6); }
  });
}
function bez(e, t) {
  const [x1, y1] = e.a, [x2, y2] = e.b, dx = (x2 - x1) * 0.5, u = 1 - t;
  return [u * u * u * x1 + 3 * u * u * t * (x1 + dx) + 3 * u * t * t * (x2 - dx) + t * t * t * x2, u * u * u * y1 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y2];
}
function frame(now) {
  requestAnimationFrame(frame);
  if (document.body.dataset.mode !== 'sketch') return;
  const dt = Math.min(0.05, (now - lastT) / 1000 || 0); lastT = now;
  const [c, w, h] = sizeCanvas(net);
  if (!w) return;
  if (!geo || geo.w !== w || geo.h !== h) { geo = layout(w, h); dirty = true; }
  if (dirty) { buildEdges(); drawCache(); drawKern(); dirty = false; }
  c.clearRect(0, 0, w, h); c.drawImage(cache, 0, 0, w, h);
  if (!still && S.f) for (const s of sparks) {
    s.t += s.v * dt; if (s.t > 1) s.t -= 1;
    const [x, y] = bez(s.e, s.t);
    c.fillStyle = rgba(LEM, 0.22); c.beginPath(); c.arc(x, y, 3.4, 0, 7); c.fill();
    c.fillStyle = rgba([245, 255, 200], 0.95); c.beginPath(); c.arc(x, y, 1.3, 0, 7); c.fill();
  }
}
const tip = $('#stip');
net.addEventListener('pointermove', e => {
  if (!geo || !S.f) return;
  const r = net.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const hit = (list, l) => { const i = list.findIndex(t => x >= t.x && x <= t.x + t.s && y >= t.y && y <= t.y + t.s); return i >= 0 ? { l, i } : null; };
  const h = hit(geo.c1, 1) || hit(geo.c2, 2);
  if (!h) { tip.style.display = 'none'; return; }
  const a = h.l === 1 ? S.f.a1 : S.f.a2, C = h.l === 1 ? 16 : 32, W = h.l === 1 ? 28 : 14;
  tip.innerHTML = `<b>Layer ${+h.l} · filter ${+h.i}</b><br><span class="mono">strongest response ${esc(chanMax(a, C, h.i).toFixed(2))}</span><canvas></canvas>`;
  const cv = tip.querySelector('canvas'); cv.width = cv.height = W * 4;
  const g = cv.getContext('2d'); g.imageSmoothingEnabled = false; g.drawImage(mapTile(a, W, C, h.i, chanMax(a, C, h.i)), 0, 0, W * 4, W * 4);
  tip.style.display = 'block';
  tip.style.left = Math.min(x + 18, r.width - 210) + 'px'; tip.style.top = Math.max(0, Math.min(y - 20, r.height - 250)) + 'px';
});
net.addEventListener('pointerleave', () => { tip.style.display = 'none'; });

/* ------------------------------------------------------------ details */
function details() {
  const f = fmt, rows = [['Input', '28 × 28 × 1', '0'], ['Conv 3 × 3 + ReLU', '28 × 28 × 16', f(16 * 9 + 16)], ['Max pool 2 × 2', '14 × 14 × 16', '0'],
    ['Conv 3 × 3 + ReLU', '14 × 14 × 32', f(32 * 16 * 9 + 32)], ['Max pool 2 × 2', '7 × 7 × 32', '0'], ['Dense + ReLU', '1,568 → 128', f(1568 * 128 + 128)],
    ['Dense + softmax', '128 → 50', f(128 * 50 + 50)], ['Total', '', f(SM.params)]];
  $('#sArchTable').innerHTML = '<tr><th>Layer</th><th>Output</th><th>Parameters</th></tr>' + rows.map(r => '<tr>' + r.map(x => `<td>${x}</td>`).join('') + '</tr>').join('');
  $('#sTrainNote').textContent = `Trained for ${SM.epochs} epochs on ${f(SM.trainSize)} drawings with AdamW (learning rate ${SM.lr[0]} falling to ${SM.lr[1]} on a cosine, weight decay ${SM.weightDecay}), batches of ${SM.batch}, with random mirroring, rotation, scaling and shifts. The page runs int8 weights with one scale per neuron; every number here is measured on those weights. Test accuracy ${pct(SM.testAcc)} on ${f(SM.testSize)} held-out drawings, and the right answer is in the top three ${pct(SM.top3)} of the time. Calibration error ${pct(SM.eceRaw)} before temperature scaling and ${pct(SM.eceCal)} after (T = ${SM.temperature}).`;
  const conf = SM.confusions.slice(0, 3).map(([n, a, b]) => `${SM.classes[a]} → ${SM.classes[b]}`).join(', ');
  $('#sStats').innerHTML = `<b>${esc(pct(SM.testAcc))}</b><span>named correctly, ${esc(f(SM.testSize))} held-out drawings</span><b>${esc(pct(SM.top3))}</b><span>right answer in its top three</span><b>${esc(f(SM.params))}</b><span>parameters, trained from scratch in NumPy</span><span class="mono">Most confused</span><span>${esc(conf)}</span>`;
}

/* ------------------------------------------------------------ mode switch */
function setMode(m) {
  const sk = m === 'sketch';
  document.body.dataset.mode = m;
  $('#digitsView').hidden = sk; $('#sketchView').hidden = !sk;
  $('#dNav').hidden = sk; $('#sNavSet').hidden = !sk;
  $('#arch').hidden = sk; $('#sArch').hidden = !sk;
  $('#hMode').textContent = sk ? 'sketches' : 'digits';
  $('#mDigits').setAttribute('aria-pressed', String(!sk)); $('#mSketch').setAttribute('aria-pressed', String(sk));
  if (!sk) stopDemo();
  if (location.hash !== (sk ? '#sketches' : '') && history.replaceState) history.replaceState(null, '', sk ? '#sketches' : location.pathname + location.search);
  dirty = true; requestAnimationFrame(() => { drawPad(); dispatchEvent(new Event('resize')); });
}
$('#mDigits').addEventListener('click', () => setMode('digits'));
$('#mSketch').addEventListener('click', () => setMode('sketch'));
$('#sClear').addEventListener('click', () => { stopDemo(); clear(); });
$('#sNext').addEventListener('click', () => { stopDemo(); nextSample(); });
$('#sMistake').addEventListener('click', () => { stopDemo(); nextMistake(); });
$('#sDemo').addEventListener('click', toggleDemo);
$('#sEv').addEventListener('click', e => { S.evOn = !S.evOn; e.currentTarget.setAttribute('aria-pressed', String(S.evOn)); drawPad(); });
addEventListener('keydown', e => {
  if (e.target.closest && e.target.closest('input,textarea,select') || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 's') { setMode(document.body.dataset.mode === 'sketch' ? 'digits' : 'sketch'); return; }
  if (document.body.dataset.mode !== 'sketch') return;
  if (k === 'c') { stopDemo(); clear(); } else if (k === 'n') { stopDemo(); nextSample(); } else if (k === 'm') { stopDemo(); nextMistake(); } else if (k === 'e') $('#sEv').click();
});
new ResizeObserver(() => { drawPad(); dirty = true; }).observe(pad);

/* ------------------------------------------------------------ start */
document.body.dataset.mode = 'digits';
(async () => {
  S.test = await sprite(SD.testPng, SD.testLabels.length);
  buildKnown(); details(); S.ready = true;
  if (location.hash === '#sketches') setMode('sketch');
  recompute();
  requestAnimationFrame(frame);
  /* re-check accuracy on the embedded test drawings, a slice at a time so the page stays responsive */
  let k = 0, ok = 0; const n = SD.testLabels.length, x = new Float32Array(784);
  const step = () => {
    const end = Math.min(n, k + 40);
    for (; k < end; k++) {
      for (let i = 0; i < 784; i++) x[i] = S.test[k * 784 + i] / 255;
      const l = CNN.forward(P, x, 1).logits; let b = 0; for (let d = 1; d < 50; d++) if (l[d] > l[b]) b = d;
      if (b === SD.testLabels[k]) ok++; else S.mistakes.push(k);
    }
    if (k < n) return setTimeout(step, 0);
    for (let i = S.mistakes.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [S.mistakes[i], S.mistakes[j]] = [S.mistakes[j], S.mistakes[i]]; }
    $('#sScore').textContent = `${pct(ok / n)} on ${fmt(n)} held-out drawings, checked in your browser just now`;
    $('#sMistake').title = `${S.mistakes.length} of ${fmt(n)} test drawings are misread. Shortcut M`;
  };
  setTimeout(step, 600);
})();
}
