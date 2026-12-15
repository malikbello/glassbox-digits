/* Checks the sketch network in the browser against NumPy, and the stroke renderer against Quick, Draw!.
   Run: node test/cnn.test.cjs   (after python tools/train_sketch.py && python tools/build.py) */
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const CNN = require('../web/cnn.js');

const root = path.join(__dirname, '..');
const model = JSON.parse(fs.readFileSync(path.join(root, 'model', 'sketch.json'), 'utf8'));
const par = JSON.parse(fs.readFileSync(path.join(root, 'build', 'sketch_parity.json'), 'utf8'));
const fix = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'quickdraw.json'), 'utf8'));
const P = CNN.load(model);
let pass = 0;
const ok = (name, fn) => { fn(); pass++; console.log('ok  ', name); };

ok('parameter count matches the architecture', () => {
  const n = P.k1.length + P.b1.length + P.k2.length + P.b2.length + P.w3.length + P.b3.length + P.w4.length + P.b4.length;
  assert.strictEqual(n, 212082);
  assert.strictEqual(model.params, n);
  assert.strictEqual(model.classes.length, 50);
});

ok('forward pass matches NumPy to 1e-4 on 200 test sketches', () => {
  let worst = 0;
  par.x.forEach((img, k) => {
    const p = CNN.forward(P, Float32Array.from(img, v => v / 255), model.temperature).probs;
    for (let d = 0; d < 50; d++) worst = Math.max(worst, Math.abs(p[d] - par.p[k][d]));
  });
  assert.ok(worst < 1e-4, 'max difference ' + worst);
});

ok('evidence equals a finite-difference gradient x input', () => {
  const x = Float32Array.from(par.x[7], v => v / 255), f = CNN.forward(P, x, 1);
  const a = 1, b = 30, e = CNN.evidence(P, f, a, b), eps = 1e-3;
  const score = xx => { const l = CNN.forward(P, xx, 1).logits; return l[a] - l[b]; };
  let checked = 0;
  const s0 = score(x);
  for (let p = 0; p < 784 && checked < 15; p++) {
    if (x[p] < 0.2) continue;
    const u = x.slice(), d = x.slice(); u[p] += eps; d[p] -= eps;
    const up = (score(u) - s0) / eps, dn = (s0 - score(d)) / eps;
    if (Math.abs(up - dn) > 0.02 + 0.05 * Math.abs(up)) continue; /* a ReLU or max-pool kink sits inside the step */
    const g = (up + dn) / 2;
    assert.ok(Math.abs(g * x[p] - e[p]) < 3e-3 * Math.max(1, Math.abs(e[p])), `pixel ${p}: ${g * x[p]} vs ${e[p]}`);
    checked++;
  }
  assert.ok(checked >= 10, 'too few smooth pixels checked: ' + checked);
});

ok('stroke renderer reproduces the official Quick, Draw! bitmaps', () => {
  let worst = 0;
  for (const it of fix.items) {
    const r = CNN.rasterize(it.drawing); let se = 0;
    for (let i = 0; i < 784; i++) se += (r[i] - it.bitmap[i] / 255) ** 2;
    worst = Math.max(worst, se / 784);
  }
  assert.ok(worst < 0.002, 'worst mean squared error ' + worst);
});

ok('renderer ignores where and how big you draw', () => {
  const d = fix.items[5].drawing, a = CNN.rasterize(d);
  const moved = d.map(([xs, ys]) => [xs.map(v => v * 1.9 + 40), ys.map(v => v * 1.9 + 7)]);
  const b = CNN.rasterize(moved); let se = 0;
  for (let i = 0; i < 784; i++) se += (a[i] - b[i]) ** 2;
  assert.ok(se / 784 < 1e-3, 'difference ' + se / 784);
});

ok('the network names the fixture drawings drawn as strokes', () => {
  let right = 0;
  for (const it of fix.items) {
    const p = CNN.forward(P, CNN.rasterize(it.drawing), model.temperature).probs;
    let b = 0; for (let k = 1; k < 50; k++) if (p[k] > p[b]) b = k;
    if (model.classes[b] === it.word) right++;
  }
  console.log(`      ${right}/${fix.items.length} named correctly from their strokes`);
  assert.ok(right >= fix.items.length * 0.75);
});

console.log(`\n${pass} checks passed`);
