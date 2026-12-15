/* Checks the browser maths against NumPy, and the drawing pipeline against MNIST.
   Run: node test/nn.test.cjs   (after python tools/train.py && python tools/build.py) */
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const NN = require('../web/nn.js');

const root = path.join(__dirname, '..');
const model = JSON.parse(fs.readFileSync(path.join(root, 'model', 'model.json'), 'utf8'));
const par = JSON.parse(fs.readFileSync(path.join(root, 'build', 'parity.json'), 'utf8'));
const P = new Float32Array(Buffer.from(model.final, 'base64').buffer.slice(0));
let pass = 0;
const ok = (name, fn) => { fn(); pass++; console.log('ok  ', name); };

ok('parameter count matches the architecture', () => {
  assert.strictEqual(NN.N, 52650);
  assert.strictEqual(P.length, NN.N);
  assert.strictEqual(model.params, NN.N);
});

ok('forward pass matches NumPy to 1e-4 on 200 test digits', () => {
  let worst = 0;
  par.x.forEach((img, k) => {
    const x = Float32Array.from(img, v => v / 255);
    const p = NN.forward(P, x, model.temperature).probs;
    for (let d = 0; d < 10; d++) worst = Math.max(worst, Math.abs(p[d] - par.p[k][d]));
  });
  assert.ok(worst < 1e-4, 'max difference ' + worst);
});

ok('evidence equals a finite-difference gradient x input', () => {
  const x = Float32Array.from(par.x[3], v => v / 255), f = NN.forward(P, x, 1);
  const e = NN.evidence(P, f, 2, 7), eps = 1e-3;
  const score = xx => { const l = NN.forward(P, xx, 1).logits; return l[2] - l[7]; };
  for (const p of f.nz.slice(0, 12)) {
    const a = x.slice(), b = x.slice(); a[p] += eps; b[p] -= eps;
    const g = (score(a) - score(b)) / (2 * eps);
    assert.ok(Math.abs(g * x[p] - e[p]) < 2e-3, `pixel ${p}: ${g * x[p]} vs ${e[p]}`);
  }
});

ok('snapshot dequantisation stays within half a step', () => {
  const s = model.snaps[model.snaps.length - 1];
  const Q = NN.dequant(new Int8Array(Buffer.from(s.q, 'base64').buffer.slice(0)), s.scales);
  for (let t = 0; t < 6; t++) {
    const end = t < 5 ? NN.OFF[t + 1] : NN.N;
    for (let i = NN.OFF[t]; i < end; i++) assert.ok(Math.abs(Q[i] - P[i]) <= s.scales[t] / 2 + 1e-7);
  }
});

ok('drawing pipeline: MNIST digits blown up to the 560 px pad still read correctly', () => {
  let same = 0, right = 0;
  const W = 560, A = new Float32Array(W * W);
  par.x.slice(0, 100).forEach((img, k) => {
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
      const sx = (x + 0.5) / 20 - 0.5, sy = (y + 0.5) / 20 - 0.5;
      const ix = Math.max(0, Math.min(27, Math.floor(sx))), iy = Math.max(0, Math.min(27, Math.floor(sy)));
      const ix1 = Math.min(27, ix + 1), iy1 = Math.min(27, iy + 1), fx = Math.max(0, sx - ix), fy = Math.max(0, sy - iy);
      A[y * W + x] = ((img[iy * 28 + ix] * (1 - fx) + img[iy * 28 + ix1] * fx) * (1 - fy) + (img[iy1 * 28 + ix] * (1 - fx) + img[iy1 * 28 + ix1] * fx) * fy) / 255;
    }
    const xp = NN.preprocess(A, W, W);
    const a = NN.forward(P, xp, 1).probs, b = NN.forward(P, Float32Array.from(img, v => v / 255), 1).probs;
    const arg = p => p.indexOf(Math.max(...p));
    if (arg(a) === arg(b)) same++;
    if (arg(a) === par.y[k]) right++;
  });
  assert.ok(same >= 97, `only ${same}/100 agree after preprocessing`);
  console.log(`      ${same}/100 agree with the raw digit, ${right}/100 correct`);
});

ok('live trainer learns: 300 steps lift accuracy well above chance', () => {
  const n = 2000, imgs = new Uint8Array(n * 784), labels = [];
  // reuse the 200 parity digits ten times with the trainer's own random shifts
  for (let k = 0; k < n; k++) { imgs.set(par.x[k % 200], k * 784); labels.push(par.y[k % 200]); }
  const Q = NN.init(5), tr = new NN.Trainer(Q, { seed: 6 });
  const r = NN.rng(9), t0 = Date.now();
  for (let s = 0; s < 300; s++) tr.batch(imgs, labels, Array.from({ length: 32 }, () => Math.floor(r() * n)));
  const ms = Date.now() - t0;
  let right = 0;
  par.x.forEach((img, k) => { const p = NN.forward(Q, Float32Array.from(img, v => v / 255), 1).probs; if (p.indexOf(Math.max(...p)) === par.y[k]) right++; });
  assert.ok(right / 200 > 0.8, 'accuracy ' + right / 200);
  console.log(`      ${right}/200 after 300 steps, ${Math.round(9600 / ms * 1000)} digits a second in Node`);
});

console.log(`\n${pass} checks passed`);
