/* Glassbox Digits: live training in a Web Worker, so drawing stays smooth.
   Receives the 10,000 embedded training digits, trains from a random start and
   posts the weights back about 12 times a second. Needs nn.js loaded first. */
var S = { P: null, tr: null, imgs: null, labels: null, tx: null, ty: null, n: 0,
  order: null, pos: 0, step: 0, seen: 0, ema: null, run: false, slow: false, epochs: 8, rate: 0 };
var BATCH = 32;
var EARLY = [5, 15, 40, 100, 200];

function shuffle(n, r) {
  var a = new Uint32Array(n), i;
  for (i = 0; i < n; i++) a[i] = i;
  for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; }
  return a;
}

function testAcc() {
  var x = new Float32Array(784), ok = 0, n = S.ty.length;
  for (var k = 0; k < n; k++) {
    for (var i = 0; i < 784; i++) x[i] = S.tx[k * 784 + i] / 255;
    var p = NN.forward(S.P, x, 1).probs, best = 0;
    for (var d = 1; d < 10; d++) if (p[d] > p[best]) best = d;
    if (best === S.ty[k]) ok++;
  }
  return ok / n;
}

function post(type) {
  postMessage({ type: type, P: S.P.slice(), step: S.step, epoch: S.seen / S.n, loss: S.ema,
    acc: type === 'snap' ? testAcc() : null, rate: S.rate, done: S.seen / S.n >= S.epochs });
}

function loop() {
  if (!S.run) return;
  var t0 = performance.now(), budget = S.slow ? 0 : 70, did = 0;
  do {
    if (S.pos + BATCH > S.n) { S.order = shuffle(S.n, S.rand); S.pos = 0; }
    var r = S.tr.batch(S.imgs, S.labels, S.order.subarray(S.pos, S.pos + BATCH));
    S.pos += BATCH; S.step++; did++;
    var before = S.seen; S.seen += BATCH;
    S.ema = S.ema === null ? r.loss : 0.97 * S.ema + 0.03 * r.loss;
    var quarter = Math.floor(S.seen / (S.n / 4)) > Math.floor(before / (S.n / 4));
    if (quarter || EARLY.indexOf(S.step) >= 0) { post('snap'); break; }
  } while (performance.now() - t0 < budget);
  var now = performance.now();
  if (S.last) {
    var inst = did * BATCH / Math.max((now - S.last) / 1000, 1e-3);
    S.rate = S.rate ? 0.85 * S.rate + 0.15 * inst : inst;
  }
  S.last = now;
  post('tick');
  if (S.seen / S.n >= S.epochs) { S.run = false; post('snap'); return; }
  setTimeout(loop, S.slow ? 120 : 0);
}

onmessage = function (e) {
  var m = e.data;
  if (m.type === 'init') {
    S.imgs = m.imgs; S.labels = m.labels; S.tx = m.tx; S.ty = m.ty; S.n = m.labels.length;
    S.epochs = m.epochs; S.rand = NN.rng(m.seed + 3);
    S.P = NN.init(m.seed); S.tr = new NN.Trainer(S.P, { seed: m.seed + 1 });
    S.order = shuffle(S.n, S.rand); S.pos = 0; S.step = 0; S.seen = 0; S.ema = null; S.rate = 0;
    post('snap');
  } else if (m.type === 'run') {
    if (!S.run) { S.run = true; S.last = 0; loop(); }
  } else if (m.type === 'pause') {
    S.run = false;
  } else if (m.type === 'slow') {
    S.slow = m.on;
  }
};
