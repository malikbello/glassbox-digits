/* Glassbox Digits: the network maths.
   One file shared by the page, the in-browser training worker and the Node tests.
   Network: 784 -> 64 ReLU -> 32 ReLU -> 10 softmax. Weights live in one flat
   Float32Array in the order W1, b1, W2, b2, W3, b3 (rows = output units). */
(function (root) {
  'use strict';
  var SIZES = [784, 64, 32, 10];
  var SHAPES = [[64, 784], [64], [32, 64], [32], [10, 32], [10]];
  var OFF = [];
  var N = 0;
  for (var s = 0; s < SHAPES.length; s++) {
    OFF.push(N);
    N += SHAPES[s].reduce(function (a, b) { return a * b; }, 1);
  }

  function views(P) {
    return {
      w1: P.subarray(OFF[0], OFF[1]), b1: P.subarray(OFF[1], OFF[2]),
      w2: P.subarray(OFF[2], OFF[3]), b2: P.subarray(OFF[3], OFF[4]),
      w3: P.subarray(OFF[4], OFF[5]), b3: P.subarray(OFF[5], N)
    };
  }

  /* int8 snapshot -> float weights, one scale per tensor */
  function dequant(q, scales) {
    var P = new Float32Array(N);
    for (var t = 0; t < 6; t++) {
      var end = t < 5 ? OFF[t + 1] : N;
      for (var i = OFF[t]; i < end; i++) P[i] = q[i] * scales[t];
    }
    return P;
  }

  /* He initialisation with a seeded generator, so a live run is reproducible */
  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function init(seed) {
    var r = rng(seed), P = new Float32Array(N);
    function gauss() { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }
    for (var t = 0; t < 6; t += 2) {
      var fanIn = SHAPES[t][1], sd = Math.sqrt(2 / fanIn);
      for (var i = OFF[t]; i < OFF[t + 1]; i++) P[i] = gauss() * sd;
    }
    return P;
  }

  function softmax(z, T) {
    T = T || 1;
    var m = -Infinity, i, out = new Float32Array(z.length), sum = 0;
    for (i = 0; i < z.length; i++) if (z[i] / T > m) m = z[i] / T;
    for (i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] / T - m); sum += out[i]; }
    for (i = 0; i < z.length; i++) out[i] /= sum;
    return out;
  }

  /* Forward pass. Skips blank pixels, which are about 80% of a digit. */
  function forward(P, x, T) {
    var v = views(P), i, j, k, a;
    var nz = [];
    for (i = 0; i < 784; i++) if (x[i] !== 0) nz.push(i);
    var z1 = new Float32Array(64), h1 = new Float32Array(64);
    for (j = 0; j < 64; j++) {
      a = v.b1[j]; var row = j * 784;
      for (k = 0; k < nz.length; k++) a += v.w1[row + nz[k]] * x[nz[k]];
      z1[j] = a; h1[j] = a > 0 ? a : 0;
    }
    var z2 = new Float32Array(32), h2 = new Float32Array(32);
    for (j = 0; j < 32; j++) {
      a = v.b2[j];
      for (i = 0; i < 64; i++) a += v.w2[j * 64 + i] * h1[i];
      z2[j] = a; h2[j] = a > 0 ? a : 0;
    }
    var logits = new Float32Array(10);
    for (j = 0; j < 10; j++) {
      a = v.b3[j];
      for (i = 0; i < 32; i++) a += v.w3[j * 32 + i] * h2[i];
      logits[j] = a;
    }
    return { x: x, nz: nz, z1: z1, h1: h1, z2: z2, h2: h2, logits: logits, probs: softmax(logits, T) };
  }

  /* Pixel evidence: gradient x input of (logit[a] - logit[b]).
     With b < 0 it explains class a alone. Positive = pushes towards a. */
  function evidence(P, f, a, b) {
    var v = views(P), i, j;
    var d3 = new Float32Array(10);
    d3[a] = 1; if (b >= 0) d3[b] = -1;
    var d2 = new Float32Array(32);
    for (j = 0; j < 32; j++) {
      if (f.z2[j] <= 0) continue;
      var s = 0; for (i = 0; i < 10; i++) s += v.w3[i * 32 + j] * d3[i];
      d2[j] = s;
    }
    var d1 = new Float32Array(64);
    for (j = 0; j < 64; j++) {
      if (f.z1[j] <= 0) continue;
      var t = 0; for (i = 0; i < 32; i++) t += v.w2[i * 64 + j] * d2[i];
      d1[j] = t;
    }
    var e = new Float32Array(784);
    for (var k = 0; k < f.nz.length; k++) {
      var p = f.nz[k], g = 0;
      for (j = 0; j < 64; j++) if (d1[j] !== 0) g += v.w1[j * 784 + p] * d1[j];
      e[p] = g * f.x[p];
    }
    return e;
  }

  /* Energy score (Liu et al., 2020): high means unlike the training digits */
  function energy(logits, T) {
    T = T || 1;
    var m = -Infinity, i, s = 0;
    for (i = 0; i < 10; i++) m = Math.max(m, logits[i] / T);
    for (i = 0; i < 10; i++) s += Math.exp(logits[i] / T - m);
    return -(m + Math.log(s));
  }

  /* Turn a drawing (alpha 0..1, W x H) into an MNIST-style 28x28 input:
     fit the ink into a 20x20 box keeping its shape, then move its centre
     of mass to the middle, as LeCun et al. prepared the original digits.
     Each output pixel averages 8x8 bilinear samples, so thin strokes do not alias. */
  function preprocess(alpha, W, H) {
    var x0 = W, y0 = H, x1 = -1, y1 = -1, x, y;
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      if (alpha[y * W + x] > 0.04) {
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
    if (x1 < 0) return null;
    var bw = x1 - x0 + 1, bh = y1 - y0 + 1, side = Math.max(bw, bh);
    var s = 20 / side;
    var cxBox = x0 + bw / 2, cyBox = y0 + bh / 2;
    function sample(sx, sy) {
      if (sx < 0 || sy < 0 || sx > W - 1 || sy > H - 1) return 0;
      var ix = Math.floor(sx), iy = Math.floor(sy), fx = sx - ix, fy = sy - iy;
      var ix1 = Math.min(ix + 1, W - 1), iy1 = Math.min(iy + 1, H - 1);
      return (alpha[iy * W + ix] * (1 - fx) + alpha[iy * W + ix1] * fx) * (1 - fy) +
             (alpha[iy1 * W + ix] * (1 - fx) + alpha[iy1 * W + ix1] * fx) * fy;
    }
    function render(dx, dy) {
      var out = new Float32Array(784), SS = 8;
      for (var v = 0; v < 28; v++) for (var u = 0; u < 28; u++) {
        var acc = 0;
        for (var b = 0; b < SS; b++) for (var a = 0; a < SS; a++) {
          var tu = u + (a + 0.5) / SS - 0.5 - dx, tv = v + (b + 0.5) / SS - 0.5 - dy;
          acc += sample(cxBox + (tu - 13.5) / s, cyBox + (tv - 13.5) / s);
        }
        out[v * 28 + u] = Math.min(1, acc / (SS * SS));
      }
      return out;
    }
    var img = render(0, 0), m = 0, cx = 0, cy = 0;
    for (y = 0; y < 28; y++) for (x = 0; x < 28; x++) {
      var w = img[y * 28 + x]; m += w; cx += w * x; cy += w * y;
    }
    if (m < 1e-6) return null;
    var dx = 14 - cx / m, dy = 14 - cy / m, out = render(dx, dy);
    /* how the 28x28 grid maps back onto the drawing, for the evidence overlay */
    out.map = { s: s, cx: cxBox, cy: cyBox, dx: dx, dy: dy };
    return out;
  }

  /* AdamW trainer with the same recipe as tools/train.py, sparse in the first layer */
  function Trainer(P, opt) {
    opt = opt || {};
    this.P = P; this.lr = opt.lr || 2e-3; this.wd = opt.wd || 2e-4;
    this.m = new Float32Array(N); this.v = new Float32Array(N); this.g = new Float32Array(N);
    this.t = 0; this.rand = rng(opt.seed || 11);
    this.x = new Float32Array(784);
  }
  Trainer.prototype.batch = function (images, labels, idx) {
    var P = this.P, G = this.g, V = views(P), Gv = views(G), x = this.x;
    var i, j, k, B = idx.length, loss = 0, correct = 0;
    G.fill(0);
    var d3 = new Float32Array(10), d2 = new Float32Array(32), d1 = new Float32Array(64);
    for (var n = 0; n < B; n++) {
      var base = idx[n] * 784;
      var dx = Math.floor(this.rand() * 5) - 2, dy = Math.floor(this.rand() * 5) - 2;
      x.fill(0);
      for (var r = 0; r < 28; r++) {
        var ry = r + dy; if (ry < 0 || ry > 27) continue;
        for (var c = 0; c < 28; c++) {
          var cx = c + dx; if (cx < 0 || cx > 27) continue;
          var val = images[base + r * 28 + c];
          if (val) x[ry * 28 + cx] = val / 255;
        }
      }
      var f = forward(P, x, 1), y = labels[idx[n]];
      loss -= Math.log(f.probs[y] + 1e-12);
      var best = 0; for (k = 1; k < 10; k++) if (f.probs[k] > f.probs[best]) best = k;
      if (best === y) correct++;
      for (k = 0; k < 10; k++) d3[k] = (f.probs[k] - (k === y ? 1 : 0)) / B;
      for (k = 0; k < 10; k++) {
        Gv.b3[k] += d3[k];
        for (j = 0; j < 32; j++) Gv.w3[k * 32 + j] += d3[k] * f.h2[j];
      }
      for (j = 0; j < 32; j++) {
        if (f.z2[j] <= 0) { d2[j] = 0; continue; }
        var s2 = 0; for (k = 0; k < 10; k++) s2 += V.w3[k * 32 + j] * d3[k];
        d2[j] = s2; Gv.b2[j] += s2;
        for (i = 0; i < 64; i++) Gv.w2[j * 64 + i] += s2 * f.h1[i];
      }
      for (i = 0; i < 64; i++) {
        if (f.z1[i] <= 0) { d1[i] = 0; continue; }
        var s1 = 0; for (j = 0; j < 32; j++) s1 += V.w2[j * 64 + i] * d2[j];
        d1[i] = s1; Gv.b1[i] += s1;
        var row = i * 784;
        for (k = 0; k < f.nz.length; k++) Gv.w1[row + f.nz[k]] += s1 * x[f.nz[k]];
      }
    }
    this.t++;
    var b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    var lr = this.lr, decay = lr * this.wd;
    for (var t = 0; t < 6; t++) {
      var end = t < 5 ? OFF[t + 1] : N, isW = t % 2 === 0;
      for (i = OFF[t]; i < end; i++) {
        var g = G[i];
        this.m[i] = b1 * this.m[i] + (1 - b1) * g;
        this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
        if (isW) P[i] -= decay * P[i];
        P[i] -= lr * (this.m[i] / c1) / (Math.sqrt(this.v[i] / c2) + 1e-8);
      }
    }
    return { loss: loss / B, acc: correct / B };
  };

  var api = {
    SIZES: SIZES, SHAPES: SHAPES, OFF: OFF, N: N, views: views, dequant: dequant, init: init, rng: rng,
    softmax: softmax, forward: forward, evidence: evidence, energy: energy, preprocess: preprocess, Trainer: Trainer
  };
  root.NN = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof self !== 'undefined' ? self : globalThis);
