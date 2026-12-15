/* Glassbox sketches: the convolutional network maths, shared by the page and the Node tests.
   28x28x1 -> conv 3x3 x16 + ReLU -> max pool 2 -> conv 3x3 x32 + ReLU -> max pool 2
   -> dense 1568 -> 128 ReLU -> dense 128 -> 50 softmax. Maps are NHWC: index (y * W + x) * C + c.
   Kernels are [out][in][ky][kx] with "same" padding, as in tools/train_sketch.py. */
(function (root) {
  'use strict';
  var C1 = 16, C2 = 32, HID = 128, K = 50;

  function b64(s) {
    if (typeof Buffer !== 'undefined') { var b = Buffer.from(s, 'base64'); return new Uint8Array(b.buffer, b.byteOffset, b.length).slice(); }
    var bin = atob(s), u = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return u;
  }

  /* int8 weights with one scale per output unit, float32 biases */
  function load(m) {
    var q = new Int8Array(b64(m.q).buffer), sc = new Float32Array(b64(m.scales).buffer), bi = new Float32Array(b64(m.biases).buffer);
    var shapes = [[C1, 9], [C2, C1 * 9], [HID, 49 * C2], [K, HID]], names = ['k1', 'k2', 'w3', 'w4'], bn = ['b1', 'b2', 'b3', 'b4'];
    var P = {}, qo = 0, so = 0, bo = 0;
    for (var t = 0; t < 4; t++) {
      var rows = shapes[t][0], cols = shapes[t][1], w = new Float32Array(rows * cols);
      for (var r = 0; r < rows; r++) { var s = sc[so + r]; for (var c = 0; c < cols; c++) w[r * cols + c] = q[qo + r * cols + c] * s; }
      P[names[t]] = w; P[bn[t]] = bi.slice(bo, bo + rows);
      qo += rows * cols; so += rows; bo += rows;
    }
    P.classes = m.classes;
    return P;
  }

  function conv(inp, W, Ci, Co, Kw, b) {
    var out = new Float32Array(W * W * Co);
    for (var y = 0; y < W; y++) for (var x = 0; x < W; x++) {
      var o0 = (y * W + x) * Co;
      for (var o = 0; o < Co; o++) out[o0 + o] = b[o];
      for (var ky = 0; ky < 3; ky++) {
        var yy = y + ky - 1; if (yy < 0 || yy >= W) continue;
        for (var kx = 0; kx < 3; kx++) {
          var xx = x + kx - 1; if (xx < 0 || xx >= W) continue;
          var i0 = (yy * W + xx) * Ci;
          for (var c = 0; c < Ci; c++) {
            var v = inp[i0 + c]; if (v === 0) continue;
            var kb = (c * 3 + ky) * 3 + kx;
            for (o = 0; o < Co; o++) out[o0 + o] += Kw[o * Ci * 9 + kb] * v;
          }
        }
      }
    }
    return out;
  }
  function relu(z) { var a = new Float32Array(z.length); for (var i = 0; i < z.length; i++) a[i] = z[i] > 0 ? z[i] : 0; return a; }
  /* 2x2 max pool; arg keeps the winning corner (first of 00, 01, 10, 11), as in training */
  function pool(a, W, C) {
    var h = W / 2, m = new Float32Array(h * h * C), arg = new Uint8Array(h * h * C);
    for (var y = 0; y < h; y++) for (var x = 0; x < h; x++) for (var c = 0; c < C; c++) {
      var best = -Infinity, k = 0;
      for (var s = 0; s < 4; s++) {
        var v = a[((2 * y + (s >> 1)) * W + 2 * x + (s & 1)) * C + c];
        if (v > best) { best = v; k = s; }
      }
      m[(y * h + x) * C + c] = best; arg[(y * h + x) * C + c] = k;
    }
    return { m: m, arg: arg };
  }
  function softmax(z, T) {
    T = T || 1; var m = -Infinity, i, out = new Float32Array(z.length), s = 0;
    for (i = 0; i < z.length; i++) m = Math.max(m, z[i] / T);
    for (i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] / T - m); s += out[i]; }
    for (i = 0; i < z.length; i++) out[i] /= s;
    return out;
  }

  function forward(P, x, T) {
    var z1 = conv(x, 28, 1, C1, P.k1, P.b1), a1 = relu(z1), p1 = pool(a1, 28, C1);
    var z2 = conv(p1.m, 14, C1, C2, P.k2, P.b2), a2 = relu(z2), p2 = pool(a2, 14, C2);
    var f = p2.m, z3 = new Float32Array(HID), h3 = new Float32Array(HID), i, j, s;
    for (j = 0; j < HID; j++) {
      s = P.b3[j]; var row = j * 1568;
      for (i = 0; i < 1568; i++) if (f[i] !== 0) s += P.w3[row + i] * f[i];
      z3[j] = s; h3[j] = s > 0 ? s : 0;
    }
    var logits = new Float32Array(K);
    for (j = 0; j < K; j++) { s = P.b4[j]; for (i = 0; i < HID; i++) s += P.w4[j * HID + i] * h3[i]; logits[j] = s; }
    return { x: x, z1: z1, a1: a1, p1: p1.m, arg1: p1.arg, z2: z2, a2: a2, p2: f, arg2: p2.arg, z3: z3, h3: h3, logits: logits, probs: softmax(logits, T) };
  }

  /* gradient of (logit[a] - logit[b]) with respect to the input, times the input */
  function evidence(P, f, a, b) {
    var i, j, o, c, y, x, ky, kx;
    var dh = new Float32Array(HID);
    for (j = 0; j < HID; j++) if (f.z3[j] > 0) dh[j] = P.w4[a * HID + j] - (b >= 0 ? P.w4[b * HID + j] : 0);
    var df = new Float32Array(1568);
    for (j = 0; j < HID; j++) if (dh[j] !== 0) { var row = j * 1568, d = dh[j]; for (i = 0; i < 1568; i++) df[i] += P.w3[row + i] * d; }
    var dz2 = unpoolRelu(df, f.arg2, f.z2, 14, C2);
    var dp1 = new Float32Array(14 * 14 * C1);
    for (y = 0; y < 14; y++) for (x = 0; x < 14; x++) for (o = 0; o < C2; o++) {
      var g = dz2[(y * 14 + x) * C2 + o]; if (g === 0) continue;
      for (ky = 0; ky < 3; ky++) { var yy = y + ky - 1; if (yy < 0 || yy > 13) continue;
        for (kx = 0; kx < 3; kx++) { var xx = x + kx - 1; if (xx < 0 || xx > 13) continue;
          var t0 = (yy * 14 + xx) * C1, kb = o * C1 * 9 + ky * 3 + kx;
          for (c = 0; c < C1; c++) dp1[t0 + c] += P.k2[kb + c * 9] * g; } }
    }
    var dz1 = unpoolRelu(dp1, f.arg1, f.z1, 28, C1);
    var e = new Float32Array(784);
    for (y = 0; y < 28; y++) for (x = 0; x < 28; x++) for (o = 0; o < C1; o++) {
      var h = dz1[(y * 28 + x) * C1 + o]; if (h === 0) continue;
      for (ky = 0; ky < 3; ky++) { var y2 = y + ky - 1; if (y2 < 0 || y2 > 27) continue;
        for (kx = 0; kx < 3; kx++) { var x2 = x + kx - 1; if (x2 < 0 || x2 > 27) continue;
          e[y2 * 28 + x2] += P.k1[o * 9 + ky * 3 + kx] * h; } }
    }
    for (i = 0; i < 784; i++) e[i] *= f.x[i];
    return e;
  }
  function unpoolRelu(d, arg, z, W, C) {
    var h = W / 2, out = new Float32Array(W * W * C);
    for (var y = 0; y < h; y++) for (var x = 0; x < h; x++) for (var c = 0; c < C; c++) {
      var i = (y * h + x) * C + c, s = arg[i], t = ((2 * y + (s >> 1)) * W + 2 * x + (s & 1)) * C + c;
      if (z[t] > 0) out[t] = d[i];
    }
    return out;
  }

  function energy(logits, T) {
    T = T || 1; var m = -Infinity, i, s = 0;
    for (i = 0; i < logits.length; i++) m = Math.max(m, logits[i] / T);
    for (i = 0; i < logits.length; i++) s += Math.exp(logits[i] / T - m);
    return -(m + Math.log(s));
  }

  /* Render vector strokes [[xs], [ys]] the way Quick, Draw! rendered its bitmaps (fitted against
     the published data, mean squared error 0.0006): centre the bounding box, scale its longest
     side to 23.5 pixels, draw 1.5-pixel lines, and average 4x4 samples per pixel. */
  var SPAN = 23.5, LW = 1.5, SS = 4;
  function rasterize(strokes) {
    var x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, s, i, n = 0;
    for (s = 0; s < strokes.length; s++) for (i = 0; i < strokes[s][0].length; i++) {
      var px = strokes[s][0][i], py = strokes[s][1][i]; n++;
      if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py;
    }
    if (!n) return null;
    var side = Math.max(x1 - x0, y1 - y0, 1), sc = SPAN / side, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    var G = 28 * SS, cov = new Uint8Array(G * G), r = LW / 2, r2 = r * r;
    for (s = 0; s < strokes.length; s++) {
      var X = strokes[s][0], Y = strokes[s][1], m = X.length;
      for (i = 0; i < Math.max(1, m - 1); i++) {
        var ax = (X[i] - cx) * sc + 14, ay = (Y[i] - cy) * sc + 14;
        var j = Math.min(i + 1, m - 1), bx = (X[j] - cx) * sc + 14, by = (Y[j] - cy) * sc + 14;
        var dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy || 1e-9;
        var u0 = Math.max(0, Math.floor((Math.min(ax, bx) - r) * SS)), u1 = Math.min(G - 1, Math.ceil((Math.max(ax, bx) + r) * SS));
        var v0 = Math.max(0, Math.floor((Math.min(ay, by) - r) * SS)), v1 = Math.min(G - 1, Math.ceil((Math.max(ay, by) + r) * SS));
        for (var v = v0; v <= v1; v++) {
          var qy = (v + 0.5) / SS;
          for (var u = u0; u <= u1; u++) {
            if (cov[v * G + u]) continue;
            var qx = (u + 0.5) / SS, t = ((qx - ax) * dx + (qy - ay) * dy) / L;
            t = t < 0 ? 0 : t > 1 ? 1 : t;
            var ex = qx - ax - t * dx, ey = qy - ay - t * dy;
            if (ex * ex + ey * ey <= r2) cov[v * G + u] = 1;
          }
        }
      }
    }
    var out = new Float32Array(784);
    for (var py2 = 0; py2 < 28; py2++) for (var px2 = 0; px2 < 28; px2++) {
      var acc = 0;
      for (var b = 0; b < SS; b++) for (var a = 0; a < SS; a++) acc += cov[(py2 * SS + b) * G + px2 * SS + a];
      out[py2 * 28 + px2] = acc / (SS * SS);
    }
    out.map = { sc: sc, cx: cx, cy: cy }; /* grid = (pad - c) * sc + 14 */
    return out;
  }

  var api = { C1: C1, C2: C2, HID: HID, K: K, load: load, forward: forward, evidence: evidence, energy: energy, softmax: softmax, rasterize: rasterize };
  root.CNN = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof self !== 'undefined' ? self : globalThis);
