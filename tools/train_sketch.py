"""Train the Glassbox sketch network from scratch with NumPy: a small convolutional network
that names 50 kinds of quick drawings.

Network (NHWC):  28x28x1 -> conv 3x3, 16 + ReLU -> max pool 2 -> conv 3x3, 32 + ReLU -> max pool 2
                 -> dense 1568 -> 128 ReLU -> dense 128 -> 50 softmax      (212,082 parameters)
Convolutions use "same" padding. Kernels are stored [out][in][ky][kx]; the flattened 7x7x32 map
is indexed (y * 7 + x) * 32 + c, exactly as web/cnn.js reads it.

Optimiser: AdamW with cosine decay. Augmentation: mirror, small rotation, scale and shift.
Outputs model/sketch.json: int8 weights (one scale per output unit), float32 biases, classes,
test metrics, calibration temperature and parity probabilities for the JS tests.

Run:  python tools/train_sketch.py          (about 40 minutes on a laptop CPU)
      python tools/train_sketch.py --bench  (time a few steps on random data)
"""
from __future__ import annotations

import base64
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "model"
SEED = 11
EPOCHS = 8
BATCH = 128
LR_MAX, LR_MIN = 2e-3, 3e-5
WEIGHT_DECAY = 1e-4
N_TRAIN, N_VAL, N_TEST = 10_000, 500, 1_000
C1, C2, HID = 16, 32, 128
SHAPES = [(C1, 1, 3, 3), (C1,), (C2, C1, 3, 3), (C2,), (HID, 7 * 7 * C2), (HID,), (50, HID), (50,)]


# ---------------------------------------------------------------- data
def augment(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mirror half the drawings, then a small random rotation, scale and shift."""
    out = np.empty_like(batch)
    c = np.array([13.5, 13.5])
    for k, img in enumerate(batch):
        if rng.random() < 0.5:
            img = img[:, ::-1]
        a = math.radians(rng.uniform(-10, 10))
        s = rng.uniform(0.88, 1.1)
        fwd = s * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        inv = np.linalg.inv(fwd)
        shift = rng.uniform(-1.5, 1.5, size=2)
        out[k] = ndimage.affine_transform(img, inv, offset=c - inv @ (c + shift), order=1, mode="constant")
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------- network
def init(rng: np.random.Generator) -> list[np.ndarray]:
    params = []
    for shape in SHAPES:
        if len(shape) == 1:
            params.append(np.zeros(shape, np.float32))
        else:
            fan_in = int(np.prod(shape[1:]))
            params.append((rng.standard_normal(shape) * math.sqrt(2.0 / fan_in)).astype(np.float32))
    return params


def im2col(x: np.ndarray) -> np.ndarray:
    """(B, H, W, C) -> (B*H*W, C*9) with 'same' padding; column order (c, ky, kx)."""
    B, H, W, C = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    return sliding_window_view(xp, (3, 3), axis=(1, 2)).reshape(B * H * W, C * 9)


def col2im(d: np.ndarray, B: int, H: int, W: int, C: int) -> np.ndarray:
    d = d.reshape(B, H, W, C, 3, 3)
    dxp = np.zeros((B, H + 2, W + 2, C), np.float32)
    for ky in range(3):
        for kx in range(3):
            dxp[:, ky:ky + H, kx:kx + W, :] += d[..., ky, kx]
    return dxp[:, 1:-1, 1:-1, :]


CORNERS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def pool(a: np.ndarray):
    """2x2 max pool. Also returns which corner (0..3) won each window, so the backward pass
    routes each gradient to exactly one input even when the window is flat."""
    s = [a[:, i::2, j::2] for i, j in CORNERS]
    m = np.maximum(np.maximum(s[0], s[1]), np.maximum(s[2], s[3]))
    arg = np.where(s[0] == m, 0, np.where(s[1] == m, 1, np.where(s[2] == m, 2, 3))).astype(np.uint8)
    return m, arg


def unpool(d: np.ndarray, arg: np.ndarray) -> np.ndarray:
    B, h, w, C = arg.shape
    out = np.zeros((B, h * 2, w * 2, C), d.dtype)
    for k, (i, j) in enumerate(CORNERS):
        out[:, i::2, j::2] = np.where(arg == k, d, 0)
    return out


def forward(params, x, keep=False):
    k1, b1, k2, b2, w3, b3, w4, b4 = params
    B = x.shape[0]
    c1 = im2col(x.reshape(B, 28, 28, 1))
    z1 = (c1 @ k1.reshape(C1, -1).T + b1).reshape(B, 28, 28, C1)
    a1 = np.maximum(z1, 0)
    p1, m1 = pool(a1)
    c2 = im2col(p1)
    z2 = (c2 @ k2.reshape(C2, -1).T + b2).reshape(B, 14, 14, C2)
    a2 = np.maximum(z2, 0)
    p2, m2 = pool(a2)
    f = p2.reshape(B, -1)
    z3 = f @ w3.T + b3
    h3 = np.maximum(z3, 0)
    logits = h3 @ w4.T + b4
    if keep:
        return logits, (c1, z1, m1, c2, z2, m2, f, z3, h3)
    return logits


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def loss_and_grads(params, x, y):
    k1, b1, k2, b2, w3, b3, w4, b4 = params
    B = x.shape[0]
    logits, (c1, z1, m1, c2, z2, m2, f, z3, h3) = forward(params, x, keep=True)
    p = softmax(logits)
    loss = -np.log(p[np.arange(B), y] + 1e-12).mean()
    d = p
    d[np.arange(B), y] -= 1
    d /= B
    gw4, gb4 = d.T @ h3, d.sum(0)
    d3 = (d @ w4) * (z3 > 0)
    gw3, gb3 = d3.T @ f, d3.sum(0)
    df = (d3 @ w3).reshape(B, 7, 7, C2)
    dz2 = (unpool(df, m2) * (z2 > 0)).reshape(-1, C2)
    gk2, gb2 = (dz2.T @ c2).reshape(k2.shape), dz2.sum(0)
    dp1 = col2im(dz2 @ k2.reshape(C2, -1), B, 14, 14, C1)
    dz1 = (unpool(dp1, m1) * (z1 > 0)).reshape(-1, C1)
    gk1, gb1 = (dz1.T @ c1).reshape(k1.shape), dz1.sum(0)
    return float(loss), [gk1, gb1, gk2, gb2, gw3, gb3, gw4, gb4]


class AdamW:
    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.b1, self.b2, self.eps, self.t = b1, b2, eps, 0

    def step(self, params, grads, lr):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            if p.ndim > 1:  # decoupled weight decay on weights only
                p -= lr * WEIGHT_DECAY * p
            p -= lr * (self.m[i] / c1) / (np.sqrt(self.v[i] / c2) + self.eps)


def logits_of(params, x, bs=1000):
    return np.concatenate([forward(params, x[i:i + bs]) for i in range(0, len(x), bs)])


# ---------------------------------------------------------------- calibration and export
def ece(probs, y, bins=15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - (pred[m] == y[m]).mean())
    return float(total)


def fit_temperature(logits, y) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 251):
        p = softmax(logits / t)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def quantise(params):
    """int8 weights with one scale per output unit; biases stay float32."""
    q, scales, biases, deq = [], [], [], []
    for p in params:
        if p.ndim == 1:
            biases.append(p.astype(np.float32)); deq.append(p.astype(np.float32))
            continue
        rows = p.reshape(p.shape[0], -1)
        s = np.abs(rows).max(1) / 127
        s[s == 0] = 1.0
        s = s.astype(np.float32)
        qi = np.round(rows / s[:, None]).astype(np.int8)
        q.append(qi.ravel()); scales.append(s)
        deq.append((qi.astype(np.float32) * s[:, None]).reshape(p.shape))
    return np.concatenate(q), np.concatenate(scales), np.concatenate(biases), deq


def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def split(x, y, rng):
    """Per class: first 10,000 train, next 500 validation, last 1,000 test."""
    parts = {"fit": [], "val": [], "test": []}
    for k in range(50):
        idx = np.flatnonzero(y == k)
        parts["fit"].append(idx[:N_TRAIN])
        parts["val"].append(idx[N_TRAIN:N_TRAIN + N_VAL])
        parts["test"].append(idx[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST])
    return {k: np.concatenate(v) for k, v in parts.items()}


def bench():
    rng = np.random.default_rng(0)
    params = init(rng)
    x = (rng.random((BATCH, 784)) > 0.8).astype(np.float32)
    y = rng.integers(0, 50, BATCH)
    loss_and_grads(params, x, y)
    t0 = time.time()
    for _ in range(10):
        loss_and_grads(params, x, y)
    dt = (time.time() - t0) / 10
    t0 = time.time()
    augment(x.reshape(-1, 28, 28), rng)
    da = time.time() - t0
    steps = 50 * N_TRAIN // BATCH
    print(f"params {sum(p.size for p in params):,}  step {dt * 1000:.0f} ms  augment {da * 1000:.0f} ms  "
          f"epoch ~{steps * (dt + da) / 60:.1f} min")


def main() -> None:
    import quickdraw

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    x, y = quickdraw.load()
    x = x.astype(np.float32) / 255
    y = y.astype(np.int64)
    sp = split(x, y, rng)
    fx, fy = x[sp["fit"]], y[sp["fit"]]
    vx, vy = x[sp["val"]], y[sp["val"]]
    sx, sy = x[sp["test"]], y[sp["test"]]
    raw_test = np.round(sx * 255).astype(np.uint8)

    params = init(rng)
    opt = AdamW(params)
    steps_per_epoch = math.ceil(len(fx) / BATCH)
    total = steps_per_epoch * EPOCHS
    cap = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else None
    step, ema, curve = 0, None, []
    for epoch in range(1, EPOCHS + 1):
        perm = rng.permutation(len(fx))
        for b in range(steps_per_epoch):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            xb = augment(fx[idx].reshape(-1, 28, 28), rng).reshape(-1, 784)
            loss, grads = loss_and_grads(params, xb, fy[idx])
            lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * step / total))
            opt.step(params, grads, lr)
            step += 1
            if cap and step >= cap:
                break
            ema = loss if ema is None else 0.98 * ema + 0.02 * loss
            if step % 200 == 0:
                curve.append([step, round(float(ema), 4)])
            if step % 1000 == 0:
                print(f"  step {step}/{total}  loss {ema:.4f}  {time.time() - t0:.0f}s", flush=True)
        val = float((logits_of(params, vx).argmax(1) == vy).mean())
        if cap and step >= cap:
            print(f"stopped at --steps {cap}  val {val:.4f}")
            break
        print(f"epoch {epoch}  loss {ema:.4f}  val {val:.4f}  {time.time() - t0:.0f}s", flush=True)

    # everything below is measured on the int8 weights the page actually ships
    q, scales, biases, deq = quantise(params)
    t = fit_temperature(logits_of(deq, vx), vy)
    tl = logits_of(deq, sx)
    pred = tl.argmax(1)
    p_raw, p_cal = softmax(tl), softmax(tl / t)
    z = tl / t
    energy = -(z.max(1) + np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)))
    conf = np.zeros((50, 50), int)
    np.add.at(conf, (sy, pred), 1)
    float_acc = float((logits_of(params, sx).argmax(1) == sy).mean())
    top3 = float((np.argsort(-tl, 1)[:, :3] == sy[:, None]).any(1).mean())

    model = {
        "classes": quickdraw.CLASSES,
        "shapes": [list(s) for s in SHAPES],
        "params": int(sum(p.size for p in params)),
        "seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": [LR_MAX, LR_MIN], "weightDecay": WEIGHT_DECAY,
        "trainSize": len(fx), "valSize": len(vx), "testSize": len(sx),
        "temperature": round(t, 4),
        "testAcc": round(float((pred == sy).mean()), 4), "testAccFloat": round(float_acc, 4), "top3": round(top3, 4),
        "perClass": [round(float(conf[k, k] / conf[k].sum()), 4) for k in range(50)],
        "confusions": sorted(([int(conf[a, b]), a, b] for a in range(50) for b in range(50) if a != b), reverse=True)[:12],
        "eceRaw": round(ece(p_raw, sy), 4), "eceCal": round(ece(p_cal, sy), 4),
        "energyP99": round(float(np.percentile(energy, 99)), 3),
        "q": b64(q), "scales": b64(scales), "biases": b64(biases),
        "curve": curve,
        # 20 test drawings per category for the page, and 200 test inputs with their probabilities for the JS parity test
        "samples": b64(np.concatenate([raw_test[k * N_TEST:k * N_TEST + 20] for k in range(50)])),
        "parityX": b64(raw_test[::250][:200]),
        "parity": np.round(p_cal[::250][:200], 6).tolist(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "sketch.json").write_text(json.dumps(model, separators=(",", ":")))
    print(f"test acc {model['testAcc']:.4f} (float {float_acc:.4f})  top-3 {top3:.4f}  T {t:.3f}  "
          f"ECE {model['eceRaw']:.4f} -> {model['eceCal']:.4f}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    bench() if "--bench" in sys.argv else main()
