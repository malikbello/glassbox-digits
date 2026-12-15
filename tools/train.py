"""Train the Glassbox Digits network from scratch with NumPy and record its whole journey.

Network: 784 -> 64 ReLU -> 32 ReLU -> 10 softmax (52,650 parameters).
Optimiser: AdamW with cosine decay. Augmentation: random affine warps and stroke
thickening, so mouse and finger drawings look like something the network has seen.

Outputs model/model.json (committed, so builds never need a retrain): final float32 weights, 19 int8 snapshots of every layer
(for the replay), the training curves, the calibration temperature and test metrics.

Run:  python tools/train.py            (about 3 minutes on a laptop CPU)
"""
from __future__ import annotations

import base64
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import mnist

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "model"
SEED = 7
SIZES = [784, 64, 32, 10]
EPOCHS = 30
BATCH = 64
LR_MAX, LR_MIN = 2e-3, 5e-5
WEIGHT_DECAY = 2e-4
VAL_SIZE = 5000
SNAP_STEPS = [0, 10, 25, 50, 100, 200, 400]
SNAP_EPOCHS = [1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30]


# ---------------------------------------------------------------- augmentation
def augment(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random affine warp around the centre, then sometimes thicken the strokes."""
    out = np.empty_like(batch)
    c = np.array([13.5, 13.5])
    for k, img in enumerate(batch):
        a = math.radians(rng.uniform(-12, 12))
        s = rng.uniform(0.85, 1.12)
        sh = rng.uniform(-0.18, 0.18)
        fwd = s * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[1, sh], [0, 1]])
        inv = np.linalg.inv(fwd)
        shift = rng.uniform(-2.0, 2.0, size=2)
        offset = c - inv @ (c + shift)
        warped = ndimage.affine_transform(img, inv, offset=offset, order=1, mode="constant")
        r = rng.random()
        if r < 0.30:
            warped = ndimage.grey_dilation(warped, size=(2, 2))
        elif r < 0.40:
            warped = ndimage.gaussian_filter(warped, 0.6) * 1.15
        out[k] = warped
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------- network
def init(rng: np.random.Generator) -> list[np.ndarray]:
    params = []
    for fan_in, fan_out in zip(SIZES[:-1], SIZES[1:]):
        params.append((rng.standard_normal((fan_out, fan_in)) * math.sqrt(2.0 / fan_in)).astype(np.float32))
        params.append(np.zeros(fan_out, np.float32))
    return params


def forward(params, x):
    w1, b1, w2, b2, w3, b3 = params
    z1 = x @ w1.T + b1
    h1 = np.maximum(z1, 0)
    z2 = h1 @ w2.T + b2
    h2 = np.maximum(z2, 0)
    logits = h2 @ w3.T + b3
    return h1, h2, logits


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def loss_and_grads(params, x, y):
    w1, b1, w2, b2, w3, b3 = params
    h1, h2, logits = forward(params, x)
    p = softmax(logits)
    n = x.shape[0]
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d3 = p.copy()
    d3[np.arange(n), y] -= 1
    d3 /= n
    gw3, gb3 = d3.T @ h2, d3.sum(0)
    d2 = (d3 @ w3) * (h2 > 0)
    gw2, gb2 = d2.T @ h1, d2.sum(0)
    d1 = (d2 @ w2) * (h1 > 0)
    gw1, gb1 = d1.T @ x, d1.sum(0)
    return loss, [gw1, gb1, gw2, gb2, gw3, gb3]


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
            if p.ndim == 2:  # decoupled weight decay on weights only, never on biases
                p -= lr * WEIGHT_DECAY * p
            p -= lr * (self.m[i] / c1) / (np.sqrt(self.v[i] / c2) + self.eps)


# ---------------------------------------------------------------- metrics
def accuracy(params, x, y) -> float:
    return float((forward(params, x)[2].argmax(1) == y).mean())


def ece(probs, y, bins=15) -> float:
    """Expected calibration error: average gap between confidence and accuracy."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - (pred[m] == y[m]).mean())
    return float(total)


def fit_temperature(logits, y) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar, fitted on validation NLL."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 251):
        p = softmax(logits / t)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


# ---------------------------------------------------------------- export helpers
def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def snapshot(params, step, epoch, loss, val_acc):
    """Quantise every tensor to int8 with its own scale: 4x smaller, visually identical."""
    scales, chunks = [], []
    for p in params:
        s = float(np.abs(p).max()) / 127 or 1.0
        scales.append(s)
        chunks.append(np.round(p.ravel() / s).astype(np.int8))
    return {"step": step, "epoch": round(epoch, 3), "loss": round(loss, 4), "acc": round(val_acc, 4),
            "scales": scales, "q": b64(np.concatenate(chunks))}


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    tx, ty, sx, sy = mnist.load()
    tx = tx.reshape(-1, 784).astype(np.float32) / 255
    sx = sx.reshape(-1, 784).astype(np.float32) / 255
    ty, sy = ty.astype(np.int64), sy.astype(np.int64)

    order = rng.permutation(len(tx))
    val_idx, fit_idx = order[:VAL_SIZE], order[VAL_SIZE:]
    vx, vy = tx[val_idx], ty[val_idx]
    fx, fy = tx[fit_idx], ty[fit_idx]

    params = init(rng)
    opt = AdamW(params)
    steps_per_epoch = math.ceil(len(fx) / BATCH)
    total_steps = steps_per_epoch * EPOCHS
    snaps, curve = [], []
    snaps.append(snapshot(params, 0, 0.0, float(loss_and_grads(params, vx, vy)[0]), accuracy(params, vx, vy)))
    step, ema = 0, None

    for epoch in range(1, EPOCHS + 1):
        perm = rng.permutation(len(fx))
        for b in range(steps_per_epoch):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            xb = augment(fx[idx].reshape(-1, 28, 28), rng).reshape(-1, 784)
            loss, grads = loss_and_grads(params, xb, fy[idx])
            lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * step / total_steps))
            opt.step(params, grads, lr)
            step += 1
            ema = loss if ema is None else 0.98 * ema + 0.02 * loss
            if step % 43 == 0:
                curve.append([step, round(float(ema), 4)])
            if step in SNAP_STEPS:
                snaps.append(snapshot(params, step, step / steps_per_epoch, float(ema), accuracy(params, vx, vy)))
        val_acc = accuracy(params, vx, vy)
        if epoch in SNAP_EPOCHS:
            snaps.append(snapshot(params, step, float(epoch), float(ema), val_acc))
        print(f"epoch {epoch:2d}  loss {ema:.4f}  val {val_acc:.4f}  lr {lr:.5f}  {time.time() - t0:.0f}s", flush=True)

    # calibration and held-out metrics
    t = fit_temperature(forward(params, vx)[2], vy)
    test_logits = forward(params, sx)[2]
    p_raw, p_cal = softmax(test_logits), softmax(test_logits / t)
    test_acc = float((test_logits.argmax(1) == sy).mean())
    z = test_logits / t
    energy = -(z.max(1) + np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)))  # Liu et al., 2020
    per_class = [float((test_logits.argmax(1)[sy == d] == d).mean()) for d in range(10)]

    model = {
        "sizes": SIZES,
        "params": int(sum(p.size for p in params)),
        "seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": [LR_MAX, LR_MIN], "weightDecay": WEIGHT_DECAY,
        "trainSize": len(fx), "valSize": VAL_SIZE,
        "temperature": round(t, 4),
        "testAcc": round(test_acc, 4),
        "valAcc": round(accuracy(params, vx, vy), 4),
        "perClass": [round(a, 4) for a in per_class],
        "eceRaw": round(ece(p_raw, sy), 4), "eceCal": round(ece(p_cal, sy), 4),
        "energyP95": round(float(np.percentile(energy, 95)), 3),
        "energyP99": round(float(np.percentile(energy, 99)), 3),
        "stepsPerEpoch": steps_per_epoch,
        "final": b64(np.concatenate([p.ravel() for p in params]).astype(np.float32)),
        "snaps": snaps,
        "curve": curve,
        # first 200 calibrated test probabilities, for the JS parity test
        "parity": np.round(p_cal[:200], 6).tolist(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    print(f"test acc {test_acc:.4f}  T {t:.3f}  ECE {model['eceRaw']:.4f} -> {model['eceCal']:.4f}  "
          f"snapshots {len(snaps)}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
