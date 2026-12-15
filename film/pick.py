"""Choose the film's drawings: unseen Quick, Draw! sketches the final model reads, rendered exactly
as the page renders strokes. Writes film/plates/unseen/pick.json.

Run after tools/train_sketch.py and film/strokes.py:  python film/pick.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import train_sketch as T  # noqa: E402
from strokes import fetch  # noqa: E402

ORDER = ["cat", "bicycle", "house", "fish", "umbrella", "guitar", "butterfly", "snail", "airplane", "ice cream", "octopus"]
TORN = ("dog", "cat")  # an honest moment of doubt


def params():
    m = json.loads((ROOT / "model" / "sketch.json").read_text())
    q = np.frombuffer(base64.b64decode(m["q"]), np.int8).astype(np.float32)
    sc = np.frombuffer(base64.b64decode(m["scales"]), np.float32)
    bi = np.frombuffer(base64.b64decode(m["biases"]), np.float32)
    P, qo, so, bo = [], 0, 0, 0
    for shp in T.SHAPES:
        if len(shp) == 1:
            P.append(bi[bo:bo + shp[0]]); bo += shp[0]; continue
        r, c = shp[0], int(np.prod(shp[1:]))
        P.append((q[qo:qo + r * c].reshape(r, c) * sc[so:so + r, None]).reshape(shp)); qo += r * c; so += r
    return P, m


def raster(strokes, span=23.5, lw=1.5, ss=4):
    """Same renderer as CNN.rasterize in web/cnn.js."""
    xs = np.concatenate([s[0] for s in strokes]).astype(float); ys = np.concatenate([s[1] for s in strokes]).astype(float)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    sc = span / max(xs.max() - xs.min(), ys.max() - ys.min(), 1)
    g = (np.arange(28 * ss) + 0.5) / ss; X, Y = np.meshgrid(g, g)
    d2 = np.full(X.shape, 1e9)
    for s in strokes:
        px = (np.array(s[0], float) - cx) * sc + 14; py = (np.array(s[1], float) - cy) * sc + 14
        if len(px) == 1: px, py = np.r_[px, px], np.r_[py, py]
        for i in range(len(px) - 1):
            ax, ay, dx, dy = px[i], py[i], px[i + 1] - px[i], py[i + 1] - py[i]
            L = dx * dx + dy * dy or 1e-9
            t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L, 0, 1)
            d2 = np.minimum(d2, (X - ax - t * dx) ** 2 + (Y - ay - t * dy) ** 2)
    return (d2 <= (lw / 2) ** 2).astype(np.float32).reshape(28, ss, 28, ss).mean((1, 3)).ravel()


def main():
    P, m = params()
    names = m["classes"]
    picks = []
    for word in ORDER:
        rows = [r for r in fetch(word) if r["recognized"] and 2 <= len(r["drawing"]) <= 9
                and 25 <= sum(len(s[0]) for s in r["drawing"]) <= 110]
        x = np.stack([raster(r["drawing"]) for r in rows[:120]])
        p = T.softmax(T.forward(P, x) / m["temperature"])
        k = names.index(word)
        good = [i for i in np.argsort(-p[:, k]) if p[i].argmax() == k and p[i, k] >= 0.93]
        if not good:
            good = [i for i in np.argsort(-p[:, k]) if p[i].argmax() == k][:1]
        if not good:
            print(f"{word:10s} skipped, never read correctly"); continue
        best = max(good[:15], key=lambda i: sum(len(s[0]) for s in rows[i]["drawing"]))
        picks.append({"word": word, "p": round(float(p[best, k]), 4), "drawing": rows[best]["drawing"]})
        print(f"{word:10s} {len(good):3d} confident of {len(x)}  picked p={p[best, k]:.3f}")
    a, b = names.index(TORN[0]), names.index(TORN[1])
    rows = [r for r in fetch(TORN[0]) if 2 <= len(r["drawing"]) <= 9]
    x = np.stack([raster(r["drawing"]) for r in rows[:200]])
    p = T.softmax(T.forward(P, x) / m["temperature"])
    torn = [i for i in range(len(x)) if set(np.argsort(-p[i])[:2]) == {a, b} and 0.4 <= p[i].max() <= 0.62]
    if torn:
        i = torn[0]
        picks.insert(6, {"word": "torn", "p": round(float(p[i].max()), 4), "drawing": rows[i]["drawing"]})
        print(f"torn       {names[p[i].argmax()]} {p[i].max():.3f}, {len(torn)} candidates")
    (ROOT / "film" / "plates" / "unseen" / "pick.json").write_text(json.dumps(picks))


if __name__ == "__main__":
    main()
