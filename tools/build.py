"""Assemble dist/index.html: one self-contained page with the model, 20,000 digits and the app.

Run after tools/train.py:  python tools/build.py
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

import mnist

ROOT = Path(__file__).resolve().parent.parent
WEB, BUILD, DIST = ROOT / "web", ROOT / "build", ROOT / "dist"
N_TEST, N_TRAIN, COLS = 10_000, 10_000, 100


def sprite(images: np.ndarray) -> str:
    """Pack 28x28 digits into one greyscale PNG, 16 grey levels (visually identical, 40% smaller)."""
    q = (images // 17 * 17).astype(np.uint8)
    rows = -(-len(q) // COLS)
    sheet = np.zeros((rows * 28, COLS * 28), np.uint8)
    for i, im in enumerate(q):
        r, c = divmod(i, COLS)
        sheet[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = im
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    tx, ty, sx, sy = mnist.load()
    model = json.loads((BUILD / "model.json").read_text())
    parity = model.pop("parity")
    data = {
        "model": model,
        "testPng": sprite(sx[:N_TEST]), "testLabels": sy[:N_TEST].tolist(),
        "trainPng": sprite(tx[:N_TRAIN]), "trainLabels": ty[:N_TRAIN].tolist(),
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

    parts = {name: (WEB / name).read_text(encoding="utf-8") for name in ("index.html", "nn.js", "worker.js", "app.js")}
    for name, text in parts.items():
        if "—" in text:
            raise SystemExit(f"{name} contains an em dash; house style forbids them")
        if name != "index.html" and "</script" in text.lower():
            raise SystemExit(f"{name} contains a closing script tag")

    html = parts["index.html"]
    html = html.replace("<!--NN-->", f'<script id="nn-src">\n{parts["nn.js"]}</script>')
    html = html.replace("/*WORKER*/", parts["worker.js"])
    html = html.replace("/*DATA*/", blob)
    html = html.replace("<!--APP-->", f"<script>\n{parts['app.js']}</script>")
    DIST.mkdir(exist_ok=True)
    (DIST / "index.html").write_text(html, encoding="utf-8")

    # inputs for the Node parity test
    (BUILD / "parity.json").write_text(json.dumps({"x": sx[:200].reshape(200, -1).tolist(), "y": sy[:200].tolist(), "p": parity}))
    print(f"dist/index.html  {len(html.encode()) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
