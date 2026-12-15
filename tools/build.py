"""Assemble dist/index.html: one self-contained page with both models, 20,000 digits, 1,000 sketches and the app.

Run after tools/train.py and tools/train_sketch.py:  python tools/build.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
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


def csp_hash(body: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode() + "'"


def headers(html: str) -> str:
    """Cloudflare Pages _headers: a strict CSP that allows exactly the inline code in this build."""
    scripts = [m.group(2) for m in re.finditer(r"<script( id=\"nn-src\")?>(.*?)</script>", html, re.S)]
    styles = re.findall(r"<style>(.*?)</style>", html, re.S)
    if len(scripts) != 2 or len(styles) != 1:  # nn-src and the app; the worker and data blocks never execute
        raise SystemExit(f"unexpected inline code: {len(scripts)} scripts, {len(styles)} styles")
    csp = "; ".join([
        "default-src 'none'",
        "script-src " + " ".join(csp_hash(s) for s in scripts),
        "style-src " + " ".join(csp_hash(s) for s in styles) + " https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src data: blob:",
        "worker-src blob:",
        "connect-src 'none'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'self'",
    ])
    return "\n".join([
        "/*",
        f"  Content-Security-Policy: {csp}",
        "  Strict-Transport-Security: max-age=31536000; includeSubDomains",
        "  X-Content-Type-Options: nosniff",
        "  Referrer-Policy: strict-origin-when-cross-origin",
        "  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        "  Cross-Origin-Opener-Policy: same-origin",
        "  Cache-Control: public, max-age=300, must-revalidate",
        "",
    ])


def main() -> None:
    tx, ty, sx, sy = mnist.load()
    model = json.loads((ROOT / "model" / "model.json").read_text())
    parity = model.pop("parity")
    data = {
        "model": model,
        "testPng": sprite(sx[:N_TEST]), "testLabels": sy[:N_TEST].tolist(),
        "trainPng": sprite(tx[:N_TRAIN]), "trainLabels": ty[:N_TRAIN].tolist(),
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

    sk = json.loads((ROOT / "model" / "sketch.json").read_text())
    sk_parity = sk.pop("parity")
    sk_imgs = np.frombuffer(base64.b64decode(sk.pop("samples")), np.uint8).reshape(-1, 784)
    sk_x = np.frombuffer(base64.b64decode(sk.pop("parityX")), np.uint8).reshape(-1, 784)
    per = len(sk_imgs) // 50
    sk_blob = json.dumps({"model": sk, "testPng": sprite(sk_imgs.reshape(-1, 28, 28)),
                          "testLabels": [k for k in range(50) for _ in range(per)]},
                         separators=(",", ":")).replace("</", "<\\/")

    parts = {name: (WEB / name).read_text(encoding="utf-8") for name in ("index.html", "nn.js", "worker.js", "app.js", "cnn.js", "sketch.js")}
    for name, text in parts.items():
        if "\u2014" in text:
            raise SystemExit(f"{name} contains an em dash; house style forbids them")
        if name != "index.html" and "</script" in text.lower():
            raise SystemExit(f"{name} contains a closing script tag")

    html = parts["index.html"]
    html = html.replace("<!--NN-->", f'<script id="nn-src">\n{parts["nn.js"]}</script>')
    html = html.replace("/*WORKER*/", parts["worker.js"])
    html = html.replace("/*DATA*/", blob)
    html = html.replace("/*SKETCH*/", sk_blob)
    html = html.replace("<!--APP-->", f"<script>\n{parts['cnn.js']}{parts['app.js']}{parts['sketch.js']}</script>")
    head = headers(html)
    if "--check" in sys.argv:
        check(html, head)
        return
    DIST.mkdir(exist_ok=True)
    (DIST / "index.html").write_text(html, encoding="utf-8", newline="\n")
    (DIST / "_headers").write_text(head, encoding="utf-8", newline="\n")

    # inputs for the Node parity test
    BUILD.mkdir(exist_ok=True)
    (BUILD / "parity.json").write_text(json.dumps({"x": sx[:200].reshape(200, -1).tolist(), "y": sy[:200].tolist(), "p": parity}))
    (BUILD / "sketch_parity.json").write_text(json.dumps({"x": sk_x.tolist(), "p": sk_parity}))
    print(f"dist/index.html  {len(html.encode()) / 1e6:.2f} MB")


PNG = re.compile(r'"(testPng|trainPng)":"([A-Za-z0-9+/=]+)"')  # also matches the sketch sprite


def pixels(html: str) -> str:
    """Swap each embedded PNG for a hash of its decoded pixels: zlib builds compress differently."""
    def sub(m: re.Match) -> str:
        arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(m.group(2)))))
        return f'"{m.group(1)}":"pixels-{hashlib.sha256(arr.tobytes()).hexdigest()}"'
    return PNG.sub(sub, html)


def check(html: str, head: str) -> None:
    """CI gate: the committed dist/ must be what the sources build."""
    built = (DIST / "index.html").read_text(encoding="utf-8")
    if pixels(built) != pixels(html):
        raise SystemExit("dist/index.html is stale: run python tools/build.py and commit dist/")
    if (DIST / "_headers").read_text(encoding="utf-8") != head:
        raise SystemExit("dist/_headers is stale: run python tools/build.py and commit dist/")
    print("dist/ matches the sources")


if __name__ == "__main__":
    main()
