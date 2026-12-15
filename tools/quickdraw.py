"""Quick, Draw! sketches: the first N drawings of each chosen category, fetched with HTTP range requests.

The full numpy_bitmap files are about 100 MB each; we only ever need the first slice, so each category
costs about 9 MB on disk. Data: Google Creative Lab, Quick, Draw! dataset, CC BY 4.0.
"""
from __future__ import annotations

import ast
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "quickdraw"
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/"
PER_CLASS = 11_500  # 10,000 train, 500 validation, 1,000 test

CLASSES = [
    "airplane", "apple", "banana", "bicycle", "bird", "book", "butterfly", "cactus", "camera",
    "car", "cat", "clock", "cloud", "crown", "cup", "dog", "donut", "envelope", "eyeglasses",
    "fish", "flower", "guitar", "hamburger", "hat", "headphones", "house", "ice cream", "key", "ladder",
    "leaf", "light bulb", "lightning", "moon", "mountain", "mushroom", "octopus", "pencil", "pizza", "rainbow", "scissors",
    "smiley face", "snail", "snowflake", "spider", "star", "sun", "sword", "t-shirt", "tree", "umbrella",
]
assert len(CLASSES) == len(set(CLASSES)) == 50


def _get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "glassbox-digits"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch(name: str, n: int = PER_CLASS) -> np.ndarray:
    path = RAW / f"{name}.npy"
    if path.exists():
        arr = np.load(path)
        if len(arr) >= n:
            return arr[:n]
    url = BASE + "numpy_bitmap/" + urllib.parse.quote(name) + ".npy"
    head = _get(url, 0, 255)
    if head[:6] != b"\x93NUMPY":
        raise SystemExit(f"{name}: not a .npy file")
    hlen = int.from_bytes(head[8:10], "little")
    meta = ast.literal_eval(head[10:10 + hlen].decode("latin1"))
    if meta["descr"] != "|u1" or meta["shape"][1] != 784 or meta["fortran_order"]:
        raise SystemExit(f"{name}: unexpected layout {meta}")
    n = min(n, meta["shape"][0])
    off = 10 + hlen
    body = _get(url, off, off + n * 784 - 1)
    arr = np.frombuffer(body, np.uint8).reshape(n, 784).copy()
    RAW.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def strokes(name: str, nbytes: int = 400_000) -> list[dict]:
    """The first few hundred simplified vector drawings (for the film's pen)."""
    path = RAW / f"{name}.strokes.json"
    if path.exists():
        return json.loads(path.read_text())
    url = BASE + "simplified/" + urllib.parse.quote(name) + ".ndjson"
    lines = _get(url, 0, nbytes).decode("utf-8", "ignore").split("\n")[:-1]
    out = [json.loads(l) for l in lines]
    path.write_text(json.dumps(out))
    return out


def load() -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for k, name in enumerate(CLASSES):
        a = fetch(name)
        xs.append(a); ys.append(np.full(len(a), k, np.uint8))
    return np.concatenate(xs), np.concatenate(ys)


if __name__ == "__main__":
    for k, name in enumerate(CLASSES):
        a = fetch(name)
        print(f"{k + 1:2d}/50 {name:12s} {a.shape}", flush=True)
    if "--strokes" in sys.argv:
        for name in CLASSES:
            strokes(name)
        print("strokes cached")
