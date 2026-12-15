"""Load the MNIST IDX files and check them against their published SHA-256 sums.

MNIST: Yann LeCun, Corinna Cortes and Christopher J. C. Burges.
Licence: CC BY-SA 3.0. Mirror: https://storage.googleapis.com/cvdf-datasets/mnist/
"""
from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"

SHA256 = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def _read(name: str) -> bytes:
    path = RAW / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Download it from {MIRROR}{name}")
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{name}: checksum {digest} does not match the published one")
    return gzip.decompress(blob)


def _images(name: str) -> np.ndarray:
    data = _read(name)
    magic, n, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051:
        raise ValueError(f"{name}: bad magic {magic}")
    return np.frombuffer(data, np.uint8, offset=16).reshape(n, rows, cols)


def _labels(name: str) -> np.ndarray:
    data = _read(name)
    magic, n = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"{name}: bad magic {magic}")
    return np.frombuffer(data, np.uint8, offset=8)


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_x, train_y, test_x, test_y) as uint8 arrays, images 28x28."""
    return (
        _images("train-images-idx3-ubyte.gz"),
        _labels("train-labels-idx1-ubyte.gz"),
        _images("t10k-images-idx3-ubyte.gz"),
        _labels("t10k-labels-idx1-ubyte.gz"),
    )
