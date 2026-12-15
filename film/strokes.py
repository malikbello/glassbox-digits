"""Fetch Quick, Draw! vector drawings the network has never seen, for the film's pen.

They come from 30 MB into each category's simplified ndjson file, tens of thousands of
drawings past the first 11,500 rows used for training, validation and testing.
Data: Quick, Draw! dataset, Google Creative Lab, CC BY 4.0.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "plates" / "unseen"
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
OFFSET, SIZE = 30_000_000, 250_000


def fetch(name: str) -> list[dict]:
    path = OUT / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    req = urllib.request.Request(BASE + urllib.parse.quote(name) + ".ndjson",
                                 headers={"Range": f"bytes={OFFSET}-{OFFSET + SIZE}", "User-Agent": "glassbox-digits"})
    with urllib.request.urlopen(req, timeout=120) as r:
        lines = r.read().decode("utf-8", "ignore").split("\n")[1:-1]  # drop the partial first and last lines
    rows = [json.loads(l) for l in lines]
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(n, len(fetch(n)))
