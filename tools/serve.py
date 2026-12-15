"""Serve dist/ locally with the same headers Cloudflare Pages will send (from dist/_headers).

Run:  python tools/serve.py [port]     then open http://127.0.0.1:8765/
"""
from __future__ import annotations

import http.server
import sys
from functools import partial
from pathlib import Path

DIST = Path(__file__).resolve().parent.parent / "dist"


def load_headers() -> list[tuple[str, str]]:
    out = []
    for line in (DIST / "_headers").read_text(encoding="utf-8").splitlines():
        if line.startswith("  ") and ":" in line:
            k, v = line.strip().split(":", 1)
            out.append((k.strip(), v.strip()))
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        for k, v in load_headers():  # re-read each time, so a rebuild never serves stale CSP hashes
            if k != "Strict-Transport-Security":
                self.send_header(k, v)
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(DIST))).serve_forever()
