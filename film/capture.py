"""Capture frame plates of the real app for the demo film.

Playwright's fake clock drives the page, so each captured frame is exactly 1/30 s
after the last, however long the screenshot takes. Frames are 3200 x 2000 JPEGs
(1600 x 1000 CSS px at 2x) in film/plates/<shot>/.

Needs the app served:  python tools/serve.py 8765
Run:  python film/capture.py [shot ...]      or  python film/capture.py probe
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://127.0.0.1:8765/"
FPS = 30
OUT = Path(__file__).resolve().parent / "plates"

PEN = """
addEventListener('DOMContentLoaded', () => {
  const s = document.createElement('style');
  s.textContent = '#pen{position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;border:2px solid #d8f74a;box-shadow:0 0 14px #d8f74a88;pointer-events:none;z-index:99;opacity:0;transition:opacity .2s}';
  document.head.append(s);
  const p = document.createElement('div'); p.id = 'pen'; document.body.append(p);
  addEventListener('pointermove', e => { p.style.transform = `translate(${e.clientX}px,${e.clientY}px)`; });
  window.__pen = on => { p.style.opacity = on ? 1 : 0; };
});
"""


# ------------------------------------------------------------------ handwriting
def catmull(points, n_per=10):
    """Smooth a list of control points into a dense, natural-looking path."""
    pts = [points[0]] + points + [points[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for k in range(n_per):
            t = k / n_per
            out.append(tuple(0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t * t
                                    + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t ** 3) for d in (0, 1)))
    out.append(points[-1])
    return out


DIGITS = {
    "3": [[(.33, .27), (.45, .19), (.6, .21), (.65, .31), (.58, .42), (.47, .46), (.6, .51), (.67, .63), (.61, .76), (.46, .81), (.32, .75)]],
    "torn": [[(.487, .208), (.37, .3), (.37, .45), (.5, .49), (.65, .46)], [(.63, .16), (.62, .5), (.6, .85)]],
    "5": [[(.64, .2), (.4, .2), (.37, .45), (.5, .42), (.63, .5), (.65, .66), (.55, .79), (.38, .78)]],
}


class Rig:
    def __init__(self, page: Page, shot: str | None, pad: str = "#pad"):
        self.page, self.n = page, 0
        self.dir = OUT / shot if shot else None
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir.mkdir(parents=True)
        box = page.locator(pad).bounding_box()
        self.pad = (box["x"], box["y"], box["width"])

    def frame(self, k: int = 1, ms: float = 1000 / FPS) -> None:
        for _ in range(k):
            self.page.clock.run_for(round(ms * (self.n + 1)) - round(ms * self.n))
            if self.dir:
                self.page.screenshot(path=str(self.dir / f"{self.n:05d}.jpg"), type="jpeg", quality=92)
            self.n += 1

    def hold(self, seconds: float) -> None:
        self.frame(round(seconds * FPS))

    def write(self, digit: str, seconds: float = 1.6) -> None:
        """Draw a digit with a human pace: each stroke eased, short lifts between strokes."""
        x0, y0, w = self.pad
        strokes = [catmull(s) for s in DIGITS[digit]]
        total = sum(len(s) for s in strokes)
        self.page.evaluate("window.__pen && window.__pen(true)")
        for s in strokes:
            frames = max(6, round(seconds * FPS * len(s) / total))
            self.page.mouse.move(x0 + s[0][0] * w, y0 + s[0][1] * w)
            self.page.mouse.down()
            for f in range(1, frames + 1):
                t = f / frames
                e = t * t * (3 - 2 * t)
                upto = max(1, round(e * (len(s) - 1)))
                start = round((f - 1) / frames * (len(s) - 1)) if f > 1 else 0
                for p in s[max(0, min(start, upto - 1)):upto + 1]:
                    self.page.mouse.move(x0 + p[0] * w, y0 + p[1] * w)
                self.frame()
            self.page.mouse.up()
            self.frame(4)
        self.page.evaluate("window.__pen && window.__pen(false)")


    def sketch(self, strokes: list, margin: float = 0.13) -> None:
        """Trace a Quick, Draw! drawing (0..255 coordinates) at a steady human pace, centred on the pad."""
        x0, y0, w = self.pad
        xs = [v for s in strokes for v in s[0]]; ys = [v for s in strokes for v in s[1]]
        ox, oy = (255 - max(xs)) / 2, (255 - max(ys)) / 2
        to = lambda x, y: (x0 + (margin + (1 - 2 * margin) * (x + ox) / 255) * w, y0 + (margin + (1 - 2 * margin) * (y + oy) / 255) * w)
        paths = [[to(x, y) for x, y in zip(*s)] for s in strokes]
        length = lambda pts: sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        total = sum(length(pts) for pts in paths) or 1
        seconds = min(3.4, max(1.6, total / 900))
        self.page.evaluate("window.__pen && window.__pen(true)")
        for pts in paths:
            L = length(pts)
            frames = max(3, round(seconds * FPS * L / total))
            self.page.mouse.move(*pts[0]); self.page.mouse.down()
            cum = [0.0]
            for a, b in zip(pts, pts[1:]):
                cum.append(cum[-1] + math.dist(a, b))
            j = 0
            for f in range(1, frames + 1):
                t = f / frames
                target = L * (t * t * (3 - 2 * t))
                while j < len(pts) - 1 and cum[j + 1] <= target:
                    j += 1
                    self.page.mouse.move(*pts[j])
                if j < len(pts) - 1:
                    a, b = pts[j], pts[j + 1]
                    u = (target - cum[j]) / (cum[j + 1] - cum[j] or 1)
                    self.page.mouse.move(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
                self.frame()
            self.page.mouse.up()
            self.frame(3)
        self.page.evaluate("window.__pen && window.__pen(false)")


def open_page(p):
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000}, device_scale_factor=2)
    page = ctx.new_page()
    page.add_init_script(PEN)
    page.clock.install()
    page.goto(URL)
    for _ in range(100):
        page.clock.run_for(100)
        if page.locator("#loading").count() == 0:
            break
        page.wait_for_timeout(100)
    page.clock.run_for(600)
    page.evaluate("document.fonts.ready")
    return browser, page


def say(page):
    return page.evaluate("[document.querySelector('#digit').textContent, document.querySelector('#conf').textContent, document.querySelector('#say').textContent]")


# ------------------------------------------------------------------ shots
def shot_draw(page):
    """Beats 1 and 2: the start sample, a clear, a hand-drawn 3, then a long hold for the push-in."""
    r = Rig(page, "draw")
    r.hold(1.6)
    page.keyboard.press("c"); r.hold(0.7)
    r.write("3", 1.5)
    r.hold(9.5)


def shot_torn(page):
    """Beat 3: an ambiguous digit, evidence on, the sentence that names the doubt."""
    page.keyboard.press("c")
    r = Rig(page, "torn")
    r.hold(0.5)
    r.write("torn", 1.7)
    r.hold(6.0)


def shot_learn(page):
    """Beat 4: train from random in slow motion; the 64 weight images form."""
    page.keyboard.press("c")
    r0 = Rig(page, None); r0.write("5", 1.0)
    page.click("#tLive"); page.click("#bSlow")
    page.evaluate("window.scrollTo(0, 330)")
    r = Rig(page, "learn")
    r.hold(0.4)
    page.click("#bRun")
    for _ in range(330):          # about 11 s of film; the worker trains in real time between frames
        page.wait_for_timeout(55)
        r.frame()


def shot_replay(page):
    """Beat 5: replay the recorded run on a drawn digit, from random weights to the final model."""
    page.keyboard.press("c")
    r0 = Rig(page, None); r0.write("3", 1.0)
    page.eval_on_selector("#scrub", "el => { el.value = 0; el.dispatchEvent(new Event('input')); }")
    r = Rig(page, "replay")
    r.hold(0.6)
    page.click("#bPlay")
    r.frame(round(7.0 * FPS), ms=2000 / FPS)   # double speed through 19 saved moments
    r.hold(1.2)


def shot_sketches(page):
    """One take: the pen draws unseen Quick, Draw! sketches and the network names each one live."""
    picks = json.loads((OUT / "unseen" / "pick.json").read_text())
    page.keyboard.press("s"); page.clock.run_for(400)
    page.evaluate("window.scrollTo(0, 0)")
    r = Rig(page, "sketches", pad="#spad")
    r.hold(0.8)
    for i, d in enumerate(picks):
        r.sketch(d["drawing"])
        r.hold(2.6 if d["word"] == "torn" else 1.7)
        print(" ", d["word"], page.evaluate("document.querySelector('#sWord').textContent + ' ' + document.querySelector('#sConf').textContent"))
        page.keyboard.press("c"); r.hold(0.35)


SHOTS = {"sketches": shot_sketches, "draw": shot_draw, "torn": shot_torn, "learn": shot_learn, "replay": shot_replay}


def probe(page):
    """Print what the network says for each scripted digit (used to tune the torn one)."""
    for d in DIGITS:
        page.keyboard.press("c")
        Rig(page, None).write(d, 0.6)
        Rig(page, None).frame(3)
        print(d, json.dumps(say(page)))


if __name__ == "__main__":
    names = sys.argv[1:] or list(SHOTS)
    with sync_playwright() as p:
        for name in names:
            browser, page = open_page(p)
            (probe if name == "probe" else SHOTS[name])(page)
            browser.close()
            if name != "probe":
                print(name, len(list((OUT / name).glob("*.jpg"))), "frames")
