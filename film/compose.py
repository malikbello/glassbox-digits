"""Compose the Glassbox Digits demo film from the captured plates.

1080 x 1350 (4:5, LinkedIn feed), 30 fps. The real app footage floats in a browser
window on the emerald ground; a scripted camera crops it; one statement per beat.
Music: "Soft Piano" by leberch, Pixabay Content Licence.

Run after film/capture.py:  python film/compose.py   -> film/out/glassbox-digits-demo.mp4
         python film/compose.py stills                -> film/out/still-*.png (style frames)
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
PLATES, OUT = HERE / "plates", HERE / "out"
FONTS = Path(r"C:/Users/Dell/Downloads/MSIP_Launch_Film/assets/fonts")
MUSIC = Path(r"C:/Users/Dell/Downloads/MSIP_Launch_Film/assets/music/leberch_soft_piano.mp3")
W, H, FPS = 1080, 1350, 30
BG0, BG1 = (10, 46, 30), (3, 17, 11)
INK, MUTE, EM, LEM = (232, 246, 238), (138, 172, 155), (16, 185, 129), (216, 247, 74)

# ------------------------------------------------------------------ type
def fraunces(size, italic=False, wght=500):
    f = ImageFont.truetype(str(FONTS / ("Fraunces-Italic.ttf" if italic else "Fraunces.ttf")), size)
    f.set_variation_by_axes([min(144, size), wght, 0, 1 if italic else 0])
    return f


def inter(size, bold=False):
    base = Path(r"C:/Users/Dell/Downloads/Malik/content/maths-for-ai-series/manuscript/build/fonts")
    return ImageFont.truetype(str(base / ("Inter-600.ttf" if bold else "Inter-400.ttf")), size)


def mono(size):
    return ImageFont.truetype(r"C:/Users/Dell/AppData/Local/Microsoft/Windows/Fonts/JetBrainsMono-Variable.ttf", size)


def rich(draw, text, y, size, width=940, color=INK, accent=LEM, alpha=1.0, lead=1.12, wght=500):
    """Centred, wrapped text; words wrapped in *stars* are set in lemon italic."""
    reg, ita = fraunces(size, wght=wght), fraunces(size, True, wght=wght - 100)
    words, on = [], False
    for chunk in text.split(" "):
        start = chunk.startswith("*")
        m = re.match(r"^\*?(.+?)(\*?)([.,;:!?]*)$", chunk)
        word, close, tail = m.group(1), m.group(2), m.group(3)
        it = on or start
        words.append((word, it, tail))
        on = it and not close
    lines, cur, cw = [], [], 0
    space = reg.getlength(" ")
    for w, it, tail in words:
        lw = (ita if it else reg).getlength(w) + reg.getlength(tail)
        if cur and cw + space + lw > width:
            lines.append((cur, cw)); cur, cw = [], 0
        cw += (space if cur else 0) + lw; cur.append((w, it, tail, lw))
    if cur:
        lines.append((cur, cw))
    a = int(255 * alpha)
    for i, (ws, lw) in enumerate(lines):
        x = (W - lw) / 2
        for w, it, tail, wl in ws:
            yy = y + i * size * lead
            draw.text((x, yy), w, font=ita if it else reg, fill=(*(accent if it else color), a))
            if tail:
                draw.text((x + (ita if it else reg).getlength(w), yy), tail, font=reg, fill=(*color, a))
            x += wl + space
    return y + len(lines) * size * lead


# ------------------------------------------------------------------ ground, grain, window
def ground():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W * 0.9)) ** 2 + ((yy - H * 0.05) / (H * 0.85)) ** 2).clip(0, 1)
    img = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        img[..., c] = BG0[c] + (BG1[c] - BG0[c]) * d ** 0.9
    rng = np.random.default_rng(3)
    img += rng.normal(0, 3.2, (H, W, 1))
    return Image.fromarray(img.clip(0, 255).astype(np.uint8)).convert("RGBA")


GROUND = None


@lru_cache(maxsize=8)
def plate(shot, i):
    files = sorted((PLATES / shot).glob("*.jpg"))
    return Image.open(files[min(i, len(files) - 1)]).convert("RGB")


def nframes(shot):
    return len(list((PLATES / shot).glob("*.jpg")))


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t) if t < 1 else 1.0


def smooth(t):  # ease in-out cubic
    t = max(0.0, min(1.0, t))
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def cam(keys, t):
    """keys: [(time, (x, y, w, h) in CSS px)], eased between neighbours."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, r0), (t1, r1) in zip(keys, keys[1:]):
        if t <= t1:
            return lerp(r0, r1, smooth((t - t0) / (t1 - t0)))
    return keys[-1][1]


BAR = 46


def window(base, shot, idx, rect, rise=1.0, area=(300, 1235)):
    """Draw the browser window with a crop of the plate inside it."""
    x, y, w, h = rect
    maxw, maxh = 1000, area[1] - area[0] - BAR
    ww = maxw; hh = ww * h / w
    if hh > maxh:
        hh = maxh; ww = hh * w / h
    ww, hh = int(round(ww)), int(round(hh))
    cx = W // 2
    top = int((area[0] + area[1]) / 2 - (hh + BAR) / 2 + (1 - rise) * 90)
    left = cx - ww // 2
    a = rise
    # shadow
    sh = Image.new("L", (W // 4, H // 4), 0)
    ImageDraw.Draw(sh).rounded_rectangle([left // 4, (top + 30) // 4, (left + ww) // 4, (top + hh + BAR + 40) // 4], 8, fill=int(170 * a))
    sh = sh.filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BILINEAR)
    base.paste(Image.new("RGBA", (W, H), (0, 6, 3, 255)), (0, 0), sh)
    # body
    win = Image.new("RGBA", (ww, hh + BAR), (6, 26, 17, 255))
    d = ImageDraw.Draw(win)
    for k, col in enumerate([(39, 84, 62), (39, 84, 62), (39, 84, 62)]):
        d.ellipse([18 + k * 22, BAR // 2 - 6, 30 + k * 22, BAR // 2 + 6], fill=col)
    url = "glassbox-digits.pages.dev"
    f = inter(17)
    pw = f.getlength(url) + 60
    d.rounded_rectangle([ww / 2 - pw / 2, 9, ww / 2 + pw / 2, BAR - 9], 14, fill=(3, 17, 11))
    d.text((ww / 2, BAR / 2), url, font=f, fill=MUTE, anchor="mm")
    src = plate(shot, idx)
    crop = src.resize((ww, hh), Image.BICUBIC, box=(x * 2, y * 2, (x + w) * 2, (y + h) * 2), reducing_gap=2.0)
    win.paste(crop, (0, BAR))
    d.line([0, BAR - 1, ww, BAR - 1], fill=(18, 56, 38), width=1)
    mask = Image.new("L", win.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, ww - 1, hh + BAR - 1], 22, fill=int(255 * a))
    base.paste(win, (left, top), mask)
    edge = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([left, top, left + ww - 1, top + hh + BAR - 1], 22, outline=(16, 185, 129, int(80 * a)), width=2)
    base.alpha_composite(edge)
    return top


# ------------------------------------------------------------------ script
# Each beat: start, end, shot, plate offset (s), camera keys (local time), statement
VIEW = (0, 0, 1600, 1000)
BEATS = [
    dict(t0=3.2, t1=16.4, shot="draw", camera=[(0, (80, 85, 1110, 640)), (7.0, (80, 85, 1110, 640)), (8.4, (420, 90, 760, 610))],
         lines=[(0.4, 6.4, "Draw a digit and every neuron *answers* while you write."),
                (6.8, 13.2, "Each line is a real weight times a real *activation*, drawn for your stroke.")]),
    dict(t0=16.4, t1=24.6, shot="torn", camera=[(0, (85, 95, 345, 420)), (3.4, (85, 95, 345, 420)), (5.0, (1195, 95, 320, 520))],
         lines=[(0.3, 8.2, "When it is unsure, it says so, and shows which pixels pull *each way*.")]),
    dict(t0=24.6, t1=35.6, shot="learn", camera=[(0, (85, 0, 1440, 780)), (1.6, (85, 0, 1440, 780)), (3.6, (85, 360, 720, 420))],
         lines=[(0.3, 11.0, "Or train it from random noise and watch 64 neurons learn to *see*.")]),
    dict(t0=35.6, t1=43.4, shot="replay", camera=[(0, VIEW)],
         lines=[(0.3, 7.8, "52,650 parameters. 98.4% on 10,000 test digits. *No* ML libraries.")]),
]
TOTAL = 48.0


def statement(base, beat, lt, top=300):
    d = ImageDraw.Draw(base)
    y0 = max(120, top - 205)
    for a, b, text in beat["lines"]:
        if a - 0.05 <= lt <= b:
            fi = ease((lt - a) / 0.45); fo = 1 - ease((lt - (b - 0.35)) / 0.35)
            al = min(fi, fo)
            rich(d, text, y0 + (1 - fi) * 14, 52, width=900, alpha=al)


def chrome(base, alpha=1.0):
    d = ImageDraw.Draw(base)
    f = mono(19)
    a = int(255 * alpha * 0.9)
    d.text((60, 52), "GLASSBOX DIGITS", font=f, fill=(*EM, a))
    d.text((W - 60, 52), "BACK TO BASICS", font=f, fill=(*MUTE, a), anchor="ra")
    d.text((60, H - 70), "Malik Pelumi Bello", font=inter(20), fill=(*MUTE, a))
    d.text((W - 60, H - 70), "From scratch · no ML libraries", font=inter(20), fill=(*MUTE, a), anchor="ra")


def title(base, t):
    d = ImageDraw.Draw(base)
    a = min(ease(t / 0.8), 1 - ease((t - 2.75) / 0.45))
    y = rich(d, "Back to *basics*.", 470 + (1 - ease(t / 0.8)) * 16, 112, alpha=a, wght=500)
    f = inter(34)
    for i, line in enumerate(["Rebuilding a neural network from scratch,", "to see how it works at the fundamental level."]):
        d.text((W / 2, y + 40 + i * 48), line, font=f, fill=(*MUTE, int(255 * a * ease((t - 0.5) / 0.8))), anchor="ma")


def endcard(base, t):
    d = ImageDraw.Draw(base)
    a = ease(t / 0.7)
    y = rich(d, "Glassbox *digits*", 450 + (1 - a) * 16, 104, alpha=a)
    f, fm = inter(32), mono(27)
    d.text((W / 2, y + 50), "Draw a digit and watch it think.", font=f, fill=(*INK, int(235 * a)), anchor="ma")
    rows = [("Try it", "glassbox-digits.pages.dev"), ("Code", "github.com/malikbello/glassbox-digits")]
    for i, (k, v) in enumerate(rows):
        yy = y + 160 + i * 62
        d.text((W / 2, yy), v, font=fm, fill=(*LEM, int(255 * a * ease((t - 0.4 - i * 0.2) / 0.6))), anchor="ma")
    d.text((W / 2, H - 230), "Malik Pelumi Bello", font=fraunces(40, wght=500), fill=(*INK, int(255 * a)), anchor="ma")


def frame(n):
    t = n / FPS
    base = GROUND.copy()
    if t < 3.2:
        title(base, t)
        chrome(base, ease(t / 0.8))
        return base
    for b in BEATS:
        if b["t0"] <= t < b["t1"] or (b is BEATS[-1] and b["t0"] <= t < b["t1"] + 0.6):
            lt = t - b["t0"]
            idx = min(int(lt * FPS), nframes(b["shot"]) - 1)
            rise = ease(lt / 0.6) if b is BEATS[0] else 1.0
            if b is BEATS[-1]:
                rise = 1 - ease((lt - (b["t1"] - b["t0"])) / 0.6)
            top = window(base, b["shot"], idx, cam(b["camera"], lt), rise=rise)
            statement(base, b, lt, top)
            chrome(base)
            return base
    endcard(base, t - (BEATS[-1]["t1"] + 0.6))
    chrome(base)
    return base


def main():
    global GROUND
    GROUND = ground()
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:] == ["stills"]:
        for s in [1.5, 6.0, 13.0, 18.5, 22.5, 26.0, 33.0, 39.0, 46.0]:
            frame(int(s * FPS)).convert("RGB").save(OUT / f"still-{s:04.1f}.png")
        print("stills written")
        return
    n = int(TOTAL * FPS)
    out = OUT / "glassbox-digits-demo.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-ss", "4", "-i", str(MUSIC),
           "-filter_complex", f"[1:a]atrim=0:{TOTAL},asetpts=N/SR/TB,afade=t=in:st=0:d=1.2,afade=t=out:st={TOTAL - 3}:d=3,loudnorm=I=-18:TP=-2[a]",
           "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        ff.stdin.write(frame(i).convert("RGB").tobytes())
        if i % 150 == 0:
            print(f"{i / FPS:5.1f}s", flush=True)
    ff.stdin.close(); ff.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
