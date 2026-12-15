"""Compose the Glassbox Digits demo film from the captured plates.

A plain screen demo: the real app at 1920 x 1200 (16:10), 30 fps, no titles or captions.
Cuts: "digits" (drawing, an ambiguous digit, live training, the replay), "sketches" (one take of
unseen Quick, Draw! drawings named live) and "both" (digits first, then sketches; the default).
The sequence plays through twice.
Music: "Soft Piano" by leberch, Pixabay Content Licence.

Run after film/capture.py:  python film/compose.py [digits|sketches|both]   -> film/out/glassbox-<cut>-demo.mp4
         python film/compose.py stills                -> film/out/still-*.png
"""
from __future__ import annotations

import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PLATES, OUT = HERE / "plates", HERE / "out"
MUSIC = Path(r"C:/Users/Dell/Downloads/MSIP_Launch_Film/assets/music/leberch_soft_piano.mp3")
W, H, FPS = 1920, 1200, 30
LOOPS, XF = 2, 0.4  # passes through the sequence, crossfade seconds
FULL = (0, 0, 1600, 1000)  # CSS px of the captured viewport (plates are 2x)

# shot, camera keys [(local seconds, (x, y, w, h) in CSS px, 16:10)]
DIGITS = [
    ("draw", [(0, FULL), (4.0, FULL), (9.0, (40, 30, 1504, 940))]),
    ("torn", [(0, (40, 30, 1504, 940)), (6.0, (56, 30, 1504, 940))]),
    ("learn", [(0, FULL), (4.0, FULL), (8.0, (60, 300, 1120, 700))]),
    ("replay", [(0, FULL)]),
]
SKETCHES = [("sketches", [(0, FULL)])]
CUTS = {"digits": DIGITS, "sketches": SKETCHES, "both": DIGITS + SKETCHES}
CUT = next((a for a in sys.argv[1:] if a in CUTS), "both")
SHOTS = CUTS[CUT]


@lru_cache(maxsize=8)
def plate(shot, i):
    files = sorted((PLATES / shot).glob("*.jpg"))
    return Image.open(files[min(i, len(files) - 1)]).convert("RGB")


@lru_cache(maxsize=None)
def nframes(shot):
    return len(list((PLATES / shot).glob("*.jpg")))


def smooth(t):
    t = max(0.0, min(1.0, t))
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def cam(keys, t):
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, r0), (t1, r1) in zip(keys, keys[1:]):
        if t <= t1:
            k = smooth((t - t0) / (t1 - t0))
            return tuple(a + (b - a) * k for a, b in zip(r0, r1))
    return keys[-1][1]


def view(shot, keys, lt):
    x, y, w, h = cam(keys, lt)
    src = plate(shot, min(int(lt * FPS), nframes(shot) - 1))
    return src.resize((W, H), Image.BICUBIC, box=(x * 2, y * 2, (x + w) * 2, (y + h) * 2), reducing_gap=2.0)


# timeline: each shot overlaps the next by XF seconds
TIMELINE, t = [], 0.0
for _ in range(LOOPS):
    for shot, keys in SHOTS:
        dur = nframes(shot) / FPS
        TIMELINE.append((t, dur, shot, keys))
        t += dur - XF
TOTAL = t + XF


def frame(n):
    t = n / FPS
    live = [(s, d, sh, k) for s, d, sh, k in TIMELINE if s <= t < s + d]
    img = view(live[0][2], live[0][3], t - live[0][0])
    if len(live) > 1:
        s, _, sh, k = live[1]
        img = Image.blend(img, view(sh, k, t - s), smooth((t - s) / XF))
    fade = min(1.0, t / 0.6, (TOTAL - t) / 0.8)
    if fade < 1:
        img = Image.blend(Image.new("RGB", (W, H), (3, 17, 11)), img, max(0.0, fade))
    return img


def main():
    OUT.mkdir(exist_ok=True)
    if "stills" in sys.argv[1:]:
        for s in [3, 12, 24, 36]:
            frame(int(s * FPS)).save(OUT / f"still-{s:02d}.png")
        print("stills written, total", round(TOTAL, 1), "s")
        return
    n = int(TOTAL * FPS)
    out = OUT / f"glassbox-{CUT}-demo.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-ss", "4", "-i", str(MUSIC),
           "-filter_complex", f"[1:a]atrim=0:{TOTAL:.2f},asetpts=N/SR/TB,afade=t=in:st=0:d=1.2,afade=t=out:st={TOTAL - 3:.2f}:d=3,loudnorm=I=-18:TP=-2[a]",
           "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        ff.stdin.write(frame(i).tobytes())
        if i % 300 == 0:
            print(f"{i / FPS:5.1f}s / {TOTAL:.1f}s", flush=True)
    ff.stdin.close(); ff.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
