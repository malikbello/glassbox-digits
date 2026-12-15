# Glassbox Digits

Draw a digit and watch a neural network think, explain itself and learn, live in your browser.

**Live: https://glassbox-digits.pages.dev**

A 784 → 64 → 32 → 10 network (52,650 parameters) written from scratch: NumPy for the recorded training run, plain JavaScript for everything in the page. No ML libraries. The whole thing ships as one 4.3 MB HTML file that works offline.

**98.45% on the 10,000 MNIST test digits.** The page re-checks this in your browser on load.

## What it does

| Feature | How |
|---|---|
| Live prediction as you draw | MNIST-style preprocessing: crop, fit to a 20 × 20 box, centre of mass to the middle of 28 × 28, 8 × 8 supersampling |
| Network diagram | Every connection drawn is a real contribution (weight × activation) for your digit; lemon raises a neuron, violet lowers it |
| Pixel evidence | Gradient × input of the winning score, or of the top-two difference when the network is torn |
| Honest uncertainty | Calibrated softmax (test ECE 0.28%), a plain-English sentence, and an energy-score check for drawings unlike MNIST |
| Replay training | 19 int8 snapshots of **every** layer, from random start to epoch 30 |
| Train live | A Web Worker trains a fresh network on 10,000 embedded digits at about 5,000 digits a second; scrub back through it |
| Weight views | All 64 first-layer weight images, both weight matrices, and any single weight's path through training |
| Mistakes | Every misread test digit, one click away |

## Run it

```bash
pip install -r requirements.txt
# MNIST from https://storage.googleapis.com/cvdf-datasets/mnist/ into data/raw/ (checksums verified on load)
python tools/train.py     # optional: about 6 minutes on a laptop CPU, rewrites model/model.json
python tools/build.py     # writes dist/index.html
node test/nn.test.cjs     # parity and behaviour checks
python tools/serve.py     # local preview with the production security headers
```

Open `dist/index.html` in any browser. `dist/_headers` carries a hash-based Content Security Policy for Cloudflare Pages; CI checks that the committed `dist/` matches the sources.

## Licence

Code: MIT. MNIST data: CC BY-SA 3.0 (see below).

## Tests

`test/nn.test.cjs` checks that:

- the JavaScript forward pass matches NumPy to 1e-4 on 200 test digits
- the evidence maps equal a finite-difference gradient
- int8 snapshots stay within half a quantisation step
- the drawing pipeline reads MNIST digits blown up to pad size exactly as the raw digits
- the in-browser trainer learns

## Data

MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, CC BY-SA 3.0. The page embeds 10,000 test and 10,000 training digits at 16 grey levels.

## Limits

- MNIST handwriting differs from mouse and finger drawing, so your own digits get more mistakes than the test set.
- A fully connected network learns pixel patterns, not shapes. That is what makes it inspectable, and also why it can be fooled.

Malik Pelumi Bello
