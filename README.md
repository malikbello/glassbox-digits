# Glassbox

Draw a digit or a sketch and watch a neural network built from scratch think, explain itself and learn, live in your browser.

**Live: https://glassbox-digits.pages.dev**

| Digits | Sketches |
|---|---|
| ![A 3 is drawn and every neuron of the digit network responds; it answers 3 at over 99.9%](docs/digits.gif) | ![A pen draws a cat, a bicycle, a house and more; the sketch network names each one live while its filter maps light up](docs/sketches.gif) |
| [Full demo video (81 s)](docs/demo-digits.mp4): drawing, an ambiguous digit, live training, the training replay | [Full demo video (107 s)](docs/demo-sketches.mp4): twelve drawings the network never saw, named live |

Two networks, written from scratch: NumPy for training, plain JavaScript for everything in the page. No ML libraries. The whole thing ships as one 4.8 MB HTML file that works offline.

| Network | What it reads | Architecture | Parameters | Held-out result |
|---|---|---|---|---|
| Digits | Handwritten 0 to 9 (MNIST) | 784 → 64 → 32 → 10, fully connected | 52,650 | **98.45%** on 10,000 test digits |
| Sketches | 50 kinds of doodle (Quick, Draw!) | conv 16 → conv 32 → 128 → 50 | 212,082 | **89.0%** on 50,000 test drawings, **95.4%** top three |

The page re-checks accuracy in your browser on load. Press **S** or use the switch in the header to move between the two networks.

## What it does

| Feature | How |
|---|---|
| Live prediction as you draw | Digits: MNIST-style preprocessing (fit to 20 × 20, centre of mass to the middle). Sketches: your strokes are redrawn the way Quick, Draw! made its bitmaps, fitted against the published data to a mean squared error of 0.0006 |
| Network diagram | Digits: every line is a real weight × activation. Sketches: all 16 and 32 filter maps for your drawing, the 128 dense neurons and the top 10 of 50 answers |
| Pixel evidence | Gradient × input of the winning score, back through every layer (including convolutions and max pooling), or of the top-two difference when the network is torn |
| Honest uncertainty | Temperature-scaled softmax (digits ECE 0.28%, sketches 1.62%), a plain-English sentence, and an energy-score warning for drawings unlike the training data |
| Replay training | 19 int8 snapshots of every layer of the digit network, from random start to epoch 30 |
| Train live | A Web Worker trains a fresh digit network on 10,000 embedded digits at about 5,000 digits a second |
| The 50 things it knows | A gallery of every sketch category with a test drawing each; the current answer and runner-up light up |
| Mistakes | Every misread test digit or sketch, one click away |

## Run it

```bash
pip install -r requirements.txt
# MNIST from https://storage.googleapis.com/cvdf-datasets/mnist/ into data/raw/ (checksums verified on load)
python tools/train.py           # optional: about 6 minutes, rewrites model/model.json
python tools/quickdraw.py       # optional: the first 11,500 drawings of each of 50 categories (about 450 MB)
python tools/train_sketch.py    # optional: about 80 minutes on a laptop CPU, rewrites model/sketch.json
python tools/build.py           # writes dist/index.html
node test/nn.test.cjs && node test/cnn.test.cjs
python tools/serve.py           # local preview with the production security headers
```

Both trained models are committed, so a build needs only MNIST. `dist/_headers` carries a hash-based Content Security Policy for Cloudflare Pages; CI checks that the committed `dist/` matches the sources.

## Tests

`test/nn.test.cjs` (digits) and `test/cnn.test.cjs` (sketches) check that:

- the JavaScript forward passes match NumPy to 1e-4 on 200 held-out inputs each
- the evidence maps equal a finite-difference gradient, skipping pixels where a ReLU or max-pool kink falls inside the step
- the stroke renderer reproduces the official Quick, Draw! bitmaps and ignores where and how big you draw
- the drawing pipeline reads MNIST digits blown up to pad size exactly as the raw digits
- int8 weights stay within half a quantisation step, and the in-browser trainer learns

## Data

- MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, CC BY-SA 3.0. The page embeds 10,000 test and 10,000 training digits at 16 grey levels.
- The Quick, Draw! dataset by Google Creative Lab, CC BY 4.0. Per category: 10,000 drawings for training, 500 for validation, 1,000 for testing; the page embeds 20 test drawings per category. The demo film uses drawings from much further into each file, which the network never saw.

## Limits

- MNIST handwriting differs from mouse and finger drawing, so your own digits get more mistakes than the test set.
- The sketch network only knows its 50 categories. Anything else still gets one of the 50 names, which is what the unfamiliar-drawing warning is for. Its weakest categories are bird (68%) and moon (70%, often read as a banana).

## Licence

Code: MIT. Data: as above.

Malik Pelumi Bello
