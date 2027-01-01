# nn-from-scratch

A small neural network library written with NumPy only: automatic differentiation, convolution,
attention and a transformer, with every gradient checked numerically, a comparison with PyTorch and
a browser page that shows what the networks learn.

**[Try the visualiser](https://nguyenhoang041106.github.io/nn-from-scratch/)**, or open `web/index.html`
from a copy of the repository. It needs no server and no installation.

![The Pictures tab of the visualiser: a handwritten digit, and what a small convolutional network makes of it](docs/images/visualiser.png)

[How it works, in plain words, with interview questions](docs/how-it-works.md) ·
[Design decisions](docs/decisions.md) · [Gradient check report](docs/output/gradcheck.txt)

## Setup

```bash
pip install -e .                  # the library (NumPy only)
pip install -e ".[dev]"           # tests
pip install -e ".[compare]"       # PyTorch, for the comparison
pip install -e ".[browser]"       # Playwright, for the page tests (uses an installed Chrome)
python3 tools/fetch_data.py       # downloads MNIST and Fashion-MNIST from the npm registry
```

## A first network

```python
import numpy as np
from scratchnn import Tensor, data, nn, optim, train

x, y = data.spirals(150, rng=np.random.default_rng(1))
model = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
optimizer = optim.Adam(model.parameters(), lr=0.01)
train.fit(model, x, y, optimizer, epochs=150, batch_size=90, rng=np.random.default_rng(0))
print(train.evaluate(model, x, y))      # (loss, accuracy)
```

## What is in the library

- Reverse-mode automatic differentiation on NumPy arrays
- Linear, convolution, max and average pooling, batch norm, layer norm, dropout, embedding
- Softmax, cross-entropy, mean squared error, binary cross-entropy
- Multi-head attention with a causal mask, transformer block, small language model
- SGD, Adam, AdamW, gradient clipping, cosine learning-rate schedule
- Saving and loading weights

## Results

### Gradients

75 cases covering every operation and its argument forms, 2,613 gradient elements. The worst
error is 1.2e-08 against a limit of 1e-07, where the error of an element is the difference divided
by the larger of 1 and the gradient's size (so for gradients below 1 it is an absolute difference).
Each case also agrees with PyTorch.

```bash
python3 tools/gradcheck_report.py
```

### Accuracy against PyTorch

Same architecture and settings. Each library uses its own random start and batch order; mean, with
lowest and highest of three seeds.

| Model | Data | This library | PyTorch 2.16 |
|---|---|---|---|
| Fully connected | MNIST | 98.37 (98.32 to 98.44) | 98.40 (98.36 to 98.45) |
| Fully connected | Fashion-MNIST | 89.78 (89.60 to 89.95) | 89.60 (89.55 to 89.63) |
| Convolutional | MNIST | 99.24 (99.21 to 99.29) | 99.32 (99.28 to 99.37) |
| Convolutional | Fashion-MNIST | 91.92 (91.83 to 92.02) | 91.93 (91.69 to 92.07) |
| Transformer | sorting digits | 100.00 | 99.98 (99.95 to 100.00) |

PyTorch was ahead in all three of those runs of the convolutional network on MNIST, so five more
seeds were run. Over eight, this library averages 99.25% and PyTorch 99.30%: a gap of 0.05 points,
5 test images in 10,000, at the edge of what eight runs can tell from chance. Its cause is not
known. With the same start and batches the two finish at 99.28% and 99.27%.

With identical starting weights and batches, the losses of the two libraries differ by at most
0.00002 over the first ten steps. Later they drift apart through 32-bit rounding (up to 0.08 for
the image models and 0.43 at one point for the transformer) and end with accuracies within 0.1
percentage points of each other.

### Longer runs

Trained once. The convolutional models see each training picture shifted by up to two pixels at
random.

| Model | Data | Epochs | Test accuracy |
|---|---|---|---|
| Convolutional | MNIST | 8 | 99.44% |
| Convolutional | Fashion-MNIST | 10 | 92.72% |
| Fully connected | MNIST | 8 | 98.42% |
| Fully connected | Fashion-MNIST | 8 | 89.88% |

The transformer solves addition of three-digit numbers, reversing and sorting eight digits, each
with 100% exact answers on 2,000 test problems.

### Speed

Milliseconds per training step, two CPU threads, no GPU.

| Model | This library | PyTorch | Times slower |
|---|---|---|---|
| Fully connected | 3.1 | 2.0 | 1.6 |
| Convolutional | 91.0 | 17.4 | 5.2 |
| Transformer | 13.8 | 6.0 | 2.3 |

These vary between runs: an earlier measurement of the fully connected model gave 2.0 times.

## Data

- MNIST handwritten digits, by Yann LeCun, Corinna Cortes and Christopher J. C. Burges.
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), by Zalando Research (MIT licence).

The visualiser includes a small number of pictures and picture patches from both.

## Reading the figures with care

- Fashion-MNIST uses our own train and test split, because the package used does not mark the
  official one. Do not compare those figures with published ones.
- There is no separate validation set. The reported figure is the last epoch, not the best.
- Three seeds are few. Do not read a ranking into differences of a tenth of a percent.
- Sorting has only 24,310 possible answers and training shows about 87% of them: 99% of test
  problems have an answer the model has already seen, reached from a new ordering.

## Reproducing

```bash
python3 experiments/train_mlp.py                       # and --data fashion
python3 experiments/train_cnn.py                       # and --data fashion --epochs 10
python3 experiments/train_attention.py
python3 experiments/train_viewer.py
python3 compare/compare.py lockstep
python3 compare/compare.py independent --seeds 3       # about 45 minutes on two cores
python3 compare/compare.py independent --only cnn-mnist --first-seed 3 --seeds 5   # the extra five
python3 compare/compare.py speed
python3 tools/export_web.py                            # rebuilds web/data
python3 -m pytest
```

The tests compare every gradient with a numerical slope, and the convolution and pooling code with
plain loops. The published accuracies come from the runs stored in `results/`; the tests do not
repeat the training.

Tests that need PyTorch, Playwright, Chrome, Node or the data are skipped when these are missing.
The oldest versions tried are Python 3.10 with NumPy 1.24. The tests also run on GitHub: on Linux
with PyTorch, and on Windows without it (`.github/workflows/tests.yml`).
