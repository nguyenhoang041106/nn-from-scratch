# Decisions

The build ran without anyone approving a design, so each choice is recorded here with its reason.

## Core

| Decision | Reason | Rejected |
|---|---|---|
| A small automatic differentiation engine: each operation records its inputs and a function from output gradient to input gradients | New layers and attention are then built from checked parts, and there is one place where gradients are added up | Hand-written `backward` per layer: every new model needs new, unchecked wiring |
| Convolution, softmax, cross-entropy, batch norm and layer norm are single operations with their own derivation | They are the interesting derivations, and composing them from arithmetic would be slow or numerically weak | Composing everything from `add` and `mul` |
| NCHW image layout, weight shapes (filters, channels, h, w) | Same as PyTorch, so the comparison copies weights without guessing | Channels last |
| GELU in its tanh form | NumPy has no error function, and PyTorch offers exactly the same form | Writing an `erf` approximation |
| float32 for training, float64 for gradient checks | Speed for one, precision for the other | |
| Gradient checks reduce the output with random weights, tolerance 1e-7 | A plain sum hides errors (the sum of a softmax is constant). The worst case measured is about 1e-8 | Sum of outputs |
| A test reads the source for operation names and fails if one has no gradient case | "Every gradient is checked" stays true when an operation is added | A hand-kept list |
| Each case is also checked with a deliberately spoiled gradient | Shows the checker can fail | |

## Repository

| Decision | Reason |
|---|---|
| Built locally; `nguyenhoang041106/nn-from-scratch` did not exist or was not reachable | The GitHub request returned "not found / no access" |
| Package name `scratchnn` | `nn` collides with common names |
| Runtime dependency: NumPy only. PyTorch and pytest are optional extras | The brief |

## Data

| Decision | Reason |
|---|---|
| MNIST and Fashion-MNIST from the npm packages `mnist-data` and `fashion-mnist`, pinned by SHA-256 | The brief allows package registries only. Only named members of each archive are read |
| Fashion-MNIST uses our own train/test split (seed 2026) | The package does not mark the official split. The numbers are therefore not comparable with published ones |
| Two empty rows in the Fashion-MNIST package are dropped | They are not images |
| Data files are built locally and not committed | They are large and can be rebuilt with `tools/fetch_data.py` |

## Training and tests

| Decision | Reason |
|---|---|
| The reported accuracy is that of the last epoch | Choosing the best epoch by test accuracy would flatter the result |
| No separate validation set | Settings were not searched widely. The README says what this means |
| Addition keeps one pair in ten for testing, counting `a+b` and `b+a` as the same pair | Otherwise the swapped form of a test problem could be in the training data |
| Transformer answers are written units first | The model can then carry digit by digit |
| The spiral test trains for 150 epochs with a 96% threshold | At 60 epochs some seeds reached only 87%; at 150 the worst of five reached 97% |

## Comparison with PyTorch

| Decision | Reason |
|---|---|
| Optimiser update rules copy PyTorch's | So that two runs can be compared step by step |
| Three kinds of comparison: gradients, lock-step training, independent runs | Each answers a different question; one accuracy figure answers none of them well |
| Independent runs use different batch orders and each library's own initialisation, three seeds | To show the spread that comes from chance alone |
| Both limited to two CPU threads, no augmentation | Equal conditions on a two-core machine |

## Visualiser

| Decision | Reason | Rejected |
|---|---|---|
| Plain HTML, CSS and JavaScript with no build step | Opens from disk, nothing to install | A server running Python |
| The browser repeats the forward pass itself | Drawing a digit gives an answer at once | Exporting precomputed pictures only |
| Separate small models for viewing (5×5 first filters, no batch norm) | Larger filters are readable and the browser code stays small | Showing the best-scoring model |
| Weights stored as 16-bit integers with a scale | About half the size; on MNIST the exported model still scores 99.0% | 32-bit floats |
| The generated data files under `web/data` are committed | The page then works straight after cloning | Requiring an export step |

## Later changes

| Change | Reason |
|---|---|
| Convolution builds its patch matrix one filter position at a time, not by rearranging a sliding-window view | The convolutional model's training step fell from about 120 to 98 ms in a repeat measurement; gradients still match the numeric check and PyTorch |

## After the independent review

| Change | Reason |
|---|---|
| `backward` checks the shape of every gradient it receives | A wrong `transpose` gradient had passed through silently |
| Losses refuse targets whose shape differs from the predictions | Broadcasting made a model stop learning with no error |
| Dropout layers no longer all start from seed 0 | Stacked layers produced identical masks, and the three seeds of one comparison shared their noise |
| Lists and dicts of parameters are trained and saved | They were silently ignored |
| All training and comparison runs were repeated | So that the published figures come from the corrected code |
| In-place changes between forward and backward are still not detected | It needs version counters on every array; documented as a limit instead |
| Five more seeds for the convolutional network on MNIST | PyTorch led in all of the first three; over eight seeds the gap is 0.05 points and its cause is unknown |
| A test workflow for Linux and Windows | Windows and clean machines could not be checked from the build machine |
