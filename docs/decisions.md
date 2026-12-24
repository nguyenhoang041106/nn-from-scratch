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
