# How it works

This is the long explanation of the library, in plain words, followed by questions an interviewer
might ask about it.

## The parts

| File | What is in it |
|---|---|
| `scratchnn/tensor.py` | Arrays that remember how they were made, and backpropagation |
| `scratchnn/functional.py` | Softmax, losses, convolution, pooling, normalisation, dropout |
| `scratchnn/nn.py` | Layers: linear, convolution, attention, the transformer block |
| `scratchnn/optim.py` | SGD, Adam, AdamW, gradient clipping, learning-rate schedule |
| `scratchnn/gradcheck.py` | Compares every gradient with a numerical estimate |
| `scratchnn/tasks.py` | Generated arithmetic and sorting problems for the transformer |

## 1. Recording the calculation

A `Tensor` is a NumPy array plus a note of where it came from. When two tensors are multiplied,
the result remembers both of them and keeps a small function. That function answers one question:
"if the loss changes this much for each element of the result, how much does it change for each
element of the inputs?" In the literature it is called a vector-Jacobian product.

`loss.backward()` sorts the recorded tensors so that each one comes after everything it was made
from, then walks the list backwards. At each step it calls that tensor's function and adds the
answers to the inputs. Adding matters: if a value is used twice, both uses affect the loss, so its
gradient is the sum.

The sort is done with an explicit stack, not recursion, so a very long chain of operations does
not hit Python's recursion limit.

### Broadcasting

NumPy lets you add a shape `(3, 4)` array to a shape `(4,)` array by repeating the smaller one.
Going backwards, the repeated element received gradient from three places, so the three must be
summed. `unbroadcast` does that, and it is needed by almost every binary operation.

## 2. Checking the gradients

A wrong gradient rarely crashes. The network often still learns, only worse, which is why each
gradient is checked against a slow method that cannot share the same mistake.

For one element `x`, nudge it up and down by a tiny `h` and see how the output moves:

    (f(x + h) - f(x - h)) / 2h

This uses only the forward calculation. If it agrees with what `backward` produced, the derivation
is right. Some details decide whether the check means anything:

- **64-bit floats.** With 32-bit floats the rounding error is larger than the difference being
  measured.
- **Random weights on the output.** An operation returns many numbers, and they are combined into
  one using fixed random weights. A plain sum can hide errors: the outputs of a softmax always sum
  to 1, so the gradient of their sum is zero whatever the code does.
- **No kinks.** ReLU at exactly 0, or a maximum with two equal values, has no single slope. The
  test inputs keep away from these points.
- **The check must be able to fail.** Each case is run again with one gradient made 0.1% too big,
  and the test requires a failure.
- **No operation left out.** A test reads the source code for the names of all operations and
  fails if one has no case. A name is not enough, though: one operation can take different paths
  (a negative axis, a kept dimension), and each path needs its own case. An independent review
  found a wrong gradient for `transpose` with negative axes that the first set of cases missed.
  `backward` now also refuses a gradient whose shape differs from its input's.

The result is 75 cases and 2,613 gradient elements, with a worst error of 1.2e-08 against a limit
of 1e-07. The error of an element is the difference divided by the larger of 1 and the gradient's
size, so for small gradients it is an absolute difference. A very small gradient that was wrong
could pass. The table is in `docs/output/gradcheck.txt`. Whole networks (a
convolutional one and a transformer) are also checked parameter by parameter, and the same cases
are compared with PyTorch's gradients.

## 3. Softmax and cross-entropy

Softmax turns scores into probabilities: exponentiate, then divide by the total. Exponentials
overflow quickly, so the largest score is subtracted first, which changes nothing mathematically.

Cross-entropy is minus the logarithm of the probability given to the right answer. Doing the two
together gives a very simple gradient:

    d loss / d scores = probabilities - target

where `target` is 1 for the right class and 0 elsewhere. If the network gave the right class 0.9,
its score gets a small push up. If it gave 0.01, the push is nearly as large as it can be.

## 4. Convolution

A filter is a small grid of weights that slides over the image. At each position, the output is the
sum of weight times pixel.

Python loops over every position would be far too slow. Instead, every patch the filter will look
at is laid out as one column of a matrix (often called *im2col*). The whole convolution is then a
matrix multiplication, which NumPy runs in compiled code. The matrix is filled by looping over the
positions inside the filter: for each one, a shifted copy of the image gives that row.

Backwards there are two answers:

- **For the weights:** the same big matrix, transposed, times the incoming gradient.
- **For the image:** each output pixel passes gradient back to every pixel in its patch. Patches
  overlap, so the contributions are added. The code loops over the positions inside the filter
  (25 for a 5×5 filter), not over the thousands of positions in the image.

Strictly this is cross-correlation, because the filter is not flipped. Deep learning libraries all
call it convolution, and since the weights are learned the flip would make no difference.

## 5. Pooling

Max pooling keeps the largest value in each small window. Only that value affected the output, so
it receives the whole gradient and the others receive none. With two equal values, the first one
gets it. Average pooling shares the gradient equally.

## 6. Batch norm and layer norm

Both subtract a mean, divide by a standard deviation, then apply a learned scale and shift. They
differ in what the mean is taken over.

- **Batch norm:** per feature, over the examples in the batch (for images, per channel, over
  every example and every pixel). It keeps a running average for use
  after training, because a single picture has no batch to average over. It therefore behaves
  differently in training and evaluation.
- **Layer norm:** per example, over its features. It behaves the same in both, which suits
  sequences.

The easy mistake in the backward pass is to treat the mean and variance as constants. They depend
on the input, so they add two more terms to its gradient.

## 7. Attention

Each position in a sequence produces three vectors: a **query** (what am I looking for), a **key**
(what do I offer) and a **value** (what I pass on). The score between two positions is the dot
product of a query and a key, divided by the square root of the vector length. Softmax turns the
scores of one position into weights that sum to 1, and its output is the weighted average of the
values.

- **Why divide:** dot products of long vectors are large, which pushes softmax towards picking one
  position only, where its gradient is nearly zero.
- **Causal mask:** a position that is predicting the next symbol must not see it, so scores for
  later positions are set to a very large negative number before softmax.
- **Several heads:** the vectors are split into pieces, each with its own weights, so different
  kinds of relation can be tracked at once.

A transformer block is attention followed by a small two-layer network applied to each position.
Each of the two adds its result to what came in (a residual connection), which gives gradients a
short path back through many layers. Layer norm is applied before each.

### The problems it solves

- **Addition** of two three-digit numbers, such as `478+256=4370`. The answer is written units
  first, so the model can carry from one digit to the next as you would on paper. One pair in ten
  is held out, in either order, and used only for testing.
- **Reverse** and **sort** eight digits. Test inputs are freshly generated.

All three reach 100% exact answers on 2,000 test problems. Read that with care: the problems are
small and regular. For sorting there are only 24,310 different answers. Training shows about 87% of them, and 99% of
test problems have an answer already seen, so the test mostly measures new orderings leading to
familiar answers.

## 8. Optimisers

The gradient says which way is uphill. An optimiser decides how far to step the other way.

- **SGD with momentum** keeps a running velocity, so steady directions add up and jitter cancels.
- **Adam** keeps a running average of the gradient and of its square, and divides one by the root
  of the other. Each weight then gets its own step size. Both averages start at zero, so early
  values are divided by a correction factor.
- **AdamW** applies weight decay directly to the weights. Adding it to the gradient instead, as
  plain Adam does, lets the division shrink it unevenly.

The learning rate rises linearly for a short warm-up, then falls along a cosine curve.

## 9. Comparing with PyTorch

Three comparisons answer three different questions. The figures are in the README.

- **Same gradients?** Each operation is given to both, and the results must agree.
- **Same training?** Both start from identical weights and see identical batches. Their losses
  should match closely at first and drift only through rounding in 32-bit arithmetic.
- **Same quality?** Each initialises and trains on its own, with several random seeds, to see
  whether the accuracies overlap.

Speed is reported separately. PyTorch is faster, most of all on convolution.

## 10. The visualiser

`web/index.html` is plain JavaScript that repeats the forward pass in the browser, using weights
exported from the Python models and rounded to 16 bits. A test runs both and compares the outputs.
It works opened straight from disk.

Some cautions about what the pictures show:

- **Where it looks** blanks one patch at a time and measures the change. It shows sensitivity to
  that change, not a full account of the decision.
- **The picture the network is surest about** is made by changing pixels to raise one score. It
  shows what the network rewards, which often does not look like a digit.
- **Attention weights** show where information was taken from, not why the answer came out.

## Interview questions

**What is backpropagation?**
The chain rule, applied from the output backwards, reusing each intermediate result. One backward
pass gives the gradient for every parameter, at a cost of the same order as the forward pass.

**Why reverse mode and not forward mode?**
There is one output (the loss) and many inputs (the weights). Reverse mode needs one pass per
output; forward mode needs one per input.

**How do you know your gradients are right?**
Central differences in 64-bit precision with random output weights, for every operation, plus a
test that shows the check catches a 0.1% error, plus agreement with PyTorch.

**Why central differences rather than `(f(x+h) - f(x)) / h`?**
The error of the central form shrinks with the square of `h`, the one-sided form only in
proportion to `h`.

**Why not make `h` very small?**
Subtracting two nearly equal numbers loses digits. There is a best size in the middle; 1e-6 works
well with 64-bit floats here.

**What happens when a variable is used twice?**
Its gradients are added. Forgetting this is a common bug, and there are tests for it.

**Why does ReLU help compared with sigmoid?**
The sigmoid's slope is at most 0.25 and nearly zero far from the centre, so gradients shrink
through many layers. ReLU passes them unchanged where the input is positive.

**Why does initialisation matter?**
Weights that are too large make activations blow up or saturate, and too small make them vanish.
Here the weights of linear and convolution layers are drawn from a range that narrows as the
number of inputs grows. Embeddings use a fixed spread of 0.1.

**Why does convolution need fewer weights than a fully connected layer?**
One filter is reused at every position. It assumes that a shape is worth detecting wherever it
appears.

**What is the difference between batch norm and layer norm?**
The axis of the average, and therefore whether training and evaluation differ. See section 6.

**What does dropout do, and why scale by 1/(1-p)?**
It zeroes random values during training so the network cannot depend on any one of them. Scaling
keeps the expected total the same, so nothing changes at evaluation time.

**Why divide by the square root of the dimension in attention?**
To keep the scores in a range where softmax still has a useful gradient.

**Why does a transformer need position embeddings?**
Attention by itself treats its input as a set. Without positions, apart from the causal mask, it
could not tell `12` from `21`.

**What is the difference between Adam and AdamW?**
Where weight decay is applied. See section 8.

**Your library is slower than PyTorch. Why, and what would you do?**
On a CPU, PyTorch uses hand-tuned kernels and avoids many temporary copies. Here convolution copies
every patch into a new matrix. The next steps would be to time the parts, reuse buffers, and write
the hottest loops in compiled code.

**What can this library not do?**
It has no GPU support, no higher-order gradients, no recurrent layers, and only the operations
listed in the gradient table. It does not notice when weights are changed in place between the
forward and backward pass, and then returns wrong gradients without complaint; PyTorch raises an
error. It is for learning, not for production.

**What would break if you removed the causal mask?**
The model could read the answer from the next position during training. The training loss would
look excellent and the model would fail when it has to write the answer itself.

**How did you avoid fooling yourself with the accuracy figures?**
The reported figure is the last epoch, not the best. There is no separate validation set, though,
so settings chosen by looking at test accuracy would be optimistic. Treat small differences as
noise.
