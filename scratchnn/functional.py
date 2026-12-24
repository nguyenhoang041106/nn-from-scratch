"""Operations with more structure than plain arithmetic.

Images are laid out as (batch, channels, height, width), like PyTorch.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .tensor import Tensor, _logistic, gelu, leaky_relu, make_op, relu  # noqa: F401


def _pair(value):
    return (value, value) if isinstance(value, int) else tuple(value)


# --------------------------------------------------------------- softmax and losses
def _log_softmax_array(x, axis):
    shifted = x - x.max(axis=axis, keepdims=True)  # exp can no longer overflow
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


def softmax(a, axis=-1):
    out = np.exp(_log_softmax_array(a.data, axis))

    def vjp(g):
        return (out * (g - (g * out).sum(axis=axis, keepdims=True)),)

    return make_op(out, (a,), vjp, "softmax")


def log_softmax(a, axis=-1):
    out = _log_softmax_array(a.data, axis)

    def vjp(g):
        return (g - np.exp(out) * g.sum(axis=axis, keepdims=True),)

    return make_op(out, (a,), vjp, "log_softmax")


def cross_entropy(logits, targets, ignore_index=None, label_smoothing=0.0):
    """Mean negative log-probability of the right class.

    ``logits`` is (N, classes) and ``targets`` holds N class numbers. Softmax and
    logarithm are done together, so the gradient is simply
    ``probabilities - target``.
    """
    if logits.ndim != 2:
        raise ValueError("cross_entropy expects (N, classes) scores")
    targets = np.asarray(targets.data if isinstance(targets, Tensor) else targets)
    n, classes = logits.shape
    if targets.shape != (n,):
        raise ValueError(f"expected {n} targets, got shape {targets.shape}")
    keep = np.ones(n, dtype=bool) if ignore_index is None else targets != ignore_index
    if np.any((targets[keep] < 0) | (targets[keep] >= classes)):
        raise ValueError("target class out of range")
    count = int(keep.sum())
    if count == 0:
        raise ValueError("every target is ignored")

    logp = _log_softmax_array(logits.data, 1)
    want = np.full((n, classes), label_smoothing / classes, dtype=logits.data.dtype)
    want[np.arange(n)[keep], targets[keep]] += 1 - label_smoothing
    want[~keep] = 0
    loss = -(want * logp).sum() / count

    def vjp(g):
        return (g * (np.exp(logp) * keep[:, None] - want) / count,)

    return make_op(np.asarray(loss, dtype=logits.data.dtype), (logits,), vjp, "cross_entropy")


def _same_shape(prediction, target):
    # broadcasting here would silently compare every prediction with every target
    if prediction.shape != target.shape:
        raise ValueError(f"target shape {target.shape} differs from {prediction.shape}")


def mse_loss(prediction, target):
    target = target if isinstance(target, Tensor) else Tensor(np.asarray(target, prediction.dtype))
    _same_shape(prediction, target)
    difference = prediction - target
    return (difference * difference).mean()


def bce_with_logits(logits, targets):
    """Binary cross-entropy from raw scores, stable for large ones."""
    y = np.asarray(targets.data if isinstance(targets, Tensor) else targets, dtype=logits.dtype)
    _same_shape(logits, y)
    z = logits.data
    loss = np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))

    def vjp(g):
        return (g * (_logistic(z) - y) / z.size,)

    return make_op(np.asarray(loss, dtype=z.dtype), (logits,), vjp, "bce_with_logits")


# --------------------------------------------------------------- small helpers
def masked_fill(a, mask, value):
    """Replace the entries where ``mask`` is true (they get no gradient)."""
    mask = np.asarray(mask, dtype=bool)
    out = np.where(mask, np.asarray(value, dtype=a.dtype), a.data)
    if out.shape != a.shape:
        raise ValueError("the mask must broadcast to the shape of the input")
    keep = ~np.broadcast_to(mask, a.shape)
    return make_op(out, (a,), lambda g: (g * keep,), "masked_fill")


def embedding(weight, ids):
    """Look up rows of ``weight``; a row used twice receives both gradients."""
    ids = np.asarray(ids.data if isinstance(ids, Tensor) else ids)

    def vjp(g):
        full = np.zeros_like(weight.data)
        np.add.at(full, ids, g)
        return (full,)

    return make_op(weight.data[ids], (weight,), vjp, "embedding")


def dropout(a, p, rng=None, training=True):
    """Zero each value with probability ``p`` and scale the rest up to match."""
    if not 0 <= p < 1:
        raise ValueError("p must be in [0, 1)")
    if not training or p == 0:
        return a
    rng = rng if rng is not None else np.random.default_rng()
    scale = ((rng.random(a.shape) >= p) / (1 - p)).astype(a.dtype)
    return make_op(a.data * scale, (a,), lambda g: (g * scale,), "dropout")


# --------------------------------------------------------------- convolution
def conv2d(x, weight, bias=None, stride=1, padding=0):
    """2-D cross-correlation, the operation deep learning calls convolution.

    x: (N, C, H, W), weight: (F, C, kH, kW), bias: (F,). Returns (N, F, H', W').
    """
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    if x.ndim != 4 or weight.ndim != 4 or x.shape[1] != weight.shape[1]:
        raise ValueError(f"cannot convolve {x.shape} with filters {weight.shape}")
    kh, kw = weight.shape[2:]
    padded = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    if padded.shape[2] < kh or padded.shape[3] < kw:
        raise ValueError("the filter is larger than the padded image")
    n, channels = x.shape[:2]
    out_h = (padded.shape[2] - kh) // sh + 1
    out_w = (padded.shape[3] - kw) // sw + 1
    filters = weight.shape[0]
    taps = channels * kh * kw  # numbers that go into one output value

    def shifted(array, a, b):
        """The pixels that filter position (a, b) visits, one per output pixel."""
        return array[:, :, a:a + sh * out_h:sh, b:b + sw * out_w:sw]

    # "im2col": one column per output pixel, holding the input patch it looks at.
    # It is filled one filter position at a time, which copies long straight runs of
    # memory. Convolution is then a matrix product.
    columns = np.empty((n, channels, kh, kw, out_h, out_w), dtype=padded.dtype)
    for a in range(kh):
        for b in range(kw):
            columns[:, :, a, b] = shifted(padded, a, b)
    columns = columns.reshape(n, taps, out_h * out_w)
    flat_weight = weight.data.reshape(filters, taps)
    out = (flat_weight @ columns).reshape(n, filters, out_h, out_w)
    parents = (x, weight)
    if bias is not None:
        out = out + bias.data[None, :, None, None]
        parents = (x, weight, bias)

    def vjp(g):
        flat_g = g.reshape(n, filters, out_h * out_w)
        grads = [None, None]
        if weight.requires_grad:
            grads[1] = np.tensordot(flat_g, columns, axes=([0, 2], [0, 2])).reshape(weight.shape)
        if x.requires_grad:
            # what each output pixel owes to each pixel of its patch ...
            spread = (flat_weight.T @ flat_g).reshape(n, channels, kh, kw, out_h, out_w)
            full = np.zeros_like(padded)
            for a in range(kh):
                for b in range(kw):
                    # ... added back where that patch pixel came from
                    shifted(full, a, b)[...] += spread[:, :, a, b]
            grads[0] = full[:, :, ph:ph + x.shape[2], pw:pw + x.shape[3]]
        if bias is not None:
            grads.append(g.sum(axis=(0, 2, 3)))
        return tuple(grads)

    return make_op(out, parents, vjp, "conv2d")


# --------------------------------------------------------------- pooling
def max_pool2d(x, kernel, stride=None, padding=0):
    """Largest value in each window. Of equal values only the first gets the gradient."""
    k = kernel
    s = k if stride is None else stride
    p = padding
    if p > k // 2:
        raise ValueError("padding can be at most half the kernel")
    n, c, h, w = x.shape
    if s == k and p == 0 and h % k == 0 and w % k == 0:
        return _max_pool_tiles(x, k)
    padded = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p)), constant_values=-np.inf)
    windows = sliding_window_view(padded, (k, k), axis=(2, 3))[:, :, ::s, ::s]
    flat = windows.reshape(*windows.shape[:4], k * k)
    best = flat.argmax(axis=-1)
    out = np.take_along_axis(flat, best[..., None], axis=-1)[..., 0]
    out_h, out_w = out.shape[2:]

    def vjp(g):
        full = np.zeros(padded.shape, dtype=x.dtype)
        for a in range(k):
            for b in range(k):
                full[:, :, a:a + s * out_h:s, b:b + s * out_w:s] += g * (best == a * k + b)
        return (full[:, :, p:p + h, p:p + w],)

    return make_op(out, (x,), vjp, "max_pool2d")


def _max_pool_tiles(x, k):
    """The common case, windows that neither overlap nor leave a rim: just reshape."""
    n, c, h, w = x.shape
    out_h, out_w = h // k, w // k
    tiles = x.data.reshape(n, c, out_h, k, out_w, k).transpose(0, 1, 2, 4, 3, 5)
    tiles = tiles.reshape(n, c, out_h, out_w, k * k)
    best = tiles.argmax(axis=-1)[..., None]
    out = np.take_along_axis(tiles, best, axis=-1)[..., 0]

    def vjp(g):
        back = np.zeros((n, c, out_h, out_w, k * k), dtype=x.dtype)
        np.put_along_axis(back, best, g[..., None], axis=-1)
        back = back.reshape(n, c, out_h, out_w, k, k).transpose(0, 1, 2, 4, 3, 5)
        return (back.reshape(n, c, h, w),)

    return make_op(out, (x,), vjp, "max_pool2d")


def avg_pool2d(x, kernel, stride=None, padding=0):
    """Mean of each window; padded zeros count towards the mean."""
    k = kernel
    s = k if stride is None else stride
    p = padding
    if p > k // 2:
        raise ValueError("padding can be at most half the kernel")
    padded = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p)))
    windows = sliding_window_view(padded, (k, k), axis=(2, 3))[:, :, ::s, ::s]
    out = windows.mean(axis=(-2, -1))
    out_h, out_w = out.shape[2:]

    def vjp(g):
        full = np.zeros_like(padded)
        share = g / (k * k)
        for a in range(k):
            for b in range(k):
                full[:, :, a:a + s * out_h:s, b:b + s * out_w:s] += share
        return (full[:, :, p:p + x.shape[2], p:p + x.shape[3]],)

    return make_op(out, (x,), vjp, "avg_pool2d")


# --------------------------------------------------------------- normalisation
def batch_norm(x, gamma, beta, running_mean, running_var, training, momentum=0.1, eps=1e-5):
    """Normalise each feature over the batch (and over the pixels of images).

    In training the batch's own mean and variance are used, and the running
    averages are updated in place for use at evaluation time.
    """
    if x.ndim not in (2, 4):
        raise ValueError("batch_norm expects (N, C) or (N, C, H, W)")
    axes = (0,) if x.ndim == 2 else (0, 2, 3)
    shape = (1, -1) + (1,) * (x.ndim - 2)
    count = x.size // x.shape[1]
    if training:
        if count < 2:
            raise ValueError("batch_norm needs more than one value per feature to train")
        mu = x.data.mean(axis=axes)
        var = x.data.var(axis=axes)
        running_mean += momentum * (mu - running_mean)
        running_var += momentum * (var * count / (count - 1) - running_var)
    else:
        mu, var = running_mean.astype(x.dtype), running_var.astype(x.dtype)
    scale = np.sqrt(var + eps).reshape(shape)
    hat = (x.data - mu.reshape(shape)) / scale
    g_view, b_view = gamma.data.reshape(shape), beta.data.reshape(shape)

    def vjp(g):
        h = g * g_view
        if training:  # the mean and variance depend on x as well
            h = h - h.mean(axis=axes, keepdims=True) - hat * (h * hat).mean(axis=axes, keepdims=True)
        return h / scale, (g * hat).sum(axis=axes), g.sum(axis=axes)

    return make_op(hat * g_view + b_view, (x, gamma, beta), vjp, "batch_norm")


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalise every vector along the last axis on its own."""
    mu = x.data.mean(axis=-1, keepdims=True)
    scale = np.sqrt(x.data.var(axis=-1, keepdims=True) + eps)
    hat = (x.data - mu) / scale

    def vjp(g):
        h = g * gamma.data
        h = h - h.mean(axis=-1, keepdims=True) - hat * (h * hat).mean(axis=-1, keepdims=True)
        others = tuple(range(x.ndim - 1))
        return h / scale, (g * hat).sum(axis=others), g.sum(axis=others)

    return make_op(hat * gamma.data + beta.data, (x, gamma, beta), vjp, "layer_norm")
