"""Check analytic gradients against central finite differences.

The function under test may return a tensor of any shape. It is reduced to one
number with fixed random weights ``R``: ``s = sum(fn(x) * R)``. Then ``ds/dx`` is
compared, element by element, with ``(s(x + h) - s(x - h)) / 2h``. Using random
weights rather than a plain sum matters: a plain sum hides mistakes that only
move gradient between output elements (and makes softmax look right when it is
not, because its sum is constant).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tensor import Tensor, no_grad


class GradcheckError(AssertionError):
    pass


@dataclass
class Report:
    checked: int      # number of gradient elements compared
    max_error: float  # worst error, relative to max(1, |gradient|)


def numeric_gradient(f, x, h=1e-6, indices=None):
    """Central difference of the scalar function ``f`` at array ``x``.

    ``x`` is changed in place and restored. With ``indices`` only those flat
    positions are differentiated (the rest of the result is NaN).
    """
    grad = np.full(x.shape, np.nan)
    flat, out = x.reshape(-1), grad.reshape(-1)
    if not np.shares_memory(flat, x):
        raise ValueError("x must be contiguous")
    for i in range(flat.size) if indices is None else indices:
        old = flat[i]
        flat[i] = old + h
        plus = f()
        flat[i] = old - h
        minus = f()
        flat[i] = old
        out[i] = (plus - minus) / (2 * h)
    return grad


def gradcheck(fn, inputs, h=1e-6, tol=1e-7, seed=0, wrt=None):
    """Compare the gradient of ``fn(*inputs)`` with finite differences.

    ``inputs`` are float64 arrays. ``wrt`` lists which of them to check (all of
    them by default); integer arrays such as class labels are passed through.
    """
    arrays = [np.array(a, copy=True, order="C") for a in inputs]
    if wrt is None:
        wrt = [i for i, a in enumerate(arrays) if a.dtype.kind == "f"]
    for i in wrt:
        if arrays[i].dtype != np.float64:
            raise GradcheckError("gradient checking needs float64 inputs")

    def build(requires):
        return [Tensor(a, requires_grad=i in requires) if a.dtype.kind == "f" else a
                for i, a in enumerate(arrays)]

    tensors = build(set(wrt))
    out = fn(*tensors)
    weights = np.random.default_rng(seed).normal(size=out.shape)
    out.backward(weights)

    def scalar():
        with no_grad():
            return float(np.sum(fn(*build(set())).data * weights))

    checked, worst = 0, 0.0
    for i in wrt:
        analytic = tensors[i].grad
        if analytic is None:
            raise GradcheckError(f"input {i} got no gradient at all")
        if analytic.shape != arrays[i].shape:
            raise GradcheckError(f"input {i}: gradient shape {analytic.shape} != {arrays[i].shape}")
        numeric = numeric_gradient(scalar, arrays[i], h)
        scale = np.maximum(1.0, np.maximum(np.abs(analytic), np.abs(numeric)))
        error = np.abs(analytic - numeric) / scale
        if not np.all(np.isfinite(error)) or error.max() > tol:
            where = np.unravel_index(np.nanargmax(error), error.shape) if error.size else ()
            raise GradcheckError(
                f"input {i} at {tuple(int(v) for v in where)}: analytic {analytic[where]:.10g}, "
                f"numeric {numeric[where]:.10g}")
        checked += error.size
        worst = max(worst, float(error.max()) if error.size else 0.0)
    return Report(checked, worst)


def check_model_gradients(model, loss, h=1e-6, tol=1e-6, per_parameter=None, seed=0):
    """Check d(loss)/d(parameter) for every parameter of a float64 model.

    ``loss()`` runs the model and returns a scalar tensor; it must give the same
    answer every time it is called (seed any dropout). ``per_parameter`` limits
    the number of elements tried in each parameter, chosen at random.
    """
    rng = np.random.default_rng(seed)
    named = list(model.named_parameters())
    if any(p.dtype != np.float64 for _, p in named):
        raise GradcheckError("gradient checking needs float64 parameters: call model.to(np.float64)")
    model.zero_grad()
    loss().backward()
    analytic = {name: p.grad for name, p in named}

    def scalar():
        with no_grad():
            return loss().item()

    checked, worst = 0, 0.0
    for name, p in named:
        if analytic[name] is None:
            raise GradcheckError(f"{name} got no gradient")
        take = p.size if per_parameter is None else min(per_parameter, p.size)
        where = rng.choice(p.size, size=take, replace=False)
        numeric = numeric_gradient(scalar, p.data, h, indices=where).reshape(-1)[where]
        mine = analytic[name].reshape(-1)[where]
        error = np.abs(mine - numeric) / np.maximum(1.0, np.maximum(np.abs(mine), np.abs(numeric)))
        if not np.all(np.isfinite(error)) or error.max() > tol:
            i = int(np.nanargmax(error))
            raise GradcheckError(f"{name}[{where[i]}]: analytic {mine[i]:.10g}, "
                                 f"numeric {numeric[i]:.10g}")
        checked += take
        worst = max(worst, float(error.max()))
    model.zero_grad()
    return Report(checked, worst)
