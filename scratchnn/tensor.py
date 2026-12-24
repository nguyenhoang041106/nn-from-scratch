"""Reverse-mode automatic differentiation on NumPy arrays.

A ``Tensor`` holds an array and remembers which tensors it was computed from,
together with a function that turns the gradient of the output into the
gradients of those inputs (a vector-Jacobian product). ``backward`` walks that
record from the output to the leaves and adds the contributions up.
"""
from __future__ import annotations

import contextlib

import numpy as np

_grad_enabled = True


@contextlib.contextmanager
def no_grad():
    """Run a block without recording anything for backpropagation."""
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = previous


def unbroadcast(grad, shape):
    """Sum ``grad`` over the axes that broadcasting added or stretched."""
    extra = grad.ndim - len(shape)
    if extra:
        grad = grad.sum(axis=tuple(range(extra)))
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    if stretched:
        grad = grad.sum(axis=stretched, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 100  # so that ndarray + Tensor calls Tensor.__radd__

    def __init__(self, data, requires_grad=False):
        data = np.asarray(data)
        if data.dtype.kind in "biu" and requires_grad:
            raise TypeError("only floating point tensors can require a gradient")
        if data.dtype == object:
            raise TypeError("Tensor needs numeric data")
        self.data = data
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = ()
        self._vjp = None
        self.op = "leaf"

    # ----------------------------------------------------------- basics
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def size(self):
        return self.data.size

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data

    def detach(self):
        return Tensor(self.data)

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, dtype={self.dtype}, op={self.op!r})"

    # ----------------------------------------------------------- backward
    def backward(self, gradient=None):
        if gradient is None:
            if self.data.size != 1:
                raise ValueError("backward() needs a gradient argument unless the tensor is a scalar")
            gradient = np.ones_like(self.data)
        gradient = np.asarray(gradient, dtype=self.data.dtype)
        if gradient.shape != self.data.shape:
            raise ValueError(f"gradient shape {gradient.shape} does not match {self.data.shape}")
        if not self.requires_grad:
            raise ValueError("this tensor was computed without recording gradients")

        pending = {id(self): gradient}
        for node in reversed(_topological_order(self)):
            grad = pending.pop(id(node), None)
            if grad is None:
                continue
            if node._vjp is None:  # a leaf: keep the result
                # asarray: adding two 0-d arrays would give a NumPy scalar
                node.grad = grad.copy() if node.grad is None else np.asarray(node.grad + grad)
                continue
            for parent, parent_grad in zip(node._parents, node._vjp(grad)):
                if not parent.requires_grad:
                    continue
                if parent_grad.shape != parent.shape:
                    raise RuntimeError(f"{node.op}: gradient of shape {parent_grad.shape} "
                                       f"for an input of shape {parent.shape}")
                key = id(parent)
                # never add in place: a vjp may hand back the array it was given
                pending[key] = parent_grad if key not in pending else pending[key] + parent_grad

    # ----------------------------------------------------------- operators
    def __add__(self, other):
        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return sub(self, other)

    def __rsub__(self, other):
        return sub(as_tensor(other, self), self)

    def __mul__(self, other):
        return mul(self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return div(self, other)

    def __rtruediv__(self, other):
        return div(as_tensor(other, self), self)

    def __neg__(self):
        return neg(self)

    def __pow__(self, exponent):
        return power(self, exponent)

    def __matmul__(self, other):
        return matmul(self, other)

    def __rmatmul__(self, other):
        return matmul(as_tensor(other, self), self)

    def __getitem__(self, index):
        return getitem(self, index)

    def sum(self, axis=None, keepdims=False):
        return sum_(self, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        return mean(self, axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return max_(self, axis, keepdims)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return reshape(self, shape)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return transpose(self, axes or None)

    @property
    def T(self):
        return transpose(self, None)

    def exp(self):
        return exp(self)

    def log(self):
        return log(self)

    def sqrt(self):
        return sqrt(self)

    def tanh(self):
        return tanh(self)

    def sigmoid(self):
        return sigmoid(self)

    def relu(self):
        return relu(self)


def _topological_order(output):
    """Every recorded tensor reachable from ``output``, inputs before outputs."""
    order, seen, stack = [], set(), [(output, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((p, False) for p in node._parents if p.requires_grad)
    return order


def as_tensor(value, like=None):
    """Wrap ``value``; plain numbers take the dtype of ``like``."""
    if isinstance(value, Tensor):
        return value
    if like is not None and like.data.dtype.kind == "f":
        return Tensor(np.asarray(value, dtype=like.data.dtype))
    return Tensor(value)


def make_op(data, parents, vjp, name):
    """Build the result of an operation.

    ``vjp(g)`` must return one gradient per parent, in order.
    """
    out = Tensor(data)
    out.op = name
    if _grad_enabled and any(p.requires_grad for p in parents):
        out.requires_grad = True
        out._parents = tuple(parents)
        out._vjp = vjp
    return out


def _pair(a, b):
    if isinstance(a, Tensor):
        return a, as_tensor(b, a)
    b = as_tensor(b)
    return as_tensor(a, b), b


# --------------------------------------------------------------- arithmetic
def add(a, b):
    a, b = _pair(a, b)
    return make_op(a.data + b.data, (a, b),
                   lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)), "add")


def sub(a, b):
    a, b = _pair(a, b)
    return make_op(a.data - b.data, (a, b),
                   lambda g: (unbroadcast(g, a.shape), unbroadcast(-g, b.shape)), "sub")


def mul(a, b):
    a, b = _pair(a, b)
    return make_op(a.data * b.data, (a, b),
                   lambda g: (unbroadcast(g * b.data, a.shape), unbroadcast(g * a.data, b.shape)),
                   "mul")


def div(a, b):
    a, b = _pair(a, b)
    out = a.data / b.data
    return make_op(out, (a, b),
                   lambda g: (unbroadcast(g / b.data, a.shape),
                              unbroadcast(-g * out / b.data, b.shape)), "div")


def neg(a):
    return make_op(-a.data, (a,), lambda g: (-g,), "neg")


def power(a, exponent):
    if not isinstance(exponent, (int, float)):
        raise TypeError("the exponent must be a plain number")
    if exponent == 0:  # a constant; 0 * 0**-1 would give nan at zero
        return make_op(a.data ** 0, (a,), lambda g: (np.zeros_like(g),), "power")
    return make_op(a.data ** exponent, (a,),
                   lambda g: (g * exponent * a.data ** (exponent - 1),), "power")


def matmul(a, b):
    a, b = _pair(a, b)
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("matmul needs at least two dimensions; reshape vectors first")

    def vjp(g):
        ga = g @ np.swapaxes(b.data, -1, -2)
        gb = np.swapaxes(a.data, -1, -2) @ g
        return unbroadcast(ga, a.shape), unbroadcast(gb, b.shape)

    return make_op(a.data @ b.data, (a, b), vjp, "matmul")


# --------------------------------------------------------------- elementwise
def exp(a):
    out = np.exp(a.data)
    return make_op(out, (a,), lambda g: (g * out,), "exp")


def log(a):
    return make_op(np.log(a.data), (a,), lambda g: (g / a.data,), "log")


def sqrt(a):
    out = np.sqrt(a.data)
    return make_op(out, (a,), lambda g: (g / (2 * out),), "sqrt")


def tanh(a):
    out = np.tanh(a.data)
    return make_op(out, (a,), lambda g: (g * (1 - out * out),), "tanh")


def _logistic(x):
    # written in two branches so that exp never overflows
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e)).astype(x.dtype)


def sigmoid(a):
    out = _logistic(a.data)
    return make_op(out, (a,), lambda g: (g * out * (1 - out),), "sigmoid")


def relu(a):
    mask = a.data > 0
    return make_op(a.data * mask, (a,), lambda g: (g * mask,), "relu")


def leaky_relu(a, slope=0.01):
    factor = np.where(a.data > 0, 1.0, slope).astype(a.data.dtype)
    return make_op(a.data * factor, (a,), lambda g: (g * factor,), "leaky_relu")


_GELU_C = np.sqrt(2 / np.pi)


def gelu(a):
    """GELU in its tanh form (PyTorch: ``approximate='tanh'``)."""
    x = a.data
    c = x.dtype.type(_GELU_C)
    k = x.dtype.type(0.044715)
    inner = c * (x + k * x ** 3)
    t = np.tanh(inner)
    out = 0.5 * x * (1 + t)

    def vjp(g):
        d_inner = c * (1 + 3 * k * x * x)
        return (g * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * d_inner),)

    return make_op(out, (a,), vjp, "gelu")


# --------------------------------------------------------------- reductions
def _axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        axis = (axis,)
    if any(not -ndim <= a < ndim for a in axis):
        raise ValueError(f"axis {axis} is out of range for {ndim} dimensions")
    return tuple(a % ndim for a in axis)


def sum_(a, axis=None, keepdims=False):
    axes = _axes(axis, a.ndim)
    out = a.data.sum(axis=axes, keepdims=keepdims)

    def vjp(g):
        if not keepdims:
            g = np.expand_dims(g, axes)
        return (np.broadcast_to(g, a.shape),)

    return make_op(np.asarray(out), (a,), vjp, "sum")


def mean(a, axis=None, keepdims=False):
    axes = _axes(axis, a.ndim)
    count = int(np.prod([a.shape[i] for i in axes]))
    out = a.data.mean(axis=axes, keepdims=keepdims)

    def vjp(g):
        if not keepdims:
            g = np.expand_dims(g, axes)
        return (np.broadcast_to(g / count, a.shape),)

    return make_op(np.asarray(out), (a,), vjp, "mean")


def max_(a, axis=None, keepdims=False):
    """Maximum; tied elements share the gradient equally."""
    axes = _axes(axis, a.ndim)
    out = a.data.max(axis=axes, keepdims=True)
    winners = a.data == out
    share = winners / winners.sum(axis=axes, keepdims=True)

    def vjp(g):
        if not keepdims:
            g = np.expand_dims(g, axes)
        return ((g * share).astype(a.data.dtype),)

    return make_op(out if keepdims else out.squeeze(axis=axes), (a,), vjp, "max")


# --------------------------------------------------------------- shape
def reshape(a, shape):
    return make_op(a.data.reshape(shape), (a,), lambda g: (g.reshape(a.shape),), "reshape")


def transpose(a, axes=None):
    if axes is None:
        axes = tuple(reversed(range(a.ndim)))
    axes = _axes(axes, a.ndim)  # argsort only inverts non-negative numbers
    inverse = np.argsort(axes)
    return make_op(a.data.transpose(axes), (a,), lambda g: (g.transpose(inverse),), "transpose")


def getitem(a, index):
    """Indexing, including integer arrays that pick the same element twice."""
    if isinstance(index, Tensor):
        index = index.data

    def vjp(g):
        full = np.zeros_like(a.data)
        np.add.at(full, index, g)
        return (full,)

    return make_op(a.data[index], (a,), vjp, "getitem")


def concat(tensors, axis=0):
    tensors = [as_tensor(t) for t in tensors]
    cuts = np.cumsum([t.shape[axis] for t in tensors])[:-1]
    return make_op(np.concatenate([t.data for t in tensors], axis=axis), tensors,
                   lambda g: tuple(np.split(g, cuts, axis=axis)), "concat")


def stack(tensors, axis=0):
    tensors = [as_tensor(t) for t in tensors]
    return make_op(np.stack([t.data for t in tensors], axis=axis), tensors,
                   lambda g: tuple(np.moveaxis(g, axis, 0)), "stack")
