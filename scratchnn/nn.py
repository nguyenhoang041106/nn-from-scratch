"""Layers. A ``Module`` owns parameters and other modules and computes something."""
from __future__ import annotations

import numpy as np

from . import functional
from .tensor import Tensor

F = functional


class Parameter(Tensor):
    """A tensor that training changes."""

    def __init__(self, data):
        data = np.array(data, copy=True, order="C")
        super().__init__(data, requires_grad=True)


class Module:
    def __init__(self):
        self.training = True
        self._buffer_names: list[str] = []

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # ----------------------------------------------------------- traversal
    def register_buffer(self, name, value):
        """State that is saved with the model but not trained."""
        self._buffer_names.append(name)
        setattr(self, name, value)

    def _children(self):
        for name, value in vars(self).items():
            if isinstance(value, Module):
                yield name, value
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield f"{name}.{i}", item

    def named_modules(self, prefix=""):
        yield prefix.rstrip("."), self
        for name, child in self._children():
            yield from child.named_modules(f"{prefix}{name}.")

    def modules(self):
        return (module for _, module in self.named_modules())

    def named_parameters(self):
        seen = set()
        for path, module in self.named_modules():
            for name, value in vars(module).items():
                if isinstance(value, Parameter) and id(value) not in seen:
                    seen.add(id(value))
                    yield f"{path}.{name}" if path else name, value

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def named_buffers(self):
        for path, module in self.named_modules():
            for name in module._buffer_names:
                yield f"{path}.{name}" if path else name, getattr(module, name)

    def num_parameters(self):
        return sum(p.size for p in self.parameters())

    # ----------------------------------------------------------- state
    def train(self, mode=True):
        for module in self.modules():
            module.training = mode
        return self

    def eval(self):
        return self.train(False)

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def to(self, dtype):
        for p in self.parameters():
            p.data = p.data.astype(dtype)
            p.grad = None
        for module in self.modules():
            for name in module._buffer_names:
                setattr(module, name, getattr(module, name).astype(dtype))
        return self

    def state_dict(self):
        state = {name: p.data.copy() for name, p in self.named_parameters()}
        state.update({name: b.copy() for name, b in self.named_buffers()})
        return state

    def load_state_dict(self, state):
        own = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        if set(own) | set(buffers) != set(state):
            raise ValueError("saved names differ from this model: "
                             f"{sorted((set(own) | set(buffers)) ^ set(state))}")
        for name, value in state.items():
            target = own[name].data if name in own else buffers[name]
            if target.shape != value.shape:
                raise ValueError(f"{name}: saved shape {value.shape}, model shape {target.shape}")
        for name, value in state.items():
            (own[name].data if name in own else buffers[name])[...] = value


def save(model, path):
    np.savez_compressed(path, **model.state_dict())


def load(model, path):
    with np.load(path, allow_pickle=False) as stored:
        model.load_state_dict({name: stored[name] for name in stored.files})
    return model


def _uniform(rng, bound, shape, dtype):
    return rng.uniform(-bound, bound, size=shape).astype(dtype)


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


class Linear(Module):
    """y = x W^T + b, with W of shape (out_features, in_features)."""

    def __init__(self, in_features, out_features, bias=True, rng=None, dtype=np.float32, gain=1.0):
        super().__init__()
        rng = _rng(rng)
        bound = gain / np.sqrt(in_features)
        self.weight = Parameter(_uniform(rng, bound, (out_features, in_features), dtype))
        self.bias = Parameter(_uniform(rng, bound, (out_features,), dtype)) if bias else None

    def forward(self, x):
        shape = x.shape
        flat = x if x.ndim == 2 else x.reshape(-1, shape[-1])
        out = flat @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out if x.ndim == 2 else out.reshape(*shape[:-1], self.weight.shape[0])


class ReLU(Module):
    def forward(self, x):
        return F.relu(x)


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class GELU(Module):
    def forward(self, x):
        return F.gelu(x)


class Flatten(Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1)


class Dropout(Module):
    def __init__(self, p=0.5, seed=0):
        super().__init__()
        self.p = p
        self.rng = np.random.default_rng(seed)

    def forward(self, x):
        return F.dropout(x, self.p, rng=self.rng, training=self.training)


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, padding=0, bias=True,
                 rng=None, dtype=np.float32):
        super().__init__()
        rng = _rng(rng)
        bound = 1 / np.sqrt(in_channels * kernel * kernel)
        self.stride, self.padding = stride, padding
        self.weight = Parameter(_uniform(rng, bound, (out_channels, in_channels, kernel, kernel),
                                         dtype))
        self.bias = Parameter(_uniform(rng, bound, (out_channels,), dtype)) if bias else None

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)


class MaxPool2d(Module):
    def __init__(self, kernel, stride=None, padding=0):
        super().__init__()
        self.args = (kernel, stride, padding)

    def forward(self, x):
        return F.max_pool2d(x, *self.args)


class AvgPool2d(Module):
    def __init__(self, kernel, stride=None, padding=0):
        super().__init__()
        self.args = (kernel, stride, padding)

    def forward(self, x):
        return F.avg_pool2d(x, *self.args)


class BatchNorm(Module):
    """Batch normalisation for (N, C) vectors and (N, C, H, W) images."""

    def __init__(self, features, momentum=0.1, eps=1e-5, dtype=np.float32):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.gamma = Parameter(np.ones(features, dtype))
        self.beta = Parameter(np.zeros(features, dtype))
        self.register_buffer("running_mean", np.zeros(features, dtype))
        self.register_buffer("running_var", np.ones(features, dtype))

    def forward(self, x):
        return F.batch_norm(x, self.gamma, self.beta, self.running_mean, self.running_var,
                            self.training, self.momentum, self.eps)


class LayerNorm(Module):
    def __init__(self, features, eps=1e-5, dtype=np.float32):
        super().__init__()
        self.eps = eps
        self.gamma = Parameter(np.ones(features, dtype))
        self.beta = Parameter(np.zeros(features, dtype))

    def forward(self, x):
        return F.layer_norm(x, self.gamma, self.beta, self.eps)
