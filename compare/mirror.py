"""PyTorch models that mirror ours, so both can start from identical weights."""
import numpy as np
import torch
from torch import nn as tnn
from torch.nn import functional as T

from scratchnn import nn


class Block(tnn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = tnn.LayerNorm(dim), tnn.LayerNorm(dim)
        self.qkv, self.out = tnn.Linear(dim, 3 * dim), tnn.Linear(dim, dim)
        self.expand, self.shrink = tnn.Linear(dim, hidden), tnn.Linear(hidden, dim)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        mixed = T.scaled_dot_product_attention(q, k, v, is_causal=True)  # PyTorch's own
        x = x + self.out(mixed.transpose(1, 2).reshape(b, t, d))
        return x + self.shrink(T.gelu(self.expand(self.norm2(x)), approximate="tanh"))


class Transformer(tnn.Module):
    def __init__(self, vocab, length, dim, heads, layers, hidden):
        super().__init__()
        self.tokens, self.positions = tnn.Embedding(vocab, dim), tnn.Embedding(length, dim)
        self.blocks = tnn.ModuleList(Block(dim, heads, hidden) for _ in range(layers))
        self.norm = tnn.LayerNorm(dim)
        self.head = tnn.Linear(dim, vocab)

    def forward(self, ids):
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def mirror_layer(layer):
    """The PyTorch layer that does what ``layer`` does (weights not yet copied)."""
    if isinstance(layer, nn.Linear):
        out, inp = layer.weight.shape
        return tnn.Linear(inp, out, bias=layer.bias is not None)
    if isinstance(layer, nn.Conv2d):
        out, inp, k, _ = layer.weight.shape
        return tnn.Conv2d(inp, out, k, layer.stride, layer.padding, bias=layer.bias is not None)
    if isinstance(layer, nn.BatchNorm):
        features = layer.gamma.shape[0]
        kind = tnn.BatchNorm2d
        return kind(features, momentum=layer.momentum, eps=layer.eps)
    if isinstance(layer, nn.ReLU):
        return tnn.ReLU()
    if isinstance(layer, nn.MaxPool2d):
        kernel, stride, padding = layer.args
        return tnn.MaxPool2d(kernel, stride, padding)
    if isinstance(layer, nn.Flatten):
        return tnn.Flatten()
    if isinstance(layer, nn.Dropout):
        return tnn.Dropout(layer.p)
    raise TypeError(f"no mirror for {type(layer).__name__}")


def mirror(model):
    """A PyTorch copy of ``model`` with the same weights and statistics."""
    if isinstance(model, nn.Transformer):
        vocab, dim = model.tokens.weight.shape
        theirs = Transformer(vocab, model.positions.weight.shape[0], dim,
                             model.blocks[0].attention.heads, len(model.blocks),
                             model.blocks[0].expand.weight.shape[0])
    else:
        theirs = tnn.Sequential(*(mirror_layer(layer) for layer in model.layers))
    copy_weights(model, theirs)
    return theirs


def their_name(name):
    """Our parameter or buffer name in PyTorch's naming."""
    name = name.replace("layers.", "").replace(".attention.", ".")
    return name.replace(".gamma", ".weight").replace(".beta", ".bias")


def copy_weights(model, theirs):
    dtype = torch.from_numpy(model.parameters()[0].data[:0]).dtype
    theirs.to(dtype)
    state = theirs.state_dict()
    used = set()
    for name, value in model.state_dict().items():
        other = their_name(name)
        state[other].copy_(torch.from_numpy(np.asarray(value)))
        used.add(other)
    missing = {n for n in state if not n.endswith("num_batches_tracked")} - used
    if missing:
        raise ValueError(f"PyTorch weights left at their defaults: {sorted(missing)}")
