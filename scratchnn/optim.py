"""Optimisers. The update rules are PyTorch's, so the two can be compared step by step."""
from __future__ import annotations

import numpy as np


class Optimizer:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        self.state = [{} for _ in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p, state in zip(self.params, self.state):
            if p.grad is not None:
                self._update(p, p.grad, state)


class SGD(Optimizer):
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0, nesterov=False):
        super().__init__(params, lr)
        self.momentum, self.weight_decay, self.nesterov = momentum, weight_decay, nesterov

    def _update(self, p, grad, state):
        if self.weight_decay:
            grad = grad + self.weight_decay * p.data
        if self.momentum:
            velocity = grad.copy() if "v" not in state else self.momentum * state["v"] + grad
            state["v"] = velocity
            grad = grad + self.momentum * velocity if self.nesterov else velocity
        p.data -= self.lr * grad


class Adam(Optimizer):
    """Running averages of the gradient and its square, corrected for starting at zero."""

    decoupled = False

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.betas, self.eps, self.weight_decay = betas, eps, weight_decay

    def _update(self, p, grad, state):
        b1, b2 = self.betas
        if self.weight_decay:
            if self.decoupled:
                p.data -= self.lr * self.weight_decay * p.data
            else:
                grad = grad + self.weight_decay * p.data
        if not state:
            state.update(t=0, m=np.zeros_like(p.data), v=np.zeros_like(p.data))
        state["t"] += 1
        state["m"] += (1 - b1) * (grad - state["m"])
        state["v"] += (1 - b2) * (grad * grad - state["v"])
        m_hat = state["m"] / (1 - b1 ** state["t"])
        v_hat = state["v"] / (1 - b2 ** state["t"])
        p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """Adam with weight decay applied to the weights, not mixed into the gradient."""

    decoupled = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, betas, eps, weight_decay)


def clip_grad_norm(params, max_norm):
    """Scale all gradients together so their combined length is at most ``max_norm``."""
    grads = [p.grad for p in params if p.grad is not None]
    total = float(np.sqrt(sum(float(np.vdot(g, g)) for g in grads)))
    factor = max_norm / (total + 1e-6)
    if factor < 1:
        for g in grads:
            g *= factor
    return total


def cosine_schedule(peak, total_steps, warmup=0, floor=0.0):
    """Learning rate by step number: a linear warm-up, then a cosine down to ``floor``."""

    def rate(step):
        if step < warmup:
            return peak * (step + 1) / warmup
        done = (step - warmup) / max(1, total_steps - warmup)
        return floor + (peak - floor) * 0.5 * (1 + np.cos(np.pi * min(1.0, done)))

    return rate
