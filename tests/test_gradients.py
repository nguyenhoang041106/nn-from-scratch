"""Every gradient in the library, checked numerically."""
import ast
from pathlib import Path

import numpy as np
import pytest

from scratchnn import Tensor
from scratchnn.gradcheck import GradcheckError, gradcheck
from scratchnn.tensor import _topological_order, make_op
from grad_cases import CASES

PACKAGE = Path(__file__).resolve().parents[1] / "scratchnn"


def declared_operations():
    """Every name passed to make_op anywhere in the package, read from the source."""
    names = set()
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "make_op":
                name = node.args[3]
                assert isinstance(name, ast.Constant), f"{path.name}: op names must be literals"
                names.add(name.value)
    return names


def operations_in(fn, inputs):
    tensors = [Tensor(np.array(a), requires_grad=True) for a in inputs]
    return {node.op for node in _topological_order(fn(*tensors))} - {"leaf"}


@pytest.mark.parametrize("name,fn,inputs", CASES, ids=[c[0] for c in CASES])
def test_gradient_matches_finite_differences(name, fn, inputs):
    report = gradcheck(fn, inputs)
    assert report.checked == sum(a.size for a in inputs)


def test_every_operation_has_a_case():
    covered = set()
    for _, fn, inputs in CASES:
        covered |= operations_in(fn, inputs)
    assert declared_operations() - covered == set()


def spoil(t):
    """Identity going forward, 0.1% too large going backward."""
    return make_op(t.data.copy(), (t,), lambda g: (g * 1.001,), "test_spoil")


@pytest.mark.parametrize("name,fn,inputs", CASES, ids=[c[0] for c in CASES])
def test_the_check_notices_a_slightly_wrong_gradient(name, fn, inputs):
    """Spoil the gradient of each input in turn: the check must fail every time."""
    for spoiled in range(len(inputs)):
        def broken(*tensors):
            return fn(*(spoil(t) if i == spoiled else t for i, t in enumerate(tensors)))

        with pytest.raises(GradcheckError):
            gradcheck(broken, inputs)
