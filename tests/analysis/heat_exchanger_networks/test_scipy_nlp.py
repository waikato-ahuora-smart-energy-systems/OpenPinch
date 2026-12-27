"""The solver-free NLP backend differentiates the expressions it is given."""

from __future__ import annotations

import numpy as np
import pytest

from tests.support.scipy_nlp import CompiledExpressions, ScipyModel


def test_the_compiled_jacobian_agrees_with_finite_differences():
    # Every operator the backend offers, with numbers on either side of it, a
    # power of a negative base and one intermediate shared by two expressions.
    model = ScipyModel()
    x, y, z = (model.Var() for _ in range(3))
    rate = model.Param(0.7)
    shared = model.Intermediate(x * y + 2.0)
    compiled = CompiledExpressions(
        [
            (3.0 + x) - (y - 1.5) * rate,
            (5.0 - x) / (2.0 * y),
            4.0 / shared - (-z),
            z**0.83 + (x + y) ** 3,
            shared * shared / y,
            rate + 1.0,
        ],
        len(model.variables),
    )
    point = np.array([1.3, 0.6, -2.4])

    a, b, c = point
    assert compiled.values(point) == pytest.approx(
        [
            (3.0 + a) - (b - 1.5) * 0.7,
            (5.0 - a) / (2.0 * b),
            4.0 / (a * b + 2.0) + c,
            -(abs(c) ** 0.83) + (a + b) ** 3,
            (a * b + 2.0) ** 2 / b,
            1.7,
        ],
        rel=1e-12,
    )
    step = 1e-6
    differences = np.column_stack(
        [
            (compiled.values(point + shift) - compiled.values(point - shift))
            / (2.0 * step)
            for shift in step * np.eye(len(point))
        ]
    )
    np.testing.assert_allclose(compiled.jacobian(point), differences, atol=1e-7)


def test_a_variable_exponent_is_refused():
    model = ScipyModel()
    x, y = model.Var(1.0), model.Var(2.0)

    with pytest.raises(TypeError, match="exponent"):
        CompiledExpressions([x**y], len(model.variables))


@pytest.mark.parametrize("form", [np.maximum, np.minimum, max, min])
def test_the_larger_or_smaller_of_two_expressions_is_refused(form):
    # NumPy picks one by comparing them, and a comparison is a constraint,
    # which as a truth value would silently pick the same one everywhere.
    model = ScipyModel()

    with pytest.raises(TypeError):
        form(model.Var(1.0), model.Var(2.0))
