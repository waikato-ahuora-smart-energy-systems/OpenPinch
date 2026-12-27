"""Tiny NLP backend on SciPy for solver-free HEN model tests.

It supports exactly what the fixed-structure HEN model uses: ``Var``,
``Param``, ``Equation`` (``==`` and ``>=``), ``Intermediate``, ``Minimize``
and arithmetic with ``+ - * / **``. Solved values are written back to
``var.value`` as one-element lists.

A model's expressions are kept as a tree. For a solve they are compiled into
one Python function for their values and one for their exact Jacobian
(:class:`CompiledExpressions`), so the optimiser neither walks the tree nor
estimates slopes by finite differences.
"""

from __future__ import annotations

from math import copysign

import numpy as np
from scipy.optimize import minimize

_FEASIBILITY_TOLERANCE = 1e-4


class Expr:
    """A node of an expression tree; its operators build larger trees."""

    __hash__ = object.__hash__

    def __add__(self, other):
        return Operation("+", self, other)

    def __radd__(self, other):
        return Operation("+", other, self)

    def __sub__(self, other):
        return Operation("-", self, other)

    def __rsub__(self, other):
        return Operation("-", other, self)

    def __mul__(self, other):
        return Operation("*", self, other)

    def __rmul__(self, other):
        return Operation("*", other, self)

    def __truediv__(self, other):
        return Operation("/", self, other)

    def __rtruediv__(self, other):
        return Operation("/", other, self)

    def __pow__(self, other):
        return Operation("**", self, other)

    def __neg__(self):
        return Operation("-", 0.0, self)

    def __eq__(self, other):
        return Constraint("eq", self - other)

    def __ge__(self, other):
        return Constraint("ineq", self - other)

    def __le__(self, other):
        return Constraint("ineq", other - self)


class Constant(Expr):
    def __init__(self, value: float) -> None:
        self.value = [float(value)]


class Variable(Expr):
    def __init__(self, index: int, value: float, lb, ub) -> None:
        self.index = index
        self.value = [float(value)]
        self.lower = lb
        self.upper = ub


class Intermediate(Expr):
    """A named expression, whose value is read back after a solve."""

    def __init__(self, expression) -> None:
        self.expression = _wrap(expression)
        self.value = [0.0]


class Operation(Expr):
    def __init__(self, operator: str, left, right) -> None:
        self.operator = operator
        self.left = _wrap(left)
        self.right = _wrap(right)


class Constraint:
    def __init__(self, kind: str, residual: Expr) -> None:
        self.kind = kind
        self.residual = residual

    def __bool__(self) -> bool:
        raise TypeError("a comparison of expressions is a constraint, not a truth")


def _wrap(value) -> Expr:
    if isinstance(value, Expr):
        return value
    if isinstance(value, Constraint):
        raise TypeError("constraints cannot be used in expressions")
    return Constant(float(value))


# Per operator: the code of its value, and of its slopes by its left and right
# operand. A power keeps the sign of its base, sign(a) |a|**b, and its slope is
# taken no closer to a base of zero than 1e-12, where it can be infinite.
_OPERATORS = {
    "+": ("{left} + {right}", "1.0", "1.0"),
    "-": ("{left} - {right}", "1.0", "-1.0"),
    "*": ("{left} * {right}", "{right}", "{left}"),
    "/": ("{left} / {right}", "1.0 / {right}", "-{value} / {right}"),
    "**": (
        "copysign(abs({left}) ** {right}, {left})",
        "{right} * max(abs({left}), 1e-12) ** ({right} - 1.0)",
        None,
    ),
}


class CompiledExpressions:
    """The values and the exact Jacobian of ``expressions`` at a point.

    The tree is differentiated forwards: beside the code of its value, each
    node has the code of its slope by every variable it depends on. A node
    used more than once is computed once. A constant is read when compiling.
    """

    def __init__(self, expressions, n_variables: int) -> None:
        self._shape = (len(expressions), n_variables)
        self._value_lines: list[str] = []
        self._slope_lines: list[str] = []
        # By id, as ``==`` between expressions makes a constraint.
        self._nodes: dict[int, tuple[str, dict[int, str]]] = {}
        rows = [self._node(expression) for expression in expressions]
        values = ", ".join(value for value, _ in rows)
        slopes = ", ".join(
            f"({row}, {index}, {slope})"
            for row, (_, by_variable) in enumerate(rows)
            for index, slope in by_variable.items()
        )
        self._values = _function(self._value_lines, values)
        self._slopes = _function(self._value_lines + self._slope_lines, slopes)

    def values(self, x: np.ndarray) -> np.ndarray:
        return np.array(self._values(x.tolist()))

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        jacobian = np.zeros(self._shape)
        for row, column, slope in self._slopes(x.tolist()):
            jacobian[row, column] = slope
        return jacobian

    def _node(self, expression: Expr) -> tuple[str, dict[int, str]]:
        """The code of a node's value and of its slope by variable index."""
        if id(expression) not in self._nodes:
            self._nodes[id(expression)] = self._write(expression)
        return self._nodes[id(expression)]

    def _write(self, expression: Expr) -> tuple[str, dict[int, str]]:
        if isinstance(expression, Constant):
            return f"({expression.value[0]!r})", {}
        if isinstance(expression, Variable):
            return f"x[{expression.index}]", {expression.index: "1.0"}
        if isinstance(expression, Intermediate):
            return self._node(expression.expression)
        left, left_slopes = self._node(expression.left)
        right, right_slopes = self._node(expression.right)
        code, by_left, by_right = _OPERATORS[expression.operator]
        if right_slopes and by_right is None:
            raise TypeError("an exponent that depends on a variable is not supported")
        value = self._assign(self._value_lines, code.format(left=left, right=right))
        # The chain rule, over the operands that depend on a variable.
        terms: dict[int, list[str]] = {}
        for by_operand, slopes in ((by_left, left_slopes), (by_right, right_slopes)):
            if slopes:
                factor = self._assign(
                    self._slope_lines,
                    by_operand.format(left=left, right=right, value=value),
                )
                for index, slope in slopes.items():
                    terms.setdefault(index, []).append(f"{factor} * {slope}")
        return value, {
            index: self._assign(self._slope_lines, " + ".join(products))
            for index, products in terms.items()
        }

    def _assign(self, lines: list[str], code: str) -> str:
        name = f"t{len(self._value_lines) + len(self._slope_lines)}"
        lines.append(f"{name} = {code}")
        return name


def _function(lines: list[str], results: str):
    """A function of the variables' values ``x`` that returns a list."""
    body = "".join(f"    {line}\n" for line in [*lines, f"return [{results}]"])
    namespace = {"copysign": copysign}
    exec(f"def function(x):\n{body}", namespace)
    return namespace["function"]


class ScipyModel:
    """Collects a model through the ``PyomoModel`` calls and solves it with SciPy."""

    def __init__(self) -> None:
        self.variables: list[Variable] = []
        self.constraints: list[Constraint] = []
        self.objective: Expr | None = None
        self.intermediates: list[Intermediate] = []
        self.success = False
        self.message = ""

    def Var(self, value=0.0, lb=None, ub=None, **_kwargs):
        variable = Variable(len(self.variables), value, lb, ub)
        self.variables.append(variable)
        return variable

    def Param(self, value=0.0, **_kwargs):
        return Constant(value)

    def Intermediate(self, expression):
        intermediate = Intermediate(expression)
        self.intermediates.append(intermediate)
        return intermediate

    def Equation(self, constraint):
        if isinstance(constraint, bool | np.bool_):
            if not constraint:
                raise ValueError("constant constraint is infeasible")
            return constraint
        self.constraints.append(constraint)
        return constraint

    def Minimize(self, expression):
        self.objective = _wrap(expression)

    def solve(self, *, maxiter: int = 1000) -> bool:
        x0 = np.array([v.value[0] for v in self.variables], dtype=float)
        lower = np.array(
            [-np.inf if v.lower is None else v.lower for v in self.variables], float
        )
        upper = np.array(
            [np.inf if v.upper is None else v.upper for v in self.variables], float
        )
        x0 = np.clip(x0, lower, upper)
        # Optimise in scaled coordinates x = scale * z so SLSQP sees O(1) steps.
        span = np.where(np.isfinite(upper - lower), upper - lower, 0.0)
        scale = np.maximum.reduce([np.abs(x0), span, np.ones_like(x0)])

        objective = self._compiled([self.objective])
        residuals = {
            kind: self._compiled(
                [c.residual for c in self.constraints if c.kind == kind]
            )
            for kind in sorted({c.kind for c in self.constraints})
        }

        def cost(x) -> float:
            return float(objective.values(x)[0])

        def violation(x) -> float:
            """The largest constraint violation at ``x``; NaN if one is NaN."""
            largest = [0.0]
            for kind, compiled in residuals.items():
                values = compiled.values(x)
                largest.append(
                    np.max(np.abs(values) if kind == "eq" else np.maximum(-values, 0.0))
                )
            return float(np.max(largest))

        objective_scale = max(1.0, abs(cost(x0)))
        # The objective and the constraints with their slopes, over z.
        scaled_cost = {
            "fun": lambda z: cost(z * scale) / objective_scale,
            "jac": lambda z: objective.jacobian(z * scale)[0] * scale / objective_scale,
        }
        constraints = [
            {
                "type": kind,
                "fun": lambda z, compiled=compiled: compiled.values(z * scale),
                "jac": lambda z, compiled=compiled: (
                    compiled.jacobian(z * scale) * scale
                ),
            }
            for kind, compiled in residuals.items()
        ]

        def feasible(found) -> bool:
            return violation(found.x * scale) <= _FEASIBILITY_TOLERANCE

        result = minimize(
            **scaled_cost,
            x0=x0 / scale,
            method="SLSQP",
            bounds=list(zip(lower / scale, upper / scale)),
            constraints=constraints,
            options={"maxiter": maxiter, "ftol": 1e-12},
        )
        # SLSQP can stop short of the optimum, on a linear model too, and where
        # it stops turns on rounding. So trust-constr goes on from its point,
        # and the better feasible answer is kept.
        polished = _trust_constr(
            scaled_cost,
            result.x if np.all(np.isfinite(result.x)) else x0 / scale,
            lower / scale,
            upper / scale,
            constraints,
            maxiter // 2,
        )
        if feasible(polished) and (
            not feasible(result)
            or cost(polished.x * scale) < cost(result.x * scale) - 1e-9
        ):
            result = polished
        x = result.x * scale

        for variable, value in zip(self.variables, x):
            variable.value = [float(value)]
        found = self._compiled(self.intermediates).values(x)
        for intermediate, value in zip(self.intermediates, found):
            intermediate.value = [float(value)]
        remaining = violation(x)
        self.success = remaining < _FEASIBILITY_TOLERANCE
        self.message = f"{result.message} (max violation {remaining:.2e})"
        self.objective_value = cost(x)
        return self.success

    def _compiled(self, expressions) -> CompiledExpressions:
        return CompiledExpressions(expressions, len(self.variables))


def _trust_constr(cost, z0, lower, upper, constraints, maxiter):
    import warnings

    from scipy.optimize import Bounds, NonlinearConstraint

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return minimize(
            **cost,
            x0=np.clip(z0, lower, upper),
            method="trust-constr",
            bounds=Bounds(lower, upper),
            constraints=[
                NonlinearConstraint(
                    constraint["fun"],
                    0.0,
                    0.0 if constraint["type"] == "eq" else np.inf,
                    jac=constraint["jac"],
                )
                for constraint in constraints
            ],
            options={"maxiter": maxiter, "xtol": 1e-9, "gtol": 1e-10},
        )


def scipy_fixed_structure_model():
    """Return a FixedStructureModel subclass solved by :class:`ScipyModel`."""

    from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
        FixedStructureModel,
    )

    class ScipyFixedStructureModel(FixedStructureModel):
        def setup_model(self) -> None:
            self.m = ScipyModel()
            self.mSuccess = 0
            self.solver_run = None

        def optimise(self, print_output: bool = False) -> None:
            self.mSuccess = 1 if self.m.solve() else 0
            if self.mSuccess:
                self.get_post_process()

    return ScipyFixedStructureModel
