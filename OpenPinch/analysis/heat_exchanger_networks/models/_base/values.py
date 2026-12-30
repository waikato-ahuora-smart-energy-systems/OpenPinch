"""Reading and writing numbers on base HEN models' Pyomo components.

A leaf of ``_base``: it imports nothing from the package, so every other
module of it may import it.
"""

from __future__ import annotations

from typing import Any


def _pyomo_value(expression: Any) -> Any:
    from pyomo.environ import value

    return value(expression)


def _solver_value(model, value: Any) -> float:
    try:
        return float(value[0])
    except (TypeError, IndexError, KeyError):
        # A Pyomo variable or parameter holds its number in ``value``.
        return float(getattr(value, "value", value))


_NO_VALUE = object()


def _value(value) -> float:
    """Read a number from a plain number, a ``[value]`` list, or a Pyomo component."""

    if value.__class__ is float or value.__class__ is int:
        return float(value)
    if hasattr(value, "is_expression_type") and value.is_expression_type():
        # A Pyomo expression, such as an Intermediate of a PyomoModel.
        return float(_pyomo_value(value))
    # A Pyomo variable or parameter holds its number in ``value``. Reading it
    # before trying ``value[0]`` saves raising and catching a TypeError on
    # every read of a solved model.
    number = getattr(value, "value", _NO_VALUE)
    if number is not _NO_VALUE:
        return float(number)
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(value[0])
    except (TypeError, IndexError, KeyError):
        pass
    return float(value)


def _assign_value(variable: Any, value: Any) -> None:
    """Write a value onto a Pyomo variable or parameter, unclamped.

    The value may be given bracketed (``[value]``).
    """

    if isinstance(value, list | tuple):
        (value,) = value
    if variable.__class__ is float:
        _check_constant(variable, value)
        return
    # A parameter stays fixed; neither it nor a variable is validated, since
    # the value is copied from a solved model.
    variable.set_value(value, skip_validation=True)


def _check_constant(constant: float, value: Any) -> None:
    """A disallowed match's slot is a plain number: it can only keep it, but
    for the rounding of the model the value comes from."""

    if value is None:
        return
    if not abs(float(value) - constant) <= 1e-9 * abs(constant):
        raise ValueError(
            f"Cannot set a disallowed match's constant {constant!r} to {value!r}."
        )


def _set_value(model, variable: Any, value: float) -> None:
    """Assign Pyomo values while preserving source bound-clamping behavior."""

    if variable.__class__ is float:
        _check_constant(variable, value)
        return
    if getattr(variable, "is_variable_type", lambda: False)():
        # A PyomoModel variable, or a parameter (a fixed variable). A
        # parameter is fixed already and is an unbounded real, so Pyomo's
        # domain and bound check (what fix() would run) has nothing to find.
        if variable.fixed:
            variable.set_value(value, skip_validation=True)
            return
        if variable.lb is not None:
            value = max(variable.lb, value)
        if variable.ub is not None:
            value = min(variable.ub, value)
        variable.set_value(value)
