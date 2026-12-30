"""Search for the ORC design with the lowest total annual cost."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...optimisation.errors import NoOptimisationCandidatesError
from ...optimisation.models import OptimisationOptions, OptimisationProblem
from ...optimisation.service import run_multistart_minimisation
from .carnot import OrcDesign, carnot_orc_design, orc_temperature_window
from .costing import OrcCosts, orc_costs
from .inputs import OrcTargetInputs
from .profile import OrcHeatSource

__all__ = [
    "OrcDoesNotPay",
    "OrcSearchResult",
    "OrcTargetingError",
    "initial_points",
    "optimise_carnot_orc",
    "orc_score",
    "require_beneficial",
    "search_orc",
]

# An ORC must save at least this much ($/y) to count as beneficial.
_MIN_BENEFIT = 1.0
# The payback (y) the search sees for a design that saves nothing.
_NO_PAYBACK = 1000.0


class OrcTargetingError(ValueError):
    """No ORC can work on the surplus, or the search found no valid design.

    ``zone`` (its address) and ``period_id`` say where, once a call for a
    target has raised it.
    """

    zone: str | None = None
    period_id: str | None = None


class OrcDoesNotPay(OrcTargetingError):
    """No ORC design pays, or none within ``ORC_CAPITAL_BUDGET``, or the surplus
    is too cold for one."""


@dataclass(frozen=True)
class OrcSearchResult:
    """The selected design, its costs and the decision vector behind it."""

    design: OrcDesign
    costs: OrcCosts
    x: tuple[float, ...]


def evaluate_carnot_orc(
    x: np.ndarray,
    source: OrcHeatSource,
    inputs: OrcTargetInputs,
) -> tuple[OrcDesign, OrcCosts] | None:
    """Decode ``x`` and cost the design; ``None`` if no design is possible."""
    design = carnot_orc_design(x, source, inputs)
    if design is None:
        return None
    costs = orc_costs(
        W_net=np.asarray(design.W_net),
        Q_in=design.Q_in_total,
        Q_out=design.Q_out_total,
        inputs=inputs,
        bill_change=source.bill_change(design),
    )
    return design, costs


def _objective_scale(source: OrcHeatSource, inputs: OrcTargetInputs) -> float:
    """$/y of power from converting the whole surplus, to keep values O(1)."""
    return max(source.surplus * max(inputs.power_value, 1e-9), 1.0)


def _objective(x, evaluate, source, inputs, scale, extra) -> float:
    """The value the search minimises: ``orc_score``, a $/y objective over
    ``scale`` and a payback (y, O(1) already) as it is."""
    # No ORC: 0 $/y, or under "payback" _NO_PAYBACK years, so a point with
    # no design never beats one that pays (Codex review of #794).
    no_orc = _NO_PAYBACK if inputs.objective == "payback" else 0.0
    evaluated = evaluate(x, source, inputs, *extra)
    if evaluated is None:
        return no_orc
    costs = evaluated[1]
    score = orc_score(costs, inputs)
    if not math.isfinite(score):
        # No ORC (or a payback design that saves nothing), less good over
        # the budget by its relative excess, so the search has a finite
        # slope back within it.
        value = no_orc
        budget = inputs.capital_budget
        if budget is not None:
            value += max(costs.capital_cost - float(budget), 0.0) / max(budget, 1.0)
        return value
    return score if inputs.objective == "payback" else score / scale


def initial_points(n: int, *, extra_per_unit: int = 0) -> tuple[tuple[float, ...], ...]:
    """Evenly spaced units taking all the heat available to them."""
    points = []
    for first in (0.25, 0.5, 0.75):
        # Spread the remaining units evenly over the rest of the window.
        temps = [first] + [1.0 / (n - i + 1) for i in range(1, n)]
        points.append(tuple(temps) + (1.0,) * n + (0.0,) * (extra_per_unit * n))
    return tuple(points)


def search_orc(
    evaluate,
    source: OrcHeatSource,
    inputs: OrcTargetInputs,
    *,
    n_vars: int,
    starts: tuple[tuple[float, ...], ...],
    extra: tuple = (),
) -> OrcSearchResult | None:
    """Minimise the annual cost change of ``evaluate`` over ``[0, 1]^n_vars``.

    ``evaluate(x, source, inputs, *extra)`` returns ``(design, costs)`` or
    ``None``. Returns the best design found, starts included, or ``None``.
    """
    scale = _objective_scale(source, inputs)
    problem = OptimisationProblem(
        objective=_objective,
        bounds=((0.0, 1.0),) * n_vars,
        initial_points=starts,
        args=(evaluate, source, inputs, scale, tuple(extra)),
    )
    options = OptimisationOptions(
        n_runs=max(int(inputs.max_multistart), 1),
        maxiter=max(int(inputs.maximum_iterations), 1),
        seed=int(inputs.seed),
        max_minima=4,
        local_method="SLSQP",
    )
    candidates = [np.asarray(point) for point in starts]
    try:
        result = run_multistart_minimisation(
            problem, method=inputs.bb_minimiser, options=options
        )
        candidates.extend(np.asarray(c.point) for c in result.candidates)
    except NoOptimisationCandidatesError:
        pass

    return _best(candidates, evaluate, source, inputs, tuple(extra))


def _best(
    candidates, evaluate, source: OrcHeatSource, inputs: OrcTargetInputs, extra
) -> OrcSearchResult | None:
    """The best of the evaluated ``candidates``, or ``None`` if none is a
    design."""
    best: OrcSearchResult | None = None
    for x in candidates:
        evaluated = evaluate(x, source, inputs, *extra)
        if evaluated is None:
            continue
        design, costs = evaluated
        if best is None or orc_score(costs, inputs) < orc_score(best.costs, inputs):
            best = OrcSearchResult(
                design=design,
                costs=costs,
                x=tuple(float(v) for v in np.clip(x, 0.0, 1.0)),
            )
    return best


def orc_score(costs: OrcCosts, inputs: OrcTargetInputs) -> float:
    """A design's value on ``ORC_OBJECTIVE``, lower being better: under
    "payback" its installed capital over its annual saving (y, infinite
    when it saves under 1 $/y); under "operating_cost" its operating cost
    change, the cooling less the power ($/y, no capital); otherwise
    ("auto", "total_annualised_cost") its total annualised cost change
    ($/y). A design whose installed capital is over ``ORC_CAPITAL_BUDGET``
    scores infinity, so it is never picked."""
    budget = inputs.capital_budget
    if budget is not None and costs.capital_cost > float(budget):
        return math.inf
    saving = costs.power_value - costs.cooling_cost_change
    if inputs.objective == "payback":
        # A design saving under _MIN_BENEFIT is not beneficial, however
        # quickly its (perhaps zero) capital pays back (Codex review of #794).
        return costs.capital_cost / saving if saving >= _MIN_BENEFIT else math.inf
    if inputs.objective == "operating_cost":
        return -saving
    return costs.total_annualized_cost_change


def require_beneficial(
    best: OrcSearchResult | None, inputs: OrcTargetInputs
) -> OrcSearchResult:
    """Return ``best`` if it saves money within ``ORC_CAPITAL_BUDGET``,
    else raise ``OrcDoesNotPay``: at least 1 $/y on its total annualised
    cost change, or, under "operating_cost" and "payback", on its operation
    (power less cooling)."""
    budget = inputs.capital_budget
    if best is not None and budget is not None and best.costs.capital_cost > budget:
        raise OrcDoesNotPay(
            f"No ORC within ORC_CAPITAL_BUDGET ({float(budget):g} $): every "
            "design found costs more to install."
        )
    if inputs.objective in ("operating_cost", "payback"):
        # Capital does not count against what operation saves.
        saving = (
            None
            if best is None
            else best.costs.power_value - best.costs.cooling_cost_change
        )
        if saving is None or saving < _MIN_BENEFIT:
            raise OrcDoesNotPay(
                "No beneficial ORC: no design's power is worth more than its cooling."
            )
        return best
    if best is None or best.costs.total_annualized_cost_change > -_MIN_BENEFIT:
        raise OrcDoesNotPay(
            "No beneficial ORC: no design's power is worth more than its "
            "annualised capital and cooling."
        )
    return best


def optimise_carnot_orc(
    source: OrcHeatSource,
    inputs: OrcTargetInputs,
) -> OrcSearchResult:
    """Return the Carnot ORC design with the lowest total annual cost.

    Raises ``OrcTargetingError`` when the surplus is too cold for an ORC or
    when no design saves money.
    """
    if orc_temperature_window(source, inputs) is None:
        raise OrcDoesNotPay(
            "The process surplus below the pinch is too cold for an ORC at the "
            f"{inputs.T_cond:g} degC condensing temperature."
        )
    n = int(inputs.n_stages)
    best = search_orc(
        evaluate_carnot_orc,
        source,
        inputs,
        n_vars=2 * n,
        starts=initial_points(n),
    )
    return require_beneficial(best, inputs)
