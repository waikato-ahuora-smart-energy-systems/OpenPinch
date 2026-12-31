"""One Carnot ORC machine shared by every period of a multiperiod problem.

A design places each parallel unit at one evaporating temperature for all
periods and sizes it to the most heat it takes in any period. In each period
a unit takes the least of its size and the heat that period's surplus offers
at its temperature (after the hotter units), so it runs at part load, or not
at all where the temperature is above that period's pinch. The year is the
periods' operation weighted by their shares, against one machine's capital
(review finding 74, G-UTIL-16: each period was a machine of its own, costed
as if it ran all year).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .carnot import OrcDesign, carnot_orc_work, orc_temperature_window
from .costing import OrcCosts, orc_machine_capital_costs
from .cycle import OrcCycleError, solve_orc_cycle
from .inputs import OrcTargetInputs
from .profile import OrcHeatSource
from .search import (
    OrcDoesNotPay,
    OrcTargetingError,
    initial_points,
    orc_score,
    require_beneficial,
    search_orc,
)
from .simulated import _is_known_fluid, _seed_from_carnot, simulated_orc_window

__all__ = [
    "SharedOrcPeriod",
    "SharedOrcResult",
    "optimise_shared_carnot_orc",
    "optimise_shared_simulated_orc",
    "SharedOrcSource",
    "shared_carnot_orc",
    "shared_simulated_orc",
    "shared_orc_window",
]


@dataclass(frozen=True)
class SharedOrcPeriod:
    """One period's surplus below its pinch, its share of the year and its
    cooling's cost of 1 kW for a year ($/y); ``None`` takes the inputs'.
    ``relieved_value`` is that of the process cooling the ORC takes over,
    ``None`` where it costs the same."""

    period_id: str
    share: float
    source: OrcHeatSource
    cooling_value: float | None = None
    relieved_value: float | None = None


@dataclass(frozen=True)
class SharedOrcSource:
    """The periods a shared ORC serves, as one source for the ORC search."""

    periods: tuple[SharedOrcPeriod, ...]

    @property
    def surplus(self) -> float:
        """The largest period surplus (kW), which scales the search objective."""
        return max(period.source.surplus for period in self.periods)


@dataclass(frozen=True)
class SharedOrcResult:
    """The cheapest shared machine: its installed design (each unit at its
    peak duty), each period's operation of it, and the year's costs."""

    design: OrcDesign
    operation: dict[str, OrcDesign]
    costs: OrcCosts
    x: tuple[float, ...]


def shared_orc_window(
    periods: tuple[SharedOrcPeriod, ...],
    inputs: OrcTargetInputs,
) -> tuple[float, float] | None:
    """The shifted evaporator window every unit is placed in.

    It runs from the hottest period's pinch down to the warmest of the
    periods' coldest allowed temperatures, so each unit can work in at least
    one period and sits above every period's condenser plus minimum lift.
    ``None`` when no period has a window or the joined one is empty.
    """
    windows = [orc_temperature_window(period.source, inputs) for period in periods]
    windows = [window for window in windows if window is not None]
    if not windows:
        return None
    T_hi = max(window[0] for window in windows)
    T_lo = max(window[1] for window in windows)
    return (T_hi, T_lo) if T_lo < T_hi else None


def shared_carnot_orc(
    x: np.ndarray,
    periods: tuple[SharedOrcPeriod, ...],
    inputs: OrcTargetInputs,
) -> tuple[OrcDesign, dict[str, OrcDesign], OrcCosts] | None:
    """Decode ``x`` into one installed Carnot ORC and each period's operation.

    ``x`` is laid out as for one period: a temperature fraction then a duty
    fraction per unit. A unit's size is its duty fraction of the most heat
    any period offers it. Returns the installed design (each unit at its
    peak duty), each period's operating design by period id, and the year's
    costs: the installed units' capital, and power and cooling weighted by
    the periods' shares. ``None`` when there is no window.
    """
    window = shared_orc_window(periods, inputs)
    if window is None:
        return None
    T_hi, T_lo = window
    n = int(inputs.n_stages)
    x = np.clip(np.asarray(x, dtype=float).ravel(), 0.0, 1.0)
    if x.size != 2 * n:
        raise ValueError(f"A {n}-unit ORC needs {2 * n} decision variables.")

    dt_pc = float(inputs.dt_phase_change)
    load_caps = [float(inputs.load_fraction) * p.source.surplus for p in periods]
    T_s, duties = [], [[] for _ in periods]
    T_prev = T_hi
    taken = [0.0] * len(periods)
    # The units each period has served, as max_sink_duty takes them.
    placed: list[list[tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in periods]
    share = np.array([0.0, 1.0])
    for i in range(n):
        T_i = T_prev - x[i] * (T_prev - T_lo)
        # The unit's whole evaporator (a step from T_i down to T_i - dt_pc)
        # is checked against each period's cascade: a unit above a colder
        # period's pinch takes nothing there, even when its cold end is
        # below that pinch (Codex review of #689).
        profile = np.array([T_i, T_i - dt_pc])
        offered = [
            max(
                min(
                    period.source.max_sink_duty(profile, share, tuple(already)),
                    cap - used,
                ),
                0.0,
            )
            for period, cap, used, already in zip(
                periods, load_caps, taken, placed, strict=True
            )
        ]
        size = x[n + i] * max(offered)
        for k, available in enumerate(offered):
            duty = min(size, available)
            duties[k].append(duty)
            taken[k] += duty
            placed[k].append((profile, share, duty))
        T_s.append(T_i)
        T_prev = T_i

    T_s_arr = np.asarray(T_s)
    T_evap = T_s_arr - dt_pc - float(inputs.dt_cont)
    efficiency = carnot_orc_work(T_evap, inputs.T_cond, np.ones(n), inputs.eta_ii)

    def design(Q_in) -> OrcDesign:
        Q = np.asarray(Q_in, dtype=float)
        return OrcDesign(
            T_evap_shifted=tuple(float(t) for t in T_s_arr),
            T_evap=tuple(float(t) for t in T_evap),
            T_cond=float(inputs.T_cond),
            Q_in=tuple(float(q) for q in Q),
            W_net=tuple(float(w) for w in efficiency * Q),
            profiles=tuple(((float(t), float(t - dt_pc)), (0.0, 1.0)) for t in T_s_arr),
        )

    operation = {
        period.period_id: design(Q) for period, Q in zip(periods, duties, strict=True)
    }
    installed = design(np.max(np.asarray(duties, dtype=float), axis=0))
    return installed, operation, _year_costs(installed, operation, periods, inputs)


def _shared_simulated_window(
    periods: tuple[SharedOrcPeriod, ...], inputs: OrcTargetInputs, fluid: str
) -> tuple[float, float] | None:
    """The real evaporating window of ``fluid`` every unit is placed in: from
    the hottest period's top down to the warmest of their bottoms."""
    windows = [simulated_orc_window(p.source, inputs, fluid) for p in periods]
    windows = [window for window in windows if window is not None]
    if not windows:
        return None
    T_hi = max(window[0] for window in windows)
    T_lo = max(window[1] for window in windows)
    return (T_hi, T_lo) if T_lo < T_hi else None


def shared_simulated_orc(
    x: np.ndarray,
    periods: tuple[SharedOrcPeriod, ...],
    inputs: OrcTargetInputs,
    fluid: str,
) -> tuple[OrcDesign, dict[str, OrcDesign], OrcCosts] | None:
    """Decode ``x`` into one installed simulated ORC with ``fluid`` and each
    period's operation of it.

    ``x`` is laid out as for one period: per unit a temperature fraction,
    then a duty fraction, then a superheat fraction. Each unit's cycle (its
    evaporating temperature and superheat) is fixed for every period; its
    size is its duty fraction of the most its evaporator profile can take in
    any period after the hotter units, and in each period it takes the least
    of its size and that period's offer, at the cycle's own efficiency.
    ``None`` when there is no window or a cycle cannot be solved.
    """
    window = _shared_simulated_window(periods, inputs, fluid)
    if window is None:
        return None
    T_hi, T_lo = window
    n = int(inputs.n_stages)
    x = np.clip(np.asarray(x, dtype=float).ravel(), 0.0, 1.0)
    if x.size != 3 * n:
        raise ValueError(f"A {n}-unit simulated ORC needs {3 * n} variables.")

    dt = float(inputs.dt_cont)
    T_pinch = max(period.source.T_pinch for period in periods)
    load_caps = [float(inputs.load_fraction) * p.source.surplus for p in periods]
    placed: list[list[tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in periods]
    totals = [0.0] * len(periods)
    duties: list[list[float]] = [[] for _ in periods]
    units = []
    T_prev = T_hi
    for i in range(n):
        T_e = T_prev - x[i] * (T_prev - T_lo)
        sh_max = min(float(inputs.max_superheat), T_pinch - dt - T_e)
        sh = x[2 * n + i] * max(sh_max, 0.0)
        try:
            cycle = solve_orc_cycle(
                fluid,
                T_evap=T_e,
                T_cond=inputs.T_cond,
                superheat=sh,
                eta_turbine=inputs.eta_turbine,
                eta_pump=inputs.eta_pump,
                dt_recuperator=inputs.dt_recuperator,
            )
        except OrcCycleError:
            return None
        T_profile, share = cycle.evaporator_profile(inputs.dt_phase_change)
        T_shifted = T_profile + dt
        offered = [
            max(
                min(
                    period.source.max_sink_duty(T_shifted, share, tuple(already)),
                    cap - total,
                ),
                0.0,
            )
            for period, cap, total, already in zip(
                periods, load_caps, totals, placed, strict=True
            )
        ]
        size = x[n + i] * max(offered)
        for k, available in enumerate(offered):
            duty = min(size, available)
            duties[k].append(duty)
            totals[k] += duty
            placed[k].append((T_shifted, share, duty))
        units.append((T_e, sh, cycle.eta_thermal, T_shifted, share))
        T_prev = T_e

    def design(Q_in) -> OrcDesign:
        return OrcDesign(
            T_evap_shifted=tuple(float(unit[3][0]) for unit in units),
            T_evap=tuple(float(unit[0]) for unit in units),
            T_cond=float(inputs.T_cond),
            Q_in=tuple(float(q) for q in Q_in),
            W_net=tuple(
                float(q * unit[2]) for q, unit in zip(Q_in, units, strict=True)
            ),
            fluid=fluid,
            superheat=tuple(float(unit[1]) for unit in units),
            profiles=tuple(
                (tuple(float(t) for t in unit[3]), tuple(float(v) for v in unit[4]))
                for unit in units
            ),
        )

    operation = {
        period.period_id: design(Q) for period, Q in zip(periods, duties, strict=True)
    }
    installed = design(np.max(np.asarray(duties, dtype=float), axis=0))
    return installed, operation, _year_costs(installed, operation, periods, inputs)


def _cooling_change(
    period: SharedOrcPeriod, design: OrcDesign, inputs: OrcTargetInputs
) -> float:
    """What a period's operation makes of its cooling's cost ($/y, as if it
    ran all year): the change of its utility bill, or the ORC's own price of
    cooling where that is set, each period's its own (Codex review of #821)."""
    change = period.source.bill_change(design)
    if change is not None:
        return change
    price = period.cooling_value
    if price is None:
        price = inputs.cooling_value
    relieved = price if period.relieved_value is None else period.relieved_value
    return design.Q_out_total * float(price) - design.Q_in_total * float(relieved)


def _year_costs(
    installed: OrcDesign,
    operation: dict[str, OrcDesign],
    periods: tuple[SharedOrcPeriod, ...],
    inputs: OrcTargetInputs,
) -> OrcCosts:
    """The installed machine's capital and the periods' weighted operation."""
    machine = orc_machine_capital_costs(np.asarray(installed.W_net), inputs)
    capital = float(machine.sum())
    annualized = capital * float(inputs.capital_recovery_factor)
    power = sum(
        period.share * operation[period.period_id].W_net_total for period in periods
    )
    cooling_change = sum(
        period.share * _cooling_change(period, operation[period.period_id], inputs)
        for period in periods
    )
    power_value = power * inputs.power_value
    return OrcCosts(
        machine_capital_costs=tuple(float(c) for c in machine),
        capital_cost=capital,
        annualized_capital_cost=annualized,
        power_value=power_value,
        cooling_cost_change=cooling_change,
        total_annualized_cost_change=annualized - power_value + cooling_change,
    )


def _evaluate_shared(x, source: SharedOrcSource, inputs: OrcTargetInputs):
    """``(installed design, year costs)`` for the ORC search, or ``None``."""
    decoded = shared_carnot_orc(x, source.periods, inputs)
    if decoded is None:
        return None
    installed, _operation, costs = decoded
    return installed, costs


def optimise_shared_carnot_orc(
    periods: tuple[SharedOrcPeriod, ...],
    inputs: OrcTargetInputs,
) -> SharedOrcResult:
    """The shared Carnot ORC with the lowest annual cost over the year.

    Searched as one period's design is, from the same starts. Raises
    ``OrcTargetingError`` when no period's surplus is warm enough for an ORC
    or when no shared machine saves money.
    """
    if shared_orc_window(periods, inputs) is None:
        raise OrcDoesNotPay(
            "No period's surplus below the pinch is warm enough for an ORC at "
            f"the {inputs.T_cond:g} degC condensing temperature."
        )
    n = int(inputs.n_stages)
    best = require_beneficial(
        search_orc(
            _evaluate_shared,
            SharedOrcSource(periods),
            inputs,
            n_vars=2 * n,
            starts=initial_points(n),
        ),
        inputs,
    )
    installed, operation, costs = shared_carnot_orc(np.asarray(best.x), periods, inputs)
    return SharedOrcResult(design=installed, operation=operation, costs=costs, x=best.x)


def _evaluate_shared_simulated(
    x, source: SharedOrcSource, inputs: OrcTargetInputs, fluid: str
):
    """``(installed design, year costs)`` for the ORC search, or ``None``."""
    decoded = shared_simulated_orc(x, source.periods, inputs, fluid)
    if decoded is None:
        return None
    installed, _operation, costs = decoded
    return installed, costs


def optimise_shared_simulated_orc(
    periods: tuple[SharedOrcPeriod, ...],
    inputs: OrcTargetInputs,
    *,
    carnot: SharedOrcResult | None = None,
) -> SharedOrcResult:
    """The cheapest shared simulated ORC over the configured fluids.

    Each fluid is searched as one period's simulated ORC is, seeded from the
    shared Carnot design when one is given. Raises ``OrcTargetingError`` for
    an unknown fluid, when no fluid can work in any period's window, or when
    no shared machine saves money.
    """
    unknown = [fluid for fluid in inputs.fluids if not _is_known_fluid(fluid)]
    if unknown:
        raise OrcTargetingError(
            "Unknown ORC working fluid(s): "
            + ", ".join(repr(fluid) for fluid in unknown)
            + ". Give fluid names CoolProp knows (ORC_FLUIDS)."
        )
    n = int(inputs.n_stages)
    source = SharedOrcSource(periods)
    best = None
    best_fluid = None
    for fluid in inputs.fluids:
        window = _shared_simulated_window(periods, inputs, fluid)
        if window is None:
            continue
        starts = initial_points(n, extra_per_unit=1)
        seed = _seed_from_carnot(carnot, window, n)
        if seed is not None:
            starts = (seed, *starts)
        result = search_orc(
            _evaluate_shared_simulated,
            source,
            inputs,
            n_vars=3 * n,
            starts=starts,
            extra=(fluid,),
        )
        if result is not None and (
            best is None
            or orc_score(result.costs, inputs) < orc_score(best.costs, inputs)
        ):
            best, best_fluid = result, fluid
    if best_fluid is None:
        raise OrcDoesNotPay(
            "No configured ORC working fluid can evaporate between the "
            f"{inputs.T_cond:g} degC condensing temperature plus the minimum "
            "lift and any period's pinch."
        )
    best = require_beneficial(best, inputs)
    installed, operation, costs = shared_simulated_orc(
        np.asarray(best.x), periods, inputs, best_fluid
    )
    return SharedOrcResult(design=installed, operation=operation, costs=costs, x=best.x)
