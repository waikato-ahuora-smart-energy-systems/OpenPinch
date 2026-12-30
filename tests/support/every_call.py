"""One public call at one place, and what it answers.

A place is a case, a zone of it and one, or all, of its periods. An answer is
"adds up" when the call returned a result whose heat, power and money close,
"answers" when it returned one that this file has no balance for, "returns
None", or the error's name and words.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps import optimisation_adapter
from OpenPinch.analysis.heat_pumps.targeting import (
    cascade_vapour_compression,
    vapour_compression_mvr,
)
from OpenPinch.analysis.orc import search as orc_search
from OpenPinch.analysis.utility_placement.service import optimise_utility_placement
from OpenPinch.optimisation.errors import NoOptimisationCandidatesError
from OpenPinch.optimisation.models import OptimisationCandidate, OptimisationResult

ADDS_UP = "adds up"
UNCHECKED = "answers"
NONE = "returns None"
NO_ROW = "reports no machine of its own"
NO_MACHINE = "no machine: "

_ONE_BY_ONE = {"condensers": 1, "evaporators": 1}
_AMMONIA = {"refrigerants": ["Ammonia"], **_ONE_BY_ONE}

# The arguments a call cannot do without, or that keep its machine small.
ARGUMENTS: dict[str, dict[str, Any]] = {
    "heat_recovery_dt_min": {"heat_recovery": 30.0},
    "carnot_heat_pump": _ONE_BY_ONE,
    "carnot_refrigeration": _ONE_BY_ONE,
    "vapour_compression_heat_pump": _AMMONIA,
    "vapour_compression_refrigeration": _AMMONIA,
    "isentropic_cogeneration": {"efficiency": 0.8},
    "utility_placement": {"isothermal": 2},
}

# Calls that answer with a machine, if one pays, and the row it has in a report.
MACHINES = {
    "heat_pump_and_refrigeration": "Heat Pump",
    "carnot_heat_pump": "Heat Pump",
    "carnot_refrigeration": "Refrigeration",
    "vapour_compression_heat_pump": "Heat Pump",
    "vapour_compression_refrigeration": "Refrigeration",
    "mvr_heat_pump": "Heat Pump",
    "carnot_orc": "Organic Rankine Cycle",
    "organic_rankine_cycle": "Organic Rankine Cycle",
}

# The plots each call makes possible.
PLOTS = {
    "direct_heat_integration": (
        "composite_curve",
        "shifted_composite_curve",
        "balanced_composite_curve",
        "grand_composite_curve",
        "real_grand_composite_curve",
        "net_load_profiles",
    ),
    "indirect_heat_integration": (
        "total_site_profiles",
        "site_utility_grand_composite_curve",
    ),
    "energy_transfer": ("energy_transfer_diagram",),
    "exergy": ("exergetic_grand_composite_curve", "exergetic_net_load_profiles"),
    "carnot_heat_pump": (
        "grand_composite_curve_with_heat_pump",
        "net_load_profiles_with_heat_pump",
    ),
    "carnot_refrigeration": (
        "grand_composite_curve_with_refrigeration",
        "net_load_profiles_with_refrigeration",
    ),
    "carnot_orc": ("grand_composite_curve_with_orc", "net_load_profiles_with_orc"),
}


@dataclass(frozen=True)
class Place:
    """A case, a zone of it (None for the whole) and "all" or one period."""

    case: Callable[[], Any]
    zone: str | None = None
    period: str | None = None

    def problem(self) -> PinchProblem:
        return PinchProblem(self.case())

    def call(self, problem: PinchProblem, method: str):
        """Run a target method of the catalogue at this place."""
        accessor = problem.target
        where = {} if self.zone is None else {"zone": self.zone}
        if self.period == "all":
            accessor = accessor.all_periods
        elif self.period is not None and method == "utility_placement":
            where["period_ids"] = [self.period]
        elif self.period is not None:
            where["period_id"] = self.period
        return getattr(accessor, method)(**ARGUMENTS.get(method, {}), **where)


def give_the_searches_a_few_designs(monkeypatch) -> None:
    """Judge a few given designs where a machine or level search would run."""

    def judge(*, objective, bounds, args, **_kwargs):
        found = []
        for design in _DESIGNS.get(len(bounds), ()):
            point = np.array(design)
            result = objective(point, args)
            if result.success and math.isfinite(float(result.obj)):
                found.append(OptimisationCandidate(float(result.obj), tuple(point)))
        return tuple(sorted(found, key=lambda candidate: candidate.objective))

    def no_better(*_args, **_kwargs):
        # An ORC search judges its starts itself and keeps the best of them.
        raise NoOptimisationCandidatesError("a given design, not a search")

    def first_levels(problem, *, method, **_kwargs):
        start = OptimisationCandidate(0.0, problem.initial_points[0])
        return OptimisationResult(method, (start,))

    monkeypatch.setattr(optimisation_adapter, "run_hpr_candidate_search", judge)
    monkeypatch.setattr(cascade_vapour_compression, "CASCADE_KINK_SEARCH", judge)
    monkeypatch.setattr(vapour_compression_mvr, "VC_MVR_KINK_SEARCH", judge)
    monkeypatch.setattr(orc_search, "run_multistart_minimisation", no_better)
    monkeypatch.setitem(
        optimise_utility_placement.__kwdefaults__, "runner", first_levels
    )


# By the number of variables: 3 for a Carnot cycle, 5 for ammonia with one
# condenser and one evaporator, 18 for the default steam recompression. Each
# pays for itself on a case of level_cases.py.
_DESIGNS = {
    3: ((0.07, 0.4, 0.87), (0.06, 0.76, 0.41)),
    5: ((0.46, 0.42, 0.11, 0.92, 0.59), (0.6, 0.26, 0.86, 0.08, 0.29)),
    18: (
        (0.4, 0.24, 1.0, 0.39, 0.0, 0.41, 0.78, 0.76, 0.43)
        + (0.6, 0.8, 0.11, 0.3, 0.1, 0.0, 0.73, 0.88, 0.78),
    ),
}


def answer(place: Place, problem: PinchProblem, method: str) -> str:
    """What ``method`` answers at ``place``."""
    try:
        result = place.call(problem, method)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    if result is None:
        return NONE
    results = list(result.values()) if isinstance(result, Mapping) else [result]
    if method in MACHINES and hasattr(results[0], "targets"):
        rows = {row.target_method for one in results for row in one.targets}
        if MACHINES[method] not in rows:
            return NO_ROW
    found = [_gaps(problem, place, one) for one in results]
    if None in found:
        return UNCHECKED
    if gaps := [gap for gaps in found for gap in gaps]:
        return "; ".join(gaps)
    if method not in MACHINES:
        return ADDS_UP
    if hasattr(results[0], "targets"):
        rows = [row for one in results for row in one.targets]
        results = [row for row in rows if row.target_method == MACHINES[method]]
    reasons = [one.no_machine_reason for one in results if one.no_machine_reason]
    # It adds up without a machine too.
    return NO_MACHINE + reasons[0] if reasons else ADDS_UP


def design_answer(problem: PinchProblem, method: str, *given) -> str:
    """What the design call ``method`` answers for the whole case."""
    try:
        result = getattr(problem.design, method)(*given, **_DESIGN.get(method, {}))
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    network = getattr(result, "selected_network", None)
    if hasattr(result, "frontier"):
        network = result.selected.network
    if hasattr(result, "as_piped"):
        machines = (result.ideal, result.as_piped)
        return "; ".join(gap for m in machines for gap in _retrofit_gaps(m)) or ADDS_UP
    if network is None:
        return UNCHECKED if result is not None else NONE
    return "; ".join(_network_gaps(problem, network)) or ADDS_UP


_ONE_APPROACH = {"options": {"HENS_DT_CONT_MULTIPLIERS": [1.0]}}
_DESIGN: dict[str, dict[str, Any]] = {
    "pinch_design": _ONE_APPROACH,
    "heat_exchanger_network": {"depth": 0, "width": 0, **_ONE_APPROACH},
    "total_site_heat_exchanger_network": {"depth": 0, "width": 0, **_ONE_APPROACH},
    "thermal_derivative": _ONE_APPROACH,
    "network_evolution": {
        "options": {
            **_ONE_APPROACH["options"],
            "HENS_EVM_N_AD_BRANCHES": 1,
            "HENS_EVM_N_RM_BRANCHES": 1,
        }
    },
    "retrofit": {"max_modifications": 1, "beam_width": 1, "new_match_candidates": 1},
    "retrofit_heat_pumps": {"options": {"HPR_N_COND": 1, "HPR_N_EVAP": 1}},
}


def plot_answer(problem: PinchProblem, plot: str) -> str:
    """Whether ``plot`` draws a figure of finite points."""
    try:
        figure = getattr(problem.plot, plot)()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    points = [
        value
        for trace in figure.data
        for axis in (trace.x, trace.y)
        for value in ([] if axis is None else axis)
        if isinstance(value, (int, float, np.number))
    ]
    if not points:
        return "empty figure"
    return "draws" if all(map(math.isfinite, points)) else "points not finite"


def _gaps(problem, place, result) -> list[str] | None:
    """The balances of ``result`` that do not close, in words; None without one."""
    if isinstance(result, PinchProblem):
        # Utility placement: the case with its new levels, targeted again.
        zone = {} if place.zone is None else {"zone": place.zone}
        after = result.target.direct_heat_integration(**zone)
        before = problem.target.direct_heat_integration(
            **zone,
            **({} if place.period in (None, "all") else {"period_id": place.period}),
        )
        pairs = [
            ("heating", after.hot_utility_target, before.hot_utility_target),
            ("cooling", after.cold_utility_target, before.cold_utility_target),
        ]
        gaps = [f"{name} {a:.2f} for {b:.2f}" for name, a, b in pairs if _off(a, b)]
        return gaps + _target_gaps(result, place, after)
    if hasattr(result, "targets"):
        zone = _zone(problem, place.zone)
        return [gap for row in result.targets for gap in _row_gaps(zone, row)]
    if hasattr(result, "hot_utility_target"):
        return _target_gaps(problem, place, result)
    return None


def _row_gaps(zone, row) -> list[str]:
    """A report row's utilities must add up to its heating, cooling and bill."""
    i = row.period_idx or 0
    price = {
        (side, u.name): _at(u.price, i)
        for side in ("hot_utilities", "cold_utilities")
        for u in getattr(zone, side)
    }
    utilities = sum(
        _at(u.heat_flow, i) * price[side, u.name]
        for side in ("hot_utilities", "cold_utilities")
        for u in getattr(row, side)
    )
    gaps = _own_gaps(zone, row, i, utilities / 1000.0)
    for name, total, utilities in (
        ("heating", row.Qh, row.hot_utilities),
        ("cooling", row.Qc, row.cold_utilities),
    ):
        given = sum(u.heat_flow.value for u in utilities)
        if _off(given, total.value):
            gaps.append(f"{row.scope} {name} {given:.2f} for {total.value:.2f}")
    return gaps


def _target_gaps(problem, place, target) -> list[str]:
    i = target.period_idx or 0
    zone = _zone(problem, place.zone)
    heating = _at(target.hot_utility_target, i)
    cooling = _at(target.cold_utility_target, i)
    gaps = []
    for name, total, utilities in (
        ("heating", heating, target.hot_utilities),
        ("cooling", cooling, target.cold_utilities),
    ):
        given = sum(_at(u.heat_flow, i) for u in utilities)
        if _off(given, total):
            gaps.append(f"{name} {given:.2f} for {total:.2f}")
    # The heat a machine adds: an ORC takes its power out, a heat pump puts its
    # power in, and more where its evaporators cool the air.
    machine = -_at(getattr(target, "orc_net_power", None), i)
    if hasattr(target, "hpr_hot_streams"):
        machine = _machine_heat(target, i) + _at(target.hpr_ambient_hot, i)
    hot = sum(_at(s.heat_flow, i) for s in zone.hot_streams)
    cold = sum(_at(s.heat_flow, i) for s in zone.cold_streams)
    if _off(heating + hot + machine, cooling + cold):
        gaps.append(f"heat in {heating + hot + machine:.2f}, out {cooling + cold:.2f}")
    utilities = sum(
        _at(u.heat_flow, i) * _at(u.price, i)
        for u in (*target.hot_utilities, *target.cold_utilities)
    )
    gaps += _own_gaps(zone, target, i, utilities / 1000.0)
    table = getattr(target, "heat_surplus_deficit_table", None)
    if table is not None:
        given = sum(line["total_delta_hnet"] for line in table)
        if _off(given, cooling - heating):
            gaps.append(f"surplus {given:.2f} for {cooling - heating:.2f}")
    return gaps


def _own_gaps(zone, one, i: int, utilities: float) -> list[str]:
    """The power and the money a target or a report row gives of its own."""

    def own(name):
        return _at(getattr(one, name, None), i)

    def has(name):
        return getattr(one, name, None) is not None

    costing, power = zone.config.costing, zone.config.power
    hours = costing.annual_op_time
    gaps, pairs = [], []
    bill = utilities
    if has("hpr_work"):
        # The motor of a simulated machine loses 5 % of its power to the room.
        work, heat = own("hpr_work"), _machine_heat(one, i)
        if not 0.95 * work - 0.01 <= heat <= work + 0.01:
            gaps.append(f"power {work:.2f} for {heat:.2f} of heat")
        bill += work * costing.hpr_ele_price / 1000.0
    pairs.append(("bill", bill, own("utility_cost")))
    if has("total_cost"):
        yearly = own("annualized_capital_cost") + bill * hours
        pairs.append(("yearly cost", yearly, own("total_cost")))
    if has("orc_net_power"):
        change = own("orc_annualized_capital_cost") + own("orc_cooling_cost_change")
        change -= own("orc_net_power") * costing.orc_ele_price * hours / 1000.0
        pairs.append(("ORC's gain", change, own("orc_total_annualized_cost_change")))
    if has("work_target"):
        turbine = one.turbine_result
        work = turbine.mech_eff * sum(
            stage.mass_flow_in * (stage.enthalpy_in - stage.enthalpy_out)
            for stage in turbine.stages
        )
        steam = list(one.hot_utilities)[turbine.stages[0].source_index].name
        (fuel,) = (_at(u.price, i) for u in zone.hot_utilities if u.name == steam)
        worth = work * (power.ele_price - fuel)
        pairs.append(("turbine's work", work, own("work_target")))
        pairs.append(
            ("turbine's worth", worth * hours / 1000.0, own("power_value_change"))
        )
    if has("exergy_des_min"):
        net = abs(own("exergy_sources") - own("exergy_sinks"))
        curve = abs(own("exergy_req_min") - own("exergy_des_min"))
        pairs.append(("net exergy", net, curve))
    return gaps + [f"{name} {a:.2f} for {b:.2f}" for name, a, b in pairs if _off(a, b)]


def _machine_heat(one, i: int) -> float:
    """What a heat pump gives (kW) beyond the heat it takes."""
    return sum(_at(s.heat_flow, i) for s in one.hpr_hot_streams) - sum(
        _at(s.heat_flow, i) for s in one.hpr_cold_streams
    )


def _retrofit_gaps(machine) -> list[str]:
    """What a retrofit's machine gives must be the heat and the work it takes."""
    given = machine.heat_delivered
    taken = machine.process_heat_absorbed + machine.ambient_heat + machine.work
    pairs = (("machine", taken, given), ("COP", machine.cop * machine.work, given))
    return [f"{name} {a:.2f} for {b:.2f}" for name, a, b in pairs if _off(a, b)]


def _network_gaps(problem, network) -> list[str]:
    """A network must serve every stream and be billed for the utilities it uses."""
    zone = problem.master_zone
    # A utility of type Both has a price on each side.
    prices = {f"Hot Utility.{u.name}": u.price for u in zone.hot_utilities} | {
        f"Cold Utility.{u.name}": u.price for u in zone.cold_utilities
    }
    loads = dict([*zone.hot_streams.items(), *zone.cold_streams.items()])
    gaps, bill = [], 0.0
    for i in range(len(problem.period_ids)):
        heat = 0.0
        served = dict.fromkeys(loads, 0.0)
        for exchanger in network.exchangers:
            duty = exchanger.period_states[i].duty
            for end, sign in (
                (exchanger.source_stream, 1.0),
                (exchanger.sink_stream, -1.0),
            ):
                if end in served:
                    served[end] += duty
                if end in prices:
                    heat += sign * duty
                    bill += _at(zone.weights, i) * duty * _at(prices[end], i)
        gaps += [
            f"{name} gets {served[name]:.2f} of {_at(stream.heat_flow, i):.2f}"
            for name, stream in loads.items()
            if _off(served[name], _at(stream.heat_flow, i))
        ]
        need = sum(_at(s.heat_flow, i) for s in zone.cold_streams) - sum(
            _at(s.heat_flow, i) for s in zone.hot_streams
        )
        if _off(heat, need):
            gaps.append(f"utilities give {heat:.2f} of {need:.2f}")
    bill *= zone.config.costing.annual_op_time / 1000.0
    if _off(bill, network.utility_cost):
        gaps.append(f"bill {bill:.0f} for {network.utility_cost:.0f}")
    return gaps


def _zone(problem, address):
    zone = problem.master_zone
    for name in address.split("/") if address else ():
        zone = zone.subzones[name]
    return zone


def _off(a: float, b: float) -> bool:
    if not np.isfinite([a, b]).all():
        return True
    return abs(a - b) > 1e-3 * max(1.0, abs(a), abs(b))


def _at(quantity, period: int) -> float:
    """``quantity`` in ``period``, whether it is one number or one per period."""
    if quantity is None:
        return 0.0
    values = np.atleast_1d(np.asarray(getattr(quantity, "value", quantity), float))
    return float(values[min(period, values.size - 1)])
