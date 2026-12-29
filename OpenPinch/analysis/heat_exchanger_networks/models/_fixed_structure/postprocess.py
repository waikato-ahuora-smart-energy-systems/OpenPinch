"""Post-processing: solved duties, areas and costs per exchanger and period."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ....heat_transfer import chen_lmtd, log_mean_temperature_difference
from ...costing import area_cost, utility_cost
from ...solver.piecewise import (
    duty_aligned_area_contributions,
    utility_thermal_profile,
)
from ..thermal_profiles import ThermalProfile
from .areas import existing_unit_limit
from .common import (
    _numeric,
    _utility_name,
)
from .objective import (
    _added_area_costs,
    _utility_price,
)
from .preprocessing import (
    _utility_htc,
    stream_profile,
    utility_profile,
    utility_side_temperatures,
)
from .spec import (
    HEATER,
    ExchangerPeriodResult,
    ExchangerResult,
)


def _required_area(duty: float, coefficient: float, theta_1, theta_2) -> float:
    if duty <= 0.0:
        return 0.0
    lmtd = log_mean_temperature_difference(theta_1, theta_2)
    if lmtd <= 0.0:
        return math.inf
    return duty / (coefficient * lmtd)


def _activity_floor(owner, *loads: float) -> float:
    """The duty (kW) under which an exchanger between streams of ``loads``
    is idle: 1e-4 of the smaller load, never under the model's tolerance. A
    floor on the largest stream of the problem took a small stream's
    exchangers beside a large one for idle (5 kW beside 50,000 kW)."""
    smallest = min((abs(float(load)) for load in loads), default=0.0)
    return max(float(owner.tol), 1e-4 * smallest)


def post_process_fixed_structure(owner) -> None:
    """Read the solution into plain exchanger results and cost totals."""

    value = _numeric
    spec = owner.spec
    period_ids = [str(p) for p in owner.period_ids]

    owner.recovery_results = []
    for r, match in enumerate(spec.recovery):
        periods = []
        # Every period has slices where one has: the unit's area is read off
        # them, and a stream may have one segment left in a period.
        sliced = any(
            hot[match.hot].segmented or cold[match.cold].segmented
            for hot, cold in zip(owner.hot_profiles, owner.cold_profiles)
        )
        for n in range(owner.N_periods):
            hot = owner.hot_profiles[n][match.hot]
            cold = owner.cold_profiles[n][match.cold]
            duty = value(owner.q_r[n][r])
            active = duty > _activity_floor(
                owner, owner.hot_load[n][match.hot], owner.cold_load[n][match.cold]
            )
            theta_1, theta_2 = (value(t) for t in owner.theta_r[n][r])
            x = value(owner.x[n][r])
            y = value(owner.y[n][r])
            th_in = value(owner.th_in[n][match.hot][match.stage])
            tc_in = value(owner.tc_in[n][match.cold][match.stage])
            if owner.recovery_idle[n][r]:
                # An idle match holds no approach: its streams pass at this.
                theta_1 = theta_2 = th_in - tc_in
            slices: tuple = ()
            if active and sliced:
                slices = _enhanced(
                    _slices(
                        hot.piecewise(max(x, 1e-9)),
                        cold.piecewise(max(y, 1e-9)),
                        duty,
                        th_in,
                        tc_in,
                        period_ids[n],
                    ),
                    _enhancement(owner, "recovery", r),
                )
            periods.append(
                ExchangerPeriodResult(
                    duty=duty if active else 0.0,
                    active=active,
                    approach=(theta_1, theta_2),
                    source_inlet=th_in,
                    source_outlet=value(owner.t_hx[n][r]),
                    sink_inlet=tc_in,
                    sink_outlet=value(owner.t_cy[n][r]),
                    required_area=(
                        sum(s.area for s in slices)
                        if slices
                        else _required_area(
                            duty if active else 0.0,
                            owner.recovery_U[n][r],
                            theta_1,
                            theta_2,
                        )
                    ),
                    source_split=x,
                    sink_split=y,
                    slices=slices,
                )
            )
        area, added = _reported_area(owner, spec.recovery_areas, r, periods, "recovery")
        owner.recovery_results.append(
            ExchangerResult(
                periods=periods,
                area=area,
                added_area=added,
                capital_cost=_capital(
                    area, owner.unit_cost[0], owner.A_coeff[0], owner.A_exp[0]
                ),
            )
        )

    owner.utility_results = []
    for e, match in enumerate(spec.utilities):
        periods = []
        sliced = any(
            stream_profile(owner, n, match).segmented for n in range(owner.N_periods)
        )
        for n in range(owner.N_periods):
            profile = stream_profile(owner, n, match)
            own = utility_profile(owner, n, match)
            duty = value(owner.q_u[n][e])
            active = duty > _activity_floor(owner, profile.total)
            theta_1, theta_2 = (value(t) for t in owner.theta_u[n][e])
            stream_in = value(owner.utility_in[n][e])
            stream_out = value(owner.utility_out[n][e])
            fraction = None
            if own is None:
                util_in, util_out = utility_side_temperatures(owner, n, e)
                utility_curve = None
            else:
                fraction = duty / own.total if active else 0.0
                util_in, util_out = own.supply, own.target
                # An idle unit has no profile: its segments carry nothing.
                utility_curve = own.piecewise(fraction) if active else None
            if owner.utility_idle[n][e]:
                # An idle unit holds no approach: its stream passes at this.
                theta_1, theta_2 = (
                    (util_in - stream_out, util_out - stream_in)
                    if match.side == HEATER
                    else (stream_in - util_out, stream_out - util_in)
                )
            slices = ()
            if active and (sliced or own is not None):
                if utility_curve is None:
                    utility_curve = utility_thermal_profile(
                        identity=_utility_name(owner, match.side, match.utility),
                        inlet_temperature=util_in,
                        outlet_temperature=util_out,
                        duty=duty,
                        heat_transfer_coefficient=_utility_htc(owner, n, match),
                    )
                stream_curve = profile.piecewise()
                if match.side == HEATER:
                    slices = _slices(
                        utility_curve,
                        stream_curve,
                        duty,
                        util_in,
                        stream_in,
                        period_ids[n],
                    )
                else:
                    slices = _slices(
                        stream_curve,
                        utility_curve,
                        duty,
                        stream_in,
                        util_in,
                        period_ids[n],
                    )
                slices = _enhanced(slices, _enhancement(owner, "utility", e))
            source, sink = (
                ((util_in, util_out), (stream_in, stream_out))
                if match.side == HEATER
                else ((stream_in, stream_out), (util_in, util_out))
            )
            periods.append(
                ExchangerPeriodResult(
                    duty=duty if active else 0.0,
                    active=active,
                    approach=(theta_1, theta_2),
                    source_inlet=source[0],
                    source_outlet=source[1],
                    sink_inlet=sink[0],
                    sink_outlet=sink[1],
                    required_area=(
                        sum(s.area for s in slices)
                        if slices
                        else _required_area(
                            duty if active else 0.0,
                            owner.utility_U[n][e],
                            theta_1,
                            theta_2,
                        )
                    ),
                    utility_flow=fraction,
                    slices=slices,
                )
            )
        area, added = _reported_area(owner, spec.utility_areas, e, periods, "utility")
        unit, coeff, exponent = (
            (owner.hu_unit_cost[0], owner.hu_coeff[0], owner.hu_exp[0])
            if match.side == HEATER
            else (owner.cu_unit_cost[0], owner.cu_coeff[0], owner.cu_exp[0])
        )
        owner.utility_results.append(
            ExchangerResult(
                periods=periods,
                area=area,
                added_area=added,
                capital_cost=_capital(area, unit, coeff, exponent),
            )
        )

    weights = [float(w) for w in owner.period_weights]
    weight_sum = sum(weights) or 1.0
    owner.operating_cost_by_period = [
        sum(
            _solved_utility_cost(owner, n, e, result)
            for e, result in enumerate(owner.utility_results)
        )
        for n in range(owner.N_periods)
    ]
    owner.utility_cost_value = (
        sum(w * c for w, c in zip(weights, owner.operating_cost_by_period)) / weight_sum
    )
    owner.capital_cost_value = sum(
        result.capital_cost for result in owner.recovery_results + owner.utility_results
    )
    owner.TAC = owner.utility_cost_value + owner.capital_cost_value
    owner.total_area = sum(
        result.area for result in owner.recovery_results + owner.utility_results
    )
    if owner.minimisation_goal == "rating":
        owner.rating_allowances = _rating_allowances(owner)
    elif owner.minimisation_goal != "retrofit":
        owner.rating_allowances = _enhanced_allowances(owner)
    if owner.minimisation_goal == "retrofit":
        owner.area_values = _area_values(owner)
        owner.rating_allowances = _rating_allowances(owner)
        for side, index in owner.rating_terms:
            result = (
                owner.recovery_results if side == "recovery" else owner.utility_results
            )[index]
            result.limit_share = _limit_share(owner, side, index, result)
        owner.retrofit_capital_value = float(
            sum(
                _added_area_costs(
                    owner,
                    [result.added_area for result in owner.recovery_results],
                    [result.added_area for result in owner.utility_results],
                )
            )
        )


def _area_values(owner) -> dict[tuple[str, int], float] | None:
    """Each installed unit's area value, keyed ``(side, index)``: what
    one more m2 of installed area would save in the objective ($/y per m2),
    the sum over periods of its cap's dual times the cap's slope in area.
    A cap on slices (``thetas`` ``None``) is in m2 already, so its slope is
    its factor. ``None`` when the solver reported no duals."""

    read = getattr(owner.m, "dual", None)
    if read is None:
        return None
    values = {}
    for key, caps in owner.area_caps.items():
        total = 0.0
        for constraint, factor, thetas, mean in caps:
            dual = read(constraint)
            if dual is None:
                return None
            if thetas is None:
                total += abs(dual) * float(factor)
                continue
            theta_1, theta_2 = (max(_numeric(t), 1e-6) for t in thetas)
            total += abs(dual) * float(factor) * mean(theta_1, theta_2)
        values[key] = total
    return values


def _enhanced_allowances(owner) -> dict[tuple[str, int], float]:
    """Each designed unit's enhancement factor, keyed ``(side, index)``, as
    verification sizes at the base coefficient; empty with no enhanced unit.
    A unit's slices already carry its factor (``_enhanced``)."""

    return {
        (side, index): factor
        for side, results in (
            ("recovery", owner.recovery_results),
            ("utility", owner.utility_results),
        )
        for index, result in enumerate(results)
        if (factor := _enhancement(owner, side, index)) != 1.0
        and not any(period.slices for period in result.periods)
    }


def _rating_allowances(owner) -> dict[tuple[str, int], float]:
    """How much more area verification needs than the model's cap for each
    installed unit, keyed ``(side, index)``: the largest, over its active
    periods, of the required area verification sizes (exact LMTD, or summed
    slice areas) over the area the cap needs at that duty (duty over the
    cap's factor and mean), at least 1, times a rating's area tolerance
    widening. The cap's cube-root mean is
    a little over the exact one, so an installed area can carry more duty than
    exact sizing allows. A cap on slices (``thetas`` ``None``) needs the
    reported slices' areas at Chen's LMTD, times its factor."""

    allowances = {}
    # A rating's caps hold the installed areas widened by its area tolerance
    # and an enhanced unit's factor, as verification sizes at the base
    # coefficient (a retrofit judges its widening apart). An enhanced unit's
    # slices already carry its factor (``_enhanced``).
    rating = getattr(owner, "minimisation_goal", None) == "rating"
    widen = 1.0
    if rating:
        widen += float(getattr(owner.spec, "area_tolerance", 0.0) or 0.0)
    for (side, index), terms in owner.rating_terms.items():
        results = (
            owner.recovery_results if side == "recovery" else owner.utility_results
        )
        sliced = any(p.slices for p in results[index].periods)
        enhancement = _enhancement(owner, side, index) if rating and not sliced else 1.0
        worst = 1.0
        for term, period in zip(terms, results[index].periods, strict=True):
            if not period.active or period.duty <= 0.0:
                continue
            capped = _capped_area(term, period)
            if capped > 0.0:
                worst = max(worst, period.required_area / capped)
        allowances[(side, index)] = worst * widen * enhancement
    return allowances


def _capped_area(term, period) -> float:
    """The area a cap (``term``, from ``rating_terms``) needs for the
    period's duty: the duty over its factor and mean, or, for a cap on
    slices, their area at Chen's LMTD times its factor."""

    factor, thetas, mean = term
    if thetas is None:
        return float(factor) * _chen_slice_area(period.slices)
    theta_1, theta_2 = (max(float(t), 1e-6) for t in period.approach)
    return period.duty / (float(factor) * mean(theta_1, theta_2))


def _limit_share(owner, side: str, index: int, result: ExchangerResult) -> float:
    """The largest share of an existing unit's area limit that one of its
    periods uses (``ExchangerResult.limit_share``). The limit is the solve's
    own: installed area widened, any added area, and the unit's enhancement
    factor, which its slices carry already (``_enhanced``)."""

    installed, added = (
        (owner.spec.recovery_areas, owner.added_area_r)
        if side == "recovery"
        else (owner.spec.utility_areas, owner.added_area_u)
    )
    sliced = any(period.slices for period in result.periods)
    limit = existing_unit_limit(
        owner,
        float(installed[index]),
        _numeric(added[index]),
        1.0 if sliced else _enhancement(owner, side, index),
    )
    used = (
        _capped_area(term, period)
        for term, period in zip(
            owner.rating_terms[(side, index)], result.periods, strict=True
        )
        if period.active and period.duty > 0.0
    )
    return max(used, default=0.0) / limit if limit > 0.0 else 0.0


def _chen_slice_area(slices) -> float:
    """The summed area of ``slices`` at Chen's LMTD of each slice's end
    approaches, as the solver sizes them (``_slice_area``)."""

    total = 0.0
    for piece in slices:
        theta_1 = max(piece.hot_inlet_temperature - piece.cold_outlet_temperature, 1e-6)
        theta_2 = max(piece.hot_outlet_temperature - piece.cold_inlet_temperature, 1e-6)
        total += piece.duty / (piece.overall_htc * chen_lmtd(theta_1, theta_2))
    return total


# A solve that adds less (m2) leaves a unit as it is.
_ENLARGED = 1e-3


def _added_area(owner, installed: float, index: int, periods, side: str) -> float:
    """The area a retrofit adds to an existing unit of ``installed`` m2.

    A unit the solve enlarged gets what its periods need on the exact mean,
    as a new unit does, beyond its installed area at the tolerance it is
    rated with, up to the cap on added area. The solver's own figure is on an
    approximate mean, a third over where one end is tight (review finding
    G-HENR-9); it only tells whether the unit was enlarged.
    """

    solved = _numeric(
        (owner.added_area_r if side == "recovery" else owner.added_area_u)[index]
    )
    if solved < _ENLARGED:
        return max(0.0, solved)
    needed = _design_area(periods, _enhancement(owner, side, index))
    added = max(0.0, needed - installed * (1.0 + float(owner.spec.area_tolerance)))
    fraction = owner.spec.max_added_area_fraction
    return added if fraction is None else min(added, float(fraction) * installed)


def _reported_area(
    owner, installed: Mapping[int, float], index: int, periods, side: str
) -> tuple[float, float]:
    """A unit's reported area and the part of it a retrofit adds.

    Rating reports the installed area. A retrofit reports an existing unit's
    installed area plus any area it adds (``_added_area``), and a new unit's
    design area, all of it added.
    """

    goal = owner.minimisation_goal
    if goal == "rating":
        # A slice cap keeps room for the solver's rounded kinks, so the exact
        # slices can need a little more than installed; an exchanger may not
        # have less area than its slices.
        sliced = [p.required_area for p in periods if p.active and p.slices]
        return max([float(installed[index]), *sliced]), 0.0
    if goal == "retrofit" and index in installed:
        added = _added_area(owner, float(installed[index]), index, periods, side)
        return float(installed[index]) + added, added
    area = _design_area(periods, _enhancement(owner, side, index))
    return area, area if goal == "retrofit" else 0.0


def _solved_utility_cost(owner, n: int, e: int, result: ExchangerResult) -> float:
    period = result.periods[n]
    if not period.active:
        return 0.0
    return utility_cost(period.duty, price=_utility_price(owner, n, e))


def _at_solver_heat(curve, side: str, temperature: float) -> float:
    """The temperature at which ``curve``'s exact profile holds the heat the
    solver's rounded kinks give ``temperature``.

    Slices are cut on the exact profile; an inlet just past a kink holds a
    little more heat there than the solver saw, and the solved duty would
    overrun the profile (review finding 27).
    """
    import numpy as np

    profile = ThermalProfile.from_piecewise(side, curve)
    if not profile.segmented:
        return temperature
    # An array is rounded as a solver expression is; a number is exact.
    heat = float(profile.heat(np.array([temperature]))[0])
    return profile.temperature_at(heat)


def _slices(hot_curve, cold_curve, duty, hot_inlet, cold_inlet, period):
    hot_inlet = _at_solver_heat(hot_curve, "hot", hot_inlet)
    cold_inlet = _at_solver_heat(cold_curve, "cold", cold_inlet)
    return duty_aligned_area_contributions(
        hot_curve,
        cold_curve,
        duty=duty,
        hot_inlet_temperature=min(max(hot_inlet, _low(hot_curve)), _high(hot_curve)),
        cold_inlet_temperature=min(
            max(cold_inlet, _low(cold_curve)), _high(cold_curve)
        ),
        period=period,
        tolerance=1e-6,
    )


def _enhancement(owner, side: str, index: int) -> float:
    """Unit ``index``'s enhancement factor on ``side`` (1 without inserts)."""

    enhanced = getattr(
        owner.spec,
        "enhanced_recovery" if side == "recovery" else "enhanced_utilities",
        {},
    )
    return float(enhanced.get(index, 1.0))


def _enhanced(slices: tuple, factor: float) -> tuple:
    """``slices`` at a unit's enhanced coefficient: inserts raise each
    slice's overall coefficient by ``factor`` and cut its area by it, so an
    enhanced unit's slices fit the area installed, as the model capped it."""

    if factor == 1.0:
        return slices
    return tuple(
        s.model_copy(
            update={"overall_htc": s.overall_htc * factor, "area": s.area / factor}
        )
        for s in slices
    )


def _low(curve) -> float:
    return float(min(curve.temperatures_in[0], curve.temperatures_out[-1]))


def _high(curve) -> float:
    return float(max(curve.temperatures_in[0], curve.temperatures_out[-1]))


def _design_area(
    periods: Sequence[ExchangerPeriodResult], enhancement: float = 1.0
) -> float:
    """Common design area: the largest area any period needs (exact LMTD).

    An enhanced unit needs its area over ``enhancement``; its slices already
    carry the factor (``_enhanced``).
    Periods needing less run with a bypass. The solver's Chen-LMTD area is
    only used inside the optimisation, so reported areas agree across
    objectives.
    """

    if not any(p.active for p in periods):
        return 0.0
    return max(
        p.required_area if p.slices else p.required_area / enhancement for p in periods
    )


def _capital(area: float, unit, coeff, exponent) -> float:
    """An exchanger's unit cost and area cost (``costing.area_cost``)."""
    if area <= 0.0:
        return 0.0
    return float(unit) + area_cost(float(coeff), float(exponent), [area])
