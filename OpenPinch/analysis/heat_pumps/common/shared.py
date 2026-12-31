"""Shared helpers for heat pump and refrigeration targeting."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

import CoolProp.CoolProp as _coolprop
import numpy as np

import OpenPinch.analysis.targeting.cascade as _cascade

from ....analysis.economics import (
    compute_annual_capital_cost,
    compute_annual_energy_cost,
    simple_payback,
)
from ....contracts.hpr import HPREvaluationMode
from ....domain.configuration import tol as _tol
from ....domain.fluids import build_coolprop_abstract_state, critical_point
from ....domain.stream_collection import StreamCollection, StreamCollectionNumericView
from ....domain.value import Value
from ..cycles.cascade_vapour_compression_cycle import cascade_link_approaches
from ..cycles.limits import CycleLimits
from ..optimisation_adapter import (
    build_hpr_accounting as _build_hpr_accounting,
)
from ..optimisation_adapter import (
    normalise_hpr_penalty_terms as _normalise_hpr_penalty_terms,
)
from ..optimisation_adapter import (
    relative_feasibility_penalty as _relative_feasibility_penalty,
)
from . import plotting as _plotting
from . import streams as _streams
from .air import (
    CascadeWithAir,
    cascade_with_air,
)
from .air import (
    ambient_sink_temperature as _ambient_sink_temperature,
)
from .air import (
    ambient_source_temperature as _ambient_source_temperature,
)
from .air import (
    cooling_water_sink_temperature as _cooling_water_sink_temperature,
)
from .air import (
    process_air_sink_temperature as _process_air_sink_temperature,
)
from .air import (
    process_air_source_temperature as _process_air_source_temperature,
)
from .air import (
    utility_bands as _utility_bands,
)
from .air import (
    water_sink_temperature as _water_sink_temperature,
)
from .bill import UtilityCharge
from .bundles import (
    LONGEST_PAYBACK,
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetInputs,
    HPRBackendResult,
    HPRParsedState,
    HPRThermoArtifacts,
    SimulatedHPRAnnualizedCostAccounting,
    electricity_basis,
    fixes_heating_load,
)
from .capital import CompressorDuty, MachineComponents, installed_capital
from .machine_capital import machine_components, process_side_areas

# The family whose motor law prices a Carnot machine's work: water and
# hydrocarbon compressor prices include their motors.
_CARNOT_MOTOR_FLUID = "R134a"

__all__ = [
    "SUBCRITICAL_CONDENSING_MARGIN_K",
    "NEGLIGIBLE_USEFUL_DUTY_FRACTION",
    "cap_stage_condensing_temperatures",
    "subcritical_stage_condensing_temperatures",
    "is_negligible_useful_duty",
    "condensing_temperature_search_range",
    "cycle_limits",
    "floor_stage_evaporating_temperatures",
    "fit_cascade_stage_limits",
    "limit_parallel_pressure_ratios",
    "calc_simulated_hpr_annualized_costs",
    "hpr_penalty_cost_scale",
    "refrigeration_allowance",
    "refrigeration_load",
    "heating_allowance",
    "calc_carnot_heat_engine_eta",
    "calc_carnot_heat_pump_cop",
    "compute_entropic_mean_temperature",
    "evaluate_carnot_hpr_result",
    "evaluate_vapour_hpr_result",
    "validate_vapour_hp_refrigerant_ls",
    "post_solve_error",
]


def _cycle_penalty(
    *,
    args: HeatPumpTargetInputs,
    cycle_penalty_terms: list[float] | None = None,
) -> float:
    """Return the dimensionless exact penalty rho * sum(r + r^2), r = g / Q_target.

    Violations are relative to the targeted duty, so the penalty is the same
    for a 10 kW and a 10 MW problem with the same relative shortfall. The
    linear part keeps it exact: leaving duty unserved never pays.
    """
    cycle_terms = np.maximum(
        np.asarray(_normalise_hpr_penalty_terms(cycle_penalty_terms), dtype=float),
        0.0,
    )
    if not cycle_terms.size:
        return 0.0
    return _relative_feasibility_penalty(
        cycle_terms / _penalty_duty_scale(args),
        rho=float(getattr(args, "rho_penalty", 10.0)),
    )


def _penalty_duty_scale(args: HeatPumpTargetInputs) -> float:
    """Return the duty (kW) that violations are measured against."""
    return max(abs(float(getattr(args, "Q_hpr_target", 0.0) or 0.0)), 1.0)


def hpr_penalty_cost_scale(args: HeatPumpTargetInputs) -> float:
    """Return the annual cost ($/y) that prices the feasibility penalty.

    This is what serving ``Q_hpr_target`` costs with no heat pump: the default
    hot utility (heat pumping) or default refrigeration, operating cost plus
    annualised capital. The capital part keeps the penalty in force when the
    electricity price or operating hours are zero. It is never below 1 $/y.
    """
    duty = _penalty_duty_scale(args)
    is_heat_pumping = getattr(args, "is_heat_pumping", True)
    ratio = (
        float(getattr(args, "heat_to_power_ratio", 0.0))
        if is_heat_pumping
        else float(getattr(args, "refrigeration_to_power_ratio", 0.0))
    )
    operating = compute_annual_energy_cost(
        duty,
        electricity_basis(args)[0] * max(ratio, 0.0),
        max(float(getattr(args, "annual_op_time", 0.0)), 0.0),
    )
    unit_capital = float(
        getattr(
            args,
            "hot_utility_capital_cost"
            if is_heat_pumping
            else "refrigeration_capital_cost",
            0.0,
        )
        or 0.0
    )
    capital = compute_annual_capital_cost(
        Value(duty * max(unit_capital, 0.0), "$"),
        getattr(args, "discount_rate", 0.05),
        getattr(args, "serv_life", 20.0),
    )
    total = float(operating.to("$/y").value) + float(capital.to("$/y").value)
    return max(total, 1.0)


def calc_simulated_hpr_annualized_costs(
    *,
    work: float,
    Q_ext_heat: float,
    Q_cooling_water: float,
    Q_refrigeration: float,
    machine_capital: Sequence[float],
    penalty_weight: float,
    args: HeatPumpTargetInputs,
    charge: UtilityCharge | None = None,
) -> SimulatedHPRAnnualizedCostAccounting:
    """Return unit-aware annualized cost accounting for simulated HPR candidates.

    The heat pump's installed capital is annualised unless
    ``args.hpr_capital_recovery`` is off. The capital of the default hot
    utility and refrigeration capacity the design still needs is annualised
    too unless ``args.utility_capital_recovery`` is off, so a heat pump that
    displaces utility capacity is credited for it. The utilities cost their
    ``charge``, or without one their duties at the price ratios.
    """
    annual_hours = max(float(args.annual_op_time), 0.0)
    ele_price = max(float(args.ele_price), 0.0)
    # The heating outside a heat pump's target is served by hot utility in
    # every design, so the costs cover the whole process's heating.
    Q_ext_heat = float(Q_ext_heat) + float(getattr(args, "untargeted_heating", 0.0))
    operating_cost = compute_annual_energy_cost(work, ele_price, annual_hours)
    if charge is not None:
        operating_cost += Value(charge.cost * annual_hours, "$/y")
    else:
        # A utility sold for a credit has a price, and so a ratio, below 0.
        unit, _ = electricity_basis(args)
        for duty, ratio in (
            (Q_ext_heat, args.heat_to_power_ratio),
            (Q_cooling_water, args.cooling_water_to_power_ratio),
            (Q_refrigeration, args.refrigeration_to_power_ratio),
        ):
            operating_cost += compute_annual_energy_cost(
                duty, unit * float(ratio), annual_hours
            )
    operating_cost = operating_cost.to("$/y")

    machine_capital = tuple(float(capital) for capital in machine_capital)
    machine_annualized_capital = tuple(
        float(
            compute_annual_capital_cost(
                Value(capital, "$"), args.discount_rate, args.serv_life
            )
            .to("$/y")
            .value
        )
        if getattr(args, "hpr_capital_recovery", True)
        else 0.0
        for capital in machine_capital
    )
    capital_cost = Value(sum(machine_capital), "$")
    annualized_capital = Value(sum(machine_annualized_capital), "$/y")
    # The hot utility and refrigeration plant are separate assets, each sized
    # for its own peak, so they are annualised and reported separately.
    hot_utility_annualized_capital = _annualized_utility_capital(
        Q_ext_heat, getattr(args, "hot_utility_capital_cost", 0.0), args
    )
    refrigeration_annualized_capital = _annualized_utility_capital(
        Q_refrigeration, getattr(args, "refrigeration_capital_cost", 0.0), args
    )
    utility_annualized_capital = (
        hot_utility_annualized_capital + refrigeration_annualized_capital
    ).to("$/y")
    total_annualized = (
        operating_cost + annualized_capital + utility_annualized_capital
    ).to("$/y")
    # The dimensionless penalty is priced at the no-heat-pump annual cost of
    # the targeted service, so it is in $/y on the same scale as real costs.
    feasibility_penalty = Value(
        float(penalty_weight) * hpr_penalty_cost_scale(args), "$/y"
    )

    return SimulatedHPRAnnualizedCostAccounting(
        hpr_operating_cost=operating_cost,
        hpr_capital_cost=capital_cost,
        hpr_annualized_capital_cost=annualized_capital,
        hpr_hot_utility_annualized_capital_cost=hot_utility_annualized_capital,
        hpr_refrigeration_annualized_capital_cost=refrigeration_annualized_capital,
        hpr_utility_annualized_capital_cost=utility_annualized_capital,
        hpr_total_annualized_cost=total_annualized,
        feasibility_penalty=feasibility_penalty,
        hpr_machine_capital_costs=machine_capital,
        hpr_machine_annualized_capital_costs=machine_annualized_capital,
    )


def _annualized_utility_capital(
    duty: float,
    unit_capital_cost: float,
    args: HeatPumpTargetInputs,
) -> Value:
    """Annualise the installed capital of one default-utility capacity."""
    if not getattr(args, "utility_capital_recovery", True):
        return Value(0.0, "$/y")
    capital = Value(
        max(float(duty), 0.0) * max(float(unit_capital_cost), 0.0),
        "$",
    )
    return compute_annual_capital_cost(capital, args.discount_rate, args.serv_life).to(
        "$/y"
    )


def refrigeration_allowance(args: HeatPumpTargetInputs) -> float:
    """Return the default refrigeration the untargeted cooling needs on its own.

    With a load fraction below 1, refrigeration targets the coldest
    ``Q_hpr_target`` of the cooling. The warmer rest may itself need some
    default refrigeration (when it is below the cooling-water level); that is
    not a shortfall of the design, so it is not penalised. The rest's need is
    the full cooling's need less the target, on the same cascade the designs
    are evaluated on: cascading the rest alone puts the split temperature on
    the problem table, whose rounding on a near-isothermal profile would
    leave a design that serves its whole target a fraction of a watt short.
    Computed once and stored on ``args``.
    """
    if getattr(args, "is_heat_pumping", True):
        return 0.0
    cached = getattr(args, "refrigeration_allowance", None)
    if cached is not None:
        return float(cached)
    allowance = max(_refrigeration_need(args) - float(args.Q_hpr_target), 0.0)
    try:
        args.refrigeration_allowance = allowance
    except (AttributeError, TypeError, ValueError):
        pass
    return allowance


def refrigeration_load(args: HeatPumpTargetInputs) -> float:
    """Return the cooling a refrigerator must serve: its target, or all that
    air and cooling water leave where that is less."""
    return min(_refrigeration_need(args), float(args.Q_hpr_target))


def _refrigeration_need(args: HeatPumpTargetInputs) -> float:
    """The cooling left with no machine, after air and cooling water."""
    return float(
        _evaporator_cascade(
            args.bckgrd_hot_streams, StreamCollection(), args
        ).Q_ext_bottom
    )


def heating_allowance(args: HeatPumpTargetInputs) -> float:
    """Return the hot utility the untargeted heating needs on its own.

    The heat pump counterpart of ``refrigeration_allowance``, used when
    ``args.enforce_heating_duty`` asks a heat pump to serve its whole
    ``Q_hpr_target``: the full heating's hot utility less the target, on the
    same cascade the designs are evaluated on. Computed once and stored on
    ``args``.
    """
    cached = getattr(args, "heating_allowance", None)
    if cached is not None:
        return float(cached)
    full_need = _condenser_cascade(
        StreamCollection(), args.bckgrd_cold_streams, args
    ).Q_ext_top
    allowance = max(float(full_need) - float(args.Q_hpr_target), 0.0)
    try:
        args.heating_allowance = allowance
    except (AttributeError, TypeError, ValueError):
        pass
    return allowance


def annual_emissions(
    *,
    work: float,
    Q_ext_heat: float,
    Q_cooling_water: float,
    Q_refrigeration: float,
    args: HeatPumpTargetInputs,
    charge: UtilityCharge | None = None,
) -> Value:
    """The CO2 (t/y) a design's utilities emit over the operating year: its
    electricity, the hot utility it leaves (with the untargeted heating, as
    its costs count it), its cooling water and default refrigeration, each
    at its emission factor (kg/kWh); with a ``charge``, what that counts for
    the utilities."""
    hours = max(float(getattr(args, "annual_op_time", 0.0)), 0.0)
    power = max(float(work), 0.0) * float(getattr(args, "ele_emission_factor", 0.0))
    if charge is not None:
        return Value((power + charge.emissions) * hours / 1000.0, "t/y")
    heating = float(Q_ext_heat) + float(getattr(args, "untargeted_heating", 0.0))
    kg_per_hour = (
        power
        + max(heating, 0.0) * float(getattr(args, "heat_emission_factor", 0.0))
        + max(float(Q_cooling_water), 0.0)
        * float(getattr(args, "cooling_water_emission_factor", 0.0))
        + max(float(Q_refrigeration), 0.0)
        * float(getattr(args, "refrigeration_emission_factor", 0.0))
    )
    return Value(kg_per_hour * hours / 1000.0, "t/y")


def no_heat_pump_costs(
    args: HeatPumpTargetInputs,
) -> SimulatedHPRAnnualizedCostAccounting:
    """The yearly costs of the process with no heat pump: its heating and cooling
    on the same cascades the designs are evaluated on, with no machine streams,
    priced as a design is, with the boiler and the chiller where their capital
    counts."""
    cond = _condenser_cascade(StreamCollection(), args.bckgrd_cold_streams, args)
    evap = _evaporator_cascade(args.bckgrd_hot_streams, StreamCollection(), args)
    return calc_simulated_hpr_annualized_costs(
        work=0.0,
        Q_ext_heat=cond.Q_ext_top,
        Q_cooling_water=_to_ambient(cond, evap),
        Q_refrigeration=evap.Q_ext_bottom,
        machine_capital=[],
        penalty_weight=0.0,
        args=args,
        charge=_utility_charge(cond, evap, args),
    )


def no_heat_pump_operating_cost(args: HeatPumpTargetInputs) -> Value:
    """The operating cost ($/y) of the process with no heat pump. Payback's
    saving is measured against it."""
    return no_heat_pump_costs(args).hpr_operating_cost


def _payback(
    costs: SimulatedHPRAnnualizedCostAccounting,
    args: HeatPumpTargetInputs,
    *,
    steering: bool = False,
) -> tuple[float, float]:
    """A design's payback in years, its $/y penalty off its annual saving on
    the operating cost with no heat pump (as ``_payback_year`` takes a shared
    machine's), and the years of it that the penalty makes.

    Infinite where the design saves nothing: no heat pump target (decided
    2026-12-14). Where only the penalty keeps it from paying it is
    ``LONGEST_PAYBACK`` or more, the more the further the penalty is above
    the saving, which leads the search to designs that serve their load; the
    final check refuses it (``reject_penalised_design``).

    ``steering`` a search of few evaluations, the penalty is added as years at
    the service life. Off the saving it makes a cliff, which such a search does
    not get over to the designs that serve their load."""
    capital = float(costs.hpr_capital_cost.to("$").value)
    saving = float(no_heat_pump_operating_cost(args).to("$/y").value) - float(
        costs.hpr_operating_cost.to("$/y").value
    )
    penalty = float(costs.feasibility_penalty.to("$/y").value)
    alone = simple_payback(capital, saving)
    if penalty <= 0.0 or not np.isfinite(alone):
        return alone, 0.0
    if steering:
        added = penalty / hpr_penalty_cost_scale(args) * float(args.serv_life)
        return alone + added, added
    if penalty < saving:
        years = min(simple_payback(capital, saving - penalty), LONGEST_PAYBACK)
    else:
        above = (penalty - saving) / hpr_penalty_cost_scale(args)
        years = LONGEST_PAYBACK * (1.0 + above)
    years = max(years, alone)
    return years, years - alone


def _condenser_cascade(condensers, background, args) -> CascadeWithAir:
    """The heating that ``condensers`` leave of the ``background``. Air beside
    the process (warming a cold process stream) stands off it by its own
    contribution, air beside the machine (taking condenser heat) by both (review
    of #607). A case with a ``bill`` warms its process with its own utilities
    alone, with a machine as without one."""
    return _cascade_air_duties(
        condensers,
        background,
        args,
        None if getattr(args, "bill", None) else _process_air_source_temperature(args),
        _ambient_sink_temperature(args),
        _water_sink_temperature(args),
        water_first=True,
        T_background=args.T_cold,
    )


def _evaporator_cascade(background, evaporators, args) -> CascadeWithAir:
    """The cooling that ``evaporators`` leave of the ``background``. The case's
    own utilities take it where it has a ``bill``: ``Q_ext_bottom`` is then what
    no water or air can, ``Q_cooling_water`` the rest, and outside air, which is
    none of them, cools none of the process."""
    bill = getattr(args, "bill", None)
    cooling = _cascade_air_duties(
        background,
        evaporators,
        args,
        _ambient_source_temperature(args),
        None if bill else _process_air_sink_temperature(args),
        None if bill else _cooling_water_sink_temperature(args),
        T_background=args.T_hot,
    )
    if bill is None or args.enforce_cooling_duty:
        return cooling
    too_cold = bill.too_cold(cooling)
    return replace(
        cooling,
        Q_ext_bottom=too_cold,
        Q_cooling_water=max(cooling.Q_ext_bottom - too_cold, 0.0),
    )


def _utility_charge(
    cond: CascadeWithAir, evap: CascadeWithAir, args: HeatPumpTargetInputs
) -> UtilityCharge | None:
    """What the case's utilities charge for a design's two cascades; ``None``
    where it has none, and the price ratios charge its duties."""
    bill = getattr(args, "bill", None)
    return None if bill is None else bill.charge(cond, evap)


def _to_ambient(cond: CascadeWithAir, evap: CascadeWithAir) -> float:
    """The heat (kW) that a design sends to cooling water or air."""
    return (
        evap.Q_cooling_water + evap.Q_air_sink + cond.Q_cooling_water + cond.Q_air_sink
    )


def _air_to_air(cond: CascadeWithAir, evap: CascadeWithAir) -> float:
    """Heat a machine draws from air and rejects to air.

    Air is on one side of a machine only: a source for its evaporators or a
    sink for its condensers. ``cond`` and ``evap`` are the condenser and the
    evaporator cascades; the air each places beside the process (air that
    warms a cold process stream, air that cools a hot one) is not the
    machine's.
    """
    return max(min(float(evap.Q_air_source), float(cond.Q_air_sink)), 0.0)


def _cascade_air_duties(
    hot_streams: StreamCollection,
    cold_streams: StreamCollection,
    args: HeatPumpTargetInputs,
    T_air_source: float | None,
    T_air_sink: float | None,
    T_cooling_water: float | None = None,
    *,
    water_first: bool = False,
    T_background: np.ndarray | None = None,
) -> CascadeWithAir:
    """Cascade the streams and let air, then any cooling water, cover what they can.

    On a utility background, the narrow steps of ``T_background`` are utility bands.
    The streams are collections or their numeric views.
    """
    if not _stream_count(hot_streams) and not _stream_count(cold_streams):
        return CascadeWithAir(0.0, 0.0, 0.0, 0.0)
    T, H_net = _cascade.net_heat_cascade(
        hot_streams, cold_streams, period_idx=args.period_idx
    )
    return cascade_with_air(
        T,
        H_net,
        T_air_source=T_air_source,
        T_air_sink=T_air_sink,
        T_cooling_water=T_cooling_water,
        utility_bands=(
            _utility_bands(T_background)
            if T_background is not None
            and getattr(args, "background_is_utility", False)
            else ()
        ),
        air=getattr(args, "ambient_air_enabled", True),
        water_first=water_first,
    )


def _stream_count(streams: StreamCollection | StreamCollectionNumericView) -> int:
    if isinstance(streams, StreamCollectionNumericView):
        return int(streams.cp.size)
    return len(streams)


# Refused whatever the objective (C-05): one that leaves capital out would rank
# such a machine as any other, and none can be built, priced or held to a budget.
INFINITE_CAPITAL_REASON = (
    "Heat pump candidate has infinite installed capital (an exchanger of "
    "infinite area)."
)


def _over_capital_budget(capital: float, args: HeatPumpTargetInputs) -> list:
    """The penalty term for installed capital over ``HPR_CAPITAL_BUDGET``: its
    relative excess as a share of the targeted duty, so it is penalised as a
    duty violation of that share is; none within the budget or with none."""
    budget = getattr(args, "capital_budget", None)
    if budget is None or capital <= float(budget):
        return []
    excess = (capital - float(budget)) / max(float(budget), 1.0)
    return [excess * _penalty_duty_scale(args)]


def _unserved_fixed_heating(
    Q_ext_heat: float, args: HeatPumpTargetInputs, Q_cond_total: np.ndarray
) -> list:
    """A Carnot heat pump's penalty term for the targeted heating it leaves
    to hot utility, where its load is fixed (``fixes_heating_load``); none
    otherwise.

    The condensers serve no more than their duty, so at least the target
    less ``Q_cond_total`` is unserved: the cascade's 1e-6 K grid can widen
    a level's 0.01 K span and credit it 1e-4 more (review 2026-12-16
    G-HPT-9).
    """
    if not fixes_heating_load(args) or not getattr(args, "is_heat_pumping", True):
        return []
    shortfall = float(args.Q_hpr_target) - float(np.sum(Q_cond_total))
    unserved = max(float(Q_ext_heat), shortfall)
    return [max(unserved - heating_allowance(args), 0.0)]


def evaluate_carnot_hpr_result(
    *,
    args: HeatPumpTargetInputs,
    state: HPRParsedState,
    w_net: float,
    w_hpr: float | list | np.ndarray,
    Q_cond_total: np.ndarray,
    Q_evap_total: np.ndarray,
    w_he: float | list | np.ndarray | None = None,
    heat_recovery: float | list | np.ndarray | None = None,
    cop_h: float | list | np.ndarray | None = None,
    eta_he: float | list | np.ndarray | None = None,
    Q_cond: np.ndarray | None = None,
    Q_evap: np.ndarray | None = None,
    Q_cond_he: np.ndarray | None = None,
    Q_evap_he: np.ndarray | None = None,
    penalty_terms: np.ndarray | None = None,
    debug: bool = False,
    artifact_mode: HPREvaluationMode = HPREvaluationMode.FINAL,
) -> HPRBackendResult:
    """Shared Carnot-family accounting, plotting, and result assembly.

    The search cascades the machine's levels as arrays; only the final
    result builds them as streams, which took half of each evaluation.
    """
    # A level of no span is widened by the stream itself (see
    # complete_core_state), so the search builds streams for it too.
    if (
        artifact_mode is HPREvaluationMode.SEARCH
        and abs(float(getattr(args, "dt_phase_change", 1.0))) > 1e-12
    ):
        hpr_streams = None
        condensers, evaporators = _streams.get_carnot_hpr_cycle_views(
            state.T_cond, Q_cond_total, state.T_evap, Q_evap_total, args
        )
        background_cold = args.bckgrd_cold_streams.segment_numeric_view(args.period_idx)
        background_hot = args.bckgrd_hot_streams.segment_numeric_view(args.period_idx)
    else:
        hpr_streams = _streams.get_carnot_hpr_cycle_streams(
            state.T_cond,
            Q_cond_total,
            state.T_evap,
            Q_evap_total,
            args,
        )
        condensers = hpr_streams.get_hot_utility_streams()
        evaporators = hpr_streams.get_cold_utility_streams()
        background_cold = args.bckgrd_cold_streams
        background_hot = args.bckgrd_hot_streams
    cond = _condenser_cascade(condensers, background_cold, args)
    evap = _evaporator_cascade(background_hot, evaporators, args)
    charge = _utility_charge(cond, evap, args)
    # Priced when its capital counts (total annualised cost, or a budget), as
    # vapour compression is: the work through the motor law, with no
    # compressor (a Carnot cycle has no fluid to size one on), and the process
    # and air exchangers on area. The search then builds the streams too.
    machine = None
    if "Carnot" in str(getattr(args, "hpr_type", "")) and (
        getattr(args, "objective", "auto") in ("total_annualised_cost", "payback")
        or getattr(args, "capital_budget", None) is not None
    ):
        if hpr_streams is None:
            hpr_streams = _streams.get_carnot_hpr_cycle_streams(
                state.T_cond, Q_cond_total, state.T_evap, Q_evap_total, args
            )
        machine = MachineComponents(
            compressors=(
                CompressorDuty(
                    fluid=_CARNOT_MOTOR_FLUID,
                    volume_flow=0.0,
                    shaft_power=max(float(w_net), 0.0),
                ),
            ),
            exchanger_areas=process_side_areas(
                hpr_streams,
                args,
                condensing_temperatures=np.atleast_1d(np.asarray(state.T_cond, float)),
                air_duties=(cond.Q_air_sink, evap.Q_air_source),
                water_duty=cond.Q_cooling_water,
                wrong_side_duties=(cond.Q_ext_bottom, evap.Q_ext_top),
            ),
        )
    capital = None if machine is None else installed_capital(machine)
    if capital is not None and not np.isfinite(capital):
        return HPRBackendResult.failure(reason=INFINITE_CAPITAL_REASON)
    cycle_terms = [
        *_normalise_hpr_penalty_terms(penalty_terms),
        cond.Q_ext_bottom,
        evap.Q_ext_top,
        _air_to_air(cond, evap),
        *_unserved_fixed_heating(cond.Q_ext_top, args, Q_cond_total),
        *([] if capital is None else _over_capital_budget(capital, args)),
    ]
    Q_ext_heat, Q_ext_cold, penalty, obj = _build_hpr_accounting(
        work=float(w_net),
        Q_ext_heat=cond.Q_ext_top,
        Q_ext_cold=evap.Q_ext_bottom,
        # Heat rejected to air ends at ambient: charged as cooling water.
        Q_cooling_water=_to_ambient(cond, evap),
        args=args,
        penalty_terms=cycle_terms,
        penalise_external_cold_when_refrigerating=True,
        refrigeration_allowance=refrigeration_allowance(args),
        charge=charge,
    )
    if getattr(args, "objective", "auto") == "least_work":
        # The work alone, with the penalty in power, over the targeted duty.
        obj = (float(w_net) + penalty) / float(args.Q_hpr_target)
    debug_figure = None
    if debug and artifact_mode is HPREvaluationMode.FINAL:
        debug_figure = _plotting.plot_multi_hp_profiles_from_results(
            args.T_hot,
            args.H_hot,
            args.T_cold,
            args.H_cold,
            hpr_streams.get_hot_utility_streams(),
            hpr_streams.get_cold_utility_streams(),
            title=(
                f"Obj {obj:.5f} = {(float(w_net) / args.Q_hpr_target):.5f} + "
                f"{(Q_ext_heat / args.Q_hpr_target):.5f} + "
                f"{(Q_ext_cold / args.Q_hpr_target):.5f} + "
                f"{(penalty / args.Q_hpr_target):.5f}"
            ),
            period_idx=args.period_idx,
        )

    result = HPRBackendResult(
        obj=obj,
        feasibility_penalty=penalty,
        hpr_emissions=annual_emissions(
            work=float(w_net),
            Q_ext_heat=Q_ext_heat,
            # Heat rejected to air ends at ambient: counted as cooling water.
            Q_cooling_water=_to_ambient(cond, evap),
            Q_refrigeration=Q_ext_cold,
            args=args,
            charge=charge,
        ),
        utility_tot=float(w_net + Q_ext_heat + Q_ext_cold + _to_ambient(cond, evap)),
        w_net=float(w_net),
        w_hpr=w_hpr,
        w_he=w_he,
        heat_recovery=heat_recovery,
        Q_ext_heat=Q_ext_heat,
        Q_ext_cold=Q_ext_cold + evap.Q_cooling_water + cond.Q_cooling_water,
        Q_cooling_water=evap.Q_cooling_water + cond.Q_cooling_water,
        Q_refrigeration=Q_ext_cold,
        Q_amb_hot=cond.Q_air_source + evap.Q_air_source,
        Q_amb_cold=cond.Q_air_sink + evap.Q_air_sink,
        Q_amb_cold_condenser=cond.Q_air_sink,
        Q_water_condenser=cond.Q_cooling_water,
        Q_air_to_air=_air_to_air(cond, evap),
        cop_h=cop_h,
        eta_he=eta_he,
        T_cond=state.T_cond,
        T_evap=state.T_evap,
        Q_cond=Q_cond_total if Q_cond is None else Q_cond,
        Q_evap=Q_evap_total if Q_evap is None else Q_evap,
        Q_cond_he=Q_cond_he,
        Q_evap_he=Q_evap_he,
        artifacts=(
            HPRThermoArtifacts(hpr_streams=hpr_streams, debug_figure=debug_figure)
            if artifact_mode is HPREvaluationMode.FINAL
            else None
        ),
    )
    if machine is None:
        return result
    penalty_weight = _cycle_penalty(
        args=args,
        cycle_penalty_terms=[
            *cycle_terms,
            # A refrigerator's default refrigeration beyond what the
            # untargeted rest needs on its own is cooling it leaves
            # unserved, as under the operating cost.
            0.0
            if getattr(args, "is_heat_pumping", True)
            else max(Q_ext_cold - refrigeration_allowance(args), 0.0),
        ],
    )
    costs = calc_simulated_hpr_annualized_costs(
        work=float(w_net),
        Q_ext_heat=Q_ext_heat,
        Q_cooling_water=_to_ambient(cond, evap),
        Q_refrigeration=Q_ext_cold,
        machine_capital=[installed_capital(machine)],
        penalty_weight=penalty_weight,
        args=args,
        charge=charge,
    )
    objective = getattr(args, "objective", "auto")
    if objective == "total_annualised_cost":
        penalty_cost = float(costs.feasibility_penalty.to("$/y").value)
        result = result.with_updates(
            obj=float(costs.hpr_total_annualized_cost.to("$/y").value) + penalty_cost,
            feasibility_penalty=penalty_cost,
        )
    elif objective == "payback":
        # Simple payback in years, as for vapour compression.
        years, penalty_years = _payback(
            costs,
            args,
            steering=artifact_mode is HPREvaluationMode.SEARCH
            and args.search_budget.limits_evaluations,
        )
        if not np.isfinite(years):
            # It never pays back: no heat pump target (decided 2026-12-14).
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
        result = result.with_updates(obj=years, feasibility_penalty=penalty_years)
    return result.with_updates(
        hpr_operating_cost=costs.hpr_operating_cost,
        hpr_capital_cost=costs.hpr_capital_cost,
        hpr_annualized_capital_cost=costs.hpr_annualized_capital_cost,
        hpr_machine_capital_costs=costs.hpr_machine_capital_costs,
        hpr_machine_annualized_capital_costs=(
            costs.hpr_machine_annualized_capital_costs
        ),
        hpr_machine_components=(machine,),
        # Without its process and air exchangers, which a network prices:
        # the motor alone.
        hpr_machine_internal_capital_costs=(
            installed_capital(MachineComponents(compressors=machine.compressors)),
        ),
        hpr_hot_utility_annualized_capital_cost=(
            costs.hpr_hot_utility_annualized_capital_cost
        ),
        hpr_refrigeration_annualized_capital_cost=(
            costs.hpr_refrigeration_annualized_capital_cost
        ),
        hpr_utility_annualized_capital_cost=costs.hpr_utility_annualized_capital_cost,
        hpr_total_annualized_cost=costs.hpr_total_annualized_cost,
    )


def evaluate_vapour_hpr_result(
    *,
    args: HeatPumpTargetInputs,
    state: HPRParsedState,
    work: float,
    work_arr: np.ndarray,
    Q_heat: np.ndarray,
    Q_cool: np.ndarray,
    cop_h: float,
    hpr_streams: StreamCollection,
    model: Any = None,
    penalty_terms: list[float] | None = None,
    dT_subcool: np.ndarray | None = None,
    dT_superheat: np.ndarray | None = None,
    machines: Sequence[Sequence[Any]] | None = None,
    debug: bool = False,
    artifact_mode: HPREvaluationMode = HPREvaluationMode.FINAL,
) -> HPRBackendResult:
    """Shared simulated-vapour accounting, plotting, and result assembly.

    ``machines`` lists each machine's solved stages for capital costing; by
    default all the stages of ``model`` are one machine, and with no model
    there is no machine to cost.
    """
    # Ambient air is a utility in each cascade: it supplies heat for free below
    # its source temperature and takes heat, at the cooling water price, above
    # its sink temperature, only as far as the cascade needs it.
    cond = _condenser_cascade(
        hpr_streams.get_hot_utility_streams(), args.bckgrd_cold_streams, args
    )
    Q_ext_heat = cond.Q_ext_top
    cond_wrong_side = cond.Q_ext_bottom
    evap = _evaporator_cascade(
        args.bckgrd_hot_streams, hpr_streams.get_cold_utility_streams(), args
    )
    charge = _utility_charge(cond, evap, args)
    Q_cooling_water = evap.Q_cooling_water + cond.Q_cooling_water
    Q_refrigeration = evap.Q_ext_bottom
    Q_ext_cold = Q_cooling_water + Q_refrigeration
    evap_wrong_side = evap.Q_ext_top
    Q_amb_hot = cond.Q_air_source + evap.Q_air_source
    Q_amb_cold = cond.Q_air_sink + evap.Q_air_sink
    if machines is None:
        machines = [] if model is None else [_model_stages(model)]
    components = machine_components(
        machines,
        process_areas=process_side_areas(
            hpr_streams,
            args,
            condensing_temperatures=np.atleast_1d(np.asarray(state.T_cond, float)),
            air_duties=(cond.Q_air_sink, evap.Q_air_source),
            water_duty=cond.Q_cooling_water,
            wrong_side_duties=(cond_wrong_side, evap_wrong_side),
        ),
        args=args,
    )
    capital = sum(installed_capital(machine) for machine in components)
    if not np.isfinite(capital):
        return HPRBackendResult.failure(reason=INFINITE_CAPITAL_REASON)
    all_penalty_terms = [
        *_normalise_hpr_penalty_terms(penalty_terms),
        cond_wrong_side,
        evap_wrong_side,
        *_over_capital_budget(capital, args),
    ]
    if getattr(args, "is_heat_pumping", True):
        # Heat a heat pump's condensers reject to air is heat the process could
        # not use: wrong-side heat, whatever air charges for it. A refrigerator
        # rejecting to air is an ordinary air-cooled condenser.
        all_penalty_terms.append(cond.Q_air_sink)
        if fixes_heating_load(args):
            # Hot utility beyond what the untargeted heating needs on its own
            # is targeted heating the heat pump leaves unserved.
            all_penalty_terms.append(max(Q_ext_heat - heating_allowance(args), 0.0))
    else:
        # A refrigerator must serve the targeted coldest cooling. Cooling water
        # and air take the warmer rest at the cooling water price; only default
        # refrigeration beyond what that rest needs on its own is unserved, so
        # a zero-duty refrigerator is never a valid design.
        all_penalty_terms.append(
            max(Q_refrigeration - refrigeration_allowance(args), 0.0)
        )
        # Its condensers may reject to air, so its evaporators may not draw
        # on it: heat that goes from air to air. (A heat pump's whole
        # condenser-to-air heat is a term above.)
        all_penalty_terms.append(_air_to_air(cond, evap))
    penalty_weight = _cycle_penalty(
        args=args,
        cycle_penalty_terms=all_penalty_terms,
    )
    cost_accounting = calc_simulated_hpr_annualized_costs(
        work=float(work),
        Q_ext_heat=Q_ext_heat,
        # Heat rejected to air ends at ambient: charged as cooling water.
        Q_cooling_water=_to_ambient(cond, evap),
        Q_refrigeration=Q_refrigeration,
        machine_capital=[installed_capital(machine) for machine in components],
        penalty_weight=penalty_weight,
        args=args,
        charge=charge,
    )
    penalty = float(cost_accounting.feasibility_penalty.to("$/y").value)
    obj = float(cost_accounting.hpr_total_annualized_cost.to("$/y").value) + penalty
    if getattr(args, "objective", "auto") == "operating_cost":
        # Scored as a Carnot design is: work and the utilities left, in
        # power, over the targeted duty, with no capital. The costs above
        # are still reported.
        _, _, penalty, obj = _build_hpr_accounting(
            work=float(work),
            Q_ext_heat=Q_ext_heat,
            Q_ext_cold=Q_refrigeration,
            Q_cooling_water=_to_ambient(cond, evap),
            args=args,
            penalty_terms=all_penalty_terms,
            charge=charge,
        )
    elif getattr(args, "objective", "auto") == "least_work":
        # The work alone, with the penalty in power, over the targeted duty.
        _, _, penalty, _ = _build_hpr_accounting(
            work=float(work),
            Q_ext_heat=Q_ext_heat,
            Q_ext_cold=Q_refrigeration,
            Q_cooling_water=_to_ambient(cond, evap),
            args=args,
            penalty_terms=all_penalty_terms,
            charge=charge,
        )
        obj = (float(work) + penalty) / float(args.Q_hpr_target)
    elif getattr(args, "objective", "auto") == "payback":
        # Simple payback in years: installed capital over the annual saving
        # on the operating cost with no heat pump, less the penalty.
        obj, penalty = _payback(cost_accounting, args)
        if not np.isfinite(obj):
            # It never pays back: no heat pump target (decided 2026-12-14).
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)

    debug_figure = None
    if debug and artifact_mode is HPREvaluationMode.FINAL:
        debug_figure = _plotting.plot_multi_hp_profiles_from_results(
            args.T_hot,
            args.H_hot,
            args.T_cold,
            args.H_cold,
            hpr_streams.get_hot_utility_streams(),
            hpr_streams.get_cold_utility_streams(),
            title=(
                f"Obj {obj:.5f} $/y = "
                f"{cost_accounting.hpr_total_annualized_cost.value:.5f} $/y + "
                f"{penalty:.5f} $/y"
            ),
            period_idx=args.period_idx,
        )

    return HPRBackendResult(
        obj=obj,
        utility_tot=float(
            work + Q_ext_heat + Q_refrigeration + _to_ambient(cond, evap)
        ),
        w_net=float(work),
        w_hpr=work_arr,
        Q_ext_heat=Q_ext_heat,
        Q_ext_cold=Q_ext_cold,
        Q_cooling_water=Q_cooling_water,
        Q_refrigeration=Q_refrigeration,
        hpr_operating_cost=cost_accounting.hpr_operating_cost,
        hpr_capital_cost=cost_accounting.hpr_capital_cost,
        hpr_annualized_capital_cost=cost_accounting.hpr_annualized_capital_cost,
        hpr_machine_capital_costs=cost_accounting.hpr_machine_capital_costs,
        hpr_machine_annualized_capital_costs=(
            cost_accounting.hpr_machine_annualized_capital_costs
        ),
        # Without the process and air exchangers: compressors, motors and
        # the internal exchangers (cascade exchangers, IHXs).
        hpr_machine_internal_capital_costs=tuple(
            installed_capital(machine)
            for machine in machine_components(
                machines, process_areas=(0.0, 0.0, 0.0, 0.0), args=args
            )
        ),
        hpr_machine_components=components,
        hpr_hot_utility_annualized_capital_cost=(
            cost_accounting.hpr_hot_utility_annualized_capital_cost
        ),
        hpr_refrigeration_annualized_capital_cost=(
            cost_accounting.hpr_refrigeration_annualized_capital_cost
        ),
        hpr_utility_annualized_capital_cost=(
            cost_accounting.hpr_utility_annualized_capital_cost
        ),
        hpr_total_annualized_cost=cost_accounting.hpr_total_annualized_cost,
        hpr_emissions=annual_emissions(
            work=float(work),
            Q_ext_heat=Q_ext_heat,
            # Heat rejected to air ends at ambient: counted as cooling water.
            Q_cooling_water=_to_ambient(cond, evap),
            Q_refrigeration=Q_refrigeration,
            args=args,
            charge=charge,
        ),
        feasibility_penalty=penalty,
        Q_amb_hot=Q_amb_hot,
        Q_amb_cold=Q_amb_cold,
        Q_amb_cold_condenser=cond.Q_air_sink,
        Q_water_condenser=cond.Q_cooling_water,
        Q_air_to_air=_air_to_air(cond, evap),
        cop_h=float(cop_h),
        T_cond=state.T_cond,
        T_evap=state.T_evap,
        dT_subcool=dT_subcool,
        dT_superheat=dT_superheat,
        dT_ihx_gas_side=state.dT_ihx_gas_side,
        refrigerants=(
            tuple(args.refrigerant_ls)
            if state.refrigerants is None
            else state.refrigerants
        ),
        mvr_source_split=state.x_mvr_source_split,
        mvr_process_split=state.x_mvr_process_split,
        Q_heat=Q_heat,
        Q_cool=Q_cool,
        artifacts=(
            HPRThermoArtifacts(
                hpr_streams=hpr_streams,
                model=model,
                debug_figure=debug_figure,
            )
            if artifact_mode is HPREvaluationMode.FINAL
            else None
        ),
    )


def _model_stages(model: Any) -> list[Any]:
    """The solved stages of a cascade, parallel or VC+MVR model."""
    if hasattr(model, "vc_cycles"):
        return [*model.vc_cycles, *model.mvr_cycles]
    return list(model._subcycles)


def compute_entropic_mean_temperature(
    T_arr: np.ndarray | list,
    Q_arr: np.ndarray | list,
    *,
    input_T_units: str = "C",
) -> float:
    """Return the entropic mean temperature for a distributed heat load."""
    T_arr = np.asarray(T_arr, dtype=float)
    Q_arr = np.asarray(Q_arr, dtype=float)
    unit_offset = 273.15 if input_T_units == "C" else 0
    if T_arr.var() < _tol:
        return T_arr[0] + unit_offset
    S_tot = (Q_arr / (T_arr + unit_offset)).sum()
    return Q_arr.sum() / S_tot if S_tot > 0 else (T_arr.mean() + unit_offset)


def calc_carnot_heat_pump_cop(
    T_h: float | np.ndarray,
    T_l: float | np.ndarray,
    eta_ii: float,
) -> float | np.ndarray:
    """Compute a Carnot-based heating COP with a second-law efficiency factor.

    ``eta_ii`` applies to the cooling Carnot COP, T_l/(T_h - T_l), and the
    heating COP follows from the energy balance: 1 + eta_ii x T_l/(T_h - T_l).
    """
    T_h_arr = np.asarray(T_h, dtype=float)
    T_l_arr = np.asarray(T_l, dtype=float)
    delta_T = T_h_arr - T_l_arr
    with np.errstate(divide="ignore", invalid="ignore"):
        cop = np.where(
            delta_T > 0.0,
            (T_l_arr / delta_T) * eta_ii + 1.0,
            np.inf,
        )
    return cop.item() if cop.ndim == 0 else cop


def satisfies_second_law(
    T_cond: np.ndarray,
    Q_cond: np.ndarray,
    T_evap: np.ndarray,
    Q_evap: np.ndarray,
) -> bool:
    """Return whether a cycle's entropy generation is non-negative.

    Entropy generation is sum(Q/T) over the condensers minus sum(Q/T) over the
    evaporators (temperatures in degC, work carries no entropy). The tolerance
    is relative to the entropy flows, so it does not depend on the duty scale.
    """
    S_out = np.asarray(Q_cond, dtype=float) / (np.asarray(T_cond, dtype=float) + 273.15)
    S_in = np.asarray(Q_evap, dtype=float) / (np.asarray(T_evap, dtype=float) + 273.15)
    S_scale = float(np.abs(S_out).sum() + np.abs(S_in).sum())
    return bool(S_out.sum() - S_in.sum() >= -_tol * S_scale)


def calc_carnot_heat_engine_eta(
    T_h: float | np.ndarray,
    T_l: float | np.ndarray,
    eta_ii: float,
) -> float | np.ndarray:
    """Compute a Carnot-based heat-engine efficiency with a second-law factor."""
    T_h_arr = np.asarray(T_h, dtype=float)
    T_l_arr = np.asarray(T_l, dtype=float)
    eta = np.where(
        T_h_arr > T_l_arr,
        (1 - T_l_arr / T_h_arr) * eta_ii,
        0.0,
    )
    return eta.item() if eta.ndim == 0 else eta


# TESPy models subcritical cycles only, so its condensing search stays this far
# below the refrigerant's critical temperature. CoolProp stages above the
# critical point run transcritical, so their search is not capped.
SUBCRITICAL_CONDENSING_MARGIN_K = 2.0


def post_solve_error(
    label: str,
    point: np.ndarray,
    artifact_mode: HPREvaluationMode,
    error: Exception,
) -> ValueError:
    """Return a ``ValueError`` naming where a post-solve failure arose.

    Errors after a cycle has solved (cost accounting, streams, the simulation
    record) are code defects, not infeasible candidates, so they are raised
    rather than ranked as failures: a failure would silently hand the target
    to the next-best candidate. The original error is chained as the cause.
    """
    values = ", ".join(f"{float(value):.6g}" for value in np.ravel(point))
    return ValueError(
        f"{label} post-processing failed after the cycle solved "
        f"({artifact_mode.value} evaluation, design vector [{values}]): {error}"
    )


def condensing_temperature_search_range(
    args: HeatPumpTargetInputs,
) -> tuple[float, float]:
    """Return the ``(hottest, coldest)`` condensing temperatures to search, in degC.

    The range spans the heat-sink profile (``args.T_cold``). A CoolProp stage
    above its critical point runs transcritical, so CoolProp searches all of
    it. TESPy models subcritical cycles only, so its range is capped just below
    the highest critical temperature among the candidate refrigerants, where
    every candidate would fail. The range is returned unchanged when the
    refrigerants' critical points are unknown or when the cap would leave
    nothing to search.
    """
    t_hot, t_cold = float(args.T_cold[0]), float(args.T_cold[-1])
    if getattr(args, "simulation_backend", "coolprop") != "tespy":
        return t_hot, t_cold
    try:
        refrigerants = list(getattr(args, "refrigerant_ls", None) or ["water"])
        t_crit = max(float(critical_point(ref)[0]) for ref in refrigerants)
    except (ValueError, TypeError):
        return t_hot, t_cold
    ceiling = t_crit - 273.15 - SUBCRITICAL_CONDENSING_MARGIN_K
    if not np.isfinite(ceiling) or ceiling <= t_cold or ceiling >= t_hot:
        return t_hot, t_cold
    return ceiling, t_cold


# A design whose useful duty is below this fraction of Q_hpr_target is treated
# as no heat pump, so targeting reports "no beneficial heat pump" instead of
# returning a vanishing design.
NEGLIGIBLE_USEFUL_DUTY_FRACTION = 1e-3


def is_negligible_useful_duty(duty: float, args: HeatPumpTargetInputs) -> bool:
    """Return whether ``duty`` is too small to count as a heat pump."""
    target = abs(float(getattr(args, "Q_hpr_target", 0.0) or 0.0))
    return float(duty) <= NEGLIGIBLE_USEFUL_DUTY_FRACTION * target


def cap_stage_condensing_temperatures(
    T_cond: np.ndarray,
    args: HeatPumpTargetInputs,
) -> np.ndarray:
    """Cap each TESPy stage's condensing temperature below its refrigerant's Tcrit.

    CoolProp stages above their critical point run transcritical and are
    returned unchanged. TESPy stages are capped as in
    ``subcritical_stage_condensing_temperatures``.
    """
    if getattr(args, "simulation_backend", "coolprop") != "tespy":
        return np.asarray(T_cond, dtype=float)
    return subcritical_stage_condensing_temperatures(T_cond, args)


def subcritical_stage_condensing_temperatures(
    T_cond: np.ndarray,
    args: HeatPumpTargetInputs,
) -> np.ndarray:
    """Cap each stage's condensing temperature below its own refrigerant's Tcrit.

    TESPy decodes every candidate this way, and every warm start is seeded
    this way, so a search starts subcritical. ``condensing_temperature_search_range``
    caps a TESPy search at the highest critical temperature among the
    refrigerants, but a stage with a lower-Tcrit refrigerant (R134a beside
    water, say) could still be decoded above its own critical point. Stage
    ``i`` uses ``args.refrigerant_ls[i]`` and keeps that pairing; the result is
    non-increasing (a capped stage pulls the colder stages down with it).
    """
    T_cond = np.asarray(T_cond, dtype=float)
    refrigerants = list(getattr(args, "refrigerant_ls", None) or [])
    if not refrigerants:
        return T_cond
    ceilings = np.full(T_cond.shape, np.inf)
    for index in range(T_cond.size):
        refrigerant = refrigerants[min(index, len(refrigerants) - 1)]
        try:
            t_crit = float(critical_point(refrigerant)[0]) - 273.15
        except (ValueError, TypeError):
            continue
        ceilings[index] = t_crit - SUBCRITICAL_CONDENSING_MARGIN_K
    # Cap in stage order without re-sorting, so each temperature stays with its
    # own refrigerant: a stage is at most its ceiling and at most the stage
    # above it, keeping the stages in descending order.
    capped = np.minimum(T_cond, ceilings)
    for index in range(1, capped.size):
        capped[index] = min(capped[index], capped[index - 1])
    return capped


def vapour_seed_evaporating_temperatures(
    T_evap_carnot: np.ndarray,
    dt_phase_change: float,
) -> np.ndarray:
    """Map Carnot evaporating levels to vapour-cycle saturation temperatures.

    A Carnot evaporator at ``T`` spans ``[T - dt_phase_change, T]``, while a
    vapour evaporator widens its flat profile upwards from its saturation
    temperature. Seeding at ``T - dt_phase_change`` starts the vapour stream at
    the Carnot stream's lower edge, so a Carnot evaporator on a utility band
    edge stays on it.
    """
    return np.asarray(T_evap_carnot, dtype=float) - float(dt_phase_change)


# Keeps a floored temperature above Tmin through the degC to K round trip.
EVAPORATING_FLOOR_MARGIN_K = 1e-6


def floor_stage_evaporating_temperatures(
    T_evap: np.ndarray,
    args: HeatPumpTargetInputs,
    *,
    first_stage: int = 0,
    any_listed: bool = False,
) -> np.ndarray:
    """Raise each evaporator to its own refrigerant's minimum temperature.

    CoolProp extrapolates saturation below ``Tmin`` without error, so the search
    range must stop there. Flooring at decode keeps candidates evaluable, where
    rejecting them would spend a small search budget on failures. Evaporator
    ``i`` uses ``args.refrigerant_ls[first_stage + i]``; the result is
    non-increasing (a floored stage lifts the warmer stages with it). With
    ``any_listed``, for stages that choose their fluid (a cascade's,
    ``stage_refrigerants``), a sorted list floors each evaporator where the
    coldest listed fluid can still evaporate.
    """
    T_evap = np.asarray(T_evap, dtype=float)
    if getattr(args, "simulation_backend", "coolprop") == "tespy":
        return T_evap
    refrigerants = list(getattr(args, "refrigerant_ls", None) or [])
    if not refrigerants:
        return T_evap
    listed = (
        list(getattr(args, "refrigerant_candidates", None) or refrigerants)
        if any_listed and getattr(args, "do_refrigerant_sort", False)
        else None
    )
    floors = np.full(T_evap.shape, -np.inf)
    for index in range(T_evap.size):
        positional = refrigerants[min(first_stage + index, len(refrigerants) - 1)]
        try:
            t_min = min(
                _minimum_temperature(refrigerant)
                for refrigerant in (listed or [positional])
            )
        except (ValueError, TypeError):
            continue
        floors[index] = t_min + EVAPORATING_FLOOR_MARGIN_K
    floored = np.maximum(T_evap, floors)
    for index in range(floored.size - 2, -1, -1):
        floored[index] = max(floored[index], floored[index + 1])
    return floored


def _coldest_evaporator_within_pressure_ratio(
    refrigerant: str,
    T_cond: float,
    max_ratio: float,
) -> float:
    """Return the evaporating temperature (degC) at ``max_ratio`` below ``T_cond``.

    The high pressure follows the cycle: saturation below the critical point,
    the critical isochore within 1 K of it and above (transcritical). Returns
    -inf where there is no such state, as for a pressure below the triple
    point: those candidates fail or are floored elsewhere.
    """
    state = build_coolprop_abstract_state(refrigerant)
    try:
        t_crit, _, d_crit = critical_point(refrigerant)
        if T_cond + 273.15 > t_crit - 1.0:
            state.update(_coolprop.DmassT_INPUTS, d_crit, T_cond + 273.15)
        else:
            state.update(_coolprop.QT_INPUTS, 0.0, T_cond + 273.15)
        state.update(_coolprop.PQ_INPUTS, state.p() / max_ratio, 1.0)
    except ValueError:
        return -np.inf
    return float(state.T()) - 273.15 + EVAPORATING_FLOOR_MARGIN_K


def _pressure_ratio_limit(args: HeatPumpTargetInputs) -> float | None:
    """Return the compressor pressure ratio limit, if the backend applies one."""
    if getattr(args, "simulation_backend", "coolprop") == "tespy":
        return None
    if not getattr(args, "refrigerant_ls", None):
        return None
    return getattr(args, "max_pressure_ratio", None)


def limit_parallel_pressure_ratios(
    T_cond: np.ndarray,
    T_evap: np.ndarray,
    args: HeatPumpTargetInputs,
) -> np.ndarray:
    """Raise each machine's evaporator until its pressure ratio is within the limit.

    Machine ``i`` uses ``args.refrigerant_ls[i]``. The search penalises a
    ratio over the limit; this places the warm start within it, so even a
    small search starts from a design the penalty does not reject. The result
    is non-increasing (a raised machine lifts the warmer machines with it).
    """
    T_evap = np.asarray(T_evap, dtype=float)
    max_ratio = _pressure_ratio_limit(args)
    if max_ratio is None:
        return T_evap
    refrigerants = args.refrigerant_ls
    limited = T_evap.copy()
    for index in range(limited.size):
        limited[index] = max(
            limited[index],
            _coldest_evaporator_within_pressure_ratio(
                refrigerants[min(index, len(refrigerants) - 1)],
                float(T_cond[index]),
                max_ratio,
            ),
        )
    for index in range(limited.size - 2, -1, -1):
        limited[index] = max(limited[index], limited[index + 1])
    return limited


# Keeps a warm start's stage strictly inside a pressure ceiling or the ratio
# limit through the degC to K round trip and the cycle's own state solves.
STAGE_LIMIT_MARGIN_K = 1e-3


def _saturation_temperature(refrigerant: str, pressure: float, quality: float) -> float:
    """Return the saturation temperature (degC) at ``pressure``, NaN where none."""
    state = build_coolprop_abstract_state(refrigerant)
    try:
        if pressure >= critical_point(refrigerant)[1]:
            return np.nan
        state.update(_coolprop.PQ_INPUTS, pressure, quality)
    except ValueError:
        return np.nan
    return float(state.T()) - 273.15


def _saturation_pressure(refrigerant: str, T: float, quality: float) -> float:
    """Return the saturation pressure (Pa) at ``T`` (degC), NaN where none."""
    state = build_coolprop_abstract_state(refrigerant)
    try:
        state.update(_coolprop.QT_INPUTS, quality, T + 273.15)
    except ValueError:
        return np.nan
    return float(state.p())


def _discharge_ceiling(refrigerant: str, args: HeatPumpTargetInputs) -> float:
    """Return the hottest condensing temperature within the discharge limit.

    ``inf`` when there is no limit, or when it is at or above the critical
    pressure (the stage runs transcritical, capped elsewhere).
    """
    limits = cycle_limits(args)
    is_co2 = build_coolprop_abstract_state(refrigerant).fluid_names() == [
        "CarbonDioxide"
    ]
    limit = (
        limits.max_discharge_pressure_co2
        if is_co2 and limits.max_discharge_pressure_co2 is not None
        else limits.max_discharge_pressure
    )
    if limit is None:
        return np.inf
    ceiling = _saturation_temperature(refrigerant, float(limit), 0.0)
    return ceiling - STAGE_LIMIT_MARGIN_K if np.isfinite(ceiling) else np.inf


def _suction_floor(refrigerant: str, args: HeatPumpTargetInputs) -> float:
    """Return the coldest evaporating temperature within the suction limit."""
    limit = cycle_limits(args).min_suction_pressure
    if limit is None:
        return -np.inf
    floor = _saturation_temperature(refrigerant, float(limit), 1.0)
    return floor + STAGE_LIMIT_MARGIN_K if np.isfinite(floor) else -np.inf


def _hottest_condenser_within_pressure_ratio(
    refrigerant: str,
    T_evap: float,
    max_ratio: float | None,
) -> float:
    """Return the condensing temperature (degC) ``max_ratio`` above ``T_evap``.

    ``inf`` with no limit, no evaporating state, or a high pressure at or
    above the critical point (the critical cap holds the stage there).
    """
    if max_ratio is None or not np.isfinite(T_evap):
        return np.inf
    p_lo = _saturation_pressure(refrigerant, T_evap, 1.0)
    if not np.isfinite(p_lo):
        return np.inf
    T_cond = _saturation_temperature(refrigerant, p_lo * max_ratio, 0.0)
    return T_cond - STAGE_LIMIT_MARGIN_K if np.isfinite(T_cond) else np.inf


def fit_cascade_stage_limits(
    T_cond: np.ndarray,
    T_evap: np.ndarray,
    args: HeatPumpTargetInputs,
) -> tuple[np.ndarray, np.ndarray]:
    """Move a cascade's levels until every stage is inside its fluid's limits.

    The levels run hottest first through ``T_cond`` then ``T_evap``, and stage
    ``i`` with ``args.refrigerant_ls[i]`` lifts from level ``i + 1`` to level
    ``i``. A stage condensing at an evaporator level sits its link's approach
    above it; one evaporating below a condenser level sits that far below it.
    The approach is ``dt_cascade_hx``, or 0 K between stages of one fluid
    (``cascade_link_approaches``).
    The limits are those the cycle penalises: the discharge pressure, the
    suction pressure, the pressure ratio and the minimum lift.

    From the bottom up, each level is capped at the hottest its stage can
    condense at, within the discharge limit and within the pressure ratio of
    the hottest level below it; from the top down, each lower level is then
    lowered to keep the minimum lift and raised to meet the pressure ratio and
    the suction limit. Used to place the warm start inside the limits: a
    stage over one is penalised by its condenser duty, so a start with every
    loaded stage over one leaves the search nowhere to start (review
    finding 7, where the warm start of ``basic_pinch`` put two ammonia stages
    at 130 degC, over the 60 bar discharge limit).
    """
    T_cond = np.asarray(T_cond, dtype=float)
    T_evap = np.asarray(T_evap, dtype=float)
    if getattr(args, "simulation_backend", "coolprop") == "tespy":
        return T_cond, T_evap
    refrigerants = list(getattr(args, "refrigerant_ls", None) or [])
    if not refrigerants:
        return T_cond, T_evap
    max_ratio = _pressure_ratio_limit(args)
    min_lift = cycle_limits(args).min_lift
    dt_hx = float(getattr(args, "dt_cascade_hx", 0.0))
    n_cond = T_cond.size
    levels = np.concatenate([T_cond, T_evap])
    n_stages = levels.size - 1

    def fluid(stage: int) -> str:
        return refrigerants[min(stage, len(refrigerants) - 1)]

    # The link at level ``i`` joins stages ``i - 1`` and ``i``: no approach
    # between stages of one fluid (user 2026-12-18).
    links = cascade_link_approaches([fluid(s) for s in range(n_stages)], dt_hx)

    def above(stage: int) -> float:
        # A stage's condensing temperature over its upper level.
        return links[stage - 1] if stage >= n_cond else 0.0

    def below(stage: int) -> float:
        # A stage's evaporating temperature under its lower level.
        return links[stage] if stage + 1 < n_cond else 0.0

    ceilings = np.full(levels.shape, np.inf)
    for stage in range(n_stages - 1, -1, -1):
        hottest = min(
            _discharge_ceiling(fluid(stage), args),
            _hottest_condenser_within_pressure_ratio(
                fluid(stage), ceilings[stage + 1] - below(stage), max_ratio
            ),
        )
        ceilings[stage] = hottest - above(stage)
    levels = np.minimum(levels, ceilings)
    for index in range(1, levels.size):
        levels[index] = min(levels[index], levels[index - 1])

    for stage in range(n_stages):
        stage_T_cond = levels[stage] + above(stage)
        lower = stage + 1
        levels[lower] = min(levels[lower], stage_T_cond - min_lift + below(stage))
        floor = _suction_floor(fluid(stage), args)
        if max_ratio is not None:
            floor = max(
                floor,
                _coldest_evaporator_within_pressure_ratio(
                    fluid(stage), float(stage_T_cond), max_ratio
                ),
            )
        levels[lower] = max(levels[lower], floor + below(stage))
    return levels[:n_cond], levels[n_cond:]


def stage_refrigerants(
    T_evap: Sequence[float],
    T_cond: Sequence[float],
    args: HeatPumpTargetInputs,
) -> list[str]:
    """Each stage's refrigerant, for stages evaporating at ``T_evap`` and
    condensing at ``T_cond`` (degC, stage by stage).

    A stage keeps the refrigerant its position gives (``args.refrigerant_ls``)
    where that can work between its temperatures, and otherwise takes the
    listed refrigerant (``args.refrigerant_candidates``, every one the case
    lists; else ``refrigerant_ls``) of lowest critical temperature that can.
    Unsorted
    refrigerants (``do_refrigerant_sort`` off) are one per stage, as given.
    """
    positional = list(args.refrigerant_ls)
    if not getattr(args, "do_refrigerant_sort", False):
        return positional
    # Lowest critical temperature first: the fluid that suits the coldest
    # stage it can work on.
    # Every listed fluid, not only those a stage got by position: the list
    # is cut to the stage count before the search.
    listed = getattr(args, "refrigerant_candidates", None) or positional
    candidates = sorted(dict.fromkeys(listed), key=_critical_temperature)
    limits = cycle_limits(args)
    fluids = []
    for index, (t_evap, t_cond) in enumerate(zip(T_evap, T_cond)):
        fluid = positional[min(index, len(positional) - 1)]
        if not _works_between(fluid, float(t_evap), float(t_cond), limits):
            fluid = next(
                (
                    other
                    for other in candidates
                    if _works_between(other, float(t_evap), float(t_cond), limits)
                ),
                fluid,
            )
        fluids.append(fluid)
    return fluids


@lru_cache(maxsize=None)
def _critical_temperature(fluid: str) -> float:
    """A fluid's critical temperature in degC; each search evaluation asks
    for it once per stage."""
    return float(critical_point(fluid)[0]) - 273.15


# One CoolProp state per fluid and thread: a state is updated then read, and
# periods may be targeted on concurrent threads.
_STAGE_FLUID_STATES = threading.local()


def _saturation_state(fluid: str):
    """This thread's CoolProp state of ``fluid`` for saturation pressures,
    built as the cycle builds it (mixture fractions normalised, as
    ``PropsSI`` does not)."""
    states = getattr(_STAGE_FLUID_STATES, "states", None)
    if states is None:
        states = _STAGE_FLUID_STATES.states = {}
    if fluid not in states:
        states[fluid] = build_coolprop_abstract_state(fluid)
    return states[fluid]


def _minimum_temperature(fluid: str) -> float:
    """A fluid's minimum temperature (CoolProp's ``Tmin``) in degC."""
    return float(_saturation_state(fluid).Tmin()) - 273.15


def _stage_saturation_pressure(fluid: str, T: float, quality: float) -> float:
    """A stage fluid's saturation pressure (Pa) at ``T`` (degC); raises
    ``ValueError`` where CoolProp has none (``_saturation_pressure`` gives NaN
    for the warm-start fit)."""
    state = _saturation_state(fluid)
    state.update(_coolprop.QT_INPUTS, quality, T + 273.15)
    return float(state.p())


def _works_between(
    fluid: str, T_evap: float, T_cond: float, limits: CycleLimits
) -> bool:
    """Whether a stage of ``fluid`` from ``T_evap`` to ``T_cond`` (degC)
    condenses below its critical point within the pressure limits."""
    if not T_evap < T_cond < _critical_temperature(fluid):
        return False
    # CoolProp extrapolates saturation below a fluid's minimum temperature,
    # where the cycle refuses it.
    if T_evap < _minimum_temperature(fluid):
        return False
    try:
        P_lo = _stage_saturation_pressure(fluid, T_evap, 1.0)
        P_hi = _stage_saturation_pressure(fluid, T_cond, 0.0)
    except ValueError:
        # A fluid CoolProp cannot evaluate there (a mixture's flash may fail)
        # cannot work the stage; the cycle would fail on it too.
        return False
    # The cycle holds CO2 to its own discharge limit.
    max_discharge = (
        limits.max_discharge_pressure_co2
        if limits.max_discharge_pressure_co2 is not None
        and _saturation_state(fluid).fluid_names() == ["CarbonDioxide"]
        else limits.max_discharge_pressure
    )
    return not (
        (
            limits.max_pressure_ratio is not None
            and P_hi / P_lo > limits.max_pressure_ratio
        )
        or (max_discharge is not None and P_hi > max_discharge)
        or (
            limits.min_suction_pressure is not None
            and P_lo < limits.min_suction_pressure
        )
    )


def cycle_limits(args: HeatPumpTargetInputs) -> CycleLimits:
    """Return the practical limits each vapour compression stage is held to."""
    return CycleLimits(
        max_discharge_superheat=getattr(args, "max_discharge_superheat", None),
        max_pressure_ratio=getattr(args, "max_pressure_ratio", None),
        max_discharge_pressure=getattr(args, "max_discharge_pressure", None),
        max_discharge_pressure_co2=getattr(args, "max_discharge_pressure_co2", None),
        min_suction_pressure=getattr(args, "min_suction_pressure", None),
        min_lift=float(getattr(args, "min_stage_lift", 0.0) or 0.0),
        min_mvr_lift=float(getattr(args, "min_mvr_stage_lift", 0.0) or 0.0),
    )


def validate_vapour_hp_refrigerant_ls(
    num_stages: int,
    args: HeatPumpTargetInputs,
) -> list:
    """Return one refrigerant name per vapour-compression stage."""
    if len(args.refrigerant_ls) > 0:
        if args.do_refrigerant_sort:
            refrigerants = [
                ref
                for ref, _ in sorted(
                    (
                        (ref, _coolprop.PropsSI("Tcrit", ref))
                        for ref in args.refrigerant_ls
                    ),
                    key=lambda x: x[1],
                    reverse=True,
                )
            ]
        else:
            refrigerants = args.refrigerant_ls
        if num_stages <= len(refrigerants):
            return refrigerants[:num_stages]

        padding = [refrigerants[-1]] * (num_stages - len(refrigerants))
        return refrigerants + padding
    return ["water" for _ in range(num_stages)]
