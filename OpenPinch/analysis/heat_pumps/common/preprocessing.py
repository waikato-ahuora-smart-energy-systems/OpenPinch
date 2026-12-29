"""Preprocessing helpers for heat pump and refrigeration targeting."""

import warnings
from dataclasses import replace
from typing import Tuple

import numpy as np

from ....analysis.economics import effective_electricity_price, effective_price
from ....analysis.graphs.composite import clean_composite_curve
from ....analysis.numerics import delta_vals, linear_interpolation
from ....contracts.hpr import HPRSearchBudget
from ....domain.configuration import Configuration, tol
from ....domain.enums import HeatPumpAndRefrigerationCycle, ProblemTableLabel
from ....domain.fluids import synthetic_refrigerants
from ....domain.problem_table import ProblemTable
from ....domain.stream import Stream
from ....domain.stream_collection import StreamCollection
from ...settlement import refined
from ..performance_maps.targeting import normalize_hpr_simulation_backend
from .bill import CaseBill, Water
from .bundles import HeatPumpTargetInputs
from .compressor_efficiency import compressor_efficiency_model

# Cycles whose CoolProp models apply a compressor efficiency model; Brayton
# passes eta_comp to TESPy, which needs a number.
_VAPOUR_CYCLES = frozenset(
    {
        HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        HeatPumpAndRefrigerationCycle.ParallelVapourComp.value,
        HeatPumpAndRefrigerationCycle.VapourCompMVR.value,
    }
)

__all__ = [
    "construct_HPRTargetInputs",
    "default_refrigeration_to_power_ratio",
    "machine_inputs",
]


################################################################################
# Public API
################################################################################


def construct_HPRTargetInputs(
    Q_hpr_target: float,
    T_vals: np.ndarray,
    H_hot: np.ndarray,
    H_cold: np.ndarray,
    *,
    is_heat_pumping: bool = True,
    config: Configuration,
    period_idx: int = 0,
    debug: bool = False,
    simulation_backend: str = "coolprop",
    search_budget: HPRSearchBudget | None = None,
    background_is_utility: bool = False,
    bill: CaseBill | None = None,
) -> HeatPumpTargetInputs:
    """Prepare normalised background cascades and solver arguments for HPR
    targeting. The case's own utilities charge what each design leaves them on
    its ``bill``; a profile without one goes by the price ratios."""
    T_vals, H_hot, H_cold = T_vals.copy(), H_hot.copy(), H_cold.copy()
    hpr = config.hpr
    T_hot, T_cold = _apply_temperature_shift_for_hpr_stream_dtmin_cont(
        T_vals, hpr.dt_cont
    )

    T_hot, H_hot, z_amb_hot, s_hot = _prepare_hpr_background_profile(
        Q_hpr_target=Q_hpr_target,
        T_vals=T_hot,
        H_vals=H_hot,
        config=config,
        is_heat_pumping=is_heat_pumping,
        is_cold=False,
    )
    full_heating = float(np.max(np.abs(H_cold))) if np.size(H_cold) else 0.0
    if bill is not None and is_heat_pumping:
        # The load ends between two rows, and the rest of the heating begins.
        load = float(Q_hpr_target)
        ends = np.interp(load, H_cold[::-1], T_cold[::-1])
        T_all, H_all = refined(T_cold, H_cold, [ends])
        bill = replace(bill, untargeted=(T_all, np.maximum(H_all - load, 0.0)))
    T_cold, H_cold, z_amb_cold, s_cold = _prepare_hpr_background_profile(
        Q_hpr_target=Q_hpr_target,
        T_vals=T_cold,
        H_vals=H_cold,
        config=config,
        is_heat_pumping=is_heat_pumping,
        is_cold=True,
        water=None if bill is None or is_heat_pumping else bill.water,
    )

    return HeatPumpTargetInputs(
        search_budget=search_budget or HPRSearchBudget(),
        # Derived targeting state.
        Q_hpr_target=Q_hpr_target,
        Q_heat_max=H_cold[0],
        Q_cool_max=-H_hot[-1],
        dt_range_max=max(T_cold[0], T_hot[0]) - min(T_cold[-1], T_hot[-1]),
        T_hot=T_hot,
        H_hot=H_hot,
        z_amb_hot=z_amb_hot,
        T_cold=T_cold,
        H_cold=H_cold,
        z_amb_cold=z_amb_cold,
        bckgrd_hot_streams=s_hot,
        bckgrd_cold_streams=s_cold,
        background_is_utility=background_is_utility,
        untargeted_heating=(
            max(full_heating - float(Q_hpr_target), 0.0) if is_heat_pumping else 0.0
        ),
        is_heat_pumping=bool(is_heat_pumping),
        debug=debug,
        period_idx=period_idx,
        simulation_backend=normalize_hpr_simulation_backend(simulation_backend),
        bill=bill,
        **_configured_fields(config, T_min=float(np.min(T_vals)))
        | _billed_fields(bill, config),
    )


def _billed_fields(bill: CaseBill | None, config: Configuration) -> dict:
    """The fields that a case's own ``bill`` sets: heat or cooling that a design
    must serve and leaves counts at the dearest level's price, and the water
    that a refrigerator's heat may go to is the case's own."""
    if bill is None:
        return {}
    unit = effective_electricity_price(config.costing) or 1.0
    heat, cold = bill.dearest
    fields = {
        "heat_to_power_ratio": heat / unit,
        "refrigeration_to_power_ratio": cold / unit,
    }
    if bill.cold.coolers:
        level = max(bill.cold.side.pieces[bill.cold.coolers[0]][-1][:2])
        fields["T_cooling_water"] = level + float(config.hpr.dt_cont)
        fields["dt_cooling_water"] = 0.0
    return fields


def _configured_fields(
    config: Configuration,
    *,
    T_min: float,
) -> dict:
    """The fields of ``HeatPumpTargetInputs`` that pass ``config`` through:
    the cycle's settings, efficiencies, limits and prices."""
    hpr = config.hpr
    costing = config.costing
    environment = config.environment
    thermal = config.thermal
    cw_ratio, cw_factor = cooling_water_price_basis(costing)
    if hpr.type in _VAPOUR_CYCLES:
        synthetic = synthetic_refrigerants(hpr._normalise_config_list(hpr.refrigerants))
        if synthetic:
            warnings.warn(
                f"HPR_REFRIGERANTS names refrigerants that are not natural: "
                f"{', '.join(synthetic)}. OpenPinch offers water, ammonia, "
                "CO2 and the hydrocarbons; a synthetic fluid is targeted as "
                "given.",
                UserWarning,
                stacklevel=2,
            )
    return dict(
        hpr_type=hpr.type,
        hpr_capital_recovery=costing.hpr_capital_recovery_enabled,
        utility_capital_recovery=costing.hpr_utility_capital_recovery_enabled,
        hot_utility_capital_cost=costing.hpr_hot_utility_capital_cost,
        refrigeration_capital_cost=costing.hpr_refrigeration_capital_cost,
        n_cond=hpr.n_cond,
        n_evap=hpr.n_evap,
        n_mvr=hpr.mvr_count,
        refrigerant_ls=hpr.normalised_refrigerants,
        refrigerant_candidates=list(hpr.normalised_refrigerants),
        mvr_fluid_ls=hpr.normalised_mvr_fluids,
        do_refrigerant_sort=hpr.refrigerant_sort_enabled,
        eta_comp=compressor_efficiency_model(
            hpr.compressor_model if hpr.type in _VAPOUR_CYCLES else "constant",
            hpr.eta_comp,
        ),
        eta_mvr_comp=compressor_efficiency_model(
            hpr.mvr_compressor_model, hpr.mvr_eta_comp
        ),
        eta_motor=hpr.eta_motor,
        eta_mvr_motor=hpr.mvr_eta_motor,
        eta_exp=hpr.eta_exp,
        eta_ii_hpr_carnot=hpr.eta_ii_carnot,
        eta_ii_he_carnot=hpr.effective_eta_ii_he_carnot,
        dtcont_hp=hpr.dt_cont,
        dt_hp_ihx=hpr.dt_ihx,
        dt_cascade_hx=hpr.dt_cascade_hx,
        max_pressure_ratio=hpr.max_pressure_ratio,
        max_discharge_superheat=hpr.max_discharge_superheat,
        max_discharge_pressure=hpr.max_discharge_pressure * 1e5,
        max_discharge_pressure_co2=hpr.max_discharge_pressure_co2 * 1e5,
        min_suction_pressure=hpr.screen_min_suction_pressure * 1e5,
        min_stage_lift=hpr.min_stage_lift,
        min_mvr_stage_lift=hpr.min_mvr_stage_lift,
        max_carnot_lift=hpr.max_carnot_lift,
        enforce_heating_duty=hpr.enforce_heating_duty,
        objective=hpr.objective,
        capital_budget=hpr.capital_budget,
        turndown_duty=hpr.turndown_duty,
        turndown_pressure_ratio=hpr.turndown_pressure_ratio,
        size_search_evaluations=hpr.size_search_evaluations,
        u_two_phase=hpr.u_two_phase,
        u_liquid=hpr.u_liquid,
        u_gas=hpr.u_gas,
        u_air=hpr.u_air,
        process_dt_cont=thermal.dt_cont,
        T_env=environment.temperature,
        dt_env_cont=hpr.dt_env_cont,
        ambient_air_enabled=hpr.ambient_air_enabled,
        dt_phase_change=thermal.dt_phase_change,
        eta_penalty=hpr.eta_penalty,
        rho_penalty=hpr.rho_penalty,
        max_multi_start=hpr.max_multistart,
        search_seed=hpr.search_seed,
        bb_minimiser=hpr.bb_minimiser,
        allow_integrated_expander=hpr.integrated_expander_enabled,
        initialise_simulated_cycle=hpr.initialise_simulated_cycle,
        heat_to_power_ratio=heat_to_power_ratio(costing),
        cooling_water_to_power_ratio=_with_carbon(cw_ratio, cw_factor, costing),
        refrigeration_to_power_ratio=_with_carbon(
            default_refrigeration_to_power_ratio(
                T_min=T_min, costing=costing, cw_ratio=cw_ratio
            ),
            costing.hpr_refrigeration_emission_factor,
            costing,
        ),
        T_cooling_water=costing.hpr_cooling_water_temperature,
        dt_cooling_water=costing.hpr_cooling_water_dt_min,
        ele_price=effective_electricity_price(costing),
        ele_emission_factor=costing.ele_emission_factor,
        cooling_water_emission_factor=cw_factor,
        refrigeration_emission_factor=costing.hpr_refrigeration_emission_factor,
        annual_op_time=costing.annual_op_time,
        discount_rate=costing.discount_rate,
        serv_life=costing.service_life,
    )


def machine_inputs(
    config: Configuration,
    *,
    is_heat_pumping: bool = True,
    simulation_backend: str = "coolprop",
) -> HeatPumpTargetInputs:
    """``HeatPumpTargetInputs`` for a machine alone: the settings of
    ``config``, with no process background and no load. A cycle solved
    with them is the cycle a target solves, without the process
    availability that caps a target's duties (row 10.10)."""
    empty = np.empty(0, dtype=float)
    return HeatPumpTargetInputs(
        Q_hpr_target=0.0,
        Q_heat_max=0.0,
        Q_cool_max=0.0,
        dt_range_max=0.0,
        T_hot=empty,
        H_hot=empty,
        z_amb_hot=empty,
        T_cold=empty,
        H_cold=empty,
        z_amb_cold=empty,
        bckgrd_hot_streams=StreamCollection(),
        bckgrd_cold_streams=StreamCollection(),
        is_heat_pumping=bool(is_heat_pumping),
        debug=False,
        simulation_backend=normalize_hpr_simulation_backend(simulation_backend),
        **_configured_fields(config, T_min=0.0),
    )


# Cycle families with no components, whose "auto" objective is the operating
# cost; their capital is priced on motor and area only when it counts.
_UNPRICED_CYCLES = frozenset(
    {
        HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        HeatPumpAndRefrigerationCycle.ParallelCarnot.value,
    }
)


# The unit of each objective's reported value: the operating cost is in
# power-equivalent kW per kW of the target, the total annualised cost in $/y.
_OBJECTIVE_UNITS = {
    "operating_cost": "kW/kW",
    "total_annualised_cost": "$/y",
    "least_work": "kW/kW",
    "payback": "y",
}


def objective_label(args: HeatPumpTargetInputs) -> tuple[str, str]:
    """The objective that ranks ``args``' designs, "auto" resolved to the
    cycle family's own, and the unit of its reported value."""
    objective = getattr(args, "objective", "auto")
    if objective == "auto":
        objective = (
            "operating_cost"
            if args.hpr_type in _UNPRICED_CYCLES
            else "total_annualised_cost"
        )
    return objective, _OBJECTIVE_UNITS[objective]


def _with_carbon(ratio: float, emission_factor: float, costing) -> float:
    """A price ratio to electricity with both prices' carbon priced in: the
    utility's effective price (``ratio`` times the electricity price, plus
    its carbon) over electricity's effective price. With no carbon price
    (or no electricity price) the ratio is as given."""
    electricity = effective_electricity_price(costing)
    if float(costing.carbon_price) == 0.0 or electricity <= 0.0:
        return ratio
    price = effective_price(
        float(ratio) * float(costing.hpr_ele_price),
        emission_factor,
        costing.carbon_price,
    )
    return price / electricity


def heat_to_power_ratio(costing) -> float:
    """The price of the heat a heat pump displaces, over electricity's, where no
    case bills it: ``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE`` when set, else 1."""
    ratio = costing.hpr_price_ratio_heat_to_ele
    return 1.0 if ratio is None else float(ratio)


def cooling_water_price_basis(costing) -> tuple[float, float]:
    """The cooling water price ratio to electricity, before carbon, and its
    emission factor (kg/kWh), where no case bills them:
    ``COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE`` and
    ``COSTING_HPR_COOLING_WATER_EMISSION_FACTOR``, 0 where unset."""
    return (
        float(costing.hpr_price_ratio_cooling_water_to_ele or 0.0),
        float(costing.hpr_cooling_water_emission_factor or 0.0),
    )


def default_refrigeration_to_power_ratio(
    *, T_min: float, costing, cw_ratio: float | None = None
) -> float:
    """Electricity per unit of heat removed by the default refrigeration utility.

    The default refrigeration is crude and static for a problem: it
    evaporates ``hpr_refrigeration_dt`` below the problem's minimum
    temperature ``T_min`` (degC), rejects heat at the cooling-water level
    (supply temperature plus its minimum approach), and runs at
    ``hpr_refrigeration_eta_ii`` of the Carnot COP. It never costs less than
    cooling water, whose ratio is ``cw_ratio`` (``costing``'s own when
    ``None``, 0 when unset).
    """
    if cw_ratio is None:
        cw_ratio = costing.hpr_price_ratio_cooling_water_to_ele or 0.0
    cw_ratio = max(float(cw_ratio), 0.0)
    T_evap = float(T_min) - float(costing.hpr_refrigeration_dt) + 273.15
    T_cond = (
        float(costing.hpr_cooling_water_temperature)
        + float(costing.hpr_cooling_water_dt_min)
        + 273.15
    )
    eta = float(costing.hpr_refrigeration_eta_ii)
    if T_cond <= T_evap or T_evap <= 0.0 or eta <= 0.0:
        return cw_ratio
    cop = eta * T_evap / (T_cond - T_evap)
    return max(1.0 / cop, cw_ratio)


################################################################################
# Helper Functions
################################################################################


def _prepare_hpr_background_profile(
    *,
    Q_hpr_target: float,
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    config: Configuration,
    is_heat_pumping: bool,
    is_cold: bool,
    water: Water | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StreamCollection]:
    is_refrigeration_source = (not is_cold) and (not is_heat_pumping)
    background_streams = None
    if is_cold and is_heat_pumping:
        T_vals, H_vals = _get_reduced_bckgrd_cascade_till_Q_target(
            Q_hpr_target, T_vals, H_vals, is_cold=is_cold
        )
    elif is_refrigeration_source:
        # The refrigerator searches over the coldest Q_hpr_target of the
        # cooling, but is evaluated against the full cooling profile: the
        # warmer rest goes to cooling water and air, and any default
        # refrigeration that rest needs on its own is allowed for.
        background_streams = _background_streams(T_vals, H_vals, config)
        (T_vals, H_vals), _rest = _split_cooling_profile_at_coldest_Q_target(
            Q_hpr_target, T_vals, H_vals
        )

    T_vals, H_vals, z_amb = _get_simplified_bckgrd_cascade_and_z_amb(
        T_vals=T_vals,
        H_vals=H_vals,
        config=config,
        is_cold=is_cold,
        water=water,
    )
    if background_streams is None:
        background_streams = _create_stream_collection_of_background_profile(
            T_vals, H_vals
        )
    return T_vals, H_vals, z_amb, background_streams


def _background_streams(
    T_vals: np.ndarray, H_vals: np.ndarray, config: Configuration
) -> StreamCollection:
    """Build background streams for an evaporator-side cooling profile."""
    T_vals, H_vals, _z_amb = _get_simplified_bckgrd_cascade_and_z_amb(
        T_vals=np.asarray(T_vals, dtype=float).copy(),
        H_vals=np.asarray(H_vals, dtype=float).copy(),
        config=config,
        is_cold=False,
    )
    return _create_stream_collection_of_background_profile(T_vals, H_vals)


def _create_stream_collection_of_background_profile(
    T_vals: np.ndarray,
    H_vals: np.ndarray,
) -> StreamCollection:
    """Convert a temperature-enthalpy profile into piecewise stream segments."""
    s = StreamCollection()

    T_vals = np.asarray(T_vals)
    H_vals = np.abs(np.asarray(H_vals))

    if delta_vals(T_vals).min() < tol:
        raise ValueError("Infeasible temperature interval detected in _store_TSP_data")

    dh_vals = delta_vals(H_vals)
    dh_indices = np.argwhere(np.abs(dh_vals) > tol).flatten()
    for i in dh_indices:
        if dh_vals[i] > tol:
            s.add(
                Stream(
                    supply_temperature=T_vals[i + 1],
                    target_temperature=T_vals[i],
                    heat_flow=dh_vals[i],
                )
            )
        elif -dh_vals[i] > tol:
            s.add(
                Stream(
                    supply_temperature=T_vals[i],
                    target_temperature=T_vals[i + 1],
                    heat_flow=-dh_vals[i],
                )
            )
    return s


def _apply_temperature_shift_for_hpr_stream_dtmin_cont(
    T_vals: np.ndarray,
    dtmin_hp: float,
) -> Tuple[np.ndarray, np.ndarray]:
    return T_vals - dtmin_hp, T_vals + dtmin_hp


def _get_reduced_bckgrd_cascade_till_Q_target(
    Q_hpr_target: float,
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    *,
    is_cold: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    if is_cold:
        if H_vals[0] < Q_hpr_target:
            return T_vals, H_vals

        i = H_vals.size - np.searchsorted(H_vals[::-1], Q_hpr_target, side="left") - 1
        if i == T_vals.size - 1:
            raise ValueError("Target for heat pumping cannot be zero.")
        T_cut = linear_interpolation(
            Q_hpr_target, H_vals[i], H_vals[i + 1], T_vals[i], T_vals[i + 1]
        )
        if T_cut - T_vals[i + 1] <= tol:
            # A cut on a steep segment just above a point leaves an interval
            # of no width: the point below takes the target, as the
            # refrigeration split drops a point at its cut.
            i += 1
        else:
            T_vals[i] = T_cut
        H_vals[i] = Q_hpr_target
        return T_vals[i:], H_vals[i:]

    targeted, _untargeted = _split_cooling_profile_at_coldest_Q_target(
        Q_hpr_target, T_vals, H_vals
    )
    return targeted


def _split_cooling_profile_at_coldest_Q_target(
    Q_hpr_target: float,
    T_vals: np.ndarray,
    H_vals: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    """Split a cooling profile into its coldest ``Q_hpr_target`` and the rest.

    ``T_vals`` descends from the pinch and ``H_vals`` falls from 0 to minus the
    total cooling. Refrigeration targets the coldest cooling, which only
    refrigeration can serve; the warmer rest is left to cooling water and air.
    Returns ``((T, H), rest)`` with the targeted ``H`` re-based to start at 0,
    and ``rest`` ``None`` when the target covers the whole profile.
    """
    T_vals = np.asarray(T_vals, dtype=float).copy()
    H_vals = np.asarray(H_vals, dtype=float).copy()
    total = -float(H_vals[-1])
    if total <= Q_hpr_target:
        return (T_vals, H_vals), None
    if Q_hpr_target <= tol:
        raise ValueError("Target for refrigeration cannot be zero.")

    H_cut = H_vals[-1] + Q_hpr_target  # cooling above this level is untargeted
    # First index whose cumulative cooling reaches past the cut.
    i = int(np.searchsorted(-H_vals, -H_cut, side="right"))
    i = min(max(i, 1), H_vals.size - 1)
    T_cut = linear_interpolation(
        H_cut, H_vals[i - 1], H_vals[i], T_vals[i - 1], T_vals[i]
    )
    targeted_T = np.concatenate([[T_cut], T_vals[i:]])
    targeted_H = np.concatenate([[H_cut], H_vals[i:]]) - H_cut
    rest_T = np.concatenate([T_vals[:i], [T_cut]])
    rest_H = np.concatenate([H_vals[:i], [H_cut]])
    keep = np.r_[True, np.abs(np.diff(targeted_T)) > tol]
    targeted_T, targeted_H = targeted_T[keep], targeted_H[keep]
    keep = np.r_[np.abs(np.diff(rest_T)) > tol, True]
    rest_T, rest_H = rest_T[keep], rest_H[keep]
    return (targeted_T, targeted_H), (rest_T, rest_H)


def _get_z_ambient(
    T_vals: np.ndarray,
    T_amb_star: float,
    is_cold: bool,
) -> Tuple[np.ndarray, float]:
    if is_cold:
        return np.where(T_vals > T_amb_star, 1.0, 0.0)
    return np.where(T_vals < T_amb_star, -1.0, 0.0)


def _get_simplified_bckgrd_cascade_and_z_amb(
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    config: Configuration,
    *,
    is_cold: bool,
    water: Water | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sign = 1 if is_cold else -1
    T_amb_star = (
        config.environment.temperature
        + (config.hpr.dt_env_cont + config.hpr.dt_cont) * sign
    )
    if water is not None:
        T_air = T_amb_star if config.hpr.ambient_air_enabled else np.inf
        T_amb_star = min(T_air, water.level + config.hpr.dt_cont)
    T_vals, H_vals = _add_T_amb_interval(
        T_vals, H_vals, T_amb_star, config.thermal.dt_phase_change, is_cold
    )
    z_amb = _get_z_ambient(T_vals=T_vals, T_amb_star=T_amb_star, is_cold=is_cold)
    H_vals += z_amb

    T_vals, H_vals = clean_composite_curve(T_vals, H_vals)

    z_amb = _get_z_ambient(
        T_vals=T_vals,
        T_amb_star=T_amb_star,
        is_cold=is_cold,
    )
    H_vals -= z_amb

    T_vals, H_vals, z_amb = _extend_profile_with_temperature_margin(
        T_vals, H_vals, z_amb, dt_margin=10.0
    )
    return T_vals, H_vals, z_amb


def _add_T_amb_interval(
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    T_amb: float,
    dt_phase_change: float,
    is_cold: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    H_label = ProblemTableLabel.H_NET_COLD if is_cold else ProblemTableLabel.H_NET_HOT
    pt = ProblemTable({ProblemTableLabel.T: T_vals, H_label: H_vals})
    T_amb_ls = (
        [T_amb, T_amb + dt_phase_change]
        if is_cold
        else [T_amb, T_amb - dt_phase_change]
    )
    pt.insert_temperature_interval(T_amb_ls)
    return pt[ProblemTableLabel.T], pt[H_label]


def _extend_profile_with_temperature_margin(
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    z_amb: np.ndarray,
    *,
    dt_margin: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if T_vals.size == 0:
        return T_vals, H_vals, z_amb

    T_ext = np.empty(T_vals.size + 2, dtype=T_vals.dtype)
    H_ext = np.empty(H_vals.size + 2, dtype=H_vals.dtype)
    z_ext = np.empty(z_amb.size + 2, dtype=z_amb.dtype)

    T_ext[0] = T_vals[0] + dt_margin
    T_ext[1:-1] = T_vals
    T_ext[-1] = T_vals[-1] - dt_margin

    H_ext[0] = H_vals[0]
    H_ext[1:-1] = H_vals
    H_ext[-1] = H_vals[-1]

    z_ext[0] = z_amb[0]
    z_ext[1:-1] = z_amb
    z_ext[-1] = z_amb[-1]
    return T_ext, H_ext, z_ext
