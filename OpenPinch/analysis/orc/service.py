"""Public entry point for organic Rankine cycle (ORC) targeting.

The ORC is a heat engine on a zone's process surplus below the pinch: its
evaporators take heat the process would otherwise reject to cold utility, and
its condensers reject what is not turned into power to cooling. With heat pump
and refrigeration targeting it shares the price of the cooling left
(``targeting.cooling_bill``), and no settings.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import replace

import numpy as np

from ...domain.configuration import Configuration, tol
from ...domain.enums import GraphType, ProblemTableLabel, TargetType
from ...domain.problem_table import ProblemTable
from ...domain.stream_value_state import resolve_period_weights
from ...domain.targets import DirectOrcTarget
from ...domain.value import Value
from ...domain.zone import Zone
from ..economics import compute_capital_recovery_factor, effective_price
from ..machine_approach import machine_configuration
from ..numerics import get_period_index
from ..targeting.context import place_name, without_turbine
from ..targeting.direct import compute_direct_integration_targets
from ..targeting.grand_composite import (
    get_GCC_without_pockets,
    get_seperated_gcc_heat_load_profiles,
)
from ..targeting.utilities import (
    ambient_cooling,
    ambient_sink,
    charge_rejected_heat,
    compute_utility_cost,
    compute_utility_emissions,
    cooling_margin,
    priced_at_need,
    retarget_residual_utilities,
    with_ambient_sink,
)
from .bill import (
    condenser_needed,
    orc_bill,
    orc_columns,
    orc_residual_gcc,
    orc_streams,
    rejects_by_duty,
    with_condenser,
)
from .carnot import OrcDesign
from .costing import OrcCosts
from .inputs import OrcTargetInputs
from .profile import OrcHeatSource, orc_heat_source_from_gcc
from .search import (
    OrcDoesNotPay,
    OrcSearchResult,
    OrcTargetingError,
    optimise_carnot_orc,
    require_beneficial,
)
from .shared import (
    SharedOrcPeriod,
    optimise_shared_carnot_orc,
    optimise_shared_simulated_orc,
)
from .simulated import optimise_simulated_orc

__all__ = [
    "compute_direct_orc_target",
    "orc_target_inputs",
]


def orc_cooling_basis(
    costing, cooling: tuple[float, float] | None = None
) -> tuple[float, float]:
    """The ORC's cooling price ($/MWh, before carbon) and emission factor
    (kg/kWh): ``COSTING_ORC_COOLING_PRICE`` and
    ``COSTING_ORC_COOLING_EMISSION_FACTOR`` where set, else those of
    ``cooling``, the case's utility that rejects heat to ambient (review
    finding 22); with neither, 0."""
    price, factor = costing.orc_cooling_price, costing.orc_cooling_emission_factor
    if price is None:
        price = max(float(cooling[0]), 0.0) if cooling is not None else 0.0
    if factor is None:
        factor = float(cooling[1]) if cooling is not None else 0.0
    return float(price), float(factor)


def _relieved_basis(
    costing, relieved: tuple[float, float] | None
) -> tuple[float, float] | None:
    """The price and factor of the process cooling an ORC takes over: those
    of ``relieved``, but the ORC's own settings where given, as in
    ``orc_cooling_basis``; ``None`` where it costs what the ORC's does."""
    if relieved is None:
        return None
    price, factor = costing.orc_cooling_price, costing.orc_cooling_emission_factor
    return (
        float(relieved[0] if price is None else price),
        float(relieved[1] if factor is None else factor),
    )


def _cooling_with_an_orc(target, config: Configuration, idx: int):
    """The cold utilities of a zone with an ORC, the ambient cooling its heat
    is rejected at and the cooling it takes over (price in $/MWh before
    carbon, factor in kg/kWh). In a case with mains only the first gain the
    default ``CU`` and the last is what those mains cost, their mean; else
    all cooling costs the ambient price and the last is ``None``."""
    given = target.cold_utilities
    cold_utilities = with_ambient_sink(given, config, idx)
    relieved = None
    if cold_utilities is not given:
        duty = float(given.sum_stream_attribute("heat_flow", idx=idx))
        relieved = (0.0, 0.0)
        if duty > tol:
            relieved = (
                1000.0 * compute_utility_cost(given, period_idx=idx) / duty,
                float(
                    compute_utility_emissions(
                        given, period_idx=idx, annual_op_time=1000.0
                    ).value
                )
                / duty,
            )
    return cold_utilities, ambient_cooling(cold_utilities, idx), relieved


def orc_target_inputs(
    config: Configuration,
    args: dict | None = None,
    *,
    cooling: tuple[float, float] | None = None,
    relieved: tuple[float, float] | None = None,
) -> OrcTargetInputs:
    """Collect the ORC settings of one zone's configuration; ``cooling`` is
    the case's ambient cooling (``orc_cooling_basis``) and ``relieved`` the
    process cooling the ORC takes over, where that costs something else."""
    orc = config.orc
    costing = config.costing
    cooling_price, cooling_factor = orc_cooling_basis(costing, cooling)
    relieved = _relieved_basis(costing, relieved)
    crf = (
        compute_capital_recovery_factor(costing.discount_rate, costing.service_life)
        if costing.orc_capital_recovery_enabled
        else 0.0
    )
    runtime = args or {}
    return OrcTargetInputs(
        n_stages=int(orc.n_stages),
        eta_ii=float(orc.eta_ii_carnot),
        dt_cont=float(orc.dt_cont),
        T_cond=float(orc.t_cond),
        min_lift=float(orc.min_lift),
        dt_phase_change=float(config.thermal.dt_phase_change),
        load_fraction=float(orc.load_fraction),
        # Its power displaces grid electricity, credited with its carbon.
        ele_price=effective_price(
            costing.orc_ele_price, costing.ele_emission_factor, costing.carbon_price
        ),
        cooling_price=effective_price(
            cooling_price, cooling_factor, costing.carbon_price
        ),
        relieved_price=(
            None
            if relieved is None
            else effective_price(*relieved, costing.carbon_price)
        ),
        annual_hours=float(costing.annual_op_time),
        equipment_cost=float(costing.orc_equipment_cost),
        installation_factor=float(costing.orc_installation_factor),
        cost_exp=float(costing.orc_cost_exp),
        capital_recovery_factor=float(crf),
        objective=str(orc.objective),
        capital_budget=(
            None if orc.capital_budget is None else float(orc.capital_budget)
        ),
        max_multistart=int(orc.max_multistart),
        bb_minimiser=str(orc.bb_minimiser),
        maximum_iterations=int(runtime.get("maximum_iterations", 300)),
        fluids=tuple(str(fluid) for fluid in orc.fluids),
        eta_turbine=float(orc.eta_turbine),
        eta_pump=float(orc.eta_pump),
        max_superheat=float(orc.max_superheat),
        dt_recuperator=(float(orc.dt_recuperator) if orc.recuperator_enabled else None),
    )


def compute_direct_orc_target(
    zone: Zone,
    args: dict | None = None,
) -> DirectOrcTarget:
    """Target an ORC on one zone's direct-integration surplus.

    ``ORC_MODEL``, set by the calling method, selects ``"carnot"`` or
    ``"simulated"``; the simulated search starts from the Carnot design.
    Where the zone has no surplus below the pinch, or one too cold for an ORC, or
    no ORC pays, the target is the case without one and says why
    (``no_machine_reason``). Raises ``OrcTargetingError`` where the case names an
    unknown fluid.
    """
    try:
        return _orc_target(zone, args)
    except OrcDoesNotPay as error:
        why = str(error)
    idx, period_id = get_period_index(period_ids=zone.period_ids, args=args)
    base = without_turbine(zone.targets[TargetType.DI.value])
    place = place_name(zone, period_id)
    source = _surplus(base)
    reason = _place_and_surplus(place, source) + (f": {why}" if source else ".")
    cost, emitted = base._cost_and_emissions_without_components()
    dt_phase_change = float(zone.config.thermal.dt_phase_change)
    none = OrcSearchResult(
        design=OrcDesign((), (), float(zone.config.orc.t_cond), (), ()),
        costs=OrcCosts((), 0.0, 0.0, 0.0, 0.0, 0.0),
        x=(),
    )
    return DirectOrcTarget.model_validate(
        {
            **_target_identity(zone, idx, period_id),
            "pt": deepcopy(base.pt),
            "graphs": orc_graphs(base.pt, none.design, dt_phase_change),
            "hot_utilities": base.hot_utilities.copy(deep=True),
            "cold_utilities": base.cold_utilities.copy(deep=True),
            "hot_utility_target": base.hot_utility_target,
            "cold_utility_target": base.cold_utility_target,
            "heat_recovery_target": base.heat_recovery_target,
            "heat_recovery_limit": base.heat_recovery_limit,
            "degree_of_int": base.degree_of_int,
            "utility_cost": cost,
            "utility_emissions": Value(emitted, "t/y"),
            "hot_pinch": base.hot_pinch,
            "cold_pinch": base.cold_pinch,
            **_orc_summary(none, model=str(zone.config.orc.model)),
            "orc_emissions_change": Value(0.0, "t/y"),
            "no_machine_reason": reason,
        }
    )


def _surplus(base_target) -> OrcHeatSource | None:
    """The heat below the pinch that an ORC can take, or ``None``."""
    pt = base_target.pt
    return orc_heat_source_from_gcc(
        np.asarray(pt[ProblemTableLabel.T], dtype=float),
        np.asarray(pt[ProblemTableLabel.H_NET_A], dtype=float),
        tol=tol,
    )


def _target_identity(zone: Zone, idx: int, period_id) -> dict:
    """The fields of an ORC target that say what it is a target of."""
    return {
        "zone_name": zone.name,
        "scope": zone.address,
        "zone_type": zone.type,
        "type": TargetType.DORC.value,
        "parent_zone": zone.parent_zone,
        "config": zone.config,
        "period_id": period_id,
        "period_idx": idx,
    }


def _orc_target(zone: Zone, args: dict | None) -> DirectOrcTarget:
    """``compute_direct_orc_target``, raising ``OrcDoesNotPay`` where no ORC
    pays."""
    idx, period_id = get_period_index(period_ids=zone.period_ids, args=args)
    base_target = without_turbine(zone.targets[TargetType.DI.value])
    pt = deepcopy(base_target.pt)
    source = _surplus(base_target)
    shared_over_periods = _shared_over_periods(zone)
    if source is None and not shared_over_periods:
        raise OrcDoesNotPay("No surplus heat below the pinch.")
    # Its cooling leaves as the case's does (review finding 22).
    cold_utilities, cooling, relieved = _cooling_with_an_orc(
        base_target, zone.config, idx
    )
    inputs = orc_target_inputs(
        machine_configuration(zone), args, cooling=cooling, relieved=relieved
    )
    if relieved is not None:
        warnings.warn(
            "The case gives steam or hot water mains but no cooling water or air, "
            "so the heat the ORC rejects is charged to the default cold utility "
            "CU at COSTING_UTILITY_PRICE "
            f"({zone.config.costing.utility_price:g} $/MWh); give a cold utility "
            "that starts near ENV_TEMPERATURE.",
            UserWarning,
            stacklevel=4,
        )
    by_the_bill = cooling is not None and _priced_by_the_bill(zone.config.costing)
    if by_the_bill and source is not None:
        bill = orc_bill(base_target, zone.config, inputs, idx)
        source = replace(source, bill=bill)
    _warn_condenser_below_cooler(cold_utilities, inputs, period_idx=idx)
    model = str(zone.config.orc.model)
    if shared_over_periods:
        periods, period_targets = _shared_periods(zone, args)
        if not periods:
            raise OrcDoesNotPay("No period has surplus heat below its pinch.")
        if model == "carnot":
            shared = optimise_shared_carnot_orc(periods, inputs)
        elif model == "simulated":
            try:
                carnot = optimise_shared_carnot_orc(periods, inputs)
            except OrcTargetingError:
                carnot = None
            shared = optimise_shared_simulated_orc(periods, inputs, carnot=carnot)
        else:
            raise ValueError(f"Unknown ORC model {model!r}.")
        selected = period_id if period_id is not None else _period_id_at(zone, idx)
        # A period with no surplus runs the installed machine idle: it keeps
        # its row, with the machine's capital and the year's cost (Codex
        # review of #689).
        design = shared.operation.get(selected) or _idle(shared.design)
        result = OrcSearchResult(design=design, costs=shared.costs, x=shared.x)
    elif model == "carnot":
        result = optimise_carnot_orc(source, inputs)
    elif model == "simulated":
        try:
            carnot = optimise_carnot_orc(source, inputs)
        except OrcTargetingError:
            carnot = None
        result = optimise_simulated_orc(source, inputs, carnot=carnot)
    else:
        raise ValueError(f"Unknown ORC model {model!r}.")
    utilities = _residual_utility_summary(
        pt=pt,
        base_target=base_target,
        design=result.design,
        dt_phase_change=inputs.dt_phase_change,
        dt_cont=inputs.dt_cont,
        period_idx=idx,
        costing=zone.config.costing,
    )
    # A target kept from an earlier call holds the process components'
    # electricity, which this one is charged once it is on its zone (L3).
    base_cost, base_emitted = base_target._cost_and_emissions_without_components()
    emitted = None
    if cooling is not None:
        emitted = float(utilities["utility_emissions"].to("t/y").value) - base_emitted
    if by_the_bill:
        if shared_over_periods:
            change = _shared_bill_change(
                shared, periods, period_targets, inputs, zone.config.costing
            )
        else:
            change = (utilities["utility_cost"] - base_cost) * inputs.annual_hours
        result = _settled(result, change)
        require_beneficial(result, inputs)
    hot_streams, cold_streams = orc_streams(
        result.design,
        dt_cont=inputs.dt_cont,
        dt_phase_change=inputs.dt_phase_change,
    )
    target = DirectOrcTarget.model_validate(
        {
            **_target_identity(zone, idx, period_id),
            "orc_hot_streams": hot_streams,
            "orc_cold_streams": cold_streams,
            "pt": pt,
            "graphs": orc_graphs(pt, result.design, inputs.dt_phase_change),
            **utilities,
            **_orc_summary(result, model=model),
            "orc_emissions_change": _orc_emissions_change(
                result, zone.config, cooling, emitted
            ),
        }
    )
    if shared_over_periods and result.design.W_net_total < tol:
        runs = (
            period
            for period, design in shared.operation.items()
            if design.W_net_total >= tol
        )
        target._shared_runs_in = next(runs, None)
        # The year's machine stands idle here: its costs stay on the target.
        target.no_machine_reason = (
            f"{_place_and_surplus(place_name(zone, selected), source)}: "
            "the ORC that the periods share stands idle."
        )
    return target


def _place_and_surplus(place: str, source: OrcHeatSource | None) -> str:
    """``place`` with the surplus heat below its pinch."""
    if source is None:
        return f"{place} has no surplus heat below its pinch (0 kW)"
    return f"{place}, with {source.surplus:.6g} kW of surplus heat"


def _orc_emissions_change(
    result: OrcSearchResult,
    config: Configuration,
    cooling: tuple[float, float] | None = None,
    utilities_change: float | None = None,
) -> Value:
    """The CO2 change (t/y) of an ORC against no ORC: ``utilities_change``
    (t/y), that of the case's utilities, less the grid electricity its net
    power displaces, at ``COSTING_ELE_EMISSION_FACTOR``. Where the case's
    utilities do not say it, or ``COSTING_ORC_COOLING_EMISSION_FACTOR`` is
    set, the first is its condenser's cooling less the process cooling it
    relieves, at the cooling factor (``orc_cooling_basis``)."""
    design, costing = result.design, config.costing
    tonnes_per_kw = float(costing.annual_op_time) / 1000.0
    if utilities_change is None or costing.orc_cooling_emission_factor is not None:
        duty = float(design.Q_out_total) - float(design.Q_in_total)
        utilities_change = duty * orc_cooling_basis(costing, cooling)[1] * tonnes_per_kw
    displaced = float(design.W_net_total) * float(costing.ele_emission_factor)
    return Value(utilities_change - displaced * tonnes_per_kw, "t/y")


def _priced_by_the_bill(costing) -> bool:
    """Whether an ORC's cooling costs what the case's utilities do: not where
    ``COSTING_ORC_COOLING_PRICE`` or its emission factor is set."""
    return (
        costing.orc_cooling_price is None
        and costing.orc_cooling_emission_factor is None
    )


def _settled(result: OrcSearchResult, change: float) -> OrcSearchResult:
    """``result`` with ``change``, the change of the utility bill ($/y), as
    its cooling cost change: the figure the search charged it (``OrcBill``),
    read from the finished target."""
    costs = result.costs
    total = costs.annualized_capital_cost - costs.power_value + change
    return replace(
        result,
        costs=replace(
            costs, cooling_cost_change=change, total_annualized_cost_change=total
        ),
    )


def _shared_bill_change(shared, periods, targets, inputs, costing) -> float:
    """The change of the year's utility bill ($/y) with a shared ORC: each
    period's, by its share, against its target in ``targets``."""
    change = 0.0
    with warnings.catch_warnings():
        # The period targeted gives its own warnings.
        warnings.simplefilter("ignore")
        for period in periods:
            idx, target = targets[period.period_id]
            with_orc = _residual_utility_summary(
                pt=target.pt,
                base_target=target,
                design=shared.operation[period.period_id],
                dt_phase_change=inputs.dt_phase_change,
                dt_cont=inputs.dt_cont,
                period_idx=idx,
                costing=costing,
            )
            base_cost, _ = target._cost_and_emissions_without_components()
            change += period.share * (with_orc["utility_cost"] - base_cost)
    return change * inputs.annual_hours


def _idle(installed: OrcDesign) -> OrcDesign:
    """The installed machine taking no heat and making no power."""
    zero = tuple(0.0 for _ in installed.Q_in)
    return replace(installed, Q_in=zero, W_net=zero)


def _shared_over_periods(zone: Zone) -> bool:
    """Whether one ORC is designed for all of a multiperiod zone's periods."""
    return bool(zone.config.orc.multiperiod_optimization_enabled) and (
        len(zone.period_ids or {}) > 1
    )


def _period_id_at(zone: Zone, idx: int) -> str:
    return next(str(pid) for pid, at in zone.period_ids.items() if int(at) == idx)


def _shared_periods(
    zone: Zone, args: dict | None
) -> tuple[tuple[SharedOrcPeriod, ...], dict[str, tuple]]:
    """Each period's surplus below its own pinch and its share of the year,
    and its index and direct integration target by period id.

    Every period's direct integration target is computed for the purpose and
    the zone keeps the targets it had. A period with no surplus takes no part
    in the design but keeps its share, so the machine idles through it.
    """
    items = [(str(pid), int(at)) for pid, at in zone.period_ids.items()]
    weights = resolve_period_weights([pid for pid, _ in items], zone.weights)
    total = float(np.sum(weights))
    saved = dict(zone.targets)
    periods = []
    targets = {}
    try:
        for pid, at in items:
            period_args = {**(args or {}), "period_id": pid, "period_idx": at}
            target = compute_direct_integration_targets(zone, period_args)
            pt = target.pt
            source = orc_heat_source_from_gcc(
                np.asarray(pt[ProblemTableLabel.T], dtype=float),
                np.asarray(pt[ProblemTableLabel.H_NET_A], dtype=float),
                tol=tol,
            )
            if source is not None:
                targets[pid] = (at, target)
                # Each period's cooling at its own price (Codex review of #821).
                _, cooling, relieved = _cooling_with_an_orc(target, zone.config, at)
                inputs = orc_target_inputs(
                    machine_configuration(zone),
                    args,
                    cooling=cooling,
                    relieved=relieved,
                )
                if cooling is not None and _priced_by_the_bill(zone.config.costing):
                    bill = orc_bill(target, zone.config, inputs, at)
                    source = replace(source, bill=bill)
                periods.append(
                    SharedOrcPeriod(
                        pid,
                        float(weights[at]) / total,
                        source,
                        cooling_value=inputs.cooling_value,
                        relieved_value=inputs.relieved_value,
                    )
                )
    finally:
        zone.targets.clear()
        zone.targets.update(saved)
    return tuple(periods), targets


def _warn_condenser_below_cooler(cold_utilities, inputs, *, period_idx: int) -> None:
    """Warn when the ambient cooler returns too warm for the ORC's condenser
    (review finding 74; V-06): its heat is then booked by duty and the power
    is that of a colder condenser than the cooler allows."""
    cooler = ambient_sink(cold_utilities, period_idx)
    if cooler is None:
        return
    needed = condenser_needed(cooler, inputs.dt_cont, period_idx=period_idx)
    if inputs.T_cond < needed - tol:
        warnings.warn(
            f"The ORC condenses at {inputs.T_cond:g} degC (ORC_T_COND) but "
            f"{cooler.name}, which rejects heat to ambient, needs a condenser "
            f"at {needed:g} degC: its return plus both approaches. The heat is "
            "charged to the case's ambient coolers all the same; raise ORC_T_COND "
            "for the power that allows, or give a colder cold utility.",
            UserWarning,
            stacklevel=5,
        )


def _orc_summary(result: OrcSearchResult, *, model: str) -> dict:
    design, costs = result.design, result.costs
    return {
        "orc_model": model,
        "orc_fluid": design.fluid,
        "orc_superheat": design.superheat,
        "orc_n_stages": len(design.Q_in),
        "orc_evaporating_temperatures": design.T_evap,
        "orc_condensing_temperature": design.T_cond,
        "orc_stage_heat_in": design.Q_in,
        "orc_stage_net_power": design.W_net,
        "orc_heat_in": design.Q_in_total,
        "orc_condenser_duty": design.Q_out_total,
        "orc_net_power": design.W_net_total,
        "orc_thermal_efficiency": design.eta_thermal,
        "orc_machine_capital_costs": costs.machine_capital_costs,
        "orc_capital_cost": costs.capital_cost,
        "orc_annualized_capital_cost": costs.annualized_capital_cost,
        "orc_power_value": costs.power_value,
        "orc_cooling_cost_change": costs.cooling_cost_change,
        "orc_total_annualized_cost_change": costs.total_annualized_cost_change,
    }


def orc_graphs(
    pt: ProblemTable,
    design: OrcDesign,
    dt_phase_change: float,
) -> dict:
    """Return the GCC and net load profile tables with the ORC in place.

    The GCC graph shows the process GCC and the GCC after the ORC
    evaporators. The net load graph shows the process surplus and deficit
    with the ORC evaporators as a cold utility profile.
    """
    labels = (
        ProblemTableLabel.H_NET_A,
        ProblemTableLabel.H_NET_HOT,
        ProblemTableLabel.H_NET_COLD,
    )
    available = {label: pt[label] for label in labels if label.value in pt.columns}
    grid, columns, taken = orc_columns(
        pt[ProblemTableLabel.T], available, design, dt_phase_change
    )
    graphs = {}
    if ProblemTableLabel.H_NET_A in columns:
        graphs[GraphType.GCC_ORC.value] = ProblemTable(
            {
                ProblemTableLabel.T: grid,
                ProblemTableLabel.H_NET_A: columns[ProblemTableLabel.H_NET_A],
                ProblemTableLabel.H_NET_ORC: columns[ProblemTableLabel.H_NET_A] - taken,
            }
        )
    if {ProblemTableLabel.H_NET_HOT, ProblemTableLabel.H_NET_COLD} <= columns.keys():
        graphs[GraphType.NLP_ORC.value] = ProblemTable(
            {
                ProblemTableLabel.T: grid,
                ProblemTableLabel.H_NET_HOT: columns[ProblemTableLabel.H_NET_HOT],
                ProblemTableLabel.H_NET_COLD: columns[ProblemTableLabel.H_NET_COLD],
                # Cold utility profiles run from 0 at the top to minus the duty.
                ProblemTableLabel.H_COLD_ORC: -taken,
            }
        )
    return graphs


def _residual_utility_summary(
    *,
    pt: ProblemTable,
    base_target,
    design: OrcDesign,
    dt_phase_change: float,
    dt_cont: float,
    period_idx: int,
    costing,
) -> dict:
    """Retarget the zone's utilities against the GCC with the ORC in place,
    their cost with their carbon at ``costing``'s carbon price priced in and
    their emissions over its operating hours.

    The evaporators take their heat from the cascade, and the condenser puts
    its reject back as a source at its shifted temperature (``T_cond`` less
    the working fluid's contribution), so a cold utility takes it and only
    the net power leaves the cooling.
    """
    T_vals, residual = orc_residual_gcc(
        pt[ProblemTableLabel.T],
        pt[ProblemTableLabel.H_NET_A],
        design,
        dt_phase_change,
    )
    cold_utilities = with_ambient_sink(
        base_target.cold_utilities, base_target.config, period_idx
    )
    # A cooler too warm for the condenser takes its heat by duty (V-06).
    by_duty = rejects_by_duty(
        cold_utilities,
        design.T_cond,
        dt_cont=dt_cont,
        dt_phase_change=dt_phase_change,
        period_idx=period_idx,
    )
    if not by_duty:
        T_vals, residual = with_condenser(
            T_vals, residual, design, dt_cont=dt_cont, dt_phase_change=dt_phase_change
        )
    # Heat taken that is not there has to come from hot utility (V-08).
    excess = max(-float(residual.min()), 0.0)
    if excess > max(1e-3, 1e-6 * design.Q_in_total):
        warnings.warn(
            f"The ORC takes {excess:.6g} kW more heat than the process has at "
            "its temperatures, so both the hot and the cold utility rise by it.",
            UserWarning,
            stacklevel=2,
        )
    residual = residual + excess
    residual[np.abs(residual) <= tol] = 0.0
    residual_pt = ProblemTable(
        {ProblemTableLabel.T: T_vals, ProblemTableLabel.H_NET: residual}
    )
    get_GCC_without_pockets(residual_pt)
    T_vals = np.asarray(residual_pt[ProblemTableLabel.T], dtype=float)
    net = np.asarray(residual_pt[ProblemTableLabel.H_NET_NP], dtype=float)
    updates = get_seperated_gcc_heat_load_profiles(
        T_col=T_vals,
        H_net=net,
        is_process_stream=True,
    )["updates"]
    rejected = design.Q_out_total if by_duty else 0.0
    margin = cooling_margin(cold_utilities, period_idx)
    if margin is not None:
        # A limit binds, or no longer does, with the ORC in place.
        cooling = float(net[-1]) + rejected
        need = max(margin.need + cooling - float(base_target.cold_utility_target), 0.0)
        cold_utilities = priced_at_need(cold_utilities, need, period_idx)
    net_pt = ProblemTable({ProblemTableLabel.T: T_vals, ProblemTableLabel.H_NET: net})
    hot_utilities, cold_utilities = retarget_residual_utilities(
        T_vals=T_vals,
        residual_net=net,
        hot_profile=np.asarray(updates[ProblemTableLabel.H_NET_COLD], dtype=float),
        cold_profile=np.asarray(updates[ProblemTableLabel.H_NET_HOT], dtype=float),
        hot_utilities=base_target.hot_utilities.copy(deep=True),
        cold_utilities=cold_utilities.copy(deep=True),
        is_real_temperatures=False,
        period_idx=period_idx,
        # In the case's own order (DIRECT_UTILITY_ORDER; Codex review of
        # #818).
        by_price=base_target.config.direct.utility_order == "price",
        carbon_price=float(costing.carbon_price),
    )
    cold_utilities = charge_rejected_heat(
        cold_utilities,
        rejected,
        base_target.config,
        period_idx=period_idx,
        machine="the ORC",
        remedy="lower ORC_LOAD_FRACTION",
    )
    hot_pinch, cold_pinch = net_pt.pinch_temperatures(col_H=ProblemTableLabel.H_NET)
    utility_cost = compute_utility_cost(
        hot_utilities,
        cold_utilities,
        period_idx=period_idx,
        carbon_price=float(costing.carbon_price),
    )
    utility_emissions = compute_utility_emissions(
        hot_utilities,
        cold_utilities,
        period_idx=period_idx,
        annual_op_time=float(costing.annual_op_time),
    )
    return {
        "hot_utilities": hot_utilities,
        "cold_utilities": cold_utilities,
        "hot_utility_target": float(
            hot_utilities.sum_stream_attribute("heat_flow", idx=period_idx)
        ),
        "cold_utility_target": float(
            cold_utilities.sum_stream_attribute("heat_flow", idx=period_idx)
        ),
        "heat_recovery_target": float(base_target.heat_recovery_target),
        "heat_recovery_limit": base_target.heat_recovery_limit,
        "degree_of_int": base_target.degree_of_int,
        "utility_cost": utility_cost,
        "utility_emissions": utility_emissions,
        "hot_pinch": hot_pinch,
        "cold_pinch": cold_pinch,
    }
