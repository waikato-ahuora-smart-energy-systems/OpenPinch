"""Detach and allocate a selected HPR residual using canonical problem input."""

import math

from ...analysis.targeting.residual import compute_residual_utility_target
from ...analysis.targeting.utilities import _apply_utility_duties, is_default_utility
from ...domain.configuration import Configuration
from ...domain.configuration_fields import USER_CONFIG_FIELD_SPECS
from ...domain.enums import TargetType, ZoneType
from ...domain.hpr import HPRResidualSnapshot
from ...domain.zone import Zone
from .._problem.input.utilities import _get_hot_and_cold_utilities, input_price
from .hpr_selection import hpr_result_digest, validate_hpr_target


def residual_basis(problem):
    return (
        problem._validated_data.residual_basis
        if problem._validated_data is not None
        else None
    )


def create_hpr_residual_case(problem, *, base_target, project_name=None):
    target = validate_hpr_target(problem, base_target)
    data = target.hpr_residual
    if data is None or target.hpr_load is None:
        raise ValueError(
            "Residual utility conversion requires a supported scalar HPR target."
        )
    basis = HPRResidualSnapshot(
        data=data,
        source_identity=target.provenance.identity,
        source_fingerprint=target.provenance.input_fingerprint,
        source_zone=target.scope,
        result_digest=hpr_result_digest(target),
    )
    idx = target.period_idx

    def scalar(value):
        return (
            None
            if value is None
            else {"value": float(value[idx]), "unit": str(value.unit)}
        )

    def maximum_duty(value):
        # Identity-aware caps use NaN internally for periods without a limit.
        # Canonical scalar input expresses that case as an absent capacity.
        if value is None or math.isnan(float(value[idx])):
            return None
        return scalar(value)

    utilities = []
    for side, collection in (
        ("Hot", target.hot_utilities),
        ("Cold", target.cold_utilities),
    ):
        for u in collection:
            if is_default_utility(u):
                # Preparing the case adds its own; written here it would come
                # back as a given one that may set the cooling price.
                continue
            item = {
                "name": u.name,
                "type": side,
                "t_supply": scalar(u.supply_temperature),
                "t_target": scalar(u.target_temperature),
                "heat_flow": 0.0,
                "dt_cont": scalar(u.effective_delta_t_contribution),
                "htc": scalar(u.heat_transfer_coefficient),
                # As given: preparing the case prices it for rejection again.
                "price": scalar(input_price(u)),
                "emission_factor": u.emission_factor,
                "active": u.is_active,
                "maximum_heat_flow": maximum_duty(u.maximum_heat_flow),
                "fluid_name": u.fluid_name,
                "fluid_phase": u.fluid_phase,
                "p_supply": scalar(u.supply_pressure),
                "p_target": scalar(u.target_pressure),
                "h_supply": scalar(u.supply_enthalpy),
                "h_target": scalar(u.target_enthalpy),
            }
            if u.segments:
                item["heat_flow"] = None
                duties = [float(part.heat_flow[idx]) for part in u.segments]
                total = sum(duties)
                fractions = (
                    [q / total for q in duties]
                    if total > 0
                    else u._segment_targeting_fractions.get(idx)
                )
                if fractions is None:
                    raise ValueError("Segmented utility has no scalable duty profile.")
                item["segments"] = [
                    {
                        "t_supply": scalar(part.supply_temperature),
                        "t_target": scalar(part.target_temperature),
                        "heat_flow": {"value": fraction, "unit": "kW"},
                        "dt_cont": scalar(part.effective_delta_t_contribution),
                        "htc": scalar(part.heat_transfer_coefficient),
                        "price": scalar(input_price(part)),
                        "p_supply": scalar(part.supply_pressure),
                        "p_target": scalar(part.target_pressure),
                        "h_supply": scalar(part.supply_enthalpy),
                        "h_target": scalar(part.target_enthalpy),
                    }
                    for part, fraction in zip(u.segments, fractions, strict=True)
                ]
            utilities.append(item)

    options = {
        k: v
        for k, v in target.config._values.items()
        if k in USER_CONFIG_FIELD_SPECS and not k.startswith("HPR_")
    }
    zone = problem.master_zone.get_subzone(target.scope)
    options.update(
        # The case has a multiplier of 1, so what its default utilities and
        # placed levels carry is multiplied here, as its utilities' own is.
        THERMAL_DT_CONT=target.config.thermal.dt_cont * zone.dt_cont_multiplier,
        PROBLEM_PERIOD_IDS=[data.period_id],
        PROBLEM_PERIOD_WEIGHTS=[1.0],
        HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=False,
    )
    name = project_name or f"{problem.project_name} residual"
    return type(problem)(
        source={
            "streams": [],
            "utilities": utilities,
            "options": options,
            "residual_basis": basis.model_dump(mode="json"),
            "zone_tree": {"name": name, "type": "Process Zone"},
        },
        project_name=name,
    )


def residual_utility_service(data):
    def service(zone, args=None):
        if args and args.get("period_id") not in (None, data.period_id):
            raise ValueError("Select the frozen residual period.")
        target = compute_residual_utility_target(zone, data)
        zone.targets[TargetType.DI.value] = target
        return zone

    return service


def _last_wanted(temperatures, duties) -> float:
    """The temperature nearest the pinch by which all of ``duties`` is wanted:
    the profile's grid goes on to levels of the machine that need none."""
    total = max(duties)
    rows = [T for T, duty in zip(temperatures, duties, strict=True) if duty == total]
    return min(rows) if duties[0] == total else max(rows)


def prepare_residual_problem(input_data, project_name):
    from .._problem.input.canonicalization import _zone_label

    data = input_data.residual_basis.data
    # A zone's dots become dashes, as on every other problem's root.
    project = _zone_label(project_name)
    name = (
        _zone_label(input_data.zone_tree.name)
        if input_data.zone_tree is not None
        else project
    )
    config = Configuration(
        options=input_data.options or {},
        top_zone_name=project,
        top_zone_identifier=ZoneType.P.value,
    )
    zone = Zone(
        name=name,
        type=ZoneType.P.value,
        config=config,
    )
    zone.set_period_context({data.period_id: 0}, config.problem.period_weights, 1)
    temperatures = data.profile.temperatures
    need = data.cooling_need
    if need is None:
        need = max(data.profile.cooling)
    utilities = _get_hot_and_cold_utilities(
        utilities=input_data.utilities,
        hu_t_min=_last_wanted(temperatures, data.profile.heating),
        cu_t_max=_last_wanted(temperatures, data.profile.cooling),
        config=config,
        # The profile adds up the cooling along the grid.
        cooling_need=lambda _period_idx: need,
    )

    _apply_utility_duties(utilities, (0.0,) * len(utilities), idx=0)
    zone.hot_utilities = utilities.get_hot_utility_streams()
    zone.cold_utilities = utilities.get_cold_utility_streams()
    return zone
