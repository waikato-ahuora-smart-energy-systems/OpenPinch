"""Service-layer orchestration helpers for prepared OpenPinch workflows."""

from __future__ import annotations

from ..analysis.energy_transfer.diagram import compute_energy_transfer_target
from ..analysis.energy_transfer.service import run_energy_transfer_analysis_service
from ..analysis.exergy.service import (
    apply_exergy_targeting,
    run_exergy_targeting_service,
)
from ..analysis.heat_pumps.service import (
    compute_direct_heat_pump_or_refrigeration_target,
    compute_indirect_heat_pump_or_refrigeration_target,
)
from ..analysis.orc.service import compute_direct_orc_target
from ..analysis.power.service import (
    get_power_cogeneration_above_pinch,
    run_power_cogeneration_service,
)
from ..analysis.targeting.context import (
    apply_zone_config_overrides,
    record_selected_period,
    target_matches_requested_period,
)
from ..analysis.targeting.direct import compute_direct_integration_targets
from ..analysis.targeting.indirect import (
    compute_indirect_integration_targets,
    compute_subzone_aggregate_target,
)
from ..contracts.input import TargetInput
from ..domain.enums import TargetType, ZoneType
from ..domain.zone import Zone
from ._problem.input.construction import prepare_problem

__all__ = [
    "data_preprocessing_service",
    "direct_heat_integration_service",
    "exergy_targeting_service",
    "indirect_heat_integration_service",
    "direct_heat_pump_service",
    "indirect_heat_pump_service",
    "direct_refrigeration_service",
    "indirect_refrigeration_service",
    "direct_orc_service",
    "power_cogeneration_service",
    "area_cost_targeting_service",
    "energy_transfer_analysis_service",
]


def data_preprocessing_service(
    input_data: TargetInput,
    project_name: str = "Site",
) -> Zone:
    """Validate raw input data and construct the in-memory zone tree."""
    if input_data.residual_basis is not None:
        from .workflows.residual_utility import prepare_residual_problem

        return prepare_residual_problem(input_data, project_name)
    return prepare_problem(
        project_name=project_name,
        streams=input_data.streams,
        utilities=input_data.utilities,
        options=input_data.options,
        zone_tree=input_data.zone_tree,
    )


def direct_heat_integration_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run direct heat integration targeting for a prepared zone."""
    apply_zone_config_overrides(zone, args)
    record_selected_period(zone, args)
    prepared_profiles = (
        args.get("_prepared_direct_profiles") if isinstance(args, dict) else None
    )
    prepared_profile = (
        prepared_profiles.get(zone.address)
        if isinstance(prepared_profiles, dict)
        else None
    )
    if prepared_profile is None:
        target = compute_direct_integration_targets(zone, args)
    else:
        target = compute_direct_integration_targets(
            zone,
            args,
            prepared_profile=prepared_profile,
        )
    zone.add_target(target)
    return zone


def indirect_heat_integration_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run indirect heat integration targeting for a prepared zone.

    A zone with no child zones (a leaf process zone or unit operation) has
    nothing to integrate through utilities, so this service adds no Total
    Site target to it (its row read 0 kW), whether the traversal or
    ``include_subzones=False`` reaches it.
    Utility heat pump and refrigeration services still build their base on
    it (``_indirect_heat_integration``), and that base row stays: the leaf is
    returned as it is, not cleared.
    """
    if not zone.subzones:
        return zone
    return _indirect_heat_integration(zone, args)


def _indirect_heat_integration(zone: Zone, args: dict | None = None) -> Zone:
    """The zone's Total Site (indirect) targets, on any zone."""
    apply_zone_config_overrides(zone, args)
    if not target_matches_requested_period(
        zone.targets.get(TargetType.DI.value),
        args=args,
        period_ids=zone.period_ids,
        config=zone.config,
    ):
        direct_heat_integration_service(zone, args)
    for subzone in zone.subzones.values():
        if not target_matches_requested_period(
            subzone.targets.get(TargetType.DI.value),
            args=args,
            period_ids=subzone.period_ids,
            config=subzone.config,
        ):
            direct_heat_integration_service(subzone, args)
        # A child Site, Community or Region takes part through its own Total
        # Site result, built for this period (raised by the review of #608).
        if (
            subzone.subzones
            and subzone.type != ZoneType.P.value
            and not target_matches_requested_period(
                subzone.targets.get(TargetType.II.value),
                args=args,
                period_ids=subzone.period_ids,
                config=subzone.config,
            )
        ):
            _indirect_heat_integration(subzone, args)
    record_selected_period(zone, args)
    zone.add_target(compute_subzone_aggregate_target(zone, args))
    target = compute_indirect_integration_targets(zone, args)
    if target is not None:
        zone.add_target(target)
    return zone


def direct_heat_pump_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run direct Heat Pump targeting after ensuring a base DI target exists."""
    apply_zone_config_overrides(zone, args)
    record_selected_period(zone, args)
    if not target_matches_requested_period(
        zone.targets.get(TargetType.DI.value),
        args=args,
        period_ids=zone.period_ids,
        config=zone.config,
    ):
        direct_heat_integration_service(zone, args)
    target = compute_direct_heat_pump_or_refrigeration_target(
        zone,
        is_heat_pumping=True,
        args=args,
    )
    if target is None:
        zone.targets.pop(TargetType.DHP.value, None)
    else:
        zone.add_target(target)
    return zone


def indirect_heat_pump_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run indirect Heat Pump targeting after ensuring an indirect target exists."""
    apply_zone_config_overrides(zone, args)
    record_selected_period(zone, args)
    if not target_matches_requested_period(
        zone.targets.get(TargetType.II.value),
        args=args,
        period_ids=zone.period_ids,
        config=zone.config,
    ):
        _indirect_heat_integration(zone, args)
    target = compute_indirect_heat_pump_or_refrigeration_target(
        zone,
        is_heat_pumping=True,
        args=args,
    )
    if target is None:
        zone.targets.pop(TargetType.IHP.value, None)
    else:
        zone.add_target(target)
    return zone


def direct_refrigeration_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run direct refrigeration targeting after ensuring a base DI target exists."""
    apply_zone_config_overrides(zone, args)
    record_selected_period(zone, args)
    if not target_matches_requested_period(
        zone.targets.get(TargetType.DI.value),
        args=args,
        period_ids=zone.period_ids,
        config=zone.config,
    ):
        direct_heat_integration_service(zone, args)
    target = compute_direct_heat_pump_or_refrigeration_target(
        zone,
        is_heat_pumping=False,
        args=args,
    )
    if target is None:
        zone.targets.pop(TargetType.DR.value, None)
    else:
        zone.add_target(target)
    return zone


def indirect_refrigeration_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run indirect refrigeration after ensuring an indirect target exists."""
    apply_zone_config_overrides(zone, args)
    record_selected_period(zone, args)
    if not target_matches_requested_period(
        zone.targets.get(TargetType.II.value),
        args=args,
        period_ids=zone.period_ids,
        config=zone.config,
    ):
        _indirect_heat_integration(zone, args)
    target = compute_indirect_heat_pump_or_refrigeration_target(
        zone,
        is_heat_pumping=False,
        args=args,
    )
    if target is None:
        zone.targets.pop(TargetType.IR.value, None)
    else:
        zone.add_target(target)
    return zone


def direct_orc_service(zone: Zone, args: dict | None = None) -> Zone:
    """Run ORC targeting after ensuring a base DI target exists."""
    apply_zone_config_overrides(zone, args)
    record_selected_period(zone, args)
    if not target_matches_requested_period(
        zone.targets.get(TargetType.DI.value),
        args=args,
        period_ids=zone.period_ids,
        config=zone.config,
    ):
        direct_heat_integration_service(zone, args)
    target = compute_direct_orc_target(zone, args)
    if target is None:
        zone.targets.pop(TargetType.DORC.value, None)
    else:
        zone.add_target(target)
    return zone


def power_cogeneration_service(zone: Zone, args: dict | None = None) -> Zone:
    """Put a turbine on the named base target, or else on the zone's own heat
    target."""
    return run_power_cogeneration_service(
        zone,
        args,
        refresh_services={
            TargetType.DI.value: direct_heat_integration_service,
            TargetType.II.value: indirect_heat_integration_service,
            TargetType.DHP.value: direct_heat_pump_service,
            TargetType.DR.value: direct_refrigeration_service,
            TargetType.IHP.value: indirect_heat_pump_service,
            TargetType.IR.value: indirect_refrigeration_service,
        },
        cogeneration_func=get_power_cogeneration_above_pinch,
    )


def exergy_targeting_service(zone: Zone, args: dict | None = None) -> Zone:
    """Enrich the named base target, or else the zone's own heat target, with
    exergy outputs."""
    return run_exergy_targeting_service(
        zone,
        args,
        refresh_services={
            TargetType.DI.value: direct_heat_integration_service,
            TargetType.II.value: indirect_heat_integration_service,
        },
        apply_func=apply_exergy_targeting,
    )


def area_cost_targeting_service(zone: Zone, args: dict | None = None) -> Zone:
    """Refresh direct integration targets before area and cost reporting."""
    apply_zone_config_overrides(zone, args)
    direct_heat_integration_service(zone, args)
    return zone


def energy_transfer_analysis_service(zone: Zone, args: dict | None = None) -> Zone:
    """Create the energy-transfer diagram and heat-surplus/deficit table."""
    return run_energy_transfer_analysis_service(
        zone,
        args,
        refresh_services={
            TargetType.DI.value: direct_heat_integration_service,
            TargetType.II.value: indirect_heat_integration_service,
        },
        compute_func=compute_energy_transfer_target,
    )
