"""Closed capability declarations for named analysis workflows."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ....domain.configuration_fields import USER_CONFIG_FIELD_SPECS
from ....domain.enums import ZoneType

PROCESS_SCOPES = (ZoneType.S.value, ZoneType.P.value, ZoneType.UO.value)
AGGREGATE_SCOPES = (
    ZoneType.R.value,
    ZoneType.C.value,
    ZoneType.S.value,
    ZoneType.P.value,
)


@dataclass(frozen=True)
class AnalysisMethodSpec:
    scopes: tuple[str, ...]
    prerequisites: tuple[str, ...]
    period_behavior: str
    configuration_fields: tuple[str, ...]
    optional_dependencies: tuple[str, ...]
    result_adapter: str
    available: bool = True


def _spec(
    *,
    scopes=PROCESS_SCOPES,
    prerequisites=(),
    periods="independent",
    dependencies=(),
    adapter="thermal",
    available=True,
):
    return AnalysisMethodSpec(
        scopes,
        prerequisites,
        periods,
        tuple(sorted(USER_CONFIG_FIELD_SPECS)),
        dependencies,
        adapter,
        available,
    )


METHOD_CATALOG = MappingProxyType(
    {
        "target.direct_heat_integration": _spec(),
        "target.indirect_heat_integration": _spec(
            scopes=AGGREGATE_SCOPES, prerequisites=("direct_heat_integration",)
        ),
        "target.total_site_heat_integration": _spec(
            scopes=(ZoneType.S.value,), prerequisites=("direct_heat_integration",)
        ),
        "target.all_heat_integration": _spec(
            scopes=AGGREGATE_SCOPES + (ZoneType.UO.value,)
        ),
        "target.heat_exchanger_area_and_cost": _spec(
            prerequisites=("direct_heat_integration",)
        ),
        "target.heat_recovery_dt_min": _spec(
            periods="nonmutating", adapter="inverse_dt_min"
        ),
        "target.hpr_load_kinks": _spec(periods="nonmutating", adapter="load_kinks"),
        # Describes the registered cycles; reads no problem data.
        "target.hpr_cycles": _spec(periods="nonmutating", adapter="cycle_catalog"),
        **{
            f"target.{name}": _spec(
                scopes=AGGREGATE_SCOPES + (ZoneType.UO.value,),
                prerequisites=("direct_heat_integration", "indirect_heat_integration"),
                dependencies=("tespy (explicit backend only)",)
                if "vapour" in name
                else (),
            )
            for name in (
                "heat_pump_and_refrigeration",
                "carnot_heat_pump",
                "carnot_refrigeration",
                "vapour_compression_heat_pump",
                "vapour_compression_refrigeration",
                "mvr_heat_pump",
            )
        },
        **{
            f"target.{name}": _spec(available=False, periods="unsupported")
            for name in ("brayton_heat_pump", "brayton_refrigeration")
        },
        **{
            f"target.{name}": _spec(prerequisites=("direct_heat_integration",))
            for name in ("carnot_orc", "organic_rankine_cycle")
        },
        **{
            f"target.{name}": _spec(
                scopes=AGGREGATE_SCOPES + (ZoneType.UO.value,),
                prerequisites=("compatible_thermal_target",),
            )
            for name in (
                "cogeneration",
                "sun_smith_cogeneration",
                "varbanov_small_turbine_cogeneration",
                "varbanov_large_turbine_cogeneration",
                "isentropic_cogeneration",
                "cogeneration_models",
                "exergy",
                "energy_transfer",
            )
        },
        "target.utility_placement": _spec(
            scopes=AGGREGATE_SCOPES + (ZoneType.UO.value,),
            periods="shared",
            prerequisites=("direct_heat_integration",),
            adapter="placement",
        ),
        "target.hpr_performance_map": _spec(
            prerequisites=("scalar_hpr_target",),
            periods="nonmutating",
            dependencies=("tespy (explicit backend only)",),
            adapter="hpr_map",
        ),
        "target.hpr_refrigerant_screen": _spec(
            scopes=AGGREGATE_SCOPES + (ZoneType.UO.value,),
            prerequisites=("carnot_hpr_target",),
            periods="nonmutating",
            adapter="refrigerant_screen",
        ),
        # Reads the problem's inputs only: no targets, solver or synthesis.
        "design.design_basis": _spec(periods="shared", adapter="hen"),
        # An empty record for heat_exchanger_network to fill.
        "design.network_record": _spec(periods="shared", adapter="hen"),
        **{
            f"design.{name}": _spec(
                prerequisites=("direct_heat_integration",),
                periods="shared" if name == "heat_exchanger_network" else "specialized",
                dependencies=("synthesis", "external solver"),
                adapter="hen",
            )
            for name in (
                "heat_exchanger_network",
                "network_evolution",
                "optimise_duties",
                "pinch_design",
                "retrofit",
                "thermal_derivative",
            )
        },
        # One network for a site's process zones, each holding its levels.
        "design.total_site_heat_exchanger_network": _spec(
            scopes=(ZoneType.S.value,),
            prerequisites=("direct_heat_integration",),
            periods="specialized",
            dependencies=("synthesis", "external solver"),
            adapter="hen",
        ),
        # HPR targets on an existing network: no synthesis or solver.
        "design.retrofit_heat_pumps": _spec(
            prerequisites=("direct_heat_integration",),
            periods="specialized",
            adapter="hen",
        ),
    }
)


_UNAVAILABLE_DETAILS = MappingProxyType(
    {
        f"target.{name}": "Brayton targeting is unavailable pending solver repair."
        for name in ("brayton_heat_pump", "brayton_refrigeration")
    }
)


def require_available(method: str) -> AnalysisMethodSpec:
    spec = METHOD_CATALOG[method]
    if not spec.available:
        message = f"Analysis method {method!r} is not available."
        detail = _UNAVAILABLE_DETAILS.get(method)
        raise NotImplementedError(f"{message} {detail}" if detail else message)
    return spec


def catalog_method_names(surface: str) -> tuple[str, ...]:
    """Return the catalogued method names on one accessor surface, in order."""
    prefix = f"{surface}."
    return tuple(
        name.removeprefix(prefix) for name in METHOD_CATALOG if name.startswith(prefix)
    )


def install_catalog_forwarders(
    cls: type,
    *,
    surface: str,
    factory: Callable[[str], Callable[..., Any]],
    exclude: Iterable[str] = (),
) -> type:
    """Add one ``**kwargs`` forwarder per catalogued ``surface`` method to ``cls``.

    Methods ``cls`` defines explicitly (for example, those with keyword-only
    signatures) are left untouched, as are the names in ``exclude``. Generated
    methods are real class attributes with a proper ``__name__``,
    ``__qualname__``, ``__module__`` and ``__doc__`` so they remain visible to
    ``dir``, ``inspect`` and ``help``.
    """
    skipped = set(exclude)
    for name in catalog_method_names(surface):
        if name in skipped or name in cls.__dict__:
            continue
        method = factory(name)
        method.__name__ = name
        method.__qualname__ = f"{cls.__qualname__}.{name}"
        method.__module__ = cls.__module__
        setattr(cls, name, method)
    return cls
