"""Internal postprocessing helpers for HPR residual utility accounting."""

from __future__ import annotations

import numpy as np

from ....analysis.targeting.context import wanted_of_the_mains
from ....analysis.targeting.grand_composite import (
    get_GCC_without_pockets,
    get_seperated_gcc_heat_load_profiles,
)
from ....analysis.targeting.utilities import (
    charge_rejected_heat,
    chillers_at_their_duty,
    compute_utility_cost,
    compute_utility_emissions,
    cooling_margin,
    priced_at_need,
    retarget_residual_utilities,
    utility_side,
    with_ambient_sink,
    without_a_machine,
)
from ....domain.configuration import tol
from ....domain.enums import ProblemTableLabel
from ....domain.hpr import HPRResidualProfile
from ....domain.problem_table import ProblemTable
from ....domain.value import Value
from ...settlement import over_their_ranges


def _by_price(base_target) -> bool:
    """Whether ``base_target``'s case orders its utilities by price."""
    config = getattr(base_target, "config", None)
    return config is None or config.direct.utility_order == "price"


def _get_hpr_residual_utility_summary(
    *,
    pt: ProblemTable,
    base_target,
    period_idx: int,
    is_direct: bool,
    is_heat_pumping: bool,
    rejected: float = 0.0,
) -> dict:
    """The utilities that a machine leaves, their cost and emissions, and the
    residual profile. ``rejected`` is the heat (kW) its condensers reject to
    ambient, which ``pt`` leaves out: it is booked by duty."""
    cold_utilities = base_target.cold_utilities
    if not is_direct:
        cold_utilities = chillers_at_their_duty(
            cold_utilities, wanted_of_the_mains(base_target)[1], period_idx
        )
    if rejected > 0.0:
        cold_utilities = with_ambient_sink(
            cold_utilities, base_target.config, period_idx
        )
    residual_net = _get_hpr_residual_net_profile(
        pt=pt,
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
    )
    utility_T_vals, utility_net = _get_hpr_residual_utility_net_profile(
        T_vals=pt[ProblemTableLabel.T],
        residual_net=residual_net,
    )
    noise = _residual_noise_floor(utility_net)
    utility_net = _snap_to_zero(utility_net, noise)
    hot_profile, cold_profile = _get_hpr_residual_load_profiles(
        pt=pt,
        T_vals=utility_T_vals,
        residual_net=utility_net,
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
    )
    hot_profile = _snap_to_zero(hot_profile, noise)
    cold_profile = _snap_to_zero(cold_profile, noise)
    if not is_direct:
        utility_T_vals, hot_profile, cold_profile = _over_the_mains(
            utility_T_vals, hot_profile, cold_profile, base_target, period_idx
        )
        utility_net = hot_profile - cold_profile
    margin = cooling_margin(cold_utilities, period_idx)
    need = None
    if margin is not None:
        # A limit binds, or no longer does, with the machine in place.
        cooling = abs(float(cold_profile[-1])) + rejected
        need = max(margin.need + cooling - float(base_target.cold_utility_target), 0.0)
        cold_utilities = priced_at_need(cold_utilities, need, period_idx)
    hot_utilities, cold_utilities = retarget_residual_utilities(
        T_vals=utility_T_vals,
        residual_net=utility_net,
        hot_profile=hot_profile,
        cold_profile=cold_profile,
        hot_utilities=base_target.hot_utilities.copy(deep=True),
        cold_utilities=cold_utilities.copy(deep=True),
        is_real_temperatures=not is_direct,
        period_idx=period_idx,
        # In the case's own order (DIRECT_UTILITY_ORDER), as its residual
        # case targets (Codex review of #818). A target with no
        # configuration orders by price, the default.
        by_price=_by_price(base_target),
        carbon_price=_carbon_price(base_target),
    )
    if rejected > 0.0:
        cold_utilities = charge_rejected_heat(
            cold_utilities,
            rejected,
            base_target.config,
            period_idx=period_idx,
            machine="the machine",
            remedy="lower HPR_LOAD_FRACTION",
        )
    hot_utility_target = float(
        hot_utilities.sum_stream_attribute("heat_flow", idx=period_idx)
    )
    cold_utility_target = float(
        cold_utilities.sum_stream_attribute("heat_flow", idx=period_idx)
    )
    # The process's own heat recovery, which a machine on its utilities
    # leaves as it is. The fall in utility is not: it counts the machine's
    # work and air, and a refrigerator's reject, so it passed the limit.
    heat_recovery_target = float(
        getattr(base_target, "heat_recovery_target", 0.0) or 0.0
    )
    heat_recovery_limit = getattr(base_target, "heat_recovery_limit", None)
    # A machine already on the zone's streams goes on rejecting its heat.
    air_cost = float(getattr(base_target, "rejected_heat_cost", 0.0))
    air_emissions = float(getattr(base_target, "rejected_heat_emissions", 0.0))
    hot_pinch, cold_pinch = ProblemTable(
        {
            ProblemTableLabel.T: utility_T_vals,
            ProblemTableLabel.H_NET: utility_net,
        }
    ).pinch_temperatures(col_H=ProblemTableLabel.H_NET)
    profile_temperatures, profile_net, profile_heating, profile_cooling = (
        _deduplicate_residual_profile_rows(
            temperatures=utility_T_vals,
            net=utility_net,
            heating=np.maximum(hot_profile, 0.0),
            cooling=np.abs(cold_profile),
        )
    )

    return {
        "hot_utilities": hot_utilities,
        "cold_utilities": cold_utilities,
        "hot_utility_target": hot_utility_target,
        "cold_utility_target": cold_utility_target,
        "heat_recovery_target": heat_recovery_target,
        "heat_recovery_limit": heat_recovery_limit,
        "degree_of_int": (
            (heat_recovery_target / heat_recovery_limit)
            if isinstance(heat_recovery_limit, float | int) and heat_recovery_limit > 0
            else (1.0 if heat_recovery_limit == 0 else None)
        ),
        "utility_cost": compute_utility_cost(
            hot_utilities,
            cold_utilities,
            period_idx=period_idx,
            carbon_price=_carbon_price(base_target),
        )
        + air_cost,
        "utility_emissions": compute_utility_emissions(
            hot_utilities,
            cold_utilities,
            period_idx=period_idx,
            annual_op_time=_annual_op_time(base_target),
        )
        + Value(air_emissions, "t/y"),
        "rejected_heat_cost": air_cost,
        "rejected_heat_emissions": air_emissions,
        "hot_pinch": hot_pinch,
        "cold_pinch": cold_pinch,
        "residual_profile": HPRResidualProfile(
            temperatures=tuple(profile_temperatures),
            net=tuple(profile_net),
            heating=tuple(profile_heating),
            cooling=tuple(profile_cooling),
            temperature_basis="shifted" if is_direct else "real",
        ),
        "cooling_need": need,
    }


def _over_the_mains(temperatures, heating, cooling, base_target, period_idx: int):
    """What a machine leaves of a site's mains, each main's own spread over its
    range again: the temperatures, the ``heating`` and the ``cooling`` (negative)
    there."""
    left = []
    hot_mains, cold_mains = wanted_of_the_mains(base_target)
    for mains, bought, profile, is_hot in (
        (hot_mains, base_target.hot_utilities, heating, True),
        (cold_mains, base_target.cold_utilities, np.abs(cooling), False),
    ):
        side = utility_side(
            mains,
            period_idx,
            is_hot=is_hot,
            is_real_temperatures=True,
            by_price=_by_price(base_target),
            carbon_price=_carbon_price(base_target),
        )
        uses = without_a_machine(mains, bought, side, period_idx)
        left.append(over_their_ranges(temperatures, profile, **uses, is_hot=is_hot))
    falling = np.unique(np.concatenate([grid for grid, _ in left]))[::-1]
    heating, cooling = (
        np.interp(falling, grid[::-1], profile[::-1]) for grid, profile in left
    )
    return falling, heating, -cooling


# Residual loads are differences of cascades built from the process, the
# heat pump and ambient streams, so they carry rounding error that grows with
# the duties involved. Loads below this fraction of the largest are noise.
_RESIDUAL_NOISE_FRACTION = 1e-7


def _carbon_price(base_target) -> float:
    """The carbon price ($/t) of ``base_target``'s costing; 0 without one."""
    return float(getattr(_costing(base_target), "carbon_price", 0.0))


def _annual_op_time(base_target) -> float:
    """The operating hours of ``base_target``'s costing; 0 without one."""
    return float(getattr(_costing(base_target), "annual_op_time", 0.0))


def _costing(base_target):
    return getattr(getattr(base_target, "config", None), "costing", None)


def _residual_noise_floor(net: np.ndarray) -> float:
    """Return the load below which a residual value is rounding noise, in kW."""
    values = np.abs(np.asarray(net, dtype=float))
    scale = float(values.max()) if values.size else 0.0
    return max(tol, _RESIDUAL_NOISE_FRACTION * scale)


def _snap_to_zero(values: np.ndarray, noise: float) -> np.ndarray:
    """Set residual values within ``noise`` of zero to exactly zero."""
    values = np.asarray(values, dtype=float).copy()
    values[np.abs(values) <= noise] = 0.0
    return values


def _deduplicate_residual_profile_rows(
    *,
    temperatures: np.ndarray,
    net: np.ndarray,
    heating: np.ndarray,
    cooling: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse equivalent duplicate temperatures at the detached contract edge."""
    arrays = tuple(
        np.asarray(values, dtype=float)
        for values in (temperatures, net, heating, cooling)
    )
    if any(values.ndim != 1 for values in arrays) or len({len(v) for v in arrays}) != 1:
        raise ValueError("HPR residual profile columns must be aligned 1D arrays.")
    if not len(arrays[0]) or any(not np.isfinite(values).all() for values in arrays):
        raise ValueError("HPR residual profile columns must be finite and nonempty.")

    kept = [0]
    for index in range(1, len(arrays[0])):
        previous = kept[-1]
        if abs(arrays[0][previous] - arrays[0][index]) <= tol:
            if any(
                not np.isclose(values[previous], values[index], rtol=1e-9, atol=tol)
                for values in arrays[1:]
            ):
                raise ValueError(
                    "Duplicate HPR residual temperatures contain conflicting values."
                )
            continue
        kept.append(index)
    indices = np.asarray(kept, dtype=int)
    return tuple(values[indices] for values in arrays)


def _get_hpr_residual_net_profile(
    *,
    pt: ProblemTable,
    is_direct: bool,
    is_heat_pumping: bool,
) -> np.ndarray:
    base_col = ProblemTableLabel.H_NET_W_AIR
    hpr_col = (
        ProblemTableLabel.H_NET_HP if is_heat_pumping else ProblemTableLabel.H_NET_RFRG
    )
    return np.asarray(pt[base_col] - pt[hpr_col], dtype=float)


def _get_hpr_residual_utility_net_profile(
    *,
    T_vals: np.ndarray,
    residual_net: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    residual_net = np.asarray(residual_net, dtype=float)
    if not residual_net.size or not np.isfinite(residual_net).all():
        raise ValueError("HPR residual cascade must be finite and nonempty.")
    # Reintegrate the combined cascade before finding its pinch. In particular,
    # a tiny positive minimum must not turn a valid pinch into an absent one.
    residual_net = residual_net - residual_net.min()
    residual_pt = ProblemTable(
        {ProblemTableLabel.T: T_vals, ProblemTableLabel.H_NET: residual_net}
    )
    get_GCC_without_pockets(residual_pt)
    return (
        np.asarray(residual_pt[ProblemTableLabel.T], dtype=float),
        np.asarray(residual_pt[ProblemTableLabel.H_NET_NP], dtype=float),
    )


def _get_hpr_residual_load_profiles(
    *,
    pt: ProblemTable,
    T_vals: np.ndarray,
    residual_net: np.ndarray,
    is_direct: bool,
    is_heat_pumping: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if is_direct:
        updates = get_seperated_gcc_heat_load_profiles(
            T_col=T_vals,
            H_net=residual_net,
            is_process_stream=True,
        )["updates"]
        process_hot_profile = np.asarray(
            updates[ProblemTableLabel.H_NET_HOT], dtype=float
        )
        process_cold_profile = np.asarray(
            updates[ProblemTableLabel.H_NET_COLD], dtype=float
        )
        hot_profile = process_cold_profile
        cold_profile = process_hot_profile
        hot_after_col = (
            ProblemTableLabel.H_NET_HOT_AFTR_HP
            if is_heat_pumping
            else ProblemTableLabel.H_NET_HOT_AFTR_RFRG
        )
        cold_after_col = (
            ProblemTableLabel.H_NET_COLD_AFTR_HP
            if is_heat_pumping
            else ProblemTableLabel.H_NET_COLD_AFTR_RFRG
        )
        stored_profiles = {
            hot_after_col: process_hot_profile,
            cold_after_col: process_cold_profile,
        }
    else:
        rcp_net = (
            np.asarray(pt[ProblemTableLabel.RCP_UT_NET], dtype=float)
            if (
                ProblemTableLabel.RCP_UT_NET.value in pt.columns
                and len(pt[ProblemTableLabel.RCP_UT_NET]) == len(T_vals)
            )
            else np.zeros_like(residual_net)
        )
        updates = get_seperated_gcc_heat_load_profiles(
            T_col=T_vals,
            H_net=residual_net,
            rcp_net=rcp_net,
            is_process_stream=False,
        )["updates"]
        hot_profile = np.asarray(updates[ProblemTableLabel.H_HOT_UT], dtype=float)
        cold_profile = np.asarray(updates[ProblemTableLabel.H_COLD_UT], dtype=float)
        hot_after_col = (
            ProblemTableLabel.H_NET_HOT_UT_AFTR_HP
            if is_heat_pumping
            else ProblemTableLabel.H_NET_HOT_UT_AFTR_RFRG
        )
        cold_after_col = (
            ProblemTableLabel.H_NET_COLD_UT_AFTR_HP
            if is_heat_pumping
            else ProblemTableLabel.H_NET_COLD_UT_AFTR_RFRG
        )
        stored_profiles = {
            hot_after_col: hot_profile,
            cold_after_col: cold_profile,
        }

    pt.update(T_col=T_vals, updates=stored_profiles)
    return hot_profile, cold_profile
