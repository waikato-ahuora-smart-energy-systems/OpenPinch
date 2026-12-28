"""Utility allocation on a frozen HPR residual, without process reconstruction."""

import numpy as np

from ...domain.enums import GraphType, TargetType
from ...domain.enums import ProblemTableLabel as L
from ...domain.problem_table import ProblemTable
from ...domain.targets import ResidualUtilityTarget
from .cascade import get_utility_heat_cascade
from .utilities import (
    charge_rejected_heat,
    compute_utility_cost,
    compute_utility_emissions,
    retarget_residual_utilities,
    with_ambient_sink,
)


def allocate_residual_utilities(
    data,
    hot_utilities,
    cold_utilities,
    *,
    period_idx=0,
    by_price=True,
    carbon_price=0.0,
):
    p = data.profile
    return retarget_residual_utilities(
        by_price=by_price,
        carbon_price=carbon_price,
        T_vals=np.asarray(p.temperatures),
        residual_net=np.asarray(p.net),
        hot_profile=np.asarray(p.heating),
        cold_profile=-np.asarray(p.cooling),
        hot_utilities=hot_utilities.copy(deep=True),
        cold_utilities=cold_utilities.copy(deep=True),
        is_real_temperatures=p.temperature_basis == "real",
        period_idx=period_idx,
    )


def compute_residual_utility_target(zone, data):
    hot, cold = allocate_residual_utilities(
        data,
        zone.hot_utilities,
        zone.cold_utilities,
        # In the case's own order (DIRECT_UTILITY_ORDER): a placed residual
        # case targets by temperature (Codex review of #818).
        by_price=zone.config.direct.utility_order == "price",
        carbon_price=zone.config.costing.carbon_price,
    )
    if data.rejected > 0.0:
        cold = charge_rejected_heat(
            with_ambient_sink(cold, zone.config, 0),
            data.rejected,
            zone.config,
            period_idx=0,
            machine="the machine",
            remedy="lower HPR_LOAD_FRACTION",
        )
    p = data.profile
    pt = ProblemTable(
        {
            L.T: p.temperatures,
            L.H_NET: p.net,
            L.H_NET_A: p.net,
            L.H_NET_COLD: p.heating,
            L.H_NET_HOT: -np.asarray(p.cooling),
        }
    )
    pt.update(
        **get_utility_heat_cascade(
            T_int_vals=np.asarray(p.temperatures),
            hot_utilities=hot,
            cold_utilities=cold,
            is_shifted=p.temperature_basis == "shifted",
            period_idx=0,
        )
    )
    physical = ProblemTable(
        {
            L.T: data.physical_temperatures,
            L.H_HOT: data.physical_hot_composite,
            L.H_COLD: data.physical_cold_composite,
        }
    )
    hp, cp = pt.pinch_temperatures()
    return ResidualUtilityTarget(
        zone_name=zone.name,
        scope=zone.address,
        zone_type=zone.type,
        type=TargetType.DI.value,
        config=zone.config,
        pt=pt,
        pt_real=physical,
        period_id=data.period_id,
        period_idx=0,
        hot_utilities=hot,
        cold_utilities=cold,
        hot_utility_target=float(hot.sum_stream_attribute("heat_flow", idx=0)),
        cold_utility_target=float(cold.sum_stream_attribute("heat_flow", idx=0)),
        heat_recovery_target=0.0,
        utility_cost=compute_utility_cost(
            hot, cold, period_idx=0, carbon_price=zone.config.costing.carbon_price
        ),
        utility_emissions=compute_utility_emissions(
            hot, cold, period_idx=0, annual_op_time=zone.config.costing.annual_op_time
        ),
        hot_pinch=hp,
        cold_pinch=cp,
        graphs={GraphType.GCC.value: pt.copy, GraphType.NLP.value: pt.copy},
    )
