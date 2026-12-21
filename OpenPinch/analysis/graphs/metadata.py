"""Metadata registry for keyed graph series labels and titles."""

from dataclasses import dataclass
from typing import Optional

from ...domain.enums import LegendSeries, ProblemTableLabel, StreamLoc


@dataclass(frozen=True)
class _GraphSeriesMeta:
    """Display metadata for keyed graph series rendered in output graphs."""

    label: str
    description: str
    preferred_stream_loc: Optional[StreamLoc] = None
    composite_title: Optional[str] = None


GRAPH_SERIES_META: dict[str, _GraphSeriesMeta] = {
    ProblemTableLabel.H_HOT.value: _GraphSeriesMeta(
        label="Hot CC",
        description="Hot Composite Curve",
        composite_title="Hot CC",
    ),
    ProblemTableLabel.H_COLD.value: _GraphSeriesMeta(
        label="Cold CC",
        description="Cold Composite Curve",
        composite_title="Cold CC",
    ),
    ProblemTableLabel.H_HOT_BAL.value: _GraphSeriesMeta(
        label="Hot Balanced CC",
        description="Hot Balanced Composite Curve",
        composite_title="Hot Balanced CC",
    ),
    ProblemTableLabel.H_COLD_BAL.value: _GraphSeriesMeta(
        label="Cold Balanced CC",
        description="Cold Balanced Composite Curve",
        composite_title="Cold Balanced CC",
    ),
    ProblemTableLabel.H_NET_HOT.value: _GraphSeriesMeta(
        label="Hot Net Load",
        description="Hot Net Load",
        composite_title="Hot Net Load",
    ),
    ProblemTableLabel.H_NET_COLD.value: _GraphSeriesMeta(
        label="Cold Net Load",
        description="Cold Net Load",
        composite_title="Cold Net Load",
    ),
    ProblemTableLabel.H_HOT_UT.value: _GraphSeriesMeta(
        label="Hot Utility",
        description="Hot Utility",
        composite_title="Hot Utility",
    ),
    ProblemTableLabel.H_COLD_UT.value: _GraphSeriesMeta(
        label="Cold Utility",
        description="Cold Utility",
        composite_title="Cold Utility",
    ),
    ProblemTableLabel.H_NET.value: _GraphSeriesMeta(
        LegendSeries.GCC.name,
        LegendSeries.GCC.value,
    ),
    ProblemTableLabel.H_NET_NP.value: _GraphSeriesMeta(
        LegendSeries.GCC_N.name,
        LegendSeries.GCC_N.value,
    ),
    ProblemTableLabel.H_NET_V.value: _GraphSeriesMeta(
        LegendSeries.GCC_V.name,
        LegendSeries.GCC_V.value,
    ),
    ProblemTableLabel.H_NET_A.value: _GraphSeriesMeta(
        LegendSeries.GCC_A.name,
        LegendSeries.GCC_A.value,
    ),
    ProblemTableLabel.H_NET_UT.value: _GraphSeriesMeta(
        LegendSeries.GCC_U.name,
        LegendSeries.GCC_U.value,
        StreamLoc.HotU,
    ),
    ProblemTableLabel.H_HOT_HP.value: _GraphSeriesMeta(
        label="Heat Pump Condenser",
        description="Heat Pump Condenser",
        composite_title="Heat Pump Condenser",
    ),
    ProblemTableLabel.H_COLD_HP.value: _GraphSeriesMeta(
        label="Heat Pump Evaporator",
        description="Heat Pump Evaporator",
        composite_title="Heat Pump Evaporator",
    ),
    ProblemTableLabel.H_HOT_RFRG.value: _GraphSeriesMeta(
        label="Refrigeration Condenser",
        description="Refrigeration Condenser",
        composite_title="Refrigeration Condenser",
    ),
    ProblemTableLabel.H_COLD_RFRG.value: _GraphSeriesMeta(
        label="Refrigeration Evaporator",
        description="Refrigeration Evaporator",
        composite_title="Refrigeration Evaporator",
    ),
    ProblemTableLabel.H_NET_ORC.value: _GraphSeriesMeta(
        label="GCC with ORC",
        description="Grand Composite Curve with the ORC evaporators",
    ),
    ProblemTableLabel.H_COLD_ORC.value: _GraphSeriesMeta(
        label="ORC Evaporator",
        description="ORC Evaporator",
        composite_title="ORC Evaporator",
    ),
    ProblemTableLabel.X_GCC.value: _GraphSeriesMeta(
        label="GCC_X",
        description="Exergetic Grand Composite Curve",
    ),
    ProblemTableLabel.X_SUR.value: _GraphSeriesMeta(
        label="Exergy Surplus",
        description="Exergy Surplus",
        composite_title="Exergy Surplus",
    ),
    ProblemTableLabel.X_DEF.value: _GraphSeriesMeta(
        label="Exergy Deficit",
        description="Exergy Deficit",
        composite_title="Exergy Deficit",
    ),
}
