"""Design-view data of a HEN synthesis result, for clients that draw it.

Duties and temperatures are in the units the ``HeatExchangerNetwork`` carries.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

GridMatchKind = Literal["recovery", "hot_utility", "cold_utility"]


class _ViewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HeatExchangerNetworkGridMatch(_ViewModel):
    """One active exchanger placed on the grid, in one period."""

    kind: GridMatchKind
    exchanger_id: str
    source_stream: str
    sink_stream: str
    stage: int | None = None
    duty: float
    source_inlet_temperature: float | None = None
    source_outlet_temperature: float | None = None
    sink_inlet_temperature: float | None = None
    sink_outlet_temperature: float | None = None
    area: float | None = None


class HeatExchangerNetworkGridStream(_ViewModel):
    """A stream row's supply and target temperatures in the period.

    Taken from its exchangers: a hot stream's supply is its hottest inlet and
    its target its coldest outlet; a cold stream's the reverse.
    """

    stream: str
    side: Literal["hot", "cold"]
    supply_temperature: float | None = None
    target_temperature: float | None = None


class HeatExchangerNetworkGridBranchCount(_ViewModel):
    """The number of parallel branches of a stream in a stage."""

    stream: str
    stage: int
    count: int


class HeatExchangerNetworkGridLayout(_ViewModel):
    """The grid diagram's topology: stream rows, stage columns and matches.

    Matches list recovery exchangers first, then heaters, then coolers. Drawing
    positions are left to the client.
    """

    period_id: str
    hot_streams: tuple[str, ...]
    cold_streams: tuple[str, ...]
    stages: tuple[int, ...]
    matches: tuple[HeatExchangerNetworkGridMatch, ...]
    branch_counts: tuple[HeatExchangerNetworkGridBranchCount, ...] = ()
    stream_temperatures: tuple[HeatExchangerNetworkGridStream, ...] = ()


class HeatExchangerNetworkRankingRow(_ViewModel):
    """One network of the duplicate-free ranking, as ``design.top(n)`` lists it."""

    rank: int
    method: str
    status: str
    objective_value: float | None = None
    # The dt_cont multiplier the network was designed at.
    dt_cont_multiplier: float | None = None
    total_annual_cost: float | None = None
    # The parts of the total ($/y): the exchangers', the machines' and the
    # utilities' (a machine's electricity among them).
    capital_cost: float | None = None
    machine_capital_cost: float | None = None
    utility_cost: float | None = None
    # The network's utility emissions (t/y), beside its cost; None when the
    # view was built without the problem's emission factors.
    utility_emissions: float | None = None
    unit_count: int
    total_heat_recovery: float
    total_hot_utility: float
    total_cold_utility: float


class HeatExchangerNetworkUtilityDuty(_ViewModel):
    """One utility's active duty in a network, as ``design.utility(name)``."""

    name: str
    side: Literal["hot", "cold"]
    duty: float


class HeatExchangerNetworkMachine(_ViewModel):
    """One heat pump or refrigerator of a network, as its record there
    (``NetworkHeatPump``): duties and work in kW, its electricity and the
    annualised capital of its own parts in $/y."""

    machine: str
    cycle: str
    condenser_duty: float
    evaporator_duty: float
    work: float
    cop: float
    electricity_cost: float
    annual_capital_cost: float
    # The load (kW) its target was asked for, a starting size, and the one it
    # serves in this network: its heating, or a refrigerator's cooling (None in
    # a view written before 0.14.0).
    asked_load: float | None = None
    load: float | None = None
    # What a refrigerator rejects to outside air (kW) and its cost ($/y).
    rejected_heat: float = 0.0
    rejected_heat_cost: float = 0.0


class HeatExchangerNetworkView(_ViewModel):
    """The design view of one ranked network: what a results screen shows.

    ``ranking`` is empty when the result has no ranked outcomes; the totals
    then describe the result's own network.
    """

    rank: int
    period_id: str | None = None
    ranking: tuple[HeatExchangerNetworkRankingRow, ...]
    total_heat_recovery: float
    # The recovery between process streams, and that on a heat pump's or
    # refrigerator's own streams; the two add up to the total. None when a
    # machine's record does not hold its streams.
    process_heat_recovery: float | None = None
    machine_heat_recovery: float | None = None
    # On a site network the site's net import and dump in the period, as the
    # design's totals; the heaters' and coolers' own duty is the gross one
    # (None in a view written before 0.13.1).
    total_hot_utility: float
    total_cold_utility: float
    gross_hot_utility: float | None = None
    gross_cold_utility: float | None = None
    # The network's utility emissions (t/y), as its ranking row's.
    utility_emissions: float | None = None
    unit_count: int
    utility_duties: tuple[HeatExchangerNetworkUtilityDuty, ...]
    heat_pumps: tuple[HeatExchangerNetworkMachine, ...] = ()
    grid: HeatExchangerNetworkGridLayout


__all__ = [
    "GridMatchKind",
    "HeatExchangerNetworkMachine",
    "HeatExchangerNetworkRankingRow",
    "HeatExchangerNetworkUtilityDuty",
    "HeatExchangerNetworkView",
    "HeatExchangerNetworkGridBranchCount",
    "HeatExchangerNetworkGridLayout",
    "HeatExchangerNetworkGridMatch",
    "HeatExchangerNetworkGridStream",
]
