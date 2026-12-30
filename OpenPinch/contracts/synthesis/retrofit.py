"""Heat exchanger network retrofit result schemas."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ...domain.heat_exchanger_network import HeatExchangerNetwork


class HeatExchangerNetworkRetrofitModification(BaseModel):
    """One modification of an existing network.

    ``kind`` is ``"new_match"`` (a new recovery exchanger, ``exchanger_id``,
    between ``hot_stream`` and ``cold_stream`` at ``stage``),
    ``"area_addition"`` (area added to existing exchanger ``exchanger_id``)
    or ``"relocation"`` (existing recovery exchanger ``exchanger_id``, with
    its installed area, moved to ``hot_stream`` and ``cold_stream`` at
    ``stage``). ``added_area`` is in m2; ``fixed_cost`` and ``area_cost`` are
    installed costs in $; ``new_splits`` names the streams a new or moved
    match splits. A new or moved match may come with the new end-of-stream
    heater or cooler that lets it work, ``utility_exchanger_id`` with
    ``utility_area`` (m2); its unit and area costs are in ``fixed_cost`` and
    ``area_cost``. ``repiped_streams`` names the streams whose piping the
    modification changes; their repiping is in ``fixed_cost``.
    ``"heat_pump"`` is a heat pump from ``hot_stream`` to ``cold_stream``:
    its evaporator ``exchanger_id`` (``added_area``) and condenser
    ``utility_exchanger_id`` (``utility_area``), with ``heat_pump_cop`` and
    ``heat_pump_capacity`` (its largest condenser duty, kW) and, for a
    real-fluid cycle, ``heat_pump_refrigerant``; ``fixed_cost`` holds its
    compressor and package, or its whole machine for a real-fluid cycle
    (then ``area_cost`` is 0). ``"heat_recovery_loop"`` is a new heat
    recovery loop linking ``hot_stream`` of one process to ``cold_stream``
    of another: its loop cooler ``exchanger_id`` (``added_area``) on the hot
    stream and loop heater ``utility_exchanger_id`` (``utility_area``) on
    the cold one, at ``loop_temperature`` (degC), carrying ``loop_duty``
    (its largest duty, kW); ``fixed_cost`` holds its two new units, the
    loop's pump and piping and the repiping. ``"utility_switch"`` is
    existing heater or cooler ``exchanger_id`` served by another utility,
    ``hot_stream`` and ``cold_stream`` naming the utility and the stream it
    then joins; ``fixed_cost`` holds the switch, and any area it gains is
    an ``"area_addition"`` of its own.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "new_match",
        "area_addition",
        "relocation",
        "enhancement",
        "heat_pump",
        "heat_recovery_loop",
        "utility_switch",
    ]
    exchanger_id: str
    added_area: float = 0.0
    fixed_cost: float = 0.0
    area_cost: float = 0.0
    hot_stream: str | None = None
    cold_stream: str | None = None
    stage: int | None = None
    new_stage: bool = False
    new_splits: tuple[str, ...] = ()
    utility_exchanger_id: str | None = None
    utility_area: float = 0.0
    repiped_streams: tuple[str, ...] = ()
    heat_pump_cop: float | None = None
    heat_pump_capacity: float | None = None
    heat_pump_refrigerant: str | None = None
    loop_temperature: float | None = None
    loop_duty: float | None = None


class HeatExchangerNetworkRetrofitDesign(BaseModel):
    """One retrofit design: the existing network with its modifications.

    Utilities are period-weighted kW; ``utility_cost``, ``annual_savings``
    (against the existing network), ``annualised_capital_cost`` and
    ``net_annual_benefit`` (savings less annualised capital) are $/y;
    ``capital_cost`` is the installed cost of the modifications in $ and
    ``payback_years`` is capital over savings (``None`` without savings).
    ``dominated`` marks a design no better in net annual benefit than one
    from an earlier search step.
    """

    model_config = ConfigDict(extra="forbid")

    modifications: tuple[HeatExchangerNetworkRetrofitModification, ...] = ()
    network: HeatExchangerNetwork
    hot_utility: float
    cold_utility: float
    utility_cost: float
    annual_savings: float
    capital_cost: float
    annualised_capital_cost: float
    net_annual_benefit: float
    payback_years: float | None = None
    dominated: bool = False
    # The search steps it took, where they are not its place in the frontier:
    # a retrofit with a heat pump can hold two designs of one step.
    steps: int | None = None
    # The network's utility emissions (t/y), beside its utility cost; None
    # when the search was run without the problem's emission factors.
    utility_emissions: float | None = None

    @property
    def modification_count(self) -> int:
        return len(self.modifications)


class HeatExchangerNetworkRetrofitResult(BaseModel):
    """Retrofit search result: the best design for each number of steps.

    ``frontier[n]`` is the design after ``n`` steps that the search found
    best by net annual benefit; ``frontier[0]`` is the existing network. With
    a heat pump and an ``objective`` of "payback", "operating_cost" or
    "least_work", a step holds the design best on that and then, where it is
    another, the best without the heat pump: ``steps`` of each says its step. A
    step is one structural change with the area additions it keeps (the
    structure strategy) or one modification (the stepwise strategy), so
    ``modification_count`` can exceed ``n``.

    ``evaluated_designs`` counts every candidate the search tried, and
    ``failed_solves[n - 1]`` those of step ``n`` whose solve did not
    converge or whose solved network failed its checks; they are dropped
    from the search.
    """

    model_config = ConfigDict(extra="forbid")

    frontier: tuple[HeatExchangerNetworkRetrofitDesign, ...] = Field(min_length=1)
    evaluated_designs: int = 0
    failed_solves: tuple[int, ...] = ()
    # The HPR_OBJECTIVE a retrofit with a heat pump kept each step's design
    # on; None for a search without one.
    objective: str | None = None

    @property
    def selected(self) -> HeatExchangerNetworkRetrofitDesign:
        """The design with the best net annual benefit, fewest steps on a
        tie. Under "operating_cost" the one that costs least to run, alike to
        nine significant digits a tie, which the best net annual benefit
        breaks first."""

        def rank(n):
            design = self.frontier[n]
            to_run = (
                float(f"{design.utility_cost:.9g}")
                if self.objective == "operating_cost"
                else 0.0
            )
            return to_run, -design.net_annual_benefit, n

        return self.frontier[min(range(len(self.frontier)), key=rank)]

    def frame(self) -> pd.DataFrame:
        """One row per frontier step (0 is the existing network): its
        structural changes (modifications other than area additions and
        enhancements), its modifications as "kind exchanger" in order,
        utilities (kW), utility cost, utility emissions (t/y), savings,
        capital, annualised capital and net annual benefit ($/y; capital in
        $), payback (years) and whether it is dominated."""
        columns = [
            "steps",
            "structural_changes",
            "modifications",
            "hot_utility_kW",
            "cold_utility_kW",
            "utility_cost",
            "utility_emissions",
            "annual_savings",
            "capital_cost",
            "annualised_capital_cost",
            "net_annual_benefit",
            "payback_years",
            "dominated",
        ]
        return pd.DataFrame(
            [
                {
                    "steps": n if design.steps is None else design.steps,
                    "structural_changes": sum(
                        m.kind not in _NOT_STRUCTURAL for m in design.modifications
                    ),
                    "modifications": "; ".join(
                        f"{m.kind} {m.exchanger_id}" for m in design.modifications
                    ),
                    "hot_utility_kW": design.hot_utility,
                    "cold_utility_kW": design.cold_utility,
                    "utility_cost": design.utility_cost,
                    "utility_emissions": design.utility_emissions,
                    "annual_savings": design.annual_savings,
                    "capital_cost": design.capital_cost,
                    "annualised_capital_cost": design.annualised_capital_cost,
                    "net_annual_benefit": design.net_annual_benefit,
                    "payback_years": design.payback_years,
                    "dominated": design.dominated,
                }
                for n, design in enumerate(self.frontier)
            ],
            columns=columns,
        )


# Modifications that change no structure: more area on an existing unit, or
# an enhanced one.
_NOT_STRUCTURAL = frozenset({"area_addition", "enhancement"})


class RetrofitHeatPumpTarget(BaseModel):
    """One HPR service heat pump target, against the utility it relieves.

    Duties and work in kW, temperatures in degC. ``*_before`` is the hot and
    cold utility the target starts from, ``*_after`` what is left once the
    heat pump delivers ``heat_delivered`` and takes the process part of its
    evaporator heat (all of it but ``ambient_heat``, drawn from air).
    """

    model_config = ConfigDict(extra="forbid")

    hot_utility_before: float
    cold_utility_before: float
    heat_delivered: float
    process_heat_absorbed: float
    ambient_heat: float
    work: float
    cop: float
    condensing_temperatures: tuple[float, ...]
    condenser_duties: tuple[float, ...]
    evaporating_temperatures: tuple[float, ...]
    evaporator_duties: tuple[float, ...]
    hot_utility_price: float
    cold_utility_price: float
    electricity_price: float
    total_annualized_cost: float | None = None
    # The objective that ranked the machine (HPR_OBJECTIVE, "auto"
    # resolved), its value and its unit.
    objective: float | None = None
    objective_name: str | None = None
    objective_unit: str | None = None
    # The price of the heat delivered and of the process heat absorbed: the
    # utilities the machine relieves, dearest first, where it relieves only
    # some ($/kW/y); ``None`` prices them at the side's blend.
    relieved_heat_price: float | None = None
    relieved_cooling_price: float | None = None
    # Emission factors (kg/kWh), as the prices: each side's blend, what the
    # machine relieves (``None``: the blend) and electricity's; with the
    # operating hours, the emissions before and after. No hours, no
    # emissions.
    hot_emission_factor: float = 0.0
    cold_emission_factor: float = 0.0
    relieved_heat_emission_factor: float | None = None
    relieved_cooling_emission_factor: float | None = None
    electricity_emission_factor: float = 0.0
    annual_op_time: float | None = None

    @property
    def emissions_before(self) -> float | None:
        """The utility emissions without the heat pump, t/y."""

        if self.annual_op_time is None:
            return None
        return (
            self.hot_utility_before * self.hot_emission_factor
            + self.cold_utility_before * self.cold_emission_factor
        ) * (self.annual_op_time / 1000.0)

    @property
    def emissions_after(self) -> float | None:
        """The utility and electricity emissions with the heat pump, t/y:
        the emissions before, less the heat delivered and the process heat
        absorbed at the factors of the utilities they relieve, plus the
        work's, as ``operating_cost_after`` prices them."""

        if self.annual_op_time is None:
            return None
        heat = (
            self.hot_emission_factor
            if self.relieved_heat_emission_factor is None
            else self.relieved_heat_emission_factor
        )
        cooling = (
            self.cold_emission_factor
            if self.relieved_cooling_emission_factor is None
            else self.relieved_cooling_emission_factor
        )
        return self.emissions_before + (
            -self.heat_delivered * heat
            - self.process_heat_absorbed * cooling
            + self.work * self.electricity_emission_factor
        ) * (self.annual_op_time / 1000.0)

    @property
    def hot_utility_after(self) -> float:
        return self.hot_utility_before - self.heat_delivered

    @property
    def cold_utility_after(self) -> float:
        return self.cold_utility_before - self.process_heat_absorbed

    @property
    def operating_cost_before(self) -> float:
        """The utility cost without the heat pump, $/y."""

        return (
            self.hot_utility_before * self.hot_utility_price
            + self.cold_utility_before * self.cold_utility_price
        )

    @property
    def operating_cost_after(self) -> float:
        """The utility and electricity cost with the heat pump, $/y: the
        cost before, less the heat delivered and the process heat absorbed
        at the prices of the utilities they relieve, plus the work."""

        heat = (
            self.hot_utility_price
            if self.relieved_heat_price is None
            else self.relieved_heat_price
        )
        cooling = (
            self.cold_utility_price
            if self.relieved_cooling_price is None
            else self.relieved_cooling_price
        )
        return (
            self.operating_cost_before
            - self.heat_delivered * heat
            - self.process_heat_absorbed * cooling
            + self.work * self.electricity_price
        )


class RetrofitHeatPumpPeriodTargets(BaseModel):
    """One period's ideal and as-piped target, in a network of several:
    each machine's operation that period, at that period's prices."""

    model_config = ConfigDict(extra="forbid")

    ideal: RetrofitHeatPumpTarget
    as_piped: RetrofitHeatPumpTarget


class RetrofitHeatPumpTargets(BaseModel):
    """The ideal and the as-piped heat pump target of an existing network.

    ``ideal`` serves the process's heating target from its cooling target
    (the direct-integration cascade), as a new design could; ``as_piped``
    serves only the existing network's heaters from only its coolers, so
    it needs no process-side repiping. A target with no load is a heat pump
    that delivers nothing.

    The gap between their operating costs after the heat pump splits in
    two: ``network_gap``, what the existing network's utility costs beyond
    the targets before any heat pump (the heat recovery a network retrofit
    could win; negative for a network whose exchangers run closer than
    their streams' contributions, which the ideal target keeps), and
    ``heat_pump_gap``, the operating saving the as-piped
    heat pump falls short of the ideal's by (what reworking the network
    for the heat pump could win). Neither counts heat pump capital.
    """

    model_config = ConfigDict(extra="forbid")

    ideal: RetrofitHeatPumpTarget
    as_piped: RetrofitHeatPumpTarget
    # A network of several periods: each period's targets, by period id, of
    # the machines ``ideal`` and ``as_piped`` are the year of.
    periods: dict[str, RetrofitHeatPumpPeriodTargets] = Field(default_factory=dict)

    @property
    def network_gap(self) -> float:
        """$/y."""

        return self.as_piped.operating_cost_before - self.ideal.operating_cost_before

    @property
    def heat_pump_gap(self) -> float:
        """$/y."""

        def saving(target: RetrofitHeatPumpTarget) -> float:
            return target.operating_cost_before - target.operating_cost_after

        return saving(self.ideal) - saving(self.as_piped)

    def frame(self) -> pd.DataFrame:
        """A row for the ideal and one for the as-piped target: utilities
        before and after, heat delivered, process and ambient heat absorbed,
        work (kW), COP, operating cost before and after ($/y), and
        emissions before and after (t/y). With ``periods``, the year's
        rows (``period`` "year") and then each period's; otherwise
        ``period`` is ``None``."""
        top = "year" if self.periods else None
        rows = [(top, self), *self.periods.items()]
        return pd.DataFrame(
            [
                {
                    "period": period,
                    "target": name,
                    "hot_utility_before_kW": target.hot_utility_before,
                    "hot_utility_after_kW": target.hot_utility_after,
                    "cold_utility_before_kW": target.cold_utility_before,
                    "cold_utility_after_kW": target.cold_utility_after,
                    "heat_delivered_kW": target.heat_delivered,
                    "process_heat_absorbed_kW": target.process_heat_absorbed,
                    "ambient_heat_kW": target.ambient_heat,
                    "work_kW": target.work,
                    "cop": target.cop,
                    "operating_cost_before": target.operating_cost_before,
                    "operating_cost_after": target.operating_cost_after,
                    "emissions_before": target.emissions_before,
                    "emissions_after": target.emissions_after,
                    "objective": target.objective,
                    "objective_name": target.objective_name,
                    "objective_unit": target.objective_unit,
                }
                for period, targets in rows
                for name, target in (
                    ("ideal", targets.ideal),
                    ("as_piped", targets.as_piped),
                )
            ]
        )
