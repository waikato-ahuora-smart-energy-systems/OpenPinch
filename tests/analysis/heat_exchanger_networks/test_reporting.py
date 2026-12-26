"""Tests for heat exchanger network grid diagrams."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
    network_structure_signature,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    _heat_added,
    _heat_removed,
    _overall_heat_transfer_coefficient,
    _terminal_lmtd,
    _uses_isothermal_stage_boundaries,
    is_network_feasible,
    verify_network_feasibility,
    verify_synthesis_result,
)
from OpenPinch.analysis.heat_exchanger_networks.results.selection import (
    ranked_networks,
    select_network,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
)
from OpenPinch.application._problem.output.design_view import (
    HeatExchangerNetworkDesignView,
)
from OpenPinch.contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
from OpenPinch.contracts.synthesis.task import (
    HeatExchangerNetworkSynthesisTask,
    HeatExchangerNetworkSynthesisTaskOutcome,
)
from OpenPinch.domain.enums import (
    HeatExchangerKind,
    StreamID,
)
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from OpenPinch.presentation.network_grid._constants import (
    _COLD_STREAM_COLOR,
    _COLD_UTILITY_COLOR,
    _HOT_STREAM_COLOR,
    _HOT_UTILITY_COLOR,
    _LABEL_BACKGROUND_COLOR,
    _RECOVERY_MATCH_COLOR,
)
from OpenPinch.presentation.network_grid.dependencies import (
    MissingNetworkGridDiagramDependencyError,
    require_network_grid_diagram_dependency,
)
from OpenPinch.presentation.network_grid.geometry import build_grid_model
from OpenPinch.presentation.network_grid.labels import add_label, exchanger_tooltip
from OpenPinch.presentation.network_grid.plotly import (
    _PlotlyAxes,
    _PlotlyLine,
    _SplitGroup,
)
from OpenPinch.presentation.network_grid.rendering import _PlotlyGridRenderer
from OpenPinch.presentation.network_grid.results import (
    HeatExchangerNetworkGridDiagram,
    build_result_grid_diagram,
)
from OpenPinch.presentation.network_grid.service import build_grid_diagram
from OpenPinch.presentation.network_grid.state import (
    GridDiagramMatch,
    HeatExchangerNetworkGridModel,
)
from OpenPinch.presentation.network_grid.temperatures import (
    midpoint_temperature,
    recovery_match_x_pair,
    split_adjusted_temperature_x,
    temperature_scale,
    x_from_temperature,
)


def test_grid_model_recovers_process_topology_and_branches() -> None:
    network = _network("candidate-a")

    grid_model = build_grid_model(network)

    assert grid_model.hot_streams == ("H1", "H2")
    assert grid_model.cold_streams == ("C1", "C2")
    assert grid_model.stages == (1, 2, 3)
    assert len(grid_model.recovery_matches) == 5
    assert len(grid_model.hot_utility_matches) == 1
    assert len(grid_model.cold_utility_matches) == 1
    assert grid_model.branch_counts[("H1", 3)] == 2
    assert grid_model.branch_counts[("C1", 3)] == 2


def test_grid_model_skips_unstaged_recovery_and_keeps_each_utility() -> None:
    unstaged_recovery = _recovery("unstaged", "H1", "C1", 1, 50.0).model_copy(
        update={"stage": None}
    )
    network = HeatExchangerNetwork.model_construct(
        exchangers=(
            unstaged_recovery,
            _hot_utility("HU1", "C1", 100.0),
            _hot_utility("HU2", "C1", 25.0),
        ),
        run_id="unstaged",
        method="network_evolution_method",
        stage_count=None,
    )

    grid_model = build_grid_model(network)

    assert grid_model.stages == (1,)
    assert grid_model.recovery_matches == ()
    assert [match.duty for match in grid_model.hot_utility_matches] == [
        pytest.approx(100.0),
        pytest.approx(25.0),
    ]


def test_grid_model_accumulates_only_the_same_utility_position() -> None:
    network = HeatExchangerNetwork.model_construct(
        exchangers=(
            _hot_utility("HU1", "C1", 100.0),
            _hot_utility("HU1", "C1", 25.0),
        ),
        run_id="duplicate",
        method="network_evolution_method",
        stage_count=None,
    )

    grid_model = build_grid_model(network)

    assert [match.duty for match in grid_model.hot_utility_matches] == [
        pytest.approx(125.0)
    ]


def _placed_utility(kind, source, sink, stage, inlet, outlet, duty=50.0):
    heater = kind is HeatExchangerKind.HOT_UTILITY
    temperatures = (
        {"sink_inlet_temperature": inlet, "sink_outlet_temperature": outlet}
        if heater
        else {"source_inlet_temperature": inlet, "source_outlet_temperature": outlet}
    )
    return HeatExchanger(
        exchanger_id=f"{source}->{sink}:{stage}",
        kind=kind,
        source_stream=source,
        sink_stream=sink,
        source_stream_role=StreamID.Utility if heater else StreamID.Process,
        sink_stream_role=StreamID.Process if heater else StreamID.Utility,
        stage=stage,
        period_states=(_period_state(duty=duty, **temperatures),),
        area=10.0,
    )


def test_grid_places_series_and_mid_network_utility_exchangers() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    hot = HeatExchangerKind.HOT_UTILITY
    cold = HeatExchangerKind.COLD_UTILITY
    network = HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 500.0),
            _recovery("E2", "H1", "C1", 2, 400.0),
            _recovery("E3", "H1", "C1", 3, 300.0),
            # Two heaters in series at the C1 end: LPS (first) then HPS.
            _placed_utility(hot, "HPS", "C1", None, 420.0, 450.0),
            _placed_utility(hot, "LPS", "C1", None, 400.0, 420.0),
            # A heater between stages 3 and 2 and a cooler between 1 and 2.
            _placed_utility(hot, "LPS", "C1", 3, 350.0, 360.0),
            _placed_utility(cold, "H1", "CW", 1, 520.0, 510.0),
            _placed_utility(cold, "H1", "CW", None, 400.0, 380.0),
        ),
        run_id="placed",
        method="network_evolution_method",
        stage_count=3,
    )

    renderer = _PlotlyGridRenderer(
        build_grid_model(network), graph_objects=go, temperature_scaled=False
    )

    def x(exchanger_id: str) -> float:
        match = next(
            m
            for m in renderer.grid_model.hot_utility_matches
            + renderer.grid_model.cold_utility_matches
            if m.exchanger.exchanger_id == exchanger_id
        )
        return renderer.utility_x_by_match[id(match)]

    boundaries = renderer.stage_boundaries
    # End heaters share the band left of stage 1; the cold stream (flowing
    # right to left) meets LPS first.
    assert renderer.x_start < x("HPS->C1:None") < x("LPS->C1:None") < boundaries[0]
    # The staged heater sits on the boundary between stages 2 and 3.
    assert x("LPS->C1:3") == pytest.approx(boundaries[2])
    # The staged cooler sits between stages 1 and 2; the end cooler is right
    # of the last stage.
    assert x("H1->CW:1") == pytest.approx(boundaries[1])
    assert boundaries[-1] < x("H1->CW:None") < renderer.x_finish
    assert renderer.HU_matches == [3]
    assert renderer.CU_matches == [2]


def test_grid_diagram_service_accepts_one_network() -> None:
    _require_plotly()
    network = _network("standalone")

    diagram = build_grid_diagram(network)

    assert diagram.network is network
    assert diagram.grid_model.network is network
    assert diagram.fig.__class__.__module__.startswith("plotly.")


def test_a_notebook_draws_a_grid_diagram_instead_of_printing_it(monkeypatch) -> None:
    # display(grid) printed 36,000 characters of the figure's source.
    _require_plotly()
    from IPython.core.formatters import IPythonDisplayFormatter

    diagram = build_grid_diagram(_network("standalone"))
    drawn = []
    monkeypatch.setattr(
        type(diagram.fig), "_ipython_display_", lambda figure: drawn.append(figure)
    )

    assert IPythonDisplayFormatter()(diagram) is True
    assert drawn == [diagram.fig]


def test_network_build_grid_diagram_uses_selected_network() -> None:
    _require_plotly()
    network = _network("selected")

    diagram = build_grid_diagram(network)

    assert diagram.network is network
    assert diagram.grid_model.network is network
    assert diagram.fig.__class__.__module__.startswith("plotly.")


def test_grid_diagram_service_accepts_multiple_networks_without_index() -> None:
    _require_plotly()
    networks = (_network("first"), _distinct_network("second"))

    diagrams = build_grid_diagram(networks)

    assert isinstance(diagrams, tuple)
    assert [diagram.network.run_id for diagram in diagrams] == ["first", "second"]


def test_grid_diagram_service_uses_zero_based_index() -> None:
    _require_plotly()
    networks = [_network("first"), _distinct_network("second")]

    diagram = build_grid_diagram(networks, index=1)

    assert diagram.network.run_id == "second"


def test_grid_diagram_service_reports_invalid_network_inputs() -> None:
    _require_plotly()

    with pytest.raises(ValueError, match="at least one HeatExchangerNetwork"):
        build_grid_diagram(())
    with pytest.raises(IndexError, match="must be 0"):
        build_grid_diagram(_network("single"), index=1)
    with pytest.raises(IndexError, match="0-based"):
        build_grid_diagram((_network("first"),), index=-1)
    with pytest.raises(IndexError, match="index 2 is unavailable"):
        build_grid_diagram((_network("first"),), index=2)


def test_grid_diagram_service_reports_wrong_input_types() -> None:
    not_a_network: Any = "not-a-network"
    with pytest.raises(TypeError, match="networks must be a HeatExchangerNetwork"):
        build_grid_diagram(not_a_network)
    with pytest.raises(TypeError, match="item 1 is str"):
        build_grid_diagram([_network("first"), not_a_network])


def test_grid_diagram_dependency_error_names_extra() -> None:
    with pytest.raises(
        MissingNetworkGridDiagramDependencyError, match="openpinch\\[synthesis\\]"
    ):
        require_network_grid_diagram_dependency(
            "definitely_missing_grid_dependency",
            package="Plotly",
            purpose="grid rendering",
        )


def test_grid_diagram_save_uses_html_writer_for_html_paths(tmp_path: Path) -> None:
    class FakeFigure:
        def __init__(self):
            self.html_path = None
            self.image_path = None

        def show(self):
            self.shown = True

        def write_html(self, path):
            self.html_path = path

        def write_image(self, path):
            self.image_path = path

    fig = FakeFigure()
    network = _network("save-html")
    diagram = HeatExchangerNetworkGridDiagram(
        fig=fig,
        ax=object(),
        network=network,
        grid_model=build_grid_model(network),
    )

    diagram.show()
    diagram.save(tmp_path / "grid.html")

    assert fig.shown is True
    assert fig.html_path == tmp_path / "grid.html"
    assert fig.image_path is None


class _ImageFigure:
    """Figure whose image export raises ``error``, or records that it ran."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.image_path = None
        self.html_path = None

    def write_html(self, path):
        self.html_path = path

    def write_image(self, path):
        if self.error is not None:
            raise self.error
        self.image_path = path


def _diagram_with(fig: _ImageFigure) -> HeatExchangerNetworkGridDiagram:
    network = _network("save-image")
    return HeatExchangerNetworkGridDiagram(
        fig=fig,
        ax=object(),
        network=network,
        grid_model=build_grid_model(network),
    )


def test_grid_diagram_image_save_without_kaleido_names_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "kaleido", None)
    fig = _ImageFigure()

    with pytest.raises(
        MissingSynthesisDependencyError, match=r"kaleido.*openpinch\[synthesis\]"
    ):
        _diagram_with(fig).save(tmp_path / "grid.png")

    assert fig.image_path is None


def test_grid_diagram_html_save_does_not_need_kaleido(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "kaleido", None)
    fig = _ImageFigure()

    _diagram_with(fig).save(tmp_path / "grid.html")

    assert fig.html_path == tmp_path / "grid.html"


def test_grid_diagram_image_save_keeps_other_export_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "kaleido", ModuleType("kaleido"))
    bad_format = ValueError("Invalid format 'bad'.")

    with pytest.raises(ValueError) as exc_info:
        _diagram_with(_ImageFigure(bad_format)).save(tmp_path / "grid.bad")

    assert exc_info.value is bad_format


def test_grid_diagram_ranks_successful_networks_by_total_annual_cost() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    assert diagram.network.run_id == "accepted-best"
    assert diagram.grid_model.network is diagram.network
    assert diagram.fig.__class__.__module__.startswith("plotly.")


def test_result_ranks_only_unique_network_structures() -> None:
    result = _result()

    ranked = ranked_networks(
        result,
    )

    assert [outcome.network.run_id for outcome in ranked] == [
        "accepted-best",
        "accepted-second",
    ]
    assert network_structure_signature(
        ranked[0].network
    ) != network_structure_signature(ranked[1].network)


def test_result_ranks_stage_shifted_networks_as_duplicate_structures() -> None:
    best_task = _task(
        method="network_evolution_method",
        task_id="esm-stage-best",
        dt_cont_multiplier=1.4,
    )
    shifted_task = _task(
        method="network_evolution_method",
        task_id="esm-stage-shifted",
        dt_cont_multiplier=1.6,
    )
    distinct_task = _task(
        method="network_evolution_method",
        task_id="esm-distinct",
        dt_cont_multiplier=1.8,
    )
    best_network = _stage_gap_network("stage-best")
    shifted_network = _stage_compressed_network("stage-shifted")
    distinct_network = _distinct_network("stage-distinct")
    result = HeatExchangerNetworkSynthesisResult(
        network=best_network,
        run_id="result",
        method="network_evolution_method",
        ranked_networks=(
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=shifted_task,
                status="success",
                network=shifted_network,
                objective_value=100.05,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=distinct_task,
                status="success",
                network=distinct_network,
                objective_value=200.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=best_task,
                status="success",
                network=best_network,
                objective_value=100.0,
            ),
        ),
    )

    ranked = ranked_networks(
        result,
    )

    assert network_structure_signature(best_network) == network_structure_signature(
        shifted_network
    )
    assert [outcome.network.run_id for outcome in ranked] == [
        "stage-best",
        "stage-distinct",
    ]


def test_design_view_ranks_top_and_network_the_same_way() -> None:
    best_network = _stage_gap_network("stage-best")
    outcomes = (
        HeatExchangerNetworkSynthesisTaskOutcome(
            task=_task(
                method="network_evolution_method",
                task_id=task_id,
                dt_cont_multiplier=multiplier,
            ),
            status="success",
            network=network,
            objective_value=objective,
        )
        for task_id, multiplier, network, objective in (
            ("esm-best", 1.4, best_network, 100.0),
            ("esm-shifted", 1.6, _stage_compressed_network("shifted"), 100.05),
            ("esm-distinct", 1.8, _distinct_network("distinct"), 200.0),
        )
    )
    design = HeatExchangerNetworkDesignView(
        HeatExchangerNetworkSynthesisResult(
            network=best_network,
            run_id="result",
            method="network_evolution_method",
            ranked_networks=tuple(outcomes),
        )
    )

    assert [outcome.network for outcome in design.top(2)] == [
        design.network(rank=1),
        design.network(rank=2),
    ]


def test_result_selects_ranked_network() -> None:
    result = _result()
    ranked = result.ranked_networks

    assert (
        select_network(
            result,
        )
        is result
    )
    assert result.network.run_id == "accepted-best"
    assert result.task_id == "esm-best"
    assert result.objective_values == {}

    select_network(result, solution_rank=2)

    assert result.network.run_id == "accepted-second"
    assert result.task_id == "esm-second"
    assert result.method == "network_evolution_method"
    # Selection reads the ranking; it no longer replaces it.
    assert result.ranked_networks == ranked


def test_network_feasibility_checks_cost_and_heat_balance() -> None:
    feasible = _feasible_balance_network("feasible")

    assert verify_network_feasibility(feasible) == ()
    assert is_network_feasible(feasible) is True
    assert verify_network_feasibility(None) == ("network output is missing",)
    assert is_network_feasible(None) is False

    under_costed = _feasible_balance_network(
        "under-costed",
        total_annual_cost=75.0,
    )
    heat_balance_failure = _feasible_balance_network(
        "bad-balance",
        cold_utility_duty=400.0,
    )

    assert any(
        "total annual cost" in reason
        for reason in verify_network_feasibility(under_costed)
    )
    assert any(
        "hot stream H1 heat removed" in reason
        for reason in verify_network_feasibility(heat_balance_failure)
    )


def test_synthesis_result_verification_reports_contract_failures() -> None:
    accepted = HeatExchangerNetwork(
        exchangers=(),
        run_id="network-run",
        task_id="different-task",
    )
    infeasible_ranked = _feasible_balance_network(
        "ranked",
        total_annual_cost=75.0,
    )
    result = HeatExchangerNetworkSynthesisResult(
        network=accepted,
        run_id="result-run",
        task_id="accepted-task",
        method="network_evolution_method",
        ranked_networks=(
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=_task(
                    method="network_evolution_method",
                    task_id="missing-network",
                    dt_cont_multiplier=1.4,
                ),
                status="success",
                network=None,
                objective_value=1.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=_task(
                    method="network_evolution_method",
                    task_id="bad-network",
                    dt_cont_multiplier=1.5,
                ),
                status="success",
                network=infeasible_ranked,
                objective_value=75.0,
            ),
        ),
    )

    failures = verify_synthesis_result(result)

    assert any("at least one exchanger" in failure for failure in failures)
    assert any("network run_id must match" in failure for failure in failures)
    assert any("network task_id must match" in failure for failure in failures)
    assert any("total annual cost metadata" in failure for failure in failures)
    assert any("missing network output" in failure for failure in failures)
    assert any("bad-network infeasible" in failure for failure in failures)


def test_network_feasibility_reports_summary_and_temperature_failures() -> None:
    summary_bad = _feasible_balance_network("summary").model_copy(
        update={
            "summary_metrics": {
                "total_units": 99,
                "recovery_load": 1.0,
            }
        }
    )
    temperature_bad = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="bad-temperature",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=10.0,
                        source_inlet_temperature=100.0,
                        source_outlet_temperature=120.0,
                        sink_inlet_temperature=80.0,
                        sink_outlet_temperature=70.0,
                    ),
                ),
                area=10.0,
            ),
            HeatExchanger(
                exchanger_id="crossed-terminal",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H2",
                sink_stream="C2",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=10.0,
                        source_inlet_temperature=100.0,
                        source_outlet_temperature=70.0,
                        sink_inlet_temperature=80.0,
                        sink_outlet_temperature=120.0,
                    ),
                ),
                area=10.0,
            ),
        ),
        run_id="temperature",
    )
    inactive_bad = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="inactive",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=10.0,
                        active=False,
                        source_inlet_temperature=100.0,
                        source_outlet_temperature=120.0,
                        sink_inlet_temperature=80.0,
                        sink_outlet_temperature=70.0,
                    ),
                ),
                area=None,
            ),
        ),
        run_id="inactive",
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0},
                "cold_process_streams": {"C1": 0},
            }
        },
        source_metadata={
            "hot_stream_heat_capacity_flowrates": [1.0],
            "cold_stream_heat_capacity_flowrates": [1.0],
            "hot_stream_heat_transfer_coefficients": [1.0],
            "cold_stream_heat_transfer_coefficients": [1.0],
        },
    )

    summary_failures = verify_network_feasibility(summary_bad)
    temperature_failures = verify_network_feasibility(temperature_bad)

    assert any("total_units summary" in reason for reason in summary_failures)
    assert any("recovery_load summary" in reason for reason in summary_failures)
    assert any(
        "source temperature increases" in reason for reason in temperature_failures
    )
    assert any(
        "sink temperature decreases" in reason for reason in temperature_failures
    )
    assert any(
        "hot inlet is colder than cold outlet" in reason
        for reason in temperature_failures
    )
    assert any(
        "hot outlet is colder than cold inlet" in reason
        for reason in temperature_failures
    )
    assert verify_network_feasibility(inactive_bad) == ()


def test_temperature_order_leaves_out_a_match_idle_in_a_period() -> None:
    # A solver leaves 5e-6 kW on a match that stands still in a period, and
    # that period's temperatures say nothing about the network.
    running = _period_state(
        duty=500.0,
        source_inlet_temperature=150.0,
        source_outlet_temperature=100.0,
        sink_inlet_temperature=60.0,
        sink_outlet_temperature=90.0,
    )
    idle = running.model_copy(
        update={
            "period_id": "1",
            "period_idx": 1,
            "duty": 5e-6,
            "sink_outlet_temperature": 40.0,
        }
    )
    network = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="R1",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(running, idle),
                area=10.0,
            ),
        ),
        run_id="idle-in-a-period",
        source_metadata={"hot_stream_total_duties": [500.0]},
        solver_axis_metadata={"axis_maps": {"hot_process_streams": {"H1": 0}}},
    )

    failures = verify_network_feasibility(network)

    assert not [reason for reason in failures if "temperature decreases" in reason]


def test_network_feasibility_checks_minimum_approach_temperature() -> None:
    network = _feasible_balance_network(
        "low-approach",
        source_metadata={
            "minimum_recovery_approach": 175.0,
            "hot_stream_heat_capacity_flowrates": [10.0],
            "cold_stream_heat_capacity_flowrates": [10.0],
            "hot_stream_supply_temperatures": [500.0],
            "hot_stream_target_temperatures": [400.0],
            "cold_stream_supply_temperatures": [300.0],
            "cold_stream_target_temperatures": [350.0],
        },
    )

    assert any(
        "minimum approach" in reason for reason in verify_network_feasibility(network)
    )


def _utility_network(
    *,
    cooler_inlet: float,
    heater_outlet: float = 350.0,
    source_metadata: dict[str, object] | None = None,
) -> HeatExchangerNetwork:
    """A cooler on H1 against CW (320 to 325 K) and a heater on C1 from HPS."""
    return HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="CU1",
                kind=HeatExchangerKind.COLD_UTILITY,
                source_stream="H1",
                sink_stream="CW",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Utility,
                period_states=(
                    _period_state(
                        duty=20.0,
                        source_inlet_temperature=cooler_inlet,
                        source_outlet_temperature=322.0,
                        sink_inlet_temperature=320.0,
                        sink_outlet_temperature=325.0,
                    ),
                ),
                area=20.0,
            ),
            HeatExchanger(
                exchanger_id="HU1",
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="HPS",
                sink_stream="C1",
                source_stream_role=StreamID.Utility,
                sink_stream_role=StreamID.Process,
                period_states=(
                    _period_state(
                        duty=100.0,
                        source_inlet_temperature=450.0,
                        source_outlet_temperature=450.0,
                        sink_inlet_temperature=340.0,
                        sink_outlet_temperature=heater_outlet,
                    ),
                ),
                area=2.0,
            ),
        ),
        run_id="utility-approach",
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0},
                "cold_process_streams": {"C1": 0},
                "hot_utilities": {"HPS": 0},
                "cold_utilities": {"CW": 0},
            }
        },
        source_metadata=source_metadata or {},
    )


def test_network_feasibility_rejects_a_crossed_utility_exchanger() -> None:
    crossed = _utility_network(cooler_inlet=324.0)

    assert any(
        "CU1 hot inlet is colder than cold outlet" in reason
        for reason in verify_network_feasibility(crossed)
    )


def test_network_feasibility_checks_utility_minimum_approach() -> None:
    # [period][hot utility][cold stream] and [period][hot stream][cold utility]
    metadata = {
        "hot_utility_minimum_approach_by_period": [[[110.0]]],
        "cold_utility_minimum_approach_by_period": [[[2.0]]],
    }

    close = verify_network_feasibility(
        _utility_network(cooler_inlet=326.0, source_metadata=metadata)
    )
    clear = verify_network_feasibility(
        _utility_network(
            cooler_inlet=327.0, heater_outlet=340.0, source_metadata=metadata
        )
    )

    assert any(
        "CU1 minimum approach 1 is below its required approach 2" in reason
        for reason in close
    )
    assert any(
        "HU1 minimum approach 100 is below its required approach 110" in reason
        for reason in close
    )
    assert not any("minimum approach" in reason for reason in clear)


def test_network_feasibility_checks_installed_area_against_lmtd() -> None:
    network = _feasible_balance_network("under-area", recovery_area=1.0)

    assert any(
        "below required area" in reason
        for reason in verify_network_feasibility(network)
    )


def test_network_feasibility_checks_area_presence_and_utility_area_branches() -> None:
    missing_area = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="missing-area",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=20.0,
                        source_inlet_temperature=150.0,
                        source_outlet_temperature=120.0,
                        sink_inlet_temperature=60.0,
                        sink_outlet_temperature=90.0,
                    ),
                ),
                area=None,
            ),
        ),
        run_id="missing-area",
    )
    hot_utility_under_area = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="HU1-C1",
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="HU1",
                sink_stream="C1",
                source_stream_role=StreamID.Utility,
                sink_stream_role=StreamID.Process,
                period_states=(
                    _period_state(
                        duty=200.0,
                        source_inlet_temperature=250.0,
                        source_outlet_temperature=240.0,
                        sink_inlet_temperature=100.0,
                        sink_outlet_temperature=150.0,
                    ),
                ),
                area=0.01,
            ),
        ),
        run_id="hot-utility-area",
        solver_axis_metadata={
            "axis_maps": {
                "hot_utilities": {"HU1": 0},
                "cold_process_streams": {"C1": 0},
            }
        },
        source_metadata={
            "hot_utility_heat_transfer_coefficients": [1.0],
            "cold_stream_heat_transfer_coefficients": [1.0],
        },
    )
    cold_utility_under_area = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="H1-CU1",
                kind=HeatExchangerKind.COLD_UTILITY,
                source_stream="H1",
                sink_stream="CU1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Utility,
                period_states=(
                    _period_state(
                        duty=200.0,
                        source_inlet_temperature=250.0,
                        source_outlet_temperature=200.0,
                        sink_inlet_temperature=80.0,
                        sink_outlet_temperature=90.0,
                    ),
                ),
                area=0.01,
            ),
        ),
        run_id="cold-utility-area",
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0},
                "cold_utilities": {"CU1": 0},
            }
        },
        source_metadata={
            "hot_stream_heat_transfer_coefficients": [1.0],
            "cold_utility_heat_transfer_coefficients": [1.0],
        },
    )

    assert any(
        "no positive area" in reason
        for reason in verify_network_feasibility(missing_area)
    )
    assert any(
        "below required area" in reason
        for reason in verify_network_feasibility(hot_utility_under_area)
    )
    assert any(
        "below required area" in reason
        for reason in verify_network_feasibility(cold_utility_under_area)
    )


def test_network_feasibility_skips_match_level_checks_for_isothermal_stage_models() -> (
    None
):
    network = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="stage-boundary-match",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=999.0,
                        source_inlet_temperature=300.0,
                        source_outlet_temperature=250.0,
                        sink_inlet_temperature=100.0,
                        sink_outlet_temperature=150.0,
                    ),
                ),
                area=0.01,
            ),
        ),
        run_id="isothermal-stage",
        source_metadata={
            "solver_non_isothermal_model": False,
            "solver_framework": "PDM",
            "hot_stream_heat_transfer_coefficients": [1.0],
            "cold_stream_heat_transfer_coefficients": [1.0],
        },
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0},
                "cold_process_streams": {"C1": 0},
            }
        },
    )

    failures = verify_network_feasibility(network)

    assert not any("heat balance" in reason for reason in failures)
    assert not any("below required area" in reason for reason in failures)
    assert _uses_isothermal_stage_boundaries(network.source_metadata) is True
    assert (
        _uses_isothermal_stage_boundaries(
            {"solver_non_isothermal_model": False, "solver_framework": "EVM"}
        )
        is False
    )


def test_network_feasibility_reports_cold_stream_balance_and_handles_missing_temperatures() -> (
    None
):
    cold_balance_failure = _feasible_balance_network("cold-balance").model_copy(
        update={
            "exchangers": (
                _feasible_balance_network("cold-balance").exchangers[0],
                HeatExchanger(
                    exchanger_id="HU1-C1",
                    kind=HeatExchangerKind.HOT_UTILITY,
                    source_stream="HU1",
                    sink_stream="C1",
                    source_stream_role=StreamID.Utility,
                    sink_stream_role=StreamID.Process,
                    period_states=(
                        _period_state(
                            duty=50.0,
                            sink_inlet_temperature=350.0,
                            sink_outlet_temperature=360.0,
                        ),
                    ),
                    area=10.0,
                ),
            )
        }
    )
    missing_temperatures = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="missing-temperature",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=20.0,
                        source_inlet_temperature=150.0,
                        sink_inlet_temperature=60.0,
                    ),
                ),
                area=10.0,
            ),
        ),
        run_id="missing-temperature",
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0},
                "cold_process_streams": {"C1": 0},
            }
        },
        source_metadata={
            "hot_stream_heat_capacity_flowrates": [1.0],
            "cold_stream_heat_capacity_flowrates": [1.0],
            "hot_stream_supply_temperatures": [150.0],
            "cold_stream_supply_temperatures": [60.0],
        },
    )

    assert any(
        "cold stream C1 heat added" in reason
        for reason in verify_network_feasibility(cold_balance_failure)
    )
    assert not any(
        "heat balance" in reason
        for reason in verify_network_feasibility(missing_temperatures)
    )


def test_verification_numeric_helpers_cover_invalid_inputs_and_defensive_branches() -> (
    None
):
    # The number readers are numerics.is_finite_number and optional_float
    # (tests/analysis/test_numerics.py).
    assert _heat_removed(2.0, None, 50.0) is None
    assert _heat_added(2.0, 50.0, None) is None

    missing_terminal = HeatExchanger(
        exchanger_id="missing-terminal",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream="C1",
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=1,
        period_states=(
            _period_state(
                duty=10.0,
                source_inlet_temperature=100.0,
                sink_inlet_temperature=80.0,
            ),
        ),
        area=1.0,
    )
    negative_terminal = HeatExchanger(
        exchanger_id="negative-terminal",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream="C1",
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=1,
        period_states=(
            _period_state(
                duty=10.0,
                source_inlet_temperature=100.0,
                source_outlet_temperature=80.0,
                sink_inlet_temperature=90.0,
                sink_outlet_temperature=120.0,
            ),
        ),
        area=1.0,
    )
    invalid_kind = HeatExchanger.model_construct(
        exchanger_id="invalid-kind",
        kind="custom-kind",
        source_stream="H1",
        sink_stream="C1",
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=1,
        period_states=(_period_state(duty=10.0),),
        area=1.0,
    )

    assert _terminal_lmtd(missing_terminal.state()) is None
    assert _terminal_lmtd(negative_terminal.state()) is None
    assert (
        _overall_heat_transfer_coefficient(
            invalid_kind,
            hot_htc={},
            cold_htc={},
            hot_utility_htc={},
            cold_utility_htc={},
        )
        is None
    )


def test_ranked_network_selection_skips_infeasible_low_tac_candidate() -> None:
    low_tac_infeasible = _feasible_balance_network(
        "low-tac-infeasible",
        total_annual_cost=75.0,
    )
    feasible = _feasible_balance_network("feasible")
    low_task = _task(
        method="network_evolution_method",
        task_id="low",
        dt_cont_multiplier=1.4,
    )
    feasible_task = _task(
        method="network_evolution_method",
        task_id="feasible",
        dt_cont_multiplier=1.4,
    )
    result = HeatExchangerNetworkSynthesisResult(
        network=low_tac_infeasible,
        run_id="result",
        method="network_evolution_method",
        ranked_networks=(
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=low_task,
                status="success",
                network=low_tac_infeasible,
                objective_value=75.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=feasible_task,
                status="success",
                network=feasible,
                objective_value=150.0,
            ),
        ),
    )

    select_network(
        result,
    )

    assert result.network.run_id == "feasible"
    assert result.task_id == "feasible"
    # The infeasible candidate stays in the ranking for diagnostics.
    assert [outcome.network.run_id for outcome in result.ranked_networks] == [
        "low-tac-infeasible",
        "feasible",
    ]


def test_grid_diagram_uses_one_based_ranking_and_reports_missing_rank() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=2)

    assert diagram.network.run_id == "accepted-second"
    with pytest.raises(IndexError, match="solution_rank 3 is unavailable"):
        build_result_grid_diagram(result, solution_rank=3)
    with pytest.raises(IndexError, match="1-based"):
        build_result_grid_diagram(result, solution_rank=0)


@pytest.mark.synthesis
def test_grid_diagram_save_writes_image(tmp_path: Path) -> None:
    _require_plotly()
    result = _result()
    output_path = tmp_path / "grid.png"

    diagram = build_result_grid_diagram(result, solution_rank=1)
    diagram.save(output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_grid_diagram_labels_utility_markers_with_short_names() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    labels = {text.get_text() for text in diagram.ax.texts}
    assert "HU1" in labels
    assert "CU1" in labels
    assert "Utilities.HU1" not in labels
    assert "Cold Utility/CU1" not in labels


def test_grid_diagram_rows_carry_the_streams_own_names() -> None:
    # Rows were labelled H1.., C1.. by first appearance, so the exchanger
    # "Site.H3 -> Site.C2" was drawn on rows labelled H1 and C1 (review
    # finding 12, answer 10).
    _require_plotly()
    network = HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "Site.Crude", "Site.Feed", 1, 1200.0),
            _recovery("E2", "Site.Residue", "Site.Feed", 2, 900.0),
        ),
        run_id="result",
        method="network_evolution_method",
        stage_count=2,
    )

    diagram = build_result_grid_diagram(_result_for_network(network), solution_rank=1)

    labels = {text.get_text() for text in diagram.ax.texts}
    assert {"Crude", "Residue", "Feed"} <= labels
    assert not {"H1", "H2", "C1"} & labels


def test_grid_diagram_rows_of_a_hot_and_a_cold_stream_of_one_name_differ() -> None:
    # Clashes were looked for within the hot rows and within the cold rows,
    # so "A.Feed" (hot) and "B.Feed" (cold) were both labelled "Feed"
    # (raised by the review of #602).
    _require_plotly()
    network = HeatExchangerNetwork(
        exchangers=(_recovery("E1", "A.Feed", "B.Feed", 1, 1200.0),),
        run_id="result",
        method="network_evolution_method",
        stage_count=1,
    )

    diagram = build_result_grid_diagram(_result_for_network(network), solution_rank=1)

    labels = {text.get_text() for text in diagram.ax.texts}
    assert {"A.Feed", "B.Feed"} <= labels


def test_grid_diagram_rows_cut_to_length_stay_distinct() -> None:
    # Two names sharing their first 15 characters were cut to one label
    # (raised by the review of #602).
    from OpenPinch.presentation.network_grid.labels import row_names

    hot, cold = row_names(("P.CrudeTowerBottomsA", "P.CrudeTowerBottomsB"), ())

    assert len(set(hot)) == 2
    assert all(len(name) <= 16 for name in hot)


def test_grid_diagram_left_margin_fits_the_row_names() -> None:
    # The margin was sized for "H1".. labels, so a long name was clipped
    # (raised by the review of #602).
    _require_plotly()

    def margin(hot: str) -> float:
        network = HeatExchangerNetwork(
            exchangers=(_recovery("E1", hot, "Site.C", 1, 1200.0),),
            run_id="result",
            method="network_evolution_method",
            stage_count=1,
        )
        diagram = build_result_grid_diagram(
            _result_for_network(network), solution_rank=1
        )
        return diagram.fig.layout.margin.l

    assert margin("Site.CrudeTowerBottoms") > margin("Site.H")


def test_grid_diagram_row_of_a_key_ending_in_a_separator_is_labelled() -> None:
    # "Process." shortens to "", which drew a blank row label (raised by the
    # review of #602).
    from OpenPinch.presentation.network_grid.labels import row_names

    hot, _cold = row_names(("Process.",), ())

    assert hot == ["Process."]


def test_grid_diagram_numbered_row_labels_avoid_every_other_label() -> None:
    # A numbered fallback could equal another row's own label (raised by the
    # review of #602).
    from OpenPinch.presentation.network_grid.labels import row_names

    hot, _cold = row_names(
        ("ABCDEFG12345678xTAILTAIL", "ABCDEFG12345678yTAILTAIL", "ABCDEFG…TAILT…1"),
        (),
    )

    assert len(set(hot)) == 3
    assert all(len(name) <= 16 for name in hot)


def test_grid_diagram_duty_labels_show_a_small_network_in_kw() -> None:
    # Duties were printed in MW to two decimals, so a 9 kW network read
    # "0.00 MW" on every label (review finding 63).
    _require_plotly()
    network = HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 9.0),
            _recovery("E2", "H1", "C1", 2, 2500.0),
        ),
        run_id="result",
        method="network_evolution_method",
        stage_count=2,
    )

    diagram = build_result_grid_diagram(_result_for_network(network), solution_rank=1)

    labels = {text.get_text() for text in diagram.ax.texts}
    assert "9.0 kW" in labels
    assert "2.50 MW" in labels
    assert "0.00 MW" not in labels


def test_grid_diagram_places_endpoint_temperatures_outside_stream_lines() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)
    hot_supply = _endpoint_labels(diagram.ax, "377 $^\\circ$C")
    hot_target = _endpoint_labels(diagram.ax, "277 $^\\circ$C")
    cold_supply = _endpoint_labels(diagram.ax, "27 $^\\circ$C")
    cold_target = _endpoint_labels(diagram.ax, "127 $^\\circ$C")

    assert all(label.xy[0] == 0 for label in hot_supply)
    assert all(label.get_position()[0] < 0 for label in hot_supply)
    assert all(label.get_position()[1] == 0 for label in hot_supply)
    assert all(label.get_va() == "center_baseline" for label in hot_supply)
    assert any(label.xy[0] == 1.0 for label in hot_target)
    assert all(label.get_position()[0] > 0 for label in hot_target)
    assert all(label.get_position()[1] == 0 for label in hot_target)
    assert all(label.get_va() == "center_baseline" for label in hot_target)
    assert all(label.xy[0] == 1.0 for label in cold_supply)
    assert all(label.get_position()[0] > 0 for label in cold_supply)
    assert all(label.get_position()[1] == 0 for label in cold_supply)
    assert all(label.get_va() == "center_baseline" for label in cold_supply)
    assert all(label.xy[0] == 0 for label in cold_target)
    assert all(label.get_position()[0] < 0 for label in cold_target)
    assert all(label.get_position()[1] == 0 for label in cold_target)
    assert all(label.get_va() == "center_baseline" for label in cold_target)


def test_grid_diagram_places_intermediate_temperatures_between_exchanger_nodes() -> (
    None
):
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    intermediate_hot = _intermediate_labels(diagram.ax, "377 $^\\circ$C")
    intermediate_cold = _intermediate_labels(diagram.ax, "27 $^\\circ$C")
    intermediate_hot_utility = _intermediate_labels(diagram.ax, "287 $^\\circ$C")
    hot_midpoints = {round(label.xy[0], 2) for label in intermediate_hot}
    cold_midpoints = {round(label.xy[0], 2) for label in intermediate_cold}

    assert hot_midpoints == {0.28, 0.58}
    assert {round(label.xy[0], 2) for label in intermediate_hot_utility} == {0.87}
    assert cold_midpoints == {0.28, 0.5}
    assert {
        round(label.xy[0], 2)
        for label in _intermediate_labels(diagram.ax, "92 $^\\circ$C")
    } == {0.21}
    assert len({(label.get_text(), label.xy[1]) for label in intermediate_hot}) == len(
        intermediate_hot
    )
    assert len({(label.get_text(), label.xy[1]) for label in intermediate_cold}) == len(
        intermediate_cold
    )
    assert all(label.get_position()[1] > 0 for label in intermediate_hot)
    assert all(label.get_position()[1] == 2.625 for label in intermediate_hot)
    assert all(label.get_position()[1] > 0 for label in intermediate_hot_utility)
    assert all(label.get_position()[1] > 0 for label in intermediate_cold)
    assert not _intermediate_labels(diagram.ax, "347 $^\\circ$C")
    assert not _intermediate_labels(diagram.ax, "307 $^\\circ$C")


def test_grid_diagram_split_connections_align_with_unit_gap_midpoints() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    connector_centers_by_color = {
        color: {
            round(sum(line.get_xdata()) / 2, 3)
            for line in diagram.ax.lines
            if line.kwargs.get("color") == color and len(set(line.get_ydata())) > 1
        }
        for color in (_COLD_STREAM_COLOR, _HOT_STREAM_COLOR)
    }
    assert connector_centers_by_color[_COLD_STREAM_COLOR] == {0.35, 0.95}
    assert connector_centers_by_color[_HOT_STREAM_COLOR] == {0.35, 0.8}


def test_grid_diagram_right_side_split_temperature_labels_move_right() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(
        _result_for_network(_right_side_split_network()),
        solution_rank=1,
    )

    split_label = _intermediate_labels(diagram.ax, "377 $^\\circ$C")
    assert {round(label.xy[0], 2) for label in split_label} == {0.5}
    assert len(split_label) == 1


def test_grid_diagram_hot_utility_intermediate_temperature_uses_utility_inlet() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(
        _result_for_network(_supply_side_hot_utility_network()),
        solution_rank=1,
    )

    hot_utility = next(text for text in diagram.ax.texts if text.get_text() == "HU1")
    recovery = next(
        line
        for line in diagram.ax.lines
        if line.kwargs.get("marker")
        and line.kwargs.get("color") == _RECOVERY_MATCH_COLOR
    )

    assert hot_utility.xy[0] < min(recovery.get_xdata())
    assert _intermediate_labels(diagram.ax, "-3 $^\\circ$C")
    assert not _intermediate_labels(diagram.ax, "27 $^\\circ$C")


def test_grid_diagram_orders_stage_matches_by_mid_temperature_attributes() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(
        _result_for_network(_out_of_order_midpoint_network()),
        solution_rank=1,
    )
    recovery_lines = {
        line.openpinch_tooltip.split(" | ", maxsplit=1)[0]: line
        for line in diagram.ax.lines
        if line.kwargs.get("marker")
        and line.kwargs.get("color") == _RECOVERY_MATCH_COLOR
    }

    x_positions = {match: line.get_xdata()[0] for match, line in recovery_lines.items()}
    assert x_positions["H2 -> C2"] < x_positions["H3 -> C3"]
    assert x_positions["H3 -> C3"] < x_positions["H1 -> C1"]


def test_grid_diagram_centres_duty_labels_below_heat_exchanger_dots() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    duty_label = next(text for text in diagram.ax.texts if text.get_text() == "1.20 MW")
    assert duty_label.xy == pytest.approx((0.2, 0.56338))
    assert duty_label.get_ha() == "center"
    assert duty_label.get_position()[0] == 0
    assert duty_label.get_position()[1] < 0


def test_grid_diagram_uses_same_vertical_offset_for_utility_duty_labels() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    recovery_duty = next(
        text for text in diagram.ax.texts if text.get_text() == "1.20 MW"
    )
    utility_duty = next(
        # Below 1 MW a duty reads in kW (review finding 63).
        text
        for text in diagram.ax.texts
        if text.get_text() == "200.0 kW"
    )
    assert utility_duty.get_position()[1] == recovery_duty.get_position()[1]
    assert utility_duty.get_ha() == "center"
    assert utility_duty.get_va() == "top"


def test_grid_diagram_exchanger_artists_include_hover_tooltips() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    tooltips = [
        line.openpinch_tooltip
        for line in diagram.ax.lines
        if getattr(line, "openpinch_tooltip", None)
    ]
    assert any("H1 -> C1 | stage 1" in tooltip for tooltip in tooltips)
    assert any("Duty: 1.20 MW" in tooltip for tooltip in tooltips)
    assert any("Area: 123.40 m^2" in tooltip for tooltip in tooltips)


def test_exchanger_tooltip_shows_the_merged_match_area() -> None:
    first_exchanger = SimpleNamespace(area=10.0)
    match = GridDiagramMatch(
        exchanger=first_exchanger,
        state=None,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
        duty=1000.0,
        area=25.0,
    )

    assert "Area: 25.00 m^2" in exchanger_tooltip(match)
    unknown = replace(match, area=None)
    assert "Area: n/a" in exchanger_tooltip(unknown)


def test_grid_diagram_height_is_proportional_to_lane_count() -> None:
    _require_plotly()

    split_four_stream = build_result_grid_diagram(_result(), solution_rank=1)
    plain_four_stream = build_result_grid_diagram(
        _result_for_network(_plain_four_stream_network()),
        solution_rank=1,
    )
    two_stream = build_result_grid_diagram(
        _result_for_network(_two_stream_network()),
        solution_rank=1,
    )

    assert split_four_stream.fig.layout.height > plain_four_stream.fig.layout.height
    assert split_four_stream.fig.layout.height > two_stream.fig.layout.height


def test_grid_diagram_marker_radius_is_bounded_by_row_pitch() -> None:
    _require_plotly()

    diagrams = (
        build_result_grid_diagram(_result(), solution_rank=1),
        build_result_grid_diagram(
            _result_for_network(_plain_four_stream_network()),
            solution_rank=1,
        ),
        build_result_grid_diagram(
            _result_for_network(_two_stream_network()),
            solution_rank=1,
        ),
    )

    for diagram in diagrams:
        markers = _marker_sizes(diagram)
        assert markers
        assert min(markers) >= 35
        assert max(markers) <= 70


def test_grid_diagram_label_offsets_use_geometry_clearance() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(_result(), solution_rank=1)

    temperature_label = _intermediate_labels(diagram.ax, "377 $^\\circ$C")[0]
    duty_label = next(text for text in diagram.ax.texts if text.get_text() == "1.20 MW")
    marker_size = max(_marker_sizes(diagram))
    displayed_marker_size = max(12.0, min(marker_size * 0.42, 30.0))
    line_width = max(_line_widths(diagram))

    assert temperature_label.get_position()[1] >= line_width * 0.5
    assert abs(duty_label.get_position()[1]) >= displayed_marker_size * 0.5


def test_grid_diagram_line_width_is_marker_radius_ratio() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(_result(), solution_rank=1)

    assert max(_line_widths(diagram)) == pytest.approx(
        max(_marker_sizes(diagram)) * 0.1
    )
    assert max(_recovery_line_widths(diagram)) == pytest.approx(
        max(_line_widths(diagram)) * 0.5
    )


def test_grid_diagram_uses_stream_and_utility_colours() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(_result(), solution_rank=1)
    figure_line_colours = {
        trace.line.color for trace in diagram.fig.data if getattr(trace, "line", None)
    }
    utility_colours = {
        line.kwargs.get("color")
        for line in diagram.ax.lines
        if line.kwargs.get("marker")
        and line.kwargs.get("color") in {_HOT_UTILITY_COLOR, _COLD_UTILITY_COLOR}
    }

    assert _HOT_STREAM_COLOR in figure_line_colours
    assert _COLD_STREAM_COLOR in figure_line_colours
    assert _RECOVERY_MATCH_COLOR in figure_line_colours
    assert utility_colours == {_HOT_UTILITY_COLOR, _COLD_UTILITY_COLOR}


def test_grid_diagram_labels_have_background_to_read_over_connectors() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(_result(), solution_rank=1)
    annotations_by_text = {
        annotation.text: annotation for annotation in diagram.fig.layout.annotations
    }

    assert annotations_by_text["1.20 MW"].bgcolor == _LABEL_BACKGROUND_COLOR
    assert annotations_by_text["377 °C"].bgcolor == _LABEL_BACKGROUND_COLOR


def test_grid_diagram_terminal_utility_positions_use_utility_sections() -> None:
    _require_plotly()

    diagram = build_result_grid_diagram(_result(), solution_rank=1)

    hot_utility = next(text for text in diagram.ax.texts if text.get_text() == "HU1")
    cold_utility = next(text for text in diagram.ax.texts if text.get_text() == "CU1")

    assert hot_utility.xy[0] == pytest.approx(0.0625)
    assert cold_utility.xy[0] == pytest.approx(0.9375)


def test_plotly_axes_text_and_ticks_round_trip_to_figure() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    fig = go.Figure()
    ax = _PlotlyAxes(fig, go)

    label = ax.text(
        1.0,
        2.0,
        "95 $^\\circ$C",
        fontsize=12,
        ha="center",
        va="top",
        bgcolor="#fff",
        borderpad=2,
    )
    ax.set_yticks([1.0, 2.0], ["C1", "H1"])
    line = _PlotlyLine([0.0, 1.0], [1.0, 1.0], marker="o", markersize=100.0)
    ax.add_line(line)
    ax.update_line_hover(line, "A\nB")

    assert label.get_text() == "95 $^\\circ$C"
    assert ax.get_yticks() == [1.0, 2.0]
    assert fig.layout.annotations[0].text == "95 °C"
    assert fig.layout.annotations[0].bgcolor == "#fff"
    assert fig.data[-1].marker.size == 30.0
    assert fig.data[-1].hovertemplate == "A<br>B<extra></extra>"


def test_grid_renderer_helper_edges_cover_temperature_and_split_fallbacks() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    renderer = _PlotlyGridRenderer(
        build_grid_model(_network("helper-edges")),
        graph_objects=go,
        temperature_scaled=False,
    )
    recovery_match = renderer.grid_model.recovery_matches[0]

    assert recovery_match_x_pair(renderer, recovery_match) == (0.0, 0.0)
    assert renderer._cold_stream_unit_x_positions(renderer.cold_index["C2"])
    assert renderer._hot_stream_unit_x_positions(renderer.hot_index["H2"])
    renderer._draw_split_branches(
        stream="H1",
        branch_matches=[0.5],
        stream_unit_x=[0.2, 0.5, 0.8],
        y0=0.4,
        color=_HOT_STREAM_COLOR,
    )

    fallback_renderer = object.__new__(_PlotlyGridRenderer)
    fallback_renderer.temperature_scaled = True
    fallback_renderer.temperature_scale = (100.0, 100.0)
    fallback_renderer.x_start = 0.0
    fallback_renderer.x_finish = 1.0
    assert x_from_temperature(fallback_renderer, None) == pytest.approx(0.0)
    assert x_from_temperature(fallback_renderer, 100.0) == pytest.approx(0.5)

    empty_model = HeatExchangerNetworkGridModel(
        network=HeatExchangerNetwork(),
        period_id="0",
        hot_streams=(),
        cold_streams=(),
        stages=(),
        recovery_matches=(),
        hot_utility_matches=(),
        cold_utility_matches=(),
        branch_counts={},
    )
    assert temperature_scale(empty_model) == (0.0, 1.0)
    assert midpoint_temperature(None, None) is None
    split_group = _SplitGroup(
        start_x=0.2,
        end_x=0.8,
        left_connector_x=0.3,
        right_connector_x=0.7,
    )
    assert split_adjusted_temperature_x(0.5, 0.6, split_group) == pytest.approx(0.5)


def test_grid_renderer_draw_streams_handles_empty_cold_branch_and_stage_lines() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    cold_only_model = HeatExchangerNetworkGridModel(
        network=HeatExchangerNetwork(),
        period_id="0",
        hot_streams=(),
        cold_streams=("C1",),
        stages=(1,),
        recovery_matches=(),
        hot_utility_matches=(),
        cold_utility_matches=(),
        branch_counts={},
    )

    cold_only_renderer = _PlotlyGridRenderer(
        cold_only_model,
        graph_objects=go,
        temperature_scaled=False,
    )
    assert cold_only_renderer.cold_y_coords

    staged_renderer = _PlotlyGridRenderer(
        build_grid_model(_network("stage-lines")),
        graph_objects=go,
        temperature_scaled=False,
    )
    line_count = len(staged_renderer.ax.lines)
    staged_renderer.draw_stages = True
    staged_renderer.draw_streams()

    assert len(staged_renderer.ax.lines) > line_count
    assert any(
        line.kwargs.get("linestyle") == "dashed"
        for line in staged_renderer.ax.lines[line_count:]
    )


def test_grid_renderer_duplicate_labels_without_offsets_stack_downward() -> None:
    class FakeAxes:
        def __init__(self) -> None:
            self.calls: list[tuple[float, float, str]] = []

        def text(self, x, y, text, **_kwargs):
            self.calls.append((x, y, text))

    renderer = object.__new__(_PlotlyGridRenderer)
    renderer._label_slot_counts = {}
    renderer.size_of_font = 18
    renderer.ax = FakeAxes()

    add_label(renderer, 0.25, 0.5, "A")
    add_label(renderer, 0.25, 0.5, "B")

    assert renderer.ax.calls[0] == (0.25, 0.5, "A")
    assert renderer.ax.calls[1][0] == pytest.approx(0.25)
    assert renderer.ax.calls[1][1] == pytest.approx(0.15)
    assert renderer.ax.calls[1][2] == "B"


def test_grid_diagram_can_temperature_scale_stream_x_positions() -> None:
    _require_plotly()
    result = _result()

    staged = build_result_grid_diagram(result, solution_rank=1)
    scaled = build_result_grid_diagram(result, solution_rank=1, temperature_scaled=True)

    staged_x = _arrow_x_positions(staged)
    scaled_x = _arrow_x_positions(scaled)

    assert len(staged_x) == len(scaled_x)
    assert len({tuple(round(value, 6) for value in pair) for pair in staged_x}) == 1
    assert len({tuple(round(value, 6) for value in pair) for pair in scaled_x}) >= 2
    assert scaled_x != staged_x


def test_grid_diagram_temperature_scaled_recovery_matches_are_diagonal() -> None:
    _require_plotly()
    result = _result()

    scaled = build_result_grid_diagram(result, solution_rank=1, temperature_scaled=True)

    recovery_lines = [
        line
        for line in scaled.ax.lines
        if line.kwargs.get("marker")
        and line.kwargs.get("color") == _RECOVERY_MATCH_COLOR
    ]
    assert any(line.get_xdata()[0] != line.get_xdata()[1] for line in recovery_lines)


def test_grid_diagram_temperature_scaled_uses_process_midpoints_for_recovery() -> None:
    _require_plotly()

    scaled = build_result_grid_diagram(
        _result_for_network(_temperature_scaled_network()),
        solution_rank=1,
        temperature_scaled=True,
    )

    recovery_line = next(
        line
        for line in scaled.ax.lines
        if line.kwargs.get("marker")
        and line.kwargs.get("color") == _RECOVERY_MATCH_COLOR
    )
    hot_utility_line = next(
        line
        for line in scaled.ax.lines
        if line.kwargs.get("marker") and line.kwargs.get("color") == _HOT_UTILITY_COLOR
    )
    cold_utility_line = next(
        line
        for line in scaled.ax.lines
        if line.kwargs.get("marker") and line.kwargs.get("color") == _COLD_UTILITY_COLOR
    )

    assert recovery_line.get_xdata() == pytest.approx((0.1, 0.7))
    assert hot_utility_line.get_xdata() == pytest.approx((0.9, 0.9))
    assert cold_utility_line.get_xdata() == pytest.approx((0.3, 0.3))


def test_grid_diagram_uses_normalized_stream_geometry() -> None:
    _require_plotly()
    result = _result()

    diagram = build_result_grid_diagram(result, solution_rank=1)

    assert diagram.ax.stream_bounds
    assert all(0.0 <= left <= right <= 1.0 for left, right in diagram.ax.stream_bounds)
    assert min(y for text in diagram.ax.texts for y in [text.xy[1]]) >= 0.0
    assert max(y for text in diagram.ax.texts for y in [text.xy[1]]) <= 1.0


def _result() -> HeatExchangerNetworkSynthesisResult:
    pdm_task = _task(
        method="pinch_design_method",
        task_id="pdm",
        dt_cont_multiplier=1.0,
    )
    esm_best_task = _task(
        method="network_evolution_method",
        task_id="esm-best",
        dt_cont_multiplier=1.4,
    )
    esm_second_task = _task(
        method="network_evolution_method",
        task_id="esm-second",
        dt_cont_multiplier=1.8,
    )
    return HeatExchangerNetworkSynthesisResult(
        network=_network("accepted-best"),
        run_id="result",
        method="network_evolution_method",
        ranked_networks=(
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=pdm_task,
                status="success",
                # Same structure as the best network and dearer: ranked out.
                network=_network("pdm-dearer"),
                objective_value=300.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=esm_second_task,
                status="success",
                network=_distinct_network("accepted-second"),
                objective_value=200.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=_task(
                    method="network_evolution_method",
                    task_id="esm-duplicate",
                    dt_cont_multiplier=1.6,
                ),
                status="success",
                network=_network("accepted-duplicate"),
                objective_value=110.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=esm_best_task,
                status="success",
                network=_network("accepted-best"),
                objective_value=100.0,
            ),
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=_task(
                    method="network_evolution_method",
                    task_id="failed",
                    dt_cont_multiplier=2.0,
                ),
                status="failed",
                objective_value=0.0,
            ),
        ),
    )


def _result_for_network(
    network: HeatExchangerNetwork,
) -> HeatExchangerNetworkSynthesisResult:
    return HeatExchangerNetworkSynthesisResult(
        network=network,
        run_id="result",
        method="network_evolution_method",
        ranked_networks=(),
    )


def _feasible_balance_network(
    run_id: str,
    *,
    total_annual_cost: float = 150.0,
    cold_utility_duty: float = 500.0,
    recovery_area: float = 50.0,
    source_metadata: dict[str, object] | None = None,
) -> HeatExchangerNetwork:
    recovery_duty = 500.0
    return HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="R1",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=recovery_duty,
                        source_inlet_temperature=500.0,
                        source_outlet_temperature=450.0,
                        sink_inlet_temperature=300.0,
                        sink_outlet_temperature=350.0,
                    ),
                ),
                area=recovery_area,
            ),
            HeatExchanger(
                exchanger_id="CU1",
                kind=HeatExchangerKind.COLD_UTILITY,
                source_stream="H1",
                sink_stream="CU",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Utility,
                period_states=(
                    _period_state(
                        duty=cold_utility_duty,
                        source_inlet_temperature=450.0,
                        source_outlet_temperature=400.0,
                        sink_inlet_temperature=290.0,
                        sink_outlet_temperature=300.0,
                    ),
                ),
                area=25.0,
            ),
        ),
        run_id=run_id,
        method="network_evolution_method",
        stage_count=1,
        total_annual_cost=total_annual_cost,
        utility_cost=50.0,
        capital_cost=100.0,
        summary_metrics={
            "total_units": 2,
            "recovery_units": 1,
            "hot_utility_units": 0,
            "cold_utility_units": 1,
            "recovery_load": recovery_duty,
            "hot_utility_load": 0.0,
            "cold_utility_load": cold_utility_duty,
        },
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0},
                "cold_process_streams": {"C1": 0},
            }
        },
        source_metadata=source_metadata
        or {
            "hot_stream_heat_capacity_flowrates": [10.0],
            "cold_stream_heat_capacity_flowrates": [10.0],
            "hot_stream_heat_transfer_coefficients": [1.0],
            "cold_stream_heat_transfer_coefficients": [1.0],
            "hot_stream_supply_temperatures": [500.0],
            "hot_stream_target_temperatures": [400.0],
            "cold_stream_supply_temperatures": [300.0],
            "cold_stream_target_temperatures": [350.0],
        },
    )


def _require_plotly() -> None:
    pytest.importorskip("plotly")


def _period_state(
    *,
    duty: float,
    active: bool = True,
    approach_temperatures: tuple[float, ...] = (),
    source_inlet_temperature: float | None = None,
    source_outlet_temperature: float | None = None,
    sink_inlet_temperature: float | None = None,
    sink_outlet_temperature: float | None = None,
) -> HeatExchangerPeriodState:
    return HeatExchangerPeriodState(
        period_id="0",
        period_idx=0,
        duty=duty,
        active=active,
        approach_temperatures=approach_temperatures,
        source_inlet_temperature=source_inlet_temperature,
        source_outlet_temperature=source_outlet_temperature,
        sink_inlet_temperature=sink_inlet_temperature,
        sink_outlet_temperature=sink_outlet_temperature,
    )


def _task(
    *,
    method,
    task_id: str,
    dt_cont_multiplier: float,
) -> HeatExchangerNetworkSynthesisTask:
    return HeatExchangerNetworkSynthesisTask(
        task_id=task_id,
        run_id="run-1",
        method=method,
        dt_cont_multiplier=dt_cont_multiplier,
        derivative_threshold=0.5,
        stage_count=3,
    )


def _network(run_id: str) -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 1200.0),
            _recovery("E2", "H2", "C2", 2, 900.0),
            _recovery("E3", "H1", "C1", 3, 700.0),
            _recovery("E4", "H1", "C2", 3, 300.0),
            _recovery("E5", "H2", "C1", 3, 250.0),
            _hot_utility("Utilities.HU1", "C2", 200.0),
            _cold_utility("H2", "Cold Utility/CU1", 250.0),
            _recovery("tiny", "H2", "C1", 2, 0.001),
        ),
        run_id=run_id,
        method="network_evolution_method",
        stage_count=3,
        solver_axis_metadata={
            "axis_maps": {
                "hot_process_streams": {"H1": 0, "H2": 1},
                "cold_process_streams": {"C1": 0, "C2": 1},
            },
        },
    )


def _distinct_network(run_id: str) -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 1200.0),
            _recovery("E2", "H2", "C2", 2, 900.0),
            _recovery("E3", "H1", "C1", 3, 700.0),
            _recovery("E4", "H2", "C2", 3, 300.0),
            _hot_utility("Utilities.HU1", "C2", 200.0),
            _cold_utility("H2", "Cold Utility/CU1", 250.0),
        ),
        run_id=run_id,
        method="network_evolution_method",
        stage_count=3,
    )


def _stage_gap_network(run_id: str) -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 1200.0),
            _recovery("E2", "H2", "C2", 3, 900.0),
            _hot_utility("Utilities.HU1", "C2", 200.0),
            _cold_utility("H2", "Cold Utility/CU1", 250.0),
        ),
        run_id=run_id,
        method="network_evolution_method",
        stage_count=3,
    )


def _stage_compressed_network(run_id: str) -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 1200.0),
            _recovery("E2", "H2", "C2", 2, 900.0),
            _hot_utility("Utilities.HU1", "C2", 200.0),
            _cold_utility("H2", "Cold Utility/CU1", 250.0),
        ),
        run_id=run_id,
        method="network_evolution_method",
        stage_count=3,
    )


def _plain_four_stream_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 1200.0),
            _recovery("E2", "H2", "C2", 2, 900.0),
        ),
        run_id="plain-four-stream",
        method="network_evolution_method",
        stage_count=2,
    )


def _two_stream_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(_recovery("E1", "H1", "C1", 1, 1200.0),),
        run_id="two-stream",
        method="network_evolution_method",
        stage_count=1,
    )


def _right_side_split_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            _recovery("E1", "H1", "C1", 1, 1200.0),
            _recovery("E2", "H1", "C2", 2, 900.0),
            _recovery(
                "E3",
                "H1",
                "C3",
                2,
                700.0,
                source_outlet_temperature=510.0,
            ),
            _recovery("E4", "H1", "C4", 3, 300.0),
        ),
        run_id="right-side-split",
        method="network_evolution_method",
        stage_count=3,
    )


def _supply_side_hot_utility_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="E1",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=1200.0,
                        source_inlet_temperature=650.0,
                        source_outlet_temperature=570.0,
                        sink_inlet_temperature=300.0,
                        sink_outlet_temperature=390.0,
                    ),
                ),
            ),
            HeatExchanger(
                exchanger_id="HU1-C1",
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="HU1",
                sink_stream="C1",
                source_stream_role=StreamID.Utility,
                sink_stream_role=StreamID.Process,
                period_states=(
                    _period_state(
                        duty=350.0,
                        sink_inlet_temperature=270.0,
                        sink_outlet_temperature=300.0,
                    ),
                ),
            ),
        ),
        run_id="supply-side-hot-utility",
        method="network_evolution_method",
        stage_count=1,
    )


def _out_of_order_midpoint_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="low-temp",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=800.0,
                        source_inlet_temperature=520.0,
                        source_outlet_temperature=500.0,
                        sink_inlet_temperature=290.0,
                        sink_outlet_temperature=330.0,
                    ),
                ),
            ),
            HeatExchanger(
                exchanger_id="high-source-low-sink",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H2",
                sink_stream="C2",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=900.0,
                        source_inlet_temperature=720.0,
                        source_outlet_temperature=680.0,
                        sink_inlet_temperature=500.0,
                        sink_outlet_temperature=560.0,
                    ),
                ),
            ),
            HeatExchanger(
                exchanger_id="high-source-high-sink",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H3",
                sink_stream="C3",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=850.0,
                        source_inlet_temperature=690.0,
                        source_outlet_temperature=650.0,
                        sink_inlet_temperature=430.0,
                        sink_outlet_temperature=470.0,
                    ),
                ),
            ),
        ),
        run_id="out-of-order-midpoints",
        method="network_evolution_method",
        stage_count=1,
    )


def _temperature_scaled_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="E1",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    _period_state(
                        duty=1200.0,
                        source_inlet_temperature=700.0,
                        source_outlet_temperature=600.0,
                        sink_inlet_temperature=300.0,
                        sink_outlet_temperature=400.0,
                    ),
                ),
            ),
            HeatExchanger(
                exchanger_id="HU1-C1",
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="HU1",
                sink_stream="C1",
                source_stream_role=StreamID.Utility,
                sink_stream_role=StreamID.Process,
                period_states=(
                    _period_state(
                        duty=200.0,
                        sink_inlet_temperature=200.0,
                        sink_outlet_temperature=300.0,
                    ),
                ),
            ),
            HeatExchanger(
                exchanger_id="H1-CU1",
                kind=HeatExchangerKind.COLD_UTILITY,
                source_stream="H1",
                sink_stream="CU1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Utility,
                period_states=(
                    _period_state(
                        duty=250.0,
                        source_inlet_temperature=600.0,
                        source_outlet_temperature=500.0,
                    ),
                ),
            ),
        ),
        run_id="temperature-scaled",
        method="network_evolution_method",
        stage_count=1,
    )


def _recovery(
    exchanger_id: str,
    hot_stream: str,
    cold_stream: str,
    stage: int,
    duty: float,
    source_outlet_temperature: float = 550.0,
) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=exchanger_id,
        kind=HeatExchangerKind.RECOVERY,
        source_stream=hot_stream,
        sink_stream=cold_stream,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=stage,
        period_states=(
            _period_state(
                duty=duty,
                source_inlet_temperature=650.0,
                source_outlet_temperature=source_outlet_temperature,
                sink_inlet_temperature=300.0,
                sink_outlet_temperature=400.0,
            ),
        ),
        area=123.4,
    )


def _hot_utility(
    hot_utility: str,
    cold_stream: str,
    duty: float,
) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"{hot_utility}-{cold_stream}",
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream=hot_utility,
        sink_stream=cold_stream,
        source_stream_role=StreamID.Utility,
        sink_stream_role=StreamID.Process,
        period_states=(
            _period_state(
                duty=duty,
                sink_inlet_temperature=365.0,
                sink_outlet_temperature=400.0,
            ),
        ),
        area=45.6,
    )


def _cold_utility(
    hot_stream: str,
    cold_utility: str,
    duty: float,
) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"{hot_stream}-{cold_utility}",
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream=hot_stream,
        sink_stream=cold_utility,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Utility,
        period_states=(
            _period_state(
                duty=duty,
                source_inlet_temperature=560.0,
                source_outlet_temperature=550.0,
            ),
        ),
        area=67.8,
    )


def _arrow_x_positions(diagram) -> list[tuple[float, float]]:
    return sorted(diagram.ax.stream_bounds)


def _marker_sizes(diagram) -> list[float]:
    return [
        float(line.kwargs["markersize"])
        for line in diagram.ax.lines
        if line.kwargs.get("marker")
    ]


def _line_widths(diagram) -> list[float]:
    return [
        float(line.kwargs["lw"]) for line in diagram.ax.lines if "lw" in line.kwargs
    ]


def _recovery_line_widths(diagram) -> list[float]:
    return [
        float(line.kwargs["lw"])
        for line in diagram.ax.lines
        if line.kwargs.get("marker")
        and line.kwargs.get("color") == _RECOVERY_MATCH_COLOR
    ]


def _endpoint_labels(ax, text: str):
    return [
        item
        for item in ax.texts
        if item.get_text() == text and item.get_ha() in {"left", "right"}
    ]


def _intermediate_labels(ax, text: str):
    return [
        item
        for item in ax.texts
        if item.get_text() == text
        and item.get_ha() == "center"
        and item.get_va() == "bottom"
    ]


def test_heaters_at_different_stages_give_different_structures():
    """A staged heater sits at a stage boundary; the same heater at another
    boundary, or at the stream end, is another network, not a repeat."""
    from OpenPinch.domain.enums import StreamID
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def network(heater_stage):
        recoveries = tuple(
            HeatExchanger(
                exchanger_id=f"recovery:H1->C1:S{stage}",
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Process,
                stage=stage,
                period_states=(
                    HeatExchangerPeriodState(period_id="0", period_idx=0, duty=5.0),
                ),
            )
            for stage in (1, 2)
        )
        heater = HeatExchanger(
            exchanger_id="hot-utility:LPS->C1",
            kind=HeatExchangerKind.HOT_UTILITY,
            source_stream="LPS",
            sink_stream="C1",
            source_stream_role=StreamID.Utility,
            sink_stream_role=StreamID.Process,
            stage=heater_stage,
            period_states=(
                HeatExchangerPeriodState(period_id="0", period_idx=0, duty=3.0),
            ),
        )
        return HeatExchangerNetwork(exchangers=(*recoveries, heater), run_id="n")

    signatures = {network_structure_signature(network(stage)) for stage in (None, 2, 3)}

    assert len(signatures) == 3


def _utility_placement_network(recovery_stage, *, heater=None, cooler=None):
    exchangers = [
        HeatExchanger(
            exchanger_id=f"recovery:H1->C1:S{recovery_stage}",
            kind=HeatExchangerKind.RECOVERY,
            source_stream="H1",
            sink_stream="C1",
            source_stream_role=StreamID.Process,
            sink_stream_role=StreamID.Process,
            stage=recovery_stage,
            period_states=(
                HeatExchangerPeriodState(period_id="0", period_idx=0, duty=5.0),
            ),
        )
    ]
    if heater is not None:
        exchangers.append(
            HeatExchanger(
                exchanger_id="hot-utility:LPS->C1",
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="LPS",
                sink_stream="C1",
                source_stream_role=StreamID.Utility,
                sink_stream_role=StreamID.Process,
                stage=heater,
                period_states=(
                    HeatExchangerPeriodState(period_id="0", period_idx=0, duty=3.0),
                ),
            )
        )
    if cooler is not None:
        exchangers.append(
            HeatExchanger(
                exchanger_id="cold-utility:H1->CW",
                kind=HeatExchangerKind.COLD_UTILITY,
                source_stream="H1",
                sink_stream="CW",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Utility,
                stage=cooler,
                period_states=(
                    HeatExchangerPeriodState(period_id="0", period_idx=0, duty=3.0),
                ),
            )
        )
    return HeatExchangerNetwork(exchangers=tuple(exchangers), run_id="n")


def test_stage_shifted_grids_with_staged_utilities_share_a_signature():
    """Utility stages move with the recovery stages when gaps are removed."""
    assert network_structure_signature(
        _utility_placement_network(2, heater=3)
    ) == network_structure_signature(_utility_placement_network(1, heater=2))
    assert network_structure_signature(
        _utility_placement_network(3, cooler=2)
    ) == network_structure_signature(_utility_placement_network(2, cooler=1))


def test_utilities_on_either_side_of_recovery_give_different_signatures():
    """A heater the cold stream meets before the recovery match is another
    structure from one it meets after, however the stages are numbered."""
    assert network_structure_signature(
        _utility_placement_network(2, heater=2)
    ) != network_structure_signature(_utility_placement_network(1, heater=2))
    assert network_structure_signature(
        _utility_placement_network(2, cooler=1)
    ) != network_structure_signature(_utility_placement_network(1, cooler=1))


def test_an_end_and_a_staged_heater_on_one_stream_sort_in_a_signature():
    from OpenPinch.domain.enums import StreamID
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def heater(stage):
        return HeatExchanger(
            exchanger_id=f"hot-utility:LPS->C1:{stage}",
            kind=HeatExchangerKind.HOT_UTILITY,
            source_stream="LPS",
            sink_stream="C1",
            source_stream_role=StreamID.Utility,
            sink_stream_role=StreamID.Process,
            stage=stage,
            period_states=(
                HeatExchangerPeriodState(period_id="0", period_idx=0, duty=3.0),
            ),
        )

    network = HeatExchangerNetwork(exchangers=(heater(2), heater(None)), run_id="n")

    assert network_structure_signature(network) == (
        ("hot_utility", "LPS", "C1", None),
        ("hot_utility", "LPS", "C1", 1),
    )


def _active_structure(recovery, **utilities):
    network = HeatExchangerNetwork.from_structure(
        recovery=recovery, hot_utility="HPS", cold_utility="CW", **utilities
    )
    return network.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(
                    update={
                        "period_states": tuple(
                            state.model_copy(update={"duty": 100.0, "active": True})
                            for state in exchanger.period_states
                        )
                    }
                )
                for exchanger in network.exchangers
            )
        }
    )


def test_one_network_numbered_two_ways_has_one_signature():
    """Round 3 review M7: Raw Milk meets Milk Conc. then CIP Water, and Milk
    Conc. meets Raw Milk then HT Flash, in both; only the stage numbers of
    the two matches that share no stream differ."""
    ends = {"heaters": ("MC",), "coolers": ("RM", "HF")}
    left = _active_structure(
        (("RM", "MC", 1), ("HF", "MC", 2), ("RM", "CIP", 3)), **ends
    )
    right = _active_structure(
        (("RM", "MC", 1), ("RM", "CIP", 2), ("HF", "MC", 2)), **ends
    )

    assert network_structure_signature(left) == network_structure_signature(right)


def test_a_staged_cooler_keeps_its_place_among_relabelled_stages():
    """A staged cooler on Raw Milk between its two matches is one network
    however the independent HT Flash match is numbered, and another network
    once it sits after both matches."""
    between = _active_structure(
        (("RM", "MC", 1), ("HF", "MC", 2), ("RM", "CIP", 3)),
        coolers=(("RM", "CW", 1),),
    )
    relabelled = _active_structure(
        (("RM", "MC", 1), ("RM", "CIP", 2), ("HF", "MC", 3)),
        coolers=(("RM", "CW", 1),),
    )
    after = _active_structure(
        (("RM", "MC", 1), ("RM", "CIP", 2), ("HF", "MC", 3)),
        coolers=(("RM", "CW", 2),),
    )

    assert network_structure_signature(between) == network_structure_signature(
        relabelled
    )
    assert network_structure_signature(between) != network_structure_signature(after)


def _solver_available(solver: str) -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisSolverError,
    )

    try:
        backend.require_solver_backend(solver)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_solver_available('highs') and _solver_available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_the_four_stream_ranking_lists_each_network_once():
    """Round 3 review M7: at width 1 and depth 1 the 1.0 and 1.5 multipliers
    give one network, which used to take ranks 1 and 2."""
    from OpenPinch import PinchProblem

    view = PinchProblem(
        "Four-stream-Yee-and-Grossmann-1990-1.json"
    ).design.heat_exchanger_network(width=1, depth=1)

    def physical(network):
        # The two copies' duties differ by solver noise (0.0002 kW), so the
        # exchangers alone tell them apart from every other network here.
        return tuple(
            sorted(
                (exchanger.kind.value, exchanger.source_stream, exchanger.sink_stream)
                for exchanger in network.exchangers
                if any(state.active for state in exchanger.period_states)
            )
        )

    networks = [physical(outcome.network) for outcome in view.top(5)]

    assert len(networks) == len(set(networks))


def test_a_rated_segmented_exchanger_is_judged_with_its_allowance():
    """A segmented exchanger's installed area is compared with its
    period-total segment area; a rated one is widened by its rating
    allowance there too, as a single-segment one is."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
        _check_segment_contribution_areas,
    )

    exchanger = SimpleNamespace(
        exchanger_id="E1",
        state=lambda period: SimpleNamespace(active=True),
        segment_area_contributions=(SimpleNamespace(period="other"),),
        area=4.0,
        segment_design_area=4.2,
    )

    assert _check_segment_contribution_areas([exchanger], "0")
    assert not _check_segment_contribution_areas(
        [exchanger], "0", allowances={"E1": 1.1}
    )


def test_network_feasibility_recomputes_capital_from_exchanger_costs() -> None:
    """When every exchanger records its capital cost, the network's capital
    must be their sum: halving capital and TAC together is under-costing."""
    network = _feasible_balance_network("costed")
    costed = network.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(
                    update={
                        "capital_cost": 60.0
                        if exchanger.kind.name == "RECOVERY"
                        else 40.0
                    }
                )
                for exchanger in network.exchangers
            )
        }
    )
    halved = costed.model_copy(
        update={"capital_cost": 50.0, "total_annual_cost": 100.0}
    )

    assert verify_network_feasibility(costed) == ()
    assert any(
        "capital cost 50 does not match the exchangers' capital costs 100" in reason
        for reason in verify_network_feasibility(halved)
    )


def test_of_two_networks_with_one_heat_pump_score_the_cheaper_ranks_first():
    # The value comes out of each network's own solve, so equal machines
    # score alike only to about 5e-13; the task id decided between them.
    from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
        HEAT_PUMP_OBJECTIVE,
        outcome_ranking_key,
    )

    def outcome(task_id, score, total_annual_cost):
        network = HeatExchangerNetwork(
            total_annual_cost=total_annual_cost,
            summary_metrics={HEAT_PUMP_OBJECTIVE: score},
        )
        return SimpleNamespace(
            network=network,
            objective_value=total_annual_cost,
            task=SimpleNamespace(task_id=task_id),
        )

    dear = outcome("a", 0.35, 417_222.0)
    cheap = outcome("b", 0.35 * (1 + 5e-13), 401_477.0)

    assert min((dear, cheap), key=outcome_ranking_key) is cheap
