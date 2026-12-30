"""HEN design-view data: ranking, totals, utility duties and the grid layout."""

import pytest

from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from OpenPinch.presentation.network_grid.geometry import build_grid_model
from OpenPinch.presentation.network_grid.layout import build_grid_layout
from tests.analysis.heat_exchanger_networks.test_design_workflow import (
    _public_example_problem,
    _use_fake_default_executor,
)


@pytest.fixture
def design(monkeypatch):
    _use_fake_default_executor(monkeypatch)
    return _public_example_problem().design.heat_exchanger_network()


def test_grid_layout_is_the_grid_model_as_data(design):
    model = build_grid_model(design.network(rank=1))

    layout = design.grid_layout()

    assert layout.period_id == model.period_id
    assert layout.hot_streams == model.hot_streams
    assert layout.cold_streams == model.cold_streams
    assert layout.stages == model.stages
    expected = [
        (kind, match)
        for kind, matches in (
            ("recovery", model.recovery_matches),
            ("hot_utility", model.hot_utility_matches),
            ("cold_utility", model.cold_utility_matches),
        )
        for match in matches
    ]
    assert [m.kind for m in layout.matches] == [kind for kind, _ in expected]
    for row, (_, match) in zip(layout.matches, expected, strict=True):
        assert row.exchanger_id == match.exchanger.exchanger_id
        assert row.source_stream == match.source_stream
        assert row.sink_stream == match.sink_stream
        assert row.stage == match.stage
        assert row.duty == pytest.approx(match.duty, rel=1e-12)
        assert row.source_inlet_temperature == match.state.source_inlet_temperature
        assert row.source_outlet_temperature == match.state.source_outlet_temperature
        assert row.sink_inlet_temperature == match.state.sink_inlet_temperature
        assert row.sink_outlet_temperature == match.state.sink_outlet_temperature
    assert {
        (branch.stream, branch.stage): branch.count for branch in layout.branch_counts
    } == model.branch_counts


def test_view_totals_and_utility_duties_match_the_design_view(design):
    view = design.view()

    assert view.rank == 1
    assert view.total_heat_recovery == pytest.approx(
        design.total_heat_recovery, rel=1e-12
    )
    assert view.total_hot_utility == pytest.approx(design.total_hot_utility, rel=1e-12)
    assert view.total_cold_utility == pytest.approx(
        design.total_cold_utility, rel=1e-12
    )
    assert view.unit_count == len(design.selected_network.exchangers)
    assert [(duty.name, duty.side) for duty in view.utility_duties] == [
        ("Hot Utility.HPS", "hot"),
        ("Cold Utility.CW", "cold"),
    ]
    for duty in view.utility_duties:
        assert duty.duty == pytest.approx(design.utility(duty.name), rel=1e-12)
    assert view.grid == design.grid_layout()


def test_a_site_networks_view_gives_the_sites_net_import_and_dump():
    # Review D-41: the view added up the heaters and the coolers, 100 and
    # 200 kW in base and 400 and 0 in peak, where the design's own totals
    # leave out the steam the site raises itself.
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from OpenPinch.contracts.synthesis.site import UtilitySystemBalance
    from tests.application.test_design_view_multiperiod_totals import (
        _two_period_network,
    )

    balance = UtilitySystemBalance(
        balances=(),
        period_costs=(0.0, 0.0),
        operating_cost=0.0,
        hot_utility=(0.0, 248.0),
        cold_utility=(80.0, 0.0),
    )
    network = _two_period_network()
    network.source_metadata["site_utility_balance"] = balance
    design = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=network, ranked_networks=()),
        period_weights={"base": 0.75, "peak": 0.25},
    )

    views = design.views()

    assert [(v.total_hot_utility, v.total_cold_utility) for v in views] == [
        (0.0, 80.0),
        (248.0, 0.0),
    ]
    # The heaters' and the coolers' own duty keeps a name, as on the design.
    assert [(v.gross_hot_utility, v.gross_cold_utility) for v in views] == [
        (100.0, 200.0),
        (400.0, 0.0),
    ]


def test_an_exchanger_idle_in_every_period_is_no_unit_of_the_view():
    # Review D-41: the ranking counted 2 units and the view 3.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.reporting.accounts import (
        network_units,
    )
    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from tests.application.test_design_view_multiperiod_totals import (
        _two_period_network,
    )

    network = _two_period_network()
    idle = network.exchangers[1]
    idle = idle.model_copy(
        update={
            "period_states": tuple(
                state.model_copy(update={"duty": 0.0, "active": False})
                for state in idle.period_states
            )
        }
    )
    network = network.model_copy(
        update={"exchangers": (network.exchangers[0], idle, network.exchangers[2])}
    )
    design = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=network, ranked_networks=())
    )

    assert network_units(network) == 2
    assert design.view(period_id="base").unit_count == 2


def test_views_of_a_single_period_network_is_its_one_view(design):
    assert design.views() == (design.view(),)


def test_view_ranking_follows_the_duplicate_free_ranking(design):
    ranked = design.top(10)

    ranking = design.view().ranking

    assert [row.rank for row in ranking] == list(range(1, len(ranked) + 1))
    for row, outcome in zip(ranking, ranked, strict=True):
        assert row.method == outcome.method.value
        assert row.status == outcome.status
        assert row.objective_value == pytest.approx(outcome.objective_value, rel=1e-12)
        assert row.total_annual_cost == pytest.approx(
            outcome.network.total_annual_cost, rel=1e-12
        )
        assert row.unit_count == len(outcome.network.exchangers)


def test_the_views_ranking_rows_hold_what_the_ranking_table_holds(design):
    # Review D-41: two builders made the rows, and only one gave the parts
    # of the cost.
    table = design.ranking()

    rows = design.view().ranking

    assert len(rows) == len(table) > 0
    for column, field in (
        ("method", "method"),
        ("dt_cont_multiplier", "dt_cont_multiplier"),
        ("total_annual_cost", "total_annual_cost"),
        ("capital_cost", "capital_cost"),
        ("machine_capital_cost", "machine_capital_cost"),
        ("utility_cost", "utility_cost"),
        ("utility_emissions", "utility_emissions"),
        ("units", "unit_count"),
    ):
        assert [getattr(row, field) for row in rows] == table[column].tolist()


def test_view_reports_each_networks_emissions_beside_its_cost(design):
    # Emissions sit beside cost in the view and its ranking (adoption plan
    # row 14b, gap 18).
    view = design.view()

    assert getattr(view, "utility_emissions", None) == pytest.approx(
        design.utility_emissions().value
    )
    assert [getattr(row, "utility_emissions", None) for row in view.ranking] == [
        pytest.approx(design.utility_emissions(rank=row.rank).value)
        for row in view.ranking
    ]


@pytest.mark.parametrize("rank", [0, True, 1.0])
def test_view_rejects_a_rank_that_is_not_one_based(design, rank):
    with pytest.raises(ValueError, match="rank must be a positive one-based integer"):
        design.view(rank=rank)


def _exchanger(name, kind, source, sink, stage, duty, temperatures, area=None):
    source_in, source_out, sink_in, sink_out = temperatures
    return HeatExchanger(
        exchanger_id=name,
        kind=kind,
        source_stream=source,
        sink_stream=sink,
        source_stream_role=StreamID.Utility
        if kind is HeatExchangerKind.HOT_UTILITY
        else StreamID.Process,
        sink_stream_role=StreamID.Utility
        if kind is HeatExchangerKind.COLD_UTILITY
        else StreamID.Process,
        stage=stage,
        area=area,
        period_states=(
            HeatExchangerPeriodState(
                period_id="0",
                period_idx=0,
                duty=duty,
                source_inlet_temperature=source_in,
                source_outlet_temperature=source_out,
                sink_inlet_temperature=sink_in,
                sink_outlet_temperature=sink_out,
            ),
        ),
    )


# H1 cools 650 -> 370 K through a recovery exchanger in two parallel parts
# (one grid match) and a cooler; C1 heats 350 -> 600 K through it and a heater.
SMALL_NETWORK = HeatExchangerNetwork(
    stage_count=1,
    exchangers=(
        _exchanger(
            "E1a",
            HeatExchangerKind.RECOVERY,
            "H1",
            "C1",
            1,
            60.0,
            (650.0, 500.0, 350.0, 480.0),
            area=4.0,
        ),
        _exchanger(
            "E1b",
            HeatExchangerKind.RECOVERY,
            "H1",
            "C1",
            1,
            40.0,
            (650.0, 500.0, 350.0, 480.0),
            area=2.5,
        ),
        _exchanger(
            "C1",
            HeatExchangerKind.COLD_UTILITY,
            "H1",
            "CW",
            None,
            50.0,
            (500.0, 370.0, 290.0, 300.0),
        ),
        _exchanger(
            "H1",
            HeatExchangerKind.HOT_UTILITY,
            "Steam",
            "C1",
            None,
            30.0,
            (700.0, 699.0, 480.0, 600.0),
        ),
    ),
)


def _machine(name, *streams, zone="Site/Plant"):
    """A heat pump record with the streams it wrote into its zone."""
    return NetworkHeatPump(
        machine=name,
        cycle="Cascade Carnot cycles",
        condenser_duty=30.0,
        evaporator_duty=20.0,
        work=10.0,
        cop=3.0,
        electricity_cost=8_000.0,
        capital_cost=50_000.0,
        annual_capital_cost=5_000.0,
        streams=tuple({"zone": zone, "name": stream} for stream in streams),
    )


# F1 heats F2 (100 kW) and the evaporator (20 kW), and the condenser heats F2
# (30 kW).
HEAT_PUMP_NETWORK = HeatExchangerNetwork(
    stage_count=1,
    exchangers=tuple(
        _exchanger(
            f"{hot}->{cold}",
            HeatExchangerKind.RECOVERY,
            f"Plant.{hot}",
            f"Plant.{cold}",
            1,
            duty,
            (450.0, 400.0, 350.0, 380.0),
        )
        for hot, cold, duty in (
            ("F1", "F2", 100.0),
            ("F1", "HP_C1", 20.0),
            ("HP_H1", "F2", 30.0),
        )
    ),
    heat_pumps=(_machine("HP", "HP_H1", "HP_C1"),),
)


def test_the_view_tells_recovery_on_a_machines_streams_apart():
    # Review G-PRES-14: 420.2 kW of a 5,670.2 kW recovery went to and from
    # the heat pump, and the view did not say so.
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )

    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=HEAT_PUMP_NETWORK, ranked_networks=())
    ).view()

    assert view.total_heat_recovery == pytest.approx(150.0)
    assert view.process_heat_recovery == pytest.approx(100.0)
    assert view.machine_heat_recovery == pytest.approx(50.0)


def test_the_view_lists_every_machine_of_the_network():
    # Review G-PRES-14: the view held no word of the machines.
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )

    network = HEAT_PUMP_NETWORK.model_copy(
        update={"heat_pumps": (_machine("HP", "HP_H1"), _machine("HP2", "HP2_C1"))}
    )
    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=network, ranked_networks=())
    ).view()

    assert [row.machine for row in view.heat_pumps] == ["HP", "HP2"]
    assert view.heat_pumps[1].model_dump() == {
        "machine": "HP2",
        "cycle": "Cascade Carnot cycles",
        "condenser_duty": 30.0,
        "evaporator_duty": 20.0,
        "work": 10.0,
        "cop": 3.0,
        "electricity_cost": 8_000.0,
        "annual_capital_cost": 5_000.0,
        "asked_load": None,
        "load": 30.0,
        "rejected_heat": 0.0,
        "rejected_heat_cost": 0.0,
    }


def test_the_view_leaves_the_split_open_for_a_machine_without_its_streams():
    # A machine recorded without its streams (its case held them) may still
    # serve exchangers of the network: no split can be read.
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )

    network = HEAT_PUMP_NETWORK.model_copy(update={"heat_pumps": (_machine("HP"),)})
    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=network, ranked_networks=())
    ).view()

    assert view.total_heat_recovery == pytest.approx(150.0)
    assert (view.process_heat_recovery, view.machine_heat_recovery) == (None, None)


def test_grid_layout_gives_each_stream_its_supply_and_target_temperature():
    layout = build_grid_layout(SMALL_NETWORK, period_id="0")

    assert [
        (row.stream, row.side, row.supply_temperature, row.target_temperature)
        for row in layout.stream_temperatures
    ] == [("H1", "hot", 650.0, 370.0), ("C1", "cold", 350.0, 600.0)]


def test_grid_layout_sums_the_area_of_the_exchangers_one_match_merges():
    layout = build_grid_layout(SMALL_NETWORK, period_id="0")

    [recovery] = [match for match in layout.matches if match.kind == "recovery"]
    assert (recovery.duty, recovery.area) == (100.0, 6.5)
    assert [match.area for match in layout.matches if match.kind != "recovery"] == [
        None,
        None,
    ]


def test_grid_layout_gives_each_match_the_area_of_its_exchangers(design):
    network = design.network(rank=1)
    areas = {exchanger.exchanger_id: exchanger.area for exchanger in network.exchangers}

    layout = design.grid_layout()

    recovery = [match for match in layout.matches if match.kind == "recovery"]
    assert recovery
    for match in recovery:
        assert match.area == pytest.approx(areas[match.exchanger_id], rel=1e-12)


def test_grid_layout_stream_ends_cover_every_exchanger_one_match_merges():
    # Parallel parts of one match, listed so the first has neither stream's end.
    network = HeatExchangerNetwork(
        stage_count=1,
        exchangers=(
            _exchanger(
                "E1a",
                HeatExchangerKind.RECOVERY,
                "H1",
                "C1",
                1,
                60.0,
                (650.0, 500.0, 360.0, 480.0),
            ),
            _exchanger(
                "E1b",
                HeatExchangerKind.RECOVERY,
                "H1",
                "C1",
                1,
                40.0,
                (700.0, 450.0, 350.0, 520.0),
            ),
        ),
    )

    layout = build_grid_layout(network, period_id="0")

    assert [
        (row.stream, row.supply_temperature, row.target_temperature)
        for row in layout.stream_temperatures
    ] == [("H1", 700.0, 450.0), ("C1", 350.0, 520.0)]
    match = layout.matches[0]
    assert match.source_inlet_temperature == 650.0
    assert match.duty == pytest.approx(100.0)
