"""A zone that holds zones of its own keeps the streams placed on itself.

Streams can sit on a process zone and on a unit operation inside it, or on a
site beside its processes. The zone and those above it see every one of them,
in the direct target and in what the zones below add up to.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    holds_one_process,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    _ideal_profiles,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    _spanned_processes,
)
from OpenPinch.analysis.machine_approach import machine_multiplier
from OpenPinch.application._problem.targeting.execution import resolve_target_zone
from OpenPinch.application.problem import PinchProblem
from OpenPinch.application.workflows.utility_placement import _resolve_placement_zone
from OpenPinch.application.workspace import PinchWorkspace
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.application.heat_pump_stream_cases import full_load_target, heat_pump_zones


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": _quantity(heat_flow, "kW"),
        "dt_cont": _quantity(5.0, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "dt_cont": _quantity(2.5, "delta_degC"),
        "price": _quantity(price, "$/MWh"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
        "heat_flow": None,
    }


def _problem(*, unit_operation: bool) -> PinchProblem:
    process = {"name": "A", "type": "Process Zone"}
    streams = [
        _stream("Site/A", "H1", 200.0, 60.0, 140.0),
        _stream("Site/A", "C1", 50.0, 150.0, 100.0),
    ]
    if unit_operation:
        process["children"] = [{"name": "U", "type": "Unit Operation"}]
        streams.append(_stream("Site/A/U", "H2", 180.0, 90.0, 90.0))
    return PinchProblem(
        source={
            "streams": streams,
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {"name": "Site", "type": "Site", "children": [process]},
        }
    )


def _names(zone):
    return sorted(s.name for s in [*zone.hot_streams, *zone.cold_streams])


def test_a_process_zone_with_a_unit_operation_keeps_its_own_streams():
    problem = _problem(unit_operation=True)
    process = problem.master_zone.subzones["A"]

    assert _names(process) == ["C1", "H1", "H2"]
    assert _names(problem.master_zone) == ["C1", "H1", "H2"]


def test_the_unit_operations_heat_adds_to_its_process_zones_cold_utility():
    """H2 is a pure heat surplus below the process's hot end, so the process
    zone's cold utility target rises by its 90 kW."""

    def cold_utility(problem):
        target = problem.target.direct_heat_integration(zone="Site/A")
        return target.cold_utility_target

    assert cold_utility(_problem(unit_operation=False)) == pytest.approx(40.0, abs=1e-6)
    assert cold_utility(_problem(unit_operation=True)) == pytest.approx(130.0, abs=1e-6)


def _tree(name, kind, *children):
    return {"name": name, "type": kind, "children": list(children) or None}


def _case(tree, *streams):
    """Streams in the zones of ``tree``, with steam at 280 degC and water."""
    return PinchProblem(
        source={
            "streams": list(streams),
            "utilities": [
                _utility("HPS", "Hot", 280.0, 279.9, 20.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": tree,
        }
    )


def _utilities(target):
    return float(target.hot_utility_target), float(target.cold_utility_target)


def test_every_row_of_a_process_counts_its_streams_beside_its_unit_operations():
    # The aggregate and Total Site rows of A left its own stream out: 300 kW
    # of heating (V-57 of the 2026-12-25 review).
    process = _tree(
        "A",
        "Process Zone",
        _tree("U1", "Unit Operation"),
        _tree("U2", "Unit Operation"),
    )
    problem = _case(
        _tree("Site", "Site", process, _tree("B", "Process Zone")),
        _stream("Site/A/U1", "H1", 200.0, 100.0, 1000.0),
        _stream("Site/A/U2", "C1", 50.0, 150.0, 300.0),
        _stream("Site/A", "C2", 50.0, 150.0, 500.0),
        _stream("Site/B", "C3", 50.0, 150.0, 800.0),
    )

    problem.target.indirect_heat_integration(zone="Site/A")

    targets = problem.master_zone.subzones["A"].targets
    assert _utilities(targets["Subzone Aggregate"]) == pytest.approx((800.0, 1000.0))
    assert _utilities(targets["Indirect"]) == pytest.approx((800.0, 1000.0))


def test_a_zone_keeps_its_streams_beside_a_process_with_the_sites_name():
    # "Site/O1" was read inside the process Site, which the site's own stream
    # makes, and its unit operation O1 took the stream.
    problem = _case(
        _tree("Site", "Site", _tree("O1", "Process Zone")),
        _stream("Site/O1", "H1", 200.0, 100.0, 1000.0),
        _stream("Site", "C1", 50.0, 150.0, 500.0),
    )

    zones = problem.master_zone.subzones
    assert (_names(zones["O1"]), _names(zones["Site"])) == (["H1"], ["C1"])


def test_streams_beside_the_processes_of_a_site_are_one_process_of_it():
    # They exchange their 400 kW inside it, as on the top zone: the site S buys
    # heat for its process A alone, and so does the region.
    site = _tree("S", "Site", _tree("A", "Process Zone"))
    problem = _case(
        _tree("R", "Region", site),
        _stream("R/S/A", "C1", 50.0, 150.0, 300.0),
        _stream("R/S", "H1", 200.0, 100.0, 400.0),
        _stream("R/S", "C2", 50.0, 150.0, 400.0),
    )

    problem.target.indirect_heat_integration(include_subzones=True)

    region = problem.master_zone
    own = region.subzones["S"].subzones["S"]
    assert (own.type, _names(own)) == ("Process Zone", ["C2", "H1"])
    for zone in (region, region.subzones["S"]):
        assert _utilities(zone.targets["Indirect"]) == pytest.approx((300.0, 0.0))


def test_a_label_that_fits_two_zones_takes_the_one_below_the_top_zone():
    # Its stream was left beside the processes of R/S, so the rows of S and of R
    # missed its 500 kW, and the exergetic effectiveness of R passed 1 (review of
    # #880).
    problem = _case(
        _tree(
            "R",
            "Region",
            _tree("S", "Site", _tree("A", "Process Zone")),
            _tree("T", "Site", _tree("S", "Process Zone")),
        ),
        _stream("R/S/A", "C1", 50.0, 150.0, 300.0),
        _stream("S", "C2", 50.0, 150.0, 500.0),
        _stream("R/T/S", "C3", 50.0, 150.0, 100.0),
    )

    problem.target.indirect_heat_integration(include_subzones=True)

    region = problem.master_zone
    for zone, heating in ((region, 900.0), (region.subzones["S"], 800.0)):
        assert _utilities(zone.targets["Indirect"]) == pytest.approx((heating, 0.0))


def _community_with_a_sites_own_stream():
    site = _tree("S1", "Site", _tree("A", "Process Zone"))
    return _case(
        _tree("R", "Region", _tree("K", "Community", site)),
        _stream("R/K/S1/A", "H1", 200.0, 100.0, 1000.0),
        _stream("R/K/S1", "C1", 50.0, 150.0, 500.0),
    )


@pytest.mark.parametrize("resolve", [resolve_target_zone, _resolve_placement_zone])
def test_a_name_finds_the_zone_that_the_case_gives_it(resolve):
    # The process that S1's own stream makes has its name, and the call was
    # refused as ambiguous (review of #880).
    problem = _community_with_a_sites_own_stream()

    assert resolve(problem, "S1").address == "R/K/S1"


def test_a_plot_finds_the_zone_that_the_case_gives_the_name():
    # The plots looked zones up by themselves and refused S1 as ambiguous (second
    # check of #880).
    problem = _community_with_a_sites_own_stream()
    problem.target.direct_heat_integration(zone="S1")

    drawn, of_the_address = (
        problem.plot.grand_composite_curve(zone_name=name, return_graph_data=True)
        for name in ("S1", "R/K/S1")
    )

    assert drawn == of_the_address


def test_a_name_that_the_case_gives_twice_is_refused_with_the_addresses():
    sites = [_tree(name, "Site", _tree("A", "Process Zone")) for name in ("S", "T")]
    problem = _case(
        _tree("R", "Region", *sites), _stream("R/S/A", "C1", 50.0, 150.0, 300.0)
    )

    with pytest.raises(ValueError, match="'A' is ambiguous; use one of: R/S/A, R/T/A"):
        problem.target.direct_heat_integration(zone="A")


def test_a_heat_pump_goes_to_the_one_process_that_the_case_has():
    # The process that S1's own stream makes was counted as a second one, and the
    # streams were refused without a zone (review of #880).
    problem = _case(
        _tree("R", "Region", _tree("S1", "Site", _tree("A", "Process Zone"))),
        _stream("R/S1/A", "H1", 60.0, 40.0, 1000.0),
        _stream("R/S1/A", "C1", 65.0, 85.0, 500.0),
        _stream("R/S1", "H2", 55.0, 50.0, 300.0),
    )

    case = problem.with_heat_pump_streams(full_load_target(problem))

    assert heat_pump_zones(case) == {"R/S1/A"}


@pytest.mark.parametrize("own_process", [True, False], ids=["a process", "streams"])
def test_a_heat_pump_beside_the_top_zones_own_streams_asks_which_process(own_process):
    # Whey took it without a word, where the heat may come from the Dairy's own
    # process or from the streams on the Dairy itself (second check of #880).
    own = _tree(
        "Dairy",
        "Process Zone",
        _tree("O1", "Unit Operation"),
        _tree("O2", "Unit Operation"),
    )
    whey = _tree("Whey", "Process Zone")
    at = ("Dairy/Dairy/O1", "Dairy/Dairy/O2") if own_process else ("Dairy", "Dairy")
    problem = _case(
        _tree("Dairy", "Site", *([own] if own_process else []), whey),
        _stream(at[0], "H1", 60.0, 40.0, 1000.0),
        _stream(at[1], "C1", 65.0, 85.0, 500.0),
        _stream("Dairy/Whey", "H2", 55.0, 50.0, 300.0),
    )

    with pytest.raises(ValueError, match="covers 2 process zones; say which takes"):
        problem.with_heat_pump_streams(full_load_target(problem))


@pytest.mark.parametrize(
    ("processes", "spanned"),
    [("A", None), ("AB", {"Top/S1/A", "Top/S1/B", "Top/S1/S1"})],
    ids=["one process", "two processes"],
)
def test_a_sites_own_streams_count_as_a_process_beside_two_of_its_own(
    processes, spanned
):
    # A retrofit links processes through a loop alone. Beside one process it
    # matches S1's own stream with that one's, and it lost its heat pump and its
    # direct match when it counted a second one (second check of #880).
    problem = _case(
        _tree(
            "Top",
            "Site",
            _tree("S1", "Site", *(_tree(name, "Process Zone") for name in processes)),
        ),
        _stream("Top/S1", "H1", 180.0, 80.0, 1000.0),
        *(
            _stream(f"Top/S1/{name}", f"C{name}", 50.0, 120.0, 800.0)
            for name in processes
        ),
    )
    zone = problem.master_zone
    network = HeatExchangerNetwork.from_structure(
        recovery=[],
        heaters=[str(key) for key, _ in zone.cold_streams.items()],
        coolers=[str(key) for key, _ in zone.hot_streams.items()],
        hot_utility="HPS",
        cold_utility="CW",
    )

    found = _spanned_processes(problem, network, {})

    assert (found and set(found.values())) == spanned


@pytest.mark.parametrize(("processes", "one"), [("A", True), ("AB", False)])
def test_a_network_of_a_process_and_its_sites_streams_places_utility_by_price(
    processes, one
):
    # By temperature, as over several processes, the network took no heat pump in
    # a retrofit (second check of #880).
    problem = _case(
        _tree(
            "Top",
            "Site",
            _tree("S1", "Site", *(_tree(name, "Process Zone") for name in processes)),
        ),
        _stream("Top/S1", "H1", 180.0, 80.0, 1000.0),
        *(
            _stream(f"Top/S1/{name}", f"C{name}", 50.0, 120.0, 800.0)
            for name in processes
        ),
    )

    assert holds_one_process(problem.master_zone) is one


def test_a_site_machine_takes_the_multiplier_of_the_process_it_serves():
    # The process made for S1's own stream has S1's multiplier of 1, and the
    # approach of a machine on S1 was then no longer A's (check of #880).
    process = _tree("A", "Process Zone") | {"dt_cont_multiplier": 2.0}
    problem = _case(
        _tree("Top", "Site", _tree("S1", "Site", process)),
        _stream("Top/S1/A", "C1", 50.0, 120.0, 700.0),
        _stream("Top/S1", "H1", 180.0, 130.0, 500.0),
    )

    assert machine_multiplier(problem.master_zone) == 2.0


def test_a_retrofit_heat_pump_sees_what_a_process_and_its_sites_streams_need():
    # H1 on S1 covers 500 of C1's 700 kW in a new match, so 200 kW are left for a
    # heat pump. It saw all 700 kW beside H1's 500 kW (second check of #880).
    problem = _case(
        _tree("Top", "Site", _tree("S1", "Site", _tree("A", "Process Zone"))),
        _stream("Top/S1/A", "C1", 50.0, 120.0, 700.0),
        _stream("Top/S1", "H1", 180.0, 130.0, 500.0),
    )
    problem.target.direct_heat_integration()

    ((_, hot, cold),) = _ideal_profiles(problem).values()

    assert (abs(hot).max(), abs(cold).max()) == pytest.approx((0.0, 200.0), abs=1e-6)


def test_a_case_written_out_again_finds_the_same_zone_by_name():
    # The written tree holds the process that S1's own stream made, and a loaded
    # or derived case counted it as one of its own.
    problem = _community_with_a_sites_own_stream()
    problem.target.direct_heat_integration()

    again = PinchProblem(source=problem.to_problem_json())

    assert resolve_target_zone(again, "S1").address == "R/K/S1"


def _loaded(problem, tmp_path):
    path = tmp_path / "case.json"
    path.write_text(json.dumps(problem.to_problem_json()))
    return PinchProblem(source=path)


def _with_changed_options(problem, _tmp_path):
    problem.update_options({"THERMAL_DT_CONT": 5.0})
    return problem


def _with_a_multiplier(problem, _tmp_path):
    problem.set_dt_cont_multiplier(1.0)
    return problem


def _scenario_of_a_bundle(problem, tmp_path):
    workspace = PinchWorkspace(source=problem.to_problem_json())
    workspace.scenario("other")
    workspace.save_bundle(tmp_path / "bundle.json")
    return PinchWorkspace.load_bundle(tmp_path / "bundle.json").case("other")


@pytest.mark.parametrize(
    "derived",
    [
        lambda problem, _: problem,
        lambda problem, _: problem.copy(),
        _loaded,
        lambda problem, _: problem.with_periods({"a": 1.0, "b": 0.5}),
        lambda problem, _: problem.with_utilities_from(problem),
        _with_changed_options,
        _with_a_multiplier,
        lambda problem, _: PinchWorkspace(source=problem.to_problem_json()).case(),
        _scenario_of_a_bundle,
    ],
    ids=[
        "itself",
        "copy",
        "file",
        "periods",
        "utilities",
        "options",
        "multiplier",
        "workspace",
        "bundle",
    ],
)
def test_the_unit_made_for_a_process_is_known_as_made_in_every_case_made_of_it(
    derived, tmp_path
):
    # The unit O1 that A's own stream makes stands beside a written B/O1. The
    # case written out again held it as one of its own (second check of #880).
    problem = _case(
        _tree(
            "Site",
            "Site",
            _tree("A", "Process Zone", _tree("U1", "Unit Operation")),
            _tree("B", "Process Zone", _tree("O1", "Unit Operation")),
        ),
        _stream("Site/A/U1", "H1", 200.0, 100.0, 1000.0),
        _stream("Site/A", "C1", 50.0, 150.0, 500.0),
        _stream("Site/B/O1", "C2", 50.0, 150.0, 300.0),
    )
    problem.target.direct_heat_integration()

    assert resolve_target_zone(derived(problem, tmp_path), "O1").address == "Site/B/O1"
