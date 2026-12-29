"""A heater or cooler whose utility cannot reach its stream in some period.

A design on the default basis, fitted to every period, may have one. The
duty solves refused such a network: "cannot meet its 10 K minimum approach at
any duty" (review finding partial-units-1).
"""

from __future__ import annotations

from functools import cache

import pytest

from OpenPinch import PinchProblem
from tests.application.test_default_utility_warning import _solvers_available

pytestmark = [
    pytest.mark.solver,
    pytest.mark.synthesis,
    pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt"),
]

# By case: the periods' supply temperatures and loads of the stream that is
# heated or cooled, its target, and the weight of the first period.
_CASES = {
    "cooler, two periods": ("Cold", [60.0, 45.0], [400.0, 250.0], 20.0, 3.0),
    "cooler, three periods": (
        "Cold",
        [90.0, 75.0, 42.0],
        [900.0, 700.0, 300.0],
        25.0,
        1.0,
    ),
    "heater, two periods": ("Hot", [90.0, 140.0], [1000.0, 500.0], 190.0, 1.0),
}


def _problem(case: str) -> PinchProblem:
    """Air at 35 degC, or steam at 125, that is too near the stream's supply
    in the last period, and a dearer level that reaches it in every one."""
    side, supplies, loads, target, weight = _CASES[case]

    def utility(name, kind, supply, end, price):
        ends = {"t_supply": supply, "t_target": end, "price": price}
        return {"name": name, "type": kind, "dt_cont": 5.0, "htc": 1.0, **ends}

    def stream(name, supply, end, duties):
        ends = {"t_supply": supply, "t_target": end}
        heat = {"values": duties, "unit": "kW"}
        rest = {"dt_cont": 5.0, "htc": 1.0, "heat_flow": heat}
        return {"zone": "P", "name": name, **ends, **rest}

    supply = {"values": supplies, "unit": "degC"}
    return PinchProblem(
        {
            "streams": [
                stream("S1", supply, target, loads),
                stream("S2", 200.0, 210.0, [100.0] * len(loads))
                if side == "Cold"
                else stream("S2", 80.0, 50.0, [300.0] * len(loads)),
            ],
            "utilities": [
                utility("AIR", "Cold", 35.0, 40.0, 1.0),
                utility("BRINE", "Cold", 5.0, 10.0, 10.0),
                utility("LP", "Hot", 125.0, 124.9, 15.0),
                utility("HP", "Hot", 230.0, 229.9, 60.0),
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": [str(n) for n in range(len(loads))],
                "PROBLEM_PERIOD_WEIGHTS": [weight, *[1.0] * (len(loads) - 1)],
                "HENS_DT_CONT_MULTIPLIERS": [1.0],
                "HENS_MAX_PARALLEL": 1,
            },
        }
    )


@cache
def _designed(case: str):
    design = _problem(case).design
    return design.heat_exchanger_network(width=0, depth=0).selected_network


def _near_level(network) -> list[float]:
    """The heat (kW) that air or LP steam carries on S1 in each period."""
    return [
        sum(states)
        for states in zip(
            *(
                [state.duty for state in unit.period_states]
                for unit in network.exchangers
                if unit.source_stream.endswith(".LP")
                and unit.sink_stream == "P.S1"
                or unit.sink_stream.endswith(".AIR")
                and unit.source_stream == "P.S1"
            )
        )
    ]


@pytest.mark.parametrize("case", list(_CASES))
def test_a_network_with_a_unit_at_rest_out_of_reach_is_rated(case) -> None:
    designed = _designed(case)
    assert _near_level(designed)[0] > 100.0
    assert _near_level(designed)[-1] == pytest.approx(0.0, abs=1e-3)

    rated = _problem(case).design.optimise_duties(designed, objective="rating")

    assert rated.selected_network.utility_cost == pytest.approx(
        designed.utility_cost, rel=1e-3
    )
    assert _near_level(rated.selected_network)[-1] == 0.0


@pytest.mark.parametrize(
    "call",
    [
        lambda design, _given: (
            design.heat_exchanger_network(
                width=0, depth=0, overdesign_percentage=10
            ).selected_network
        ),
        lambda design, _given: (
            design.heat_exchanger_network(
                width=0, depth=0, overdesign_percentage="optimise"
            ).selected_network
        ),
        lambda design, given: (
            design.optimise_duties(given, objective="utility").selected_network
        ),
        lambda design, given: (
            design.optimise_duties(given, objective="cost").selected_network
        ),
        lambda design, given: (
            design.retrofit(given, max_modifications=1).frontier[0].network
        ),
    ],
    ids=["margin", "margin optimised", "utility", "cost", "retrofit"],
)
def test_every_duty_solve_takes_a_heater_at_rest_out_of_reach(call) -> None:
    # Each raised, where the network costs 329,302 $/y in utilities.
    case = "heater, two periods"
    designed = _designed(case)

    network = call(_problem(case).design, designed)

    assert _near_level(network)[0] > 200.0
    assert _near_level(network)[1] == pytest.approx(0.0, abs=1e-6)
    assert network.utility_cost <= 1.01 * designed.utility_cost


def test_a_retrofit_does_not_rest_a_cooler_that_the_plant_runs(monkeypatch) -> None:
    # The plant cools S1 from 47.8 degC with the air's first 2.8 K, 28 kW. Its
    # retrofit reads the whole air, 35 to 40 degC, which is 7.8 K from S1, and
    # gave the plant 74,966 $/y with that cooler at rest, for 73,571.
    case = ("Cold", [60.0, 47.8], [400.0, 278.0], 20.0, 1.0)
    monkeypatch.setitem(_CASES, "sliced air", case)

    def design():
        return _problem("sliced air").design

    first = design().heat_exchanger_network(width=0, depth=0).selected_network
    heater, brine = first.exchangers
    name = "cold-utility:P.S1->Cold Utility.AIR@35-37.8"
    air = {"exchanger_id": name, "sink_stream": "Cold Utility.AIR", "stage": 1}
    units = (heater, brine.model_copy(update=air), brine)
    given = first.model_copy(update={"exchangers": units})
    plant = (
        design()
        .optimise_duties(given, objective="cost", min_approach_temperature=10.0)
        .selected_network
    )
    assert _near_level(plant) == pytest.approx([150.0, 28.0], abs=1e-3)
    roomy = tuple(
        unit.model_copy(update={"area": 3.0 * unit.area}) for unit in plant.exchangers
    )

    with pytest.raises(ValueError, match=r"AIR.* 10 K .* runs it in period 1"):
        design().retrofit(plant.model_copy(update={"exchangers": roomy}))


def test_a_heater_at_rest_leaves_a_balanced_match_solvable() -> None:
    # In the second period C1 comes in at 125 degC, as hot as the steam, and
    # H1 gives it all of its 300 kW. The balance of the resting heater was one
    # equation more than the model had variables (Codex review of #875).
    case = _problem("heater, two periods").to_problem_json()
    hot, cold = case["streams"]

    def by_period(*values, unit="degC") -> dict:
        return {"values": list(values), "unit": unit}

    plain = {"heat_capacity_flowrate": None}
    hot |= {"name": "H1", "t_supply": 200.0, "t_target": by_period(100.0, 140.0)}
    hot |= plain | {"heat_flow": by_period(200.0, 300.0, unit="kW")}
    cold |= {"name": "C1", "t_supply": by_period(60.0, 125.0)}
    cold |= plain | {"t_target": by_period(90.0, 150.0)}
    cold |= {"heat_flow": by_period(300.0, 300.0, unit="kW")}
    given = {
        "recovery": [("H1", "C1", 1)],
        "heaters": [("C1", "LP")],
        "coolers": [],
    }

    solved = PinchProblem(case).design.optimise_duties(given, objective="utility")

    match, heater = solved.selected_network.exchangers
    assert [s.duty for s in match.period_states] == pytest.approx([200.0, 300.0])
    assert [s.duty for s in heater.period_states] == pytest.approx([100.0, 0.0])


def test_a_unit_at_rest_reports_the_approaches_its_stream_passes_at() -> None:
    # S1 passes the cooler at 45 degC, 5 K from the air's return at 40 and
    # 10 K from its supply at 35. The 10 K it is held to stood for both.
    case = "cooler, two periods"

    rated = _problem(case).design.optimise_duties(_designed(case), objective="rating")

    (cooler,) = (
        unit
        for unit in rated.selected_network.exchangers
        if unit.sink_stream.endswith(".AIR")
    )
    assert cooler.period_states[1].approach_temperatures == pytest.approx([5.0, 10.0])


def test_a_stream_with_no_unit_in_reach_in_a_period_names_the_unit() -> None:
    # C1 cools S1 from 45 to 20 degC and air cools it to 45 before that. With
    # 50 kW less to heat on C1 in the second period, only air is left for it,
    # which cannot cool a stream of 45 degC: no allocation of duties can help.
    def beside(cold_load: float) -> PinchProblem:
        case = _problem("cooler, two periods").to_problem_json()
        loads = {"values": [250.0, cold_load], "unit": "kW"}
        case["streams"][1] |= {"name": "C1", "t_supply": 0.0, "t_target": 15.0}
        case["streams"][1] |= {"heat_flow": loads, "heat_capacity_flowrate": None}
        return PinchProblem(case)

    given = {
        "recovery": [("S1", "C1", 2)],
        "heaters": [],
        "coolers": [("S1", "AIR", 1)],
        "stage_count": 2,
    }
    solved = beside(250.0).design.optimise_duties(given, objective="utility")
    assert _near_level(solved.selected_network) == pytest.approx([150.0, 0.0], abs=1e-3)

    with pytest.raises(RuntimeError, match=r"cooler using .*AIR.* on hot stream"):
        beside(200.0).design.optimise_duties(given, objective="utility")


@pytest.mark.parametrize("segmented", [False, True])
def test_oil_that_returns_too_cold_for_its_stream_in_a_period_rests(segmented) -> None:
    # Oil runs from 230 to 100 degC. In the second period C1 enters at 150, so
    # steam takes its 500 kW. In segments the oil was taken as in reach by its
    # supply, and the network was infeasible (Codex review of #875).
    oil = {"name": "OIL", "type": "Hot", "price": 10.0, "dt_cont": 5.0, "htc": 1.0}
    if segmented:
        corners = [(230.0, 160.0, 70.0), (160.0, 100.0, 60.0)]
        keys = ("t_supply", "t_target", "heat_flow")
        oil["segments"] = [dict(zip(keys, corner)) for corner in corners]
    else:
        oil |= {"t_supply": 230.0, "t_target": 100.0}
    source = _problem("heater, two periods").to_problem_json()
    source["streams"][0] |= {
        "t_supply": {"values": [50.0, 150.0], "unit": "degC"},
        "t_target": 200.0,
        "heat_flow": {"values": [1500.0, 500.0], "unit": "kW"},
    }
    source["utilities"] = [
        oil,
        *(u for u in source["utilities"] if u["name"] in ("HP", "BRINE")),
    ]
    structure = {
        "recovery": [],
        "heaters": [
            {"stream": "S1", "utility": utility, "area": 60.0, "id": utility}
            for utility in ("OIL", "HP")
        ],
        "coolers": [{"stream": "S2", "utility": "BRINE", "area": 20.0, "id": "C"}],
    }

    network = (
        PinchProblem(source)
        .design.optimise_duties(structure, objective="cost")
        .selected_network
    )

    duties = {
        unit.source_stream.split(".")[-1]: [s.duty for s in unit.period_states]
        for unit in network.exchangers
        if unit.sink_stream == "P.S1"
    }
    assert duties["OIL"] == pytest.approx([1500.0, 0.0], abs=0.5)
    assert duties["HP"] == pytest.approx([0.0, 500.0], abs=0.5)
