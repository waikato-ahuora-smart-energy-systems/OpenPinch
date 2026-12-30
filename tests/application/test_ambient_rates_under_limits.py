"""What heat to outside air costs a case whose ambient coolers have limits.

A refrigerator's target books that heat on the case's ambient coolers in price
order, each up to its ``maximum_heat_flow`` less what it carries already, and
what is beyond them at the overflow price. A network and the target of the
machine's own case charge it the same way (review of #878, air-1 and air-2).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.costing import priced_heat_pumps
from OpenPinch.analysis.targeting.utilities import (
    AmbientRates,
    ambient_rates,
    price_at,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.application.workflows.heat_pump_design import (
    heat_pump_design_view,
    with_heat_pumps,
)
from OpenPinch.domain.enums import HeatExchangerKind, TargetType
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)

COSTING = SimpleNamespace(
    hpr_ele_price=100.0, annual_op_time=8000.0, discount_rate=0.07, service_life=20.0
)


def _q(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, t_supply, t_target, heat_flow):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": _q(t_supply, "degC"),
        "t_target": _q(t_target, "degC"),
        "heat_flow": _q(heat_flow, "kW"),
        "dt_cont": _q(5.0, "delta_degC"),
        "htc": _q(1.0, "kW/m^2/delta_degC"),
    }


def _cold(name, t_supply, t_target, price, limit=None):
    utility = {
        "name": name,
        "type": "Cold",
        "t_supply": _q(t_supply, "degC"),
        "t_target": _q(t_target, "degC"),
        "price": _q(price, "$/MWh"),
        "dt_cont": _q(2.0, "delta_degC"),
        "htc": _q(1.0, "kW/m^2/delta_degC"),
    }
    return utility | ({} if limit is None else {"maximum_heat_flow": _q(limit, "kW")})


def _problem(*coolers, hot=(("H1", 15.0, 5.0, 600.0), ("H2", 80.0, 40.0, 300.0))):
    """The review's case: 825 kW of cooling at its heat recovery."""
    steam = _cold("HU", 150.0, 149.9, 40.0) | {"type": "Hot"}
    return PinchProblem(
        {
            "streams": [
                *(_stream(*one) for one in hot),
                _stream("C1", 60.0, 100.0, 400.0),
            ],
            "utilities": [steam, *coolers, _cold("BR", -10.0, -9.0, 90.0)],
            "options": {
                "COSTING_HPR_ELE_PRICE": 100.0,
                "COSTING_ANNUAL_OP_TIME": 8000.0,
            },
        }
    )


def _rates(problem):
    root = problem._require_prepared_root_zone()
    (rates,) = ambient_rates(root.cold_utilities, root.config, 1)
    key = next(k for k, u in root.cold_utilities.items() if u.name == "CW")
    return rates, key


@pytest.mark.parametrize("limit", [800.0, 830.0])
def test_heat_beyond_a_coolers_room_costs_the_overflow_price(limit):
    # 719 kW beside the 169 kW the water carries: the limit less 169 at 8
    # $/MWh and the rest at the default cooler's 100, whether the case needs
    # more than the limit before the machine (825 of 800 kW) or not (of 830).
    rates, water = _rates(_problem(_cold("CW", 20.0, 25.0, 8.0, limit)))

    parts = np.array(rates.booked(719.0, {water: 169.0}))

    assert parts == pytest.approx(
        np.array([(limit - 169.0, 8.0, 0.0), (888.0 - limit, 100.0, 0.0)])
    )


def _refrigerator(*rejected, **fields):
    """A machine that rejects ``rejected`` kW to air, one duty per period."""
    return NetworkHeatPump(
        machine="R1",
        cycle="carnot",
        condenser_duty=719.0,
        evaporator_duty=600.0,
        work=119.0,
        cop=5.0,
        electricity_cost=95_200.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        refrigeration=True,
        rejected_heat=1.0,
        rejected_by_period=rejected,
        **fields,
    )


def _cooled(sink, **duties):
    """A network with one cooler on ``sink``, its duty (kW) by period id."""
    states = [SimpleNamespace(period_id=p, duty=q) for p, q in duties.items()]
    cooler = SimpleNamespace(
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream="Plant.H1",
        sink_stream=sink,
        area=10.0,
        period_states=states,
    )
    return SimpleNamespace(exchangers=[cooler])


def test_a_networks_heat_to_air_takes_the_room_its_own_coolers_leave():
    # In winter the water carries nothing and takes all 300 kW at 8 $/MWh; in
    # summer it has room for 631 of 719 kW. Half a year each, of 8,000 h.
    rates = AmbientRates((("CW", 800.0, 8.0, 0.0),), (100.0, 0.0))
    network = _cooled("CW", summer=169.0, winter=0.0)
    machine = _refrigerator(300.0, 719.0, period_ids=("winter", "summer"))
    year = {"summer": 0.5, "winter": 0.5}

    (priced,) = priced_heat_pumps([machine], COSTING, year, (rates, rates), network)

    summer, winter = 631.0 * 8.0 + 88.0 * 100.0, 300.0 * 8.0
    assert priced.rejected_heat_cost == pytest.approx(8.0 * (summer + winter) / 2.0)


@pytest.fixture
def _as_listed(monkeypatch):
    """Views whose networks stand in the order they are listed in."""
    from OpenPinch.analysis.heat_exchanger_networks.results import selection

    monkeypatch.setattr(
        selection, "ranked_networks", lambda result: result.ranked_networks
    )
    monkeypatch.setattr(selection, "select_network", lambda result: result)


def _view(water, *duties):
    """A view of one network per duty (kW) of its cooler on ``water``, each at
    100,000 $/y without its machine."""
    networks = []
    for duty in duties:
        network = HeatExchangerNetwork(utility_cost=0.0, total_annual_cost=100_000.0)
        coolers = tuple(_cooled(water, **{"0": duty}).exchangers)
        network = network.model_copy(update={"exchangers": coolers})
        networks.append(_Outcome(network))
    return SimpleNamespace(result=SimpleNamespace(ranked_networks=tuple(networks)))


@dataclass
class _Outcome:
    network: HeatExchangerNetwork
    objective_value: float | None = None

    def model_copy(self, update):
        return replace(self, **update)


@pytest.mark.usefixtures("_as_listed")
def test_each_network_of_a_rated_view_pays_for_the_room_it_leaves_itself():
    # 719 kW to air in 800 kW of water, beside 169 kW of the network's own
    # and beside none.
    problem = _problem(_cold("CW", 20.0, 25.0, 8.0, 800.0))
    _, water = _rates(problem)
    costing = problem._require_prepared_root_zone().config.costing

    view = with_heat_pumps(
        _view(water, 169.0, 0.0),
        (_refrigerator(719.0),),
        costing=costing,
        problem=problem,
    )

    paid = [
        o.network.heat_pumps[0].rejected_heat_cost for o in view.result.ranked_networks
    ]
    assert paid == pytest.approx([8.0 * (631.0 * 8.0 + 8_800.0), 8.0 * 719.0 * 8.0])


@pytest.mark.usefixtures("_as_listed")
def test_a_designs_ranking_pays_for_the_room_each_network_leaves_itself():
    # The heat beyond the limit was all priced alike: at the overflow price
    # the machine network that costs less was thrown away (air-1).
    problem = _problem(_cold("CW", 20.0, 25.0, 8.0, 800.0))
    _, water = _rates(problem)
    costing = problem._require_prepared_root_zone().config.costing
    run = SimpleNamespace(case=problem, record=_refrigerator(719.0))

    merged = heat_pump_design_view(
        problem, _view(water, 0.0), [(run, _view(water, 169.0))], costing=costing
    )

    _plain, pumped = merged.result.ranked_networks
    (machine,) = pumped.network.heat_pumps
    assert machine.rejected_heat_cost == pytest.approx(8.0 * (631.0 * 8.0 + 8_800.0))
    assert pumped.network.utility_cost == pytest.approx(
        machine.electricity_cost + machine.rejected_heat_cost
    )


def _with_refrigerator(problem, cooling=600.0, rejected=719.0):
    """``problem`` with the streams of a machine that takes ``cooling`` kW at
    -1 degC and rejects ``rejected`` kW to outside air at 15 degC."""
    source = problem.to_problem_json()
    for name, role, t_supply, t_target, heat_flow in (
        ("HP_H1", "condenser", 26.01, 26.0, rejected),
        ("HP_C1", "evaporator", -1.0, -0.99, cooling),
        ("AIR_C1", "ambient_sink", 14.99, 15.0, rejected),
    ):
        mark = {"machine": "HP", "role": role, "duty": "refrigeration"}
        stream = _stream(name, t_supply, t_target, heat_flow)
        stream["dt_cont"] = _q(1.0, "delta_degC")
        source["streams"].append(stream | {"heat_pump": mark})
    return PinchProblem(source)


@pytest.mark.parametrize("limit", [800.0, 830.0])
def test_the_machines_own_case_books_its_heat_to_air_within_the_limits(limit):
    # 325 kW of steam at 40 $/MWh, and 225 + 719 kW to ambient: the limit at
    # 8 $/MWh and the rest at 100. All 719 kW went to the water at 8.
    case = _with_refrigerator(_problem(_cold("CW", 20.0, 25.0, 8.0, limit)))

    own = case.target.direct_heat_integration()

    assert own.utility_cost == pytest.approx(
        13.0 + 0.008 * limit + 0.1 * (944.0 - limit)
    )


def _of_sites(source, sites):
    """The Subzone Aggregate and the Total Site target of a plant that has the
    streams of ``source`` in each process of its ``sites``."""
    zones = [f"{s}/{p}" if p else s for s, own in sites.items() for p in own or ("",)]
    source["streams"] = [
        stream | {"zone": zone} for zone in zones for stream in source["streams"]
    ]
    source["zone_tree"] = {
        "name": "Works",
        "type": "Region" if any(sites.values()) else "Site",
        "children": [
            {
                "name": name,
                "type": "Site" if own else "Process Zone",
                "children": [{"name": p, "type": "Process Zone"} for p in own],
            }
            for name, own in sites.items()
        ],
    }
    problem = PinchProblem(source, project_name="Works")

    total_site = problem.target.indirect_heat_integration()

    aggregate = problem._require_prepared_root_zone().targets[TargetType.SA.value]
    return aggregate, total_site


@pytest.mark.parametrize(
    ("sites", "charged"),
    [
        ({"P": (), "Q": ()}, 111.6),
        ({"S": ("P", "Q"), "L": ()}, 111.6 + 19.0),
        ({"S": ("P",), "L": (), "M": ()}, 19.0 + 111.6),
        ({"S": ("P", "Q"), "T": ("R",)}, 111.6 + 19.0),
    ],
    ids=["a site", "a site and a process", "a site and two processes", "sites"],
)
def test_a_sites_processes_book_their_heat_to_air_under_one_limit(sites, charged):
    # Each process sends 719 kW to air and 225 kW to its own cooling water, of
    # 800 kW. Two that share the limit have 350 kW of room between them, at 8
    # $/MWh, and 1088 kW go beyond it, at 100: 111.6 $/h. One alone has 575:
    # 19.0 $/h. The site charged that for each (recheck of S5, 2026-12-31).
    # A child site has a limit of its own.
    source = _with_refrigerator(
        _problem(_cold("CW", 20.0, 25.0, 8.0, 800.0))
    ).to_problem_json()
    targets = _of_sites(source, sites)

    processes = sum(len(own) or 1 for own in sites.values())
    utilities = processes * (0.040 * 325.0 + 0.008 * 225.0)
    for target in targets:
        assert target.rejected_heat_cost == pytest.approx(charged)
        assert target.utility_cost == pytest.approx(utilities + charged)


@pytest.mark.parametrize(
    ("coolers", "charged"),
    [
        ("BR CW", 130.6),
        ("CW BR LP", 130.6),
        ("CX CW BR", 91.528),
    ],
    ids=["brine first", "steam raised last", "warmer water first"],
)
def test_a_process_beside_a_site_has_the_room_its_own_cooling_leaves(coolers, charged):
    # The site of two processes and the process beside it as above, their
    # coolers listed in other orders. The site's cooling was taken off another
    # cooler, so the process had no room on the water, or off the warm one at 12
    # $/MWh that nobody had bought. That one takes 300 kW of the site's heat to air
    # (2.8 + 3.6 + 78.8 $/h) and 144 of the other's (4.6 + 1.728).
    source = _with_refrigerator(
        _problem(
            _cold("CW", 20.0, 25.0, 8.0, 800.0),
            _cold("CX", 22.0, 30.0, 12.0, 300.0),
            _cold("LP", 139.9, 140.0, -15.0),
        )
    ).to_problem_json()
    given = {utility["name"]: utility for utility in source["utilities"]}
    source["utilities"] = [given[name] for name in ("HU", *coolers.split())]

    targets = _of_sites(source, {"S": ("P", "Q"), "L": ()})

    for target in targets:
        assert target.rejected_heat_cost == pytest.approx(charged)
        assert target.utility_cost == pytest.approx(3 * 14.8 + charged)


def test_a_machines_heat_to_air_counts_in_the_need_that_prices_the_brine():
    # 225 kW of the case's own and 719 kW of the machine's are beyond 830 kW
    # of water: heat the brine took on would leave at 100 $/MWh, at 1.9 kWh a
    # kWh: 90 + 190 $/MWh, as on the machine's target. It was 90 + 15.2.
    case = _with_refrigerator(_problem(_cold("CW", 20.0, 25.0, 8.0, 830.0)))

    utilities = case._require_prepared_root_zone().cold_utilities

    (brine,) = [u for u in utilities if u.name == "BR"]
    assert price_at(brine, 0) == pytest.approx(280.0)


@pytest.mark.usefixtures("_as_listed")
def test_a_rating_pays_for_the_room_the_network_leaves_itself(monkeypatch):
    # The design paid the overflow price for all of the heat, and its rating
    # the water's (air-2).
    problem = _problem(_cold("CW", 20.0, 25.0, 8.0, 800.0))
    _, water = _rates(problem)
    network = HeatExchangerNetwork(
        utility_cost=0.0, total_annual_cost=0.0, heat_pumps=(_refrigerator(719.0),)
    )
    solved = _view(water, 169.0)
    accessor = type(problem.design)
    monkeypatch.setattr(accessor, "_optimise_duties", lambda *_a, **_k: solved)

    rated = problem.design.optimise_duties(network, objective="cost")

    (outcome,) = rated.result.ranked_networks
    (machine,) = outcome.network.heat_pumps
    assert machine.rejected_heat_cost == pytest.approx(8.0 * (631.0 * 8.0 + 8_800.0))
