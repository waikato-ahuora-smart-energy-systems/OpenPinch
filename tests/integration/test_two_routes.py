"""One figure, asked for by two routes.

Two calls that must give the same figure are run on the same small case and
compared. The packaged cases have no second steam price, no limit on a
utility, no segmented utility and no emission factor, so a fault in one of the
two routes passed the suite (review of 25 December 2026, row S1.3); the cases
here have them.

A machine is one given design, never the result of a search, so every figure
is the same on every platform. A pair whose two routes still differ is not
here: the row that mends it adds it.
"""

from __future__ import annotations

import random
from collections import Counter
from functools import partial

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.costing import network_costs
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.backend import (
    require_solver_backend,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.orc import search as orc_search
from OpenPinch.analysis.targeting.context import wanted_of_the_mains
from OpenPinch.analysis.utility_placement.service import optimise_utility_placement
from OpenPinch.optimisation.errors import NoOptimisationCandidatesError
from OpenPinch.optimisation.models import OptimisationCandidate, OptimisationResult
from tests.support.search import give_heat_pump_design
from tests.support.site_programme import least_site_bill


def _stream(name, supply, target, heat, *, zone="P", **fields) -> dict:
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "dt_cont": 5.0,
        "htc": 1.0,
    } | fields


def _utility(name, kind, supply, target, price, **fields) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
    } | fields


def _problem(streams, utilities, **options) -> PinchProblem:
    case = {"streams": streams, "utilities": utilities, "options": options}
    return PinchProblem(case, project_name="Works")


_FOUR_STREAMS = [
    _stream("H1", 150.0, 60.0, 1000.0),
    _stream("H2", 80.0, 50.0, 500.0),
    _stream("C1", 40.0, 130.0, 900.0),
    _stream("C2", 100.0, 190.0, 700.0),
]


def _two_steams(dear=70.0, cheap=20.0, **cheap_fields) -> list[dict]:
    return [
        _utility("HPS", "Hot", 250.0, 249.9, dear, emission_factor=0.25),
        _utility(
            "LPS", "Hot", 145.0, 144.9, cheap, emission_factor=0.2, **cheap_fields
        ),
        _utility("CW", "Cold", 20.0, 30.0, 5.0),
    ]


def _network(problem):
    """The pinch design's network at the target's own temperature approaches."""
    design = problem.design.pinch_design(options={"HENS_DT_CONT_MULTIPLIERS": [1.0]})
    return design.selected_network


def _highs_available() -> bool:
    try:
        require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _utility_duties(network) -> Counter:
    """The heat (kW) a network takes from or gives to each utility."""
    duties = Counter()
    for exchanger in network.exchangers:
        for end in (exchanger.source_stream, exchanger.sink_stream):
            if end.startswith(("Hot Utility.", "Cold Utility.")):
                duties[end.split(".")[-1]] += exchanger.period_states[0].duty
    return duties


# Hot oil that cools from 250 to 150 degC, two thirds of its heat in the lower
# 50 K, beside the cheap steam.
_OIL = {
    "name": "Oil",
    "type": "Hot",
    "price": 50.0,
    "emission_factor": 0.3,
    "dt_cont": 5.0,
    "htc": 1.0,
    "segments": [
        {"t_supply": 250.0, "t_target": 200.0, "heat_flow": 300.0},
        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 600.0},
    ],
}


# 555.6 kW of heating, of which the cheap steam can give 166.7 kW, and 455.6 kW
# of cooling at 5 $/MWh. At 100 $/t the two steams cost 95 and 40 $/MWh and the
# oil 80.
@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
@pytest.mark.parametrize(
    ("utilities", "duties", "bill"),
    [
        pytest.param(
            _two_steams(),
            {"HPS": 388.8889, "LPS": 166.6667, "CW": 455.5556},
            45.8889,
            id="two steam prices",
        ),
        pytest.param(
            _two_steams(maximum_heat_flow=100.0),
            {"HPS": 455.5556, "LPS": 100.0, "CW": 455.5556},
            49.5556,
            id="a limit on the cheap steam",
        ),
        pytest.param(
            [_OIL, *_two_steams()[1:]],
            {"Oil": 388.8889, "LPS": 166.6667, "CW": 455.5556},
            40.0556,
            id="oil in two segments",
        ),
        # 30 and 50 $/MWh before carbon, 80 and 60 with it.
        pytest.param(
            [
                _utility("Coal", "Hot", 250.0, 249.9, 30.0, emission_factor=0.5),
                _utility("Gas", "Hot", 240.0, 239.9, 50.0, emission_factor=0.1),
                _two_steams()[2],
            ],
            {"Gas": 555.5556, "CW": 455.5556},
            35.6111,
            id="carbon turns the order of two steams",
        ),
    ],
)
def test_a_target_and_a_pinch_design_buy_the_same_heat(utilities, duties, bill):
    problem = _problem(_FOUR_STREAMS, utilities, COSTING_CARBON_PRICE=100.0)

    target = problem.target.direct_heat_integration(zone="P")
    network = _network(problem)

    hours = problem.master_zone.config.costing.annual_op_time
    targeted = {
        utility.name: float(utility.heat_flow)
        for utility in (*target.hot_utilities, *target.cold_utilities)
        if float(utility.heat_flow) > 0.0
    }
    assert targeted == pytest.approx(duties, abs=1e-3)
    assert _utility_duties(network) == pytest.approx(duties, abs=1e-3)
    assert float(target.utility_cost) == pytest.approx(bill, abs=1e-4)
    assert network.utility_cost / hours == pytest.approx(bill, abs=1e-4)


# A process with its waste heat 40 K below its heating, one whose waste heat
# boils water, and one that is cooled below ambient.
_LIFT = [_stream("H", 60.0, 50.0, 1000.0), _stream("C", 90.0, 95.0, 800.0)]
_BOIL = [_stream("H", 100.0, 99.9, 1500.0), _stream("C", 125.0, 130.0, 1600.0)]
_CHILL = [_stream("H", 12.0, 7.0, 1000.0), _stream("C", 60.0, 90.0, 500.0)]
_LIFT_AND_BOIL = [*_LIFT, _stream("D", 150.0, 155.0, 800.0)]
_STEAM = _utility("Steam", "Hot", 160.0, 159.9, 40.0, emission_factor=0.2)
_DEAR_STEAM = _utility("HPS", "Hot", 200.0, 199.9, 70.0, emission_factor=0.25)
_CHEAP_STEAM = _utility("LPS", "Hot", 110.0, 109.9, 20.0, emission_factor=0.2)
_WATER = _utility("CW", "Cold", 20.0, 25.0, 5.0)
_BRINE = _utility("Brine", "Cold", -5.0, 0.0, 60.0)
_ONE_STAGE = {"condensers": 1, "evaporators": 1}
_AMMONIA = _ONE_STAGE | {"refrigerants": ["Ammonia"]}

# (call, its arguments, streams, utilities, the design's point between the
# bounds of its search, the share of its work lost in motors). The points are
# near what a search finds for each case.
_MACHINES = [
    pytest.param(
        "carnot_heat_pump",
        _ONE_STAGE,
        _LIFT,
        [_STEAM, _WATER],
        (0.12, 0.76, 0.94),
        0.0,
        id="Carnot heat pump",
    ),
    pytest.param(
        "vapour_compression_heat_pump",
        _AMMONIA,
        _LIFT,
        [_STEAM, _WATER],
        (0.14, 0.81, 0.0, 0.9, 0.0),
        0.05,
        id="ammonia heat pump",
    ),
    pytest.param(
        "mvr_heat_pump",
        {},
        _BOIL,
        [_STEAM, _WATER],
        (
            *(0.07692301345990328, 0.10075081639110862, 0.0, 0.9082802422694654),
            *(0.0, 0.0, 0.0, 0.11878680484266459, 0.0, 0.0, 1.0),
            *(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3),
        ),
        0.05,
        id="steam recompression",
    ),
    pytest.param(
        "carnot_refrigeration",
        _ONE_STAGE,
        _CHILL,
        [_STEAM, _WATER, _BRINE],
        (0.7, 0.4, 0.95),
        0.0,
        id="Carnot refrigerator",
    ),
    pytest.param(
        "vapour_compression_refrigeration",
        _AMMONIA,
        _CHILL,
        [_STEAM, _WATER, _BRINE],
        (0.2563, 0.4, 0.6935, 1.0, 0.0),
        0.05,
        id="ammonia refrigerator",
    ),
    # The cheap steam, which the condenser relieves, and the dear one it leaves.
    pytest.param(
        "carnot_heat_pump",
        _ONE_STAGE,
        _LIFT_AND_BOIL,
        [_DEAR_STEAM, _CHEAP_STEAM, _WATER],
        (0.12, 0.76, 0.94),
        0.0,
        id="heat pump beside two steams",
    ),
    pytest.param(
        "carnot_heat_pump",
        {"condensers": 2, "evaporators": 2, "is_cascade_cycle": False},
        _LIFT_AND_BOIL,
        [_DEAR_STEAM, _CHEAP_STEAM, _WATER],
        (0.3, 0.42, 0.5, 0.3, 0.7, 0.7),
        0.0,
        id="parallel heat pumps beside two steams",
    ),
]


@pytest.fixture
def given_design(monkeypatch):
    """Put one given design in the place of every heat pump search."""

    return partial(give_heat_pump_design, monkeypatch)


def _machine_target(call, arguments, streams, utilities):
    # At this carbon price steam costs 60 $/MWh and not its 40, and power 110.
    problem = _problem(
        streams,
        utilities,
        HPR_OBJECTIVE="total_annualised_cost",
        COSTING_HPR_ELE_PRICE=100.0,
        COSTING_ELE_EMISSION_FACTOR=0.1,
        COSTING_CARBON_PRICE=100.0,
    )
    return problem, getattr(problem.target, call)(zone="P", **arguments)


def _as_process_streams(machine) -> list[dict]:
    """The streams a machine's target reports, as streams of the process."""
    streams = []
    for stream in (*machine.hpr_hot_streams, *machine.hpr_cold_streams):
        for part, piece in enumerate(stream.segments or (stream,)):
            streams.append(
                _stream(
                    f"{stream.name}_{part}",
                    float(piece.supply_temperature),
                    float(piece.target_temperature),
                    float(piece.heat_flow),
                    dt_cont=float(stream.delta_t_contribution),
                )
            )
    return streams


@pytest.mark.parametrize(
    ("call", "arguments", "streams", "utilities", "point", "motor_loss"), _MACHINES
)
def test_a_machines_bill_is_the_process_with_its_streams_and_its_power(
    given_design, call, arguments, streams, utilities, point, motor_loss
):
    given_design(point)

    problem, machine = _machine_target(call, arguments, streams, utilities)
    with_streams = _problem(
        [*streams, *_as_process_streams(machine)],
        utilities,
        COSTING_CARBON_PRICE=100.0,
    ).target.direct_heat_integration(zone="P")

    hours = problem.master_zone.config.costing.annual_op_time
    megawatts = float(machine.hpr_work) / 1000.0
    bill = float(with_streams.utility_cost) + megawatts * 110.0
    carbon = float(with_streams.utility_emissions) + megawatts * 0.1 * hours
    # What the search counts, and what the target reports.
    assert float(machine.hpr_operating_cost) / hours == pytest.approx(bill, rel=1e-6)
    assert float(machine.utility_cost) == pytest.approx(bill, rel=1e-6)
    assert float(machine.hpr_emissions) == pytest.approx(carbon, rel=1e-6)
    assert float(machine.utility_emissions) == pytest.approx(carbon, rel=1e-6)
    # The heat and work it takes in leave as heat; what its motors lose (the
    # last field) leaves by no stream. The simulated cycles close to 1e-5 kW.
    process = sum(
        s["heat_flow"] if s["t_supply"] > s["t_target"] else -s["heat_flow"]
        for s in streams
    )
    work = float(machine.hpr_work) * (1.0 - motor_loss)
    assert work > 0.0
    assert process + float(machine.hot_utility_target) + work == pytest.approx(
        float(machine.cold_utility_target), abs=1e-5
    )


def _some_process(seed: int):
    """The streams and utilities of a process, and the point of a machine on it,
    all drawn at random."""
    draw = random.Random(seed)
    streams = [
        _stream("H", draw.randint(60, 80), draw.randint(35, 50), 1200.0),
        _stream("C1", draw.randint(55, 65), draw.randint(110, 125), 900.0),
        _stream("C2", draw.randint(95, 105), draw.randint(106, 130), 400.0),
    ]
    level = draw.randint(105, 120)
    steam = _utility("LPS", "Hot", level, level - 0.1, 20.0)
    point = (draw.uniform(0.0, 0.4), draw.uniform(0.1, 0.5), draw.uniform(0.3, 0.7))
    return streams, [_DEAR_STEAM, steam, _WATER], point


@pytest.mark.parametrize("load", [0.3, 0.6, 1.0])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 8, 15, 16, 17, 20, 23])
def test_a_machine_is_counted_at_its_bill_whatever_part_of_the_load_it_takes(
    given_design, seed, load
):
    # The heat that is not the machine's load was billed as a second demand
    # beside what the machine leaves of its load: up to a third too much here.
    streams, utilities, point = _some_process(seed)
    given_design(point)
    approach, price = 2.0, 60.0
    problem = _problem(
        streams,
        utilities,
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_DT_CONT=approach,
        COSTING_HPR_ELE_PRICE=price,
    )

    machine = problem.target.carnot_heat_pump(
        zone="P", condensers=1, evaporators=1, load_fraction=load
    )
    laid = [each | {"dt_cont": approach} for each in _as_process_streams(machine)]
    plain = _problem([*streams, *laid], utilities).target.direct_heat_integration(
        zone="P"
    )

    hours = problem.master_zone.config.costing.annual_op_time
    bill = float(plain.utility_cost) + float(machine.hpr_work) * price / 1000.0
    assert float(machine.hpr_operating_cost) / hours == pytest.approx(bill, rel=1e-6)
    assert float(machine.utility_cost) == pytest.approx(bill, rel=1e-6)
    assert float(machine.hot_utility_target) == pytest.approx(
        float(plain.hot_utility_target), abs=1e-5
    )


def _some_site(seed: int):
    """The streams and mains of a site, the point of a machine on them and the
    multiplier of its approaches, all drawn at random. The low steam runs over
    0.1 or 5 K."""
    draw = random.Random(seed)
    streams = [
        _stream("H", draw.choice([85, 95]), draw.choice([75, 80]), 1800.0),
        _stream("C1", draw.choice([70, 80]), draw.choice([90, 100]), 1200.0, zone="Q"),
        _stream("C2", draw.choice([110, 125]), 140.0, 400.0, zone="Q"),
    ]
    band = draw.choice([0.1, 5.0])
    utilities = [
        _utility("HPS", "Both", 180.0, 179.9, 60.0),
        _utility("LPS", "Both", 120.0, 120.0 - band, 30.0),
        _utility("HW", "Both", 65.0, 64.9, 1.0),
        _utility("CW", "Both", 20.0, 20.1, 5.0),
    ]
    point = (draw.uniform(0.05, 0.45), draw.uniform(0.5, 0.75), 1.0)
    return streams, utilities, point, draw.choice([0.5, 1.0, 2.0])


@pytest.mark.parametrize(
    ("seed", "load"),
    [(1, 1.0), (4, 0.3), (15, 0.6), (16, 1.0), (17, 0.6), (36, 1.0)]
    + [(44, 0.3), (50, 0.6), (75, 0.6), (86, 0.6)],
)
def test_a_site_buys_what_it_needs_less_what_its_machine_delivers(
    given_design, seed, load
):
    # A level that kept half of each approach, as its multiplier says, was laid
    # as if it kept the whole: 600 kW of steam was left unserved beside it.
    streams, utilities, point, multiplier = _some_site(seed)
    given_design(point)
    problem = _problem(
        streams,
        utilities,
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=25.0,
    )
    problem.set_dt_cont_multiplier(multiplier)
    needed = float(problem.target.total_site_heat_integration().hot_utility_target)

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_fraction=load, condensers=1, evaporators=1
    )

    delivered = sum(float(stream.heat_flow) for stream in machine.hpr_hot_streams)
    assert float(machine.hot_utility_target) == pytest.approx(
        needed - delivered, abs=1e-3
    )
    hours = problem.master_zone.config.costing.annual_op_time
    counted = float(machine.hpr_operating_cost) / hours
    assert counted == pytest.approx(float(machine.utility_cost), rel=1e-5)


def _duties(target) -> dict[str, float]:
    """The heat (kW) that a target buys (in) and sends out, by utility."""
    return {
        f"{utility.name} {way}": float(utility.heat_flow)
        for way, side in (
            ("in", target.hot_utilities),
            ("out", target.cold_utilities),
        )
        for utility in side
    }


def test_a_machine_on_a_limited_main_spares_the_dear_one(given_design):
    # The dryer can take all of its 1,000 kW at the low steam's level, of which
    # 300 may be bought. A machine had only those 300 to serve there, and what it
    # gave was credited against them: all 700 kW of the dear one were bought.
    given_design((0.05, 0.5, 0.5))
    problem = _problem(
        [
            _stream("Waste heat", 95.0, 75.0, 2000.0),
            _stream("Dryer", 85.0, 95.0, 1000.0, zone="Q"),
        ],
        [
            _utility("HPS", "Both", 200.0, 199.9, 60.0),
            _utility("LPS", "Both", 125.0, 124.9, 20.0, maximum_heat_flow=300.0),
            _utility("HW", "Both", 70.0, 69.9, 0.5),
            _utility("CW", "Cold", 15.0, 25.0, 5.0),
        ],
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=30.0,
    )

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, condensers=1, evaporators=1
    )

    bought = _duties(machine)
    assert (bought["HPS in"], bought["LPS in"]) == pytest.approx((200.0, 300.0))
    laid = problem.with_heat_pump_streams(machine)
    assert bought == pytest.approx(
        _duties(laid.target.total_site_heat_integration()), abs=1e-3
    )
    hours = problem.master_zone.config.costing.annual_op_time
    counted = float(machine.hpr_operating_cost) / hours
    assert counted == pytest.approx(float(machine.utility_cost), rel=1e-5)


def test_a_shared_machine_on_a_limited_main_spares_the_dear_one(given_design):
    # The day is the site above. At night the dryer takes 600 kW, of which the
    # same condenser serves 500 and the low steam the rest.
    given_design((0.05, 0.5, 0.5))
    problem = _problem(
        [
            _stream("Waste heat", 95.0, 75.0, 2000.0),
            _stream("Dryer", 85.0, 95.0, 1000.0, zone="Q")
            | {"heat_flow": {"values": [1000.0, 600.0], "unit": "kW"}},
        ],
        [
            _utility("HPS", "Both", 200.0, 199.9, 60.0),
            _utility("LPS", "Both", 125.0, 124.9, 20.0, maximum_heat_flow=300.0),
            _utility("HW", "Both", 70.0, 69.9, 0.5),
            _utility("CW", "Cold", 15.0, 25.0, 5.0),
        ],
        PROBLEM_PERIOD_IDS=["day", "night"],
        HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True,
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=30.0,
    )

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, condensers=1, evaporators=1
    )

    # The target reports the day.
    (condenser,) = machine.hpr_hot_streams
    bought = {u.name: float(u.heat_flow[0]) for u in machine.hot_utilities}
    assert float(condenser.heat_flow[0]) == pytest.approx(500.0)
    assert (bought["HPS"], bought["LPS"]) == pytest.approx((200.0, 300.0))


@pytest.mark.parametrize(
    "periods",
    [
        {},
        {
            "PROBLEM_PERIOD_IDS": ["day", "night"],
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
        },
    ],
    ids=["one period", "shared"],
)
@pytest.mark.parametrize(
    ("load", "mains", "bill"),
    [
        (
            _stream("Washer", 60.0, 80.0, 1000.0, zone="Q"),
            [
                _utility("HPS", "Both", 200.0, 199.9, 60.0),
                _utility("Oil", "Both", 160.0, 90.0, 30.0),
                _utility("LPW", "Both", 110.0, 109.9, 20.0, maximum_heat_flow=300.0),
                _utility("HW", "Both", 60.0, 59.9, 0.5),
            ],
            37.0,
        ),
        (
            _stream("Dryer", 85.0, 95.0, 1000.0, zone="Q"),
            [
                _utility("LPS", "Both", 125.0, 124.9, 30.0),
                _utility("District heat", "Cold", 40.0, 75.0, -3.0),
                _utility("HW", "Cold", 59.9, 60.0, -8.0, maximum_heat_flow=300.0),
            ],
            22.5,
        ),
    ],
    ids=["hot oil", "district heat"],
)
def test_a_machine_of_no_size_gives_the_settled_bill_back(
    given_design, load, mains, bill, periods
):
    # A main limited to 300 kW lies inside the range of one that slopes. What is
    # wanted beyond the limit was laid at the limited main's level, where the
    # sloping one could not serve it: 1 kW of heat moved 37.00 $/h to 57.95.
    given_design((0.05, 0.5, 1.0))
    problem = _problem(
        [_stream("Waste heat", 95.0, 75.0, 2000.0), load],
        [*mains, _utility("CW", "Cold", 15.0, 25.0, 5.0)],
        HPR_OBJECTIVE="operating_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=30.0,
        **periods,
    )
    settled = problem.target.total_site_heat_integration()
    assert float(settled.utility_cost) == pytest.approx(bill)

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_duty=1.0, condensers=1, evaporators=1
    )

    (condenser,) = machine.hpr_hot_streams
    assert float(condenser.heat_flow[0]) == pytest.approx(1.0)
    assert float(machine.utility_cost) == pytest.approx(bill, abs=0.05)


def test_limits_that_settle_a_site_otherwise_leave_a_machine_what_is_bought(
    given_design,
):
    # With no limit on its oil the site would recover 8 kW less from the vapour.
    # A machine of 1 kW, laid against that, bought them from the steam: 45.88
    # $/h, and not the 45.61 of the site without it.
    given_design((0.05, 0.5, 1.0))
    problem = _problem(
        [
            _stream("Waste heat", 95.0, 75.0, 2400.0),
            _stream("Kiln", 60.0, 115.0, 1300.0, zone="R"),
            _stream("Vapour", 140.0, 100.0, 100.0),
        ],
        [
            _utility("MPS", "Both", 165.0, 164.9, 45.0),
            _utility("LPS", "Both", 120.0, 119.9, 30.0),
            _utility("Oil", "Both", 100.0, 80.0, 20.0, maximum_heat_flow=300.0),
            _utility("CW", "Cold", 15.0, 25.0, 5.0),
        ],
        HPR_OBJECTIVE="operating_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=30.0,
    )
    settled = problem.target.total_site_heat_integration()

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_duty=1.0, condensers=1, evaporators=1
    )

    before, after = _duties(settled), _duties(machine)
    assert after == pytest.approx(before, abs=1.0 + 1e-3)


def test_a_main_of_many_decimals_serves_what_a_part_load_leaves(given_design):
    # A placed level's ends carry more decimals than the problem table keeps. The
    # table's row lay a hair above the main, and the dear steam served 0.046 kW.
    top = 121.90371754422922
    given_design((0.05, 0.5, 0.5))
    problem = _problem(
        [
            _stream("Waste heat", 95.0, 75.0, 2000.0),
            _stream("Dryer", 85.0, 95.0, 1000.0, zone="Q"),
        ],
        [
            _utility("HPS", "Both", 200.0, 199.9, 60.0),
            _utility("LPS", "Both", top, top - 0.01, 30.0),
            _utility("HW", "Both", 70.0, 69.9, 0.5),
            _utility("CW", "Cold", 15.0, 25.0, 5.0),
        ],
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=30.0,
    )

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_fraction=0.75, condensers=1, evaporators=1
    )

    bought = _duties(machine)
    assert bought["HPS in"] == pytest.approx(0.0, abs=1e-3)
    assert bought["LPS in"] == pytest.approx(625.0, abs=1e-3)


def test_a_site_wants_of_its_mains_what_it_buys_without_their_limits():
    # A programme settles this site, for its oil slopes. A machine is laid
    # against what the processes can use of the oil, not the 300 kW of it bought.
    def site(limits: dict):
        return _problem(
            [
                _stream("Waste heat", 95.0, 75.0, 2000.0),
                _stream("Dryer", 85.0, 95.0, 600.0, zone="Q"),
                _stream("Oven", 100.0, 150.0, 800.0, zone="R"),
            ],
            [
                _utility("HPS", "Both", 200.0, 199.9, 60.0),
                _utility("Oil", "Both", 165.0, 95.0, 20.0, **limits),
                _utility("LPS", "Both", 125.0, 124.9, 40.0),
                _utility("HW", "Both", 70.0, 69.9, 0.5),
                _utility("CW", "Both", 20.0, 19.9, 5.0),
            ],
        ).target.total_site_heat_integration()

    limited, free = site({"maximum_heat_flow": 300.0}), site({})

    assert _duties(limited)["Oil in"] == pytest.approx(300.0)
    for wanted, bought in zip(
        wanted_of_the_mains(limited),
        (free.hot_utilities, free.cold_utilities),
        strict=True,
    ):
        assert [float(utility.heat_flow) for utility in wanted] == pytest.approx(
            [float(utility.heat_flow) for utility in bought], abs=1e-3
        )


def test_heat_a_main_takes_from_a_shared_machine_is_not_rejected_too(given_design):
    # The search booked 0.006 kW of its condensers' 960 as rejected, which the
    # low steam takes for the heating that is not the machine's load.
    streams, utilities, point, multiplier = _some_site(15)
    for stream in streams:
        heat = stream["heat_flow"]
        stream["heat_flow"] = {"values": [heat, 0.8 * heat], "unit": "kW"}
    given_design(point)
    problem = _problem(
        streams,
        utilities,
        PROBLEM_PERIOD_IDS=["day", "night"],
        HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True,
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_DT_CONT=2.0,
        COSTING_HPR_ELE_PRICE=25.0,
    )
    problem.set_dt_cont_multiplier(multiplier)
    needed = float(problem.target.total_site_heat_integration().hot_utility_target)

    machine = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_fraction=0.6, condensers=1, evaporators=1
    )

    (condenser,) = machine.hpr_hot_streams
    assert float(machine.hot_utility_target) == pytest.approx(
        needed - float(condenser.heat_flow[0]), abs=1e-3
    )


@pytest.mark.parametrize(
    ("site", "point", "electricity"),
    [
        pytest.param(False, (0.3, 0.2, 0.9), 30.0, id="process"),
        pytest.param(True, (0.4, 0.2, 0.2), 10.0, id="site"),
    ],
)
def test_a_shared_machine_is_chosen_on_the_bill_of_each_period(
    given_design, site, point, electricity
):
    # The condenser heats the colder of two loads, or on a site its main, in
    # place of steam at 20 $/MWh; the hotter one keeps the steam at 70. The
    # second period has 60 % of the first one's duties.
    given_design(point)
    loads = (("H", 60.0, 50.0, 1200.0), ("C", 70.0, 75.0, 800.0))
    streams = [
        _stream(name, supply, target, {"values": [heat, 0.6 * heat], "unit": "kW"})
        for name, supply, target, heat in (*loads, ("D", 150.0, 155.0, 800.0))
    ]
    steams = [
        _utility("HPS", "Hot", 200.0, 199.9, 70.0),
        _utility("LPS", "Hot", 100.0, 99.9, 20.0),
    ]
    problem = _problem(
        streams,
        [*steams, _WATER],
        HPR_OBJECTIVE="total_annualised_cost",
        HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True,
        COSTING_HPR_ELE_PRICE=electricity,
        PROBLEM_PERIOD_IDS=["full", "part"],
    )

    hours = problem.master_zone.config.costing.annual_op_time
    for period in ("full", "part"):
        machine = problem.target.carnot_heat_pump(
            period_id=period, is_utility_heat_pump=site, **_ONE_STAGE
        )
        assert float(machine.hpr_operating_cost) / hours == pytest.approx(
            float(machine.utility_cost), rel=1e-6
        )


@pytest.mark.parametrize("returns", [25.0, 30.0, 40.0])
def test_a_refrigerators_bill_is_the_one_it_was_chosen_on(given_design, returns):
    # Water that returns warmer than the condenser left the heat to the brine,
    # 60 $/MWh for 5, where the search had counted water (row S2.4).
    given_design((0.7, 0.4, 0.95))
    water = _utility("CW", "Cold", 20.0, returns, 5.0)

    problem, machine = _machine_target(
        "carnot_refrigeration", _ONE_STAGE, _CHILL, [_STEAM, water, _BRINE]
    )

    hours = problem.master_zone.config.costing.annual_op_time
    assert float(machine.utility_cost) == pytest.approx(
        float(machine.hpr_operating_cost) / hours, rel=1e-6
    )


def test_a_refrigerator_on_limited_water_is_chosen_on_its_bill(given_design):
    # Water takes 600 of the 1,306 kW and the machine is chosen on that. The
    # search had counted all the rest at the default cooler's price.
    given_design((0.7, 0.4, 0.95))
    water = _WATER | {"maximum_heat_flow": 600.0}

    problem, machine = _machine_target(
        "carnot_refrigeration", _ONE_STAGE, _CHILL, [_STEAM, water, _BRINE]
    )

    hours = problem.master_zone.config.costing.annual_op_time
    assert float(machine.hpr_operating_cost) / hours == pytest.approx(
        float(machine.utility_cost), rel=1e-6
    )


def test_steam_at_its_power_costs_what_a_cogeneration_target_leaves_of_it():
    # Row S2.5. One level, and so much of it that the no-load loss of the
    # turbine, which the price leaves out, does not show.
    problem = _problem(
        [_stream("C", 20.0, 150.0, 1e9)],
        [_utility("Steam", "Hot", 180.0, 179.9, 40.0), _WATER],
        POWER_TURBINE_WORK_ENABLED=True,
    )

    base = problem.target.direct_heat_integration()
    turbine = problem.target.cogeneration(base_target=base)

    hours = problem.master_zone.config.costing.annual_op_time
    earned = float(turbine.power_value_change.to("$/y").value) / hours
    assert float(base.utility_cost) < 0.8 * float(turbine.utility_cost)
    assert float(base.utility_cost) == pytest.approx(
        float(turbine.utility_cost) - earned, rel=1e-6
    )


def test_every_other_targets_heat_in_leaves_as_heat_or_power(monkeypatch):
    def no_search(*_args, **_kwargs):
        raise NoOptimisationCandidatesError("the ORC keeps its starting designs")

    monkeypatch.setattr(orc_search, "run_multistart_minimisation", no_search)
    site = [
        _stream("H1", 180.0, 80.0, 1000.0),
        _stream("C1", 40.0, 60.0, 100.0),
        _stream("C2", 60.0, 130.0, 700.0, zone="Q"),
        _stream("H2", 90.0, 50.0, 300.0, zone="Q"),
    ]
    utilities = [
        _utility("HPS", "Hot", 250.0, 249.0, 40.0),
        _utility("LPS", "Both", 140.0, 139.0, 20.0),
        _utility("CW", "Cold", 20.0, 30.0, 5.0),
    ]
    target = _problem(site, utilities, ORC_T_COND=40.0).target

    for heat_from_streams, result in (
        (900.0, target.direct_heat_integration(zone="P")),
        (500.0, target.total_site_heat_integration()),
        (900.0, target.carnot_orc(zone="P")),
        (900.0, target.organic_rankine_cycle(zone="P")),
    ):
        power = float(getattr(result, "orc_net_power", 0.0))
        assert heat_from_streams + float(result.hot_utility_target) == pytest.approx(
            float(result.cold_utility_target) + power, abs=1e-6
        )


def _three_processes(seed: int) -> dict:
    """Three processes of four random streams, joined by three steam mains."""
    rng = np.random.default_rng(seed)
    streams = []
    for index in range(12):
        cold, hot = sorted(rng.choice(np.arange(45, 215, 5), 2, replace=False))
        heating = bool(rng.integers(0, 2))
        ends = (cold, hot) if heating else (hot, cold)
        heat = float(rng.integers(1, 30)) * float(hot - cold)
        streams.append(
            _stream(f"S{index}", *map(float, ends), heat, zone=f"P{index % 3}")
        )
    return {
        "streams": streams,
        "utilities": [
            _utility("HPS", "Hot", 250.0, 249.0, 45.0, emission_factor=0.25),
            _utility("MPS", "Both", 190.0, 189.0, 36.0, emission_factor=0.2),
            _utility("LPS", "Both", 130.0, 129.0, 28.0, emission_factor=0.18),
            _utility("HW", "Both", 80.0, 60.0, 16.0, emission_factor=0.1),
            _utility("CW", "Cold", 20.0, 28.0, 3.0),
        ],
    }


# On these sites no process gains by raising steam above its own pinch, which
# a Total Site target leaves out, so both routes reach the same bill.
_SEEDS = [0, 2, 3, 8, 10, 13, 19, 22]


@pytest.mark.parametrize("carbon_price", [0.0, 100.0])
@pytest.mark.parametrize("seed", _SEEDS)
def test_a_sites_bill_is_the_least_a_linear_programme_finds(seed, carbon_price):
    case = _three_processes(seed)

    problem = _problem(**case, COSTING_CARBON_PRICE=carbon_price)
    target = problem.target.total_site_heat_integration()

    least = least_site_bill(case, carbon_price=carbon_price)
    assert float(target.utility_cost) == pytest.approx(least, rel=1e-6)


@pytest.mark.parametrize("seed", _SEEDS)
def test_a_site_short_of_a_steam_buys_the_least_a_linear_programme_finds(seed):
    case = _three_processes(seed)
    free = _problem(**case).target.total_site_heat_integration()
    (bought,) = (float(u.heat_flow) for u in free.hot_utilities if u.name == "MPS")
    case["utilities"][1]["maximum_heat_flow"] = 0.5 * bought

    limited = _problem(**case).target.total_site_heat_integration()

    assert float(limited.utility_cost) > float(free.utility_cost)
    assert float(limited.utility_cost) == pytest.approx(least_site_bill(case), rel=1e-6)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"HPS": {"price": 20.0}}, id="a cheaper hotter main"),
        pytest.param(
            {"HPS": {"price": 24.0}, "MPS": {"price": 45.0}, "LPS": {"price": 17.0}},
            id="prices in no order",
        ),
        pytest.param(
            {"LPS": {"maximum_heat_flow": 300.0}, "MPS": {"price": 50.0}},
            id="a limit below a dear main",
        ),
        pytest.param({"Town": {"price": -10.0}}, id="an outlet that pays"),
        pytest.param(
            {
                "HPS": {"price": 60.0},
                "MPS": {
                    "type": "Hot",
                    "t_supply": 240.0,
                    "t_target": 120.0,
                    "price": 25.0,
                },
                "HW": {
                    "type": "Hot",
                    "t_supply": 120.0,
                    "t_target": 70.0,
                    "price": 20.0,
                },
            },
            id="hot oil and hot water",
        ),
    ],
)
def test_a_site_is_settled_at_the_least_its_processes_leave(changes, seed):
    # Each process recovers what heat it can on its own first, so every seed
    # is compared. At these prices the site paid up to 32.59 $/h more: a
    # colder main was bought where a hotter one was cheaper (row S2.1).
    case = _three_processes(seed)
    case["utilities"].append(_utility("Town", "Cold", 60.0, 70.0, 3.0))
    for utility in case["utilities"]:
        utility.update(changes.get(utility["name"], {}))

    target = _problem(**case).target.total_site_heat_integration()

    least = least_site_bill(case, own_recovery=True)
    assert float(target.utility_cost) == pytest.approx(least, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("seed", [2, 6, 9])
def test_a_process_buys_sloping_utilities_at_the_least_cost(seed):
    # Filling the cheapest first cost up to 22.50 $/h more on these (S2.3).
    case = _three_processes(seed)
    case["streams"] = [stream | {"zone": "P0"} for stream in case["streams"][:5]]
    by_name = {utility["name"]: utility for utility in case["utilities"]}
    by_name["HPS"].update(price=60.0)
    by_name["MPS"].update(type="Hot", t_supply=240.0, t_target=120.0, price=25.0)
    by_name["HW"].update(type="Hot", t_supply=120.0, t_target=70.0, price=20.0)

    target = _problem(**case).target.direct_heat_integration()

    least = least_site_bill(case, own_recovery=True)
    assert float(target.utility_cost) == pytest.approx(least, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("seed", [1, 4, 17])
def test_a_sites_bill_lies_between_the_least_and_its_processes_own(seed):
    # Here the least bill needs a process to raise steam above its own pinch.
    case = _three_processes(seed)
    problem = _problem(**case)

    site = float(problem.target.total_site_heat_integration().utility_cost)

    own = sum(
        float(problem.target.direct_heat_integration(zone=zone).utility_cost)
        for zone in ("P0", "P1", "P2")
    )
    assert least_site_bill(case) <= site + 1e-6
    assert site < own


@pytest.mark.parametrize("seed", [1, 4, 6])
def test_a_region_costs_no_more_than_its_sites(seed):
    # Each site has its own 300 kW of LPS. The region held that limit once on
    # both sites together and cost up to 5.70 $/h more than they do (S2.2).
    case = _three_processes(seed)
    by_name = {utility["name"]: utility for utility in case["utilities"]}
    by_name["LPS"].update(price=17.0, maximum_heat_flow=300.0)
    site_of = {"P0": "S1", "P1": "S2", "P2": "S2"}
    for stream in case["streams"]:
        stream["zone"] = f"{site_of[stream['zone']]}/{stream['zone']}"
    case["zone_tree"] = {
        "name": "Works",
        "type": "Region",
        "children": [
            {
                "name": site,
                "type": "Site",
                "children": [
                    {"name": process, "type": "Process Zone"} for process in processes
                ],
            }
            for site, processes in (("S1", ["P0"]), ("S2", ["P1", "P2"]))
        ],
    }
    problem = PinchProblem(case, project_name="Works")
    problem.target.all_heat_integration()

    region = problem.master_zone.targets
    sites = sum(
        float(site.targets["Indirect"].utility_cost)
        for site in problem.master_zone.subzones.values()
    )
    assert float(region["Subzone Aggregate"].utility_cost) == pytest.approx(sites)
    assert float(region["Indirect"].utility_cost) <= sites + 1e-6


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_networks_bill_is_its_kilowatts_at_the_prices_it_is_read_at():
    carbon = {"COSTING_CARBON_PRICE": 100.0}
    designed = _problem(_FOUR_STREAMS, _two_steams(), **carbon)
    dearer = _problem(_FOUR_STREAMS, _two_steams(dear=90.0, cheap=35.0), **carbon)
    network = _network(designed)
    duties = _utility_duties(network)

    for problem, prices in (
        (designed, {"HPS": 95.0, "LPS": 40.0, "CW": 5.0}),
        (dearer, {"HPS": 115.0, "LPS": 55.0, "CW": 5.0}),
    ):
        costing = problem.master_zone.config.costing
        costs = network_costs(network, problem_to_solver_arrays(problem, 10.0), costing)

        bill = sum(duties[name] * price for name, price in prices.items()) / 1000.0
        assert costs.utility_cost / costing.annual_op_time == pytest.approx(
            bill, rel=1e-6
        )
    assert bill == pytest.approx(56.1667, abs=1e-4)


def _destroyed(target) -> float:
    return float(target.exergy_released) * (1.0 - float(target.ETE))


def test_exergy_and_utility_placement_destroy_the_same_exergy(monkeypatch):
    # Placement keeps to its own starting levels: no search.
    def first_start(problem, *, method, **_kwargs):
        start = OptimisationCandidate(0.0, problem.initial_points[0])
        return OptimisationResult(method, (start,))

    monkeypatch.setitem(
        optimise_utility_placement.__kwdefaults__, "runner", first_start
    )
    problem = _problem(
        [_FOUR_STREAMS[0], _FOUR_STREAMS[3]],
        [
            _utility("HPS", "Hot", 250.0, 249.0, 40.0),
            _utility("CW", "Cold", 20.0, 30.0, 5.0),
        ],
    )

    # By hand: the ambient 288.15 K times the entropy made by 388.9 kW of steam,
    # 688.9 kW of cooling and the two streams, q x ln(T2 / T1) / (T2 - T1).
    given = _destroyed(problem.target.exergy(zone="P"))
    assert given == pytest.approx(170.0646, abs=1e-4)

    placed = problem.target.utility_placement(isothermal=2, zone="P")

    (period,) = placed.utility_placement_result.best.period_results
    assert _destroyed(placed.target.exergy(zone="P")) == pytest.approx(
        period.thermodynamic.exergy_destruction.value, rel=1e-6
    )


def test_exergy_and_placement_destroy_the_same_exergy_on_a_site(monkeypatch):
    # The site's figure left out what its processes destroy inside themselves.
    def first_start(problem, *, method, **_kwargs):
        start = OptimisationCandidate(0.0, problem.initial_points[0])
        return OptimisationResult(method, (start,))

    monkeypatch.setitem(
        optimise_utility_placement.__kwdefaults__, "runner", first_start
    )
    problem = _problem(
        [
            {**stream, "zone": zone}
            for stream, zone in zip(_FOUR_STREAMS, ("P1", "P2", "P2", "P1"))
        ],
        [
            _utility("HPS", "Hot", 250.0, 249.0, 40.0),
            _utility("CW", "Cold", 20.0, 30.0, 5.0),
        ],
    )

    placed = problem.target.utility_placement(isothermal=2)

    (period,) = placed.utility_placement_result.best.period_results
    site = placed.target.exergy()
    assert site.type == "Indirect"
    assert 0.0 < site.ETE < 1.0
    assert _destroyed(site) == pytest.approx(
        period.thermodynamic.exergy_destruction.value, rel=1e-6
    )
