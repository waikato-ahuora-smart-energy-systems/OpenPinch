"""Several heaters or coolers at a stream's end stand one after another.

The stream meets them in temperature order, the coolest heater first and the
warmest cooler first (user 2026-12-27, row S11.5). C1 takes 300 kW from steam
at 230 degC, 130 to 160 degC, and 400 kW from steam at 260, 160 to 200: with
U = 5/6 kW/m2/K, 300 / U / (30 / ln(100/70)) = 4.280 m2 and
400 / U / (40 / ln(100/60)) = 6.130 m2.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.extraction.service import (
    extract_heat_exchanger_network,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.area import (
    set_utility_lmtd_and_areas,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.end_utilities import (
    modelled_ends,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.values import _value
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.application.problem import PinchProblem

U = 5.0 / 6.0
K = 273.15


def _solved(**changes) -> SimpleNamespace:
    """A solved model of C1's end; the hotter steam is listed first."""
    values = {
        "N_periods": 1,
        "I": 0,
        "J": 1,
        "S": 1,
        "NHU": 2,
        "NCU": 0,
        "tol": 1e-6,
        "z_hu": [[1.0, 1.0]],
        "T_hu_in_period": [[260.0, 230.0]],
        "T_hu_out_period": [[260.0, 230.0]],
        "T_c_by_period": [[[130.0, 40.0]]],
        "T_c_out_period": [[200.0]],
        "U_hu_period": [[[U, U]]],
        "_active_binary_value": float,
    }
    return SimpleNamespace(**values | changes)


def test_heaters_at_a_stream_end_are_sized_one_after_another() -> None:
    model = _solved()

    set_utility_lmtd_and_areas(model, [[[400.0, 300.0]]], [[]])

    hotter = 400.0 / U / (40.0 / math.log(100.0 / 60.0))
    cooler = 300.0 / U / (30.0 / math.log(100.0 / 70.0))
    assert model.area_hu[0] == pytest.approx([hotter, cooler], rel=1e-9)


def _bent() -> tuple[SimpleNamespace, int, int]:
    """A solved model of a C1 that takes 15 kW/K up to 160 degC and 10 kW/K
    beyond, 625 kW of it from the hotter steam and 225 kW from the cooler,
    and the two steams' indices."""
    arrays = problem_to_solver_arrays(
        PinchProblem(
            source={
                "streams": [
                    {
                        "zone": "Plant",
                        "name": "C1",
                        "segments": [
                            {
                                "t_supply": 40.0,
                                "t_target": 160.0,
                                "heat_flow": 1800.0,
                                "htc": 1.0,
                            },
                            {
                                "t_supply": 160.0,
                                "t_target": 200.0,
                                "heat_flow": 400.0,
                                "htc": 1.0,
                            },
                        ],
                    },
                    {
                        "zone": "Plant",
                        "name": "H1",
                        "t_supply": 150.0,
                        "t_target": 60.0,
                        "heat_flow": 900.0,
                        "htc": 1.0,
                    },
                ],
                "utilities": [
                    {
                        "name": name,
                        "type": "Hot",
                        "t_supply": supply,
                        "t_target": supply,
                        "htc": 5.0,
                    }
                    for name, supply in (("HPS", 260.0), ("LPS", 230.0))
                ]
                + [
                    {
                        "name": name,
                        "type": "Cold",
                        "t_supply": supply,
                        "t_target": supply + 10.0,
                        "htc": 5.0,
                    }
                    for name, supply in (("Water", 20.0), ("Air", 35.0))
                ],
            }
        ),
        10.0,
    )
    order = arrays.axis_maps["hot_utilities"]
    high, low = (
        next(u for key, u in order.items() if key.endswith(name))
        for name in ("HPS", "LPS")
    )
    count = len(order)
    supplies = [0.0] * count
    duties = [0.0] * count
    supplies[high], supplies[low] = 260.0 + K, 230.0 + K
    duties[high], duties[low] = 625.0, 225.0
    model = _solved(
        solver_arrays=arrays,
        period_ids=("base",),
        NHU=count,
        z_hu=[[1.0] * count],
        T_hu_in_period=[supplies],
        T_hu_out_period=[supplies],
        T_c_by_period=[[[130.0 + K, 40.0 + K]]],
        T_c_out_period=[[200.0 + K]],
        U_hu_period=[[[U] * count]],
        htc_hu_period=[[5.0] * count],
        Q_h_by_period=[[duties]],
    )
    set_utility_lmtd_and_areas(model, model.Q_h_by_period, [[]])
    return model, high, low


def test_a_bent_stream_passes_from_one_heater_to_the_next_on_its_curve() -> None:
    """225 kW of the cooler steam lift C1 from 130 to 145 degC, not to the
    148.5 of a line."""
    model, high, low = _bent()

    cooler = 225.0 / U / (15.0 / math.log(100.0 / 85.0))
    hotter = 225.0 / U / (15.0 / math.log(115.0 / 100.0)) + 400.0 / U / (
        40.0 / math.log(100.0 / 60.0)
    )
    areas = model.area_hu[0]
    assert (areas[high], areas[low]) == pytest.approx((hotter, cooler), rel=1e-6)


def test_heaters_of_a_stream_at_half_its_duty_meet_at_the_same_point() -> None:
    """At half its flow C1 takes half of each duty and passes from the cooler
    steam to the hotter at 145 degC still. The duties were read on its given
    curve, which put the point at 168.75 (Codex review of #875)."""
    from OpenPinch.analysis.heat_exchanger_networks.models._base.end_utilities import (
        solved_ends,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    model, high, low = _bent()
    model.free_cold = {0: FreeStream(scale=(0.5, 1.0))}
    model.free_scale_c = [{0: SimpleNamespace(value=0.5)}]
    halved = [0.5 * duty for duty in model.Q_h_by_period[0][0]]

    ends = solved_ends(model, "hot", 0, 0, halved)

    assert ends[low] == pytest.approx((130.0 + K, 145.0 + K))
    assert ends[high] == pytest.approx((145.0 + K, 200.0 + K))


def test_a_network_records_where_each_heater_takes_the_stream() -> None:
    model, _high, _low = _bent()

    network = extract_heat_exchanger_network(model, model.solver_arrays, run_id="bent")

    passed = {
        exchanger.source_stream.rsplit(".")[-1]: (
            exchanger.state().sink_inlet_temperature - K,
            exchanger.state().sink_outlet_temperature - K,
            exchanger.state().sink_split_fraction,
        )
        for exchanger in network.exchangers
    }
    assert passed["LPS"] == (pytest.approx(130.0), pytest.approx(145.0), None)
    assert passed["HPS"] == (pytest.approx(145.0), pytest.approx(200.0), None)


def test_a_network_records_where_each_cooler_takes_the_stream() -> None:
    """H1 (10 kW/K) leaves the stages at 100 degC. The air takes 300 kW of
    it, to 70, before the water takes 100, to 60."""
    arrays = _bent()[0].solver_arrays
    drawn = {"Water": (20.0, 100.0), "Air": (35.0, 300.0)}
    supplies, duties = zip(
        *(drawn[key.rsplit(".")[-1]] for key in arrays.axis_maps["cold_utilities"])
    )
    model = _solved(
        solver_arrays=arrays,
        period_ids=("base",),
        I=1,
        J=0,
        NHU=0,
        NCU=2,
        z_cu=[[1.0, 1.0]],
        T_cu_in_period=[[supply + K for supply in supplies]],
        T_cu_out_period=[[supply + 10.0 + K for supply in supplies]],
        T_h_by_period=[[[150.0 + K, 100.0 + K]]],
        T_h_out_period=[[60.0 + K]],
        U_cu_period=[[[U, U]]],
        Q_c_by_period=[[list(duties)]],
    )
    set_utility_lmtd_and_areas(model, [[]], model.Q_c_by_period)

    network = extract_heat_exchanger_network(model, arrays, run_id="cooled")

    passed = {
        exchanger.sink_stream.rsplit(".")[-1]: (
            exchanger.state().source_inlet_temperature - K,
            exchanger.state().source_outlet_temperature - K,
            exchanger.area,
        )
        for exchanger in network.exchangers
    }
    air = 300.0 / U / (20.0 / math.log(55.0 / 35.0))
    water = 100.0 / U / 40.0
    assert passed["Air"] == pytest.approx((100.0, 70.0, air))
    assert passed["Water"] == pytest.approx((70.0, 60.0, water))


def _built(
    streams: list[dict],
    hotter=(260.0, 260.0),
    cooler_limit: float | None = None,
    **options,
) -> StageWiseModel:
    """A stage-wise model of ``streams`` whose area costs 1 $/m2, its steams
    at 260 degC (or a ``hotter`` utility) and 230; it is built, not solved."""
    pytest.importorskip("pyomo.environ")
    utilities = [
        {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "htc": 5.0,
            "dt_cont": 0.0,
            "price": 40.0,
        }
        for name, kind, supply, target in (
            ("HPS", "Hot", *hotter),
            ("LPS", "Hot", 230.0, 230.0),
            ("CW", "Cold", 20.0, 25.0),
            ("Air", "Cold", 35.0, 45.0),
        )
    ]
    if cooler_limit is not None:
        utilities[1] |= {"maximum_heat_flow": cooler_limit, "price": 1.0}
    problem = PinchProblem(
        source={
            "options": {
                "COSTING_HX_UNIT_COST": 0.0,
                "COSTING_HX_AREA_COEFF": 1.0,
                "COSTING_HX_AREA_EXP": 1.0,
                "COSTING_DISCOUNT_RATE": 0.0,
                "COSTING_SERVICE_LIFE": 1.0,
                **options,
            },
            "streams": streams,
            "utilities": utilities,
        }
    )
    return StageWiseModel(
        name="built",
        framework="Stagewise",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=False,
        integers=False,
        tol=1e-3,
    )


def _stream(name: str, supply: float, target: float, heat) -> dict:
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "htc": 1.0,
    }


def test_a_design_pays_for_its_heaters_one_after_another() -> None:
    model = _built(
        [_stream("C1", 40.0, 200.0, 1600.0), _stream("H1", 150.0, 60.0, 900.0)]
    )
    model.T_c_by_period[0][0][0].set_value(130.0 + K)
    for key, u in model.solver_arrays.axis_maps["hot_utilities"].items():
        duty = 400.0 if key.endswith("HPS") else 300.0
        model.Q_h_by_period[0][0][u].set_value(duty)

    hotter = 400.0 / U / (40.0 / math.log(100.0 / 60.0))
    cooler = 300.0 / U / (30.0 / math.log(100.0 / 70.0))
    # Chen's mean is within 0.1 % of the logarithmic one here.
    assert model.hu_area_cost_total() == pytest.approx(hotter + cooler, rel=2e-3)


def test_a_design_pays_for_its_coolers_one_after_another() -> None:
    """H1 (10 kW/K) goes from 100 to 70 degC on air and to 60 on water."""
    model = _built(
        [_stream("C1", 40.0, 200.0, 1600.0), _stream("H1", 150.0, 60.0, 900.0)]
    )
    model.T_h_by_period[0][0][1].set_value(100.0 + K)
    for key, u in model.solver_arrays.axis_maps["cold_utilities"].items():
        duty = 300.0 if key.endswith("Air") else 100.0
        model.Q_c_by_period[0][0][u].set_value(duty)

    air = 300.0 / U / (20.0 / math.log(55.0 / 35.0))
    water = 100.0 / U / (5.0 / math.log(45.0 / 40.0))
    assert model.cu_area_cost_total() == pytest.approx(air + water, rel=2e-3)


def test_a_stream_off_in_a_period_has_no_flow_to_pass_between_heaters() -> None:
    """Off in the second period, C1 has a heat capacity flowrate of zero
    there, by which nothing may be divided."""
    pyo = pytest.importorskip("pyomo.environ")
    model = _built(
        [
            _stream("C1", 40.0, 200.0, {"values": [1600.0, 0.0], "unit": "kW"}),
            _stream("H1", 150.0, 60.0, {"values": [900.0, 900.0], "unit": "kW"}),
        ],
        PROBLEM_PERIOD_IDS=["on", "off"],
        PROBLEM_PERIOD_WEIGHTS=[0.5, 0.5],
    )

    rows = model.m.model.component_data_objects(pyo.Constraint, active=True)
    values = [pyo.value(row.body) for row in rows]
    assert [value for value in values if not math.isfinite(value)] == []


def test_a_hot_oil_after_steam_leaves_no_colder_than_the_steam_left_the_stream():
    """H1 warms C1 to 130 degC and 300 kW of the steam to 160. The oil after
    it cannot leave at 150: beside the steam it could, facing the 130."""
    pyo = pytest.importorskip("pyomo.environ")
    model = _built(
        [_stream("C1", 40.0, 200.0, 1600.0), _stream("H1", 150.0, 60.0, 900.0)],
        hotter=(300.0, 150.0),
    )
    model.T_h_by_period[0][0][1].set_value(60.0 + K)
    model.T_c_by_period[0][0][0].set_value(130.0 + K)
    model.Q_r_by_period[0][0][0][0].set_value(900.0)
    for theta in (model.theta_1_by_period, model.theta_2_by_period):
        theta[0][0][0][0].set_value(20.0)
    for u in range(model.NCU):
        model.Q_c_by_period[0][0][u].set_value(0.0)
    for key, u in model.solver_arrays.axis_maps["hot_utilities"].items():
        duty = 400.0 if key.endswith("HPS") else 300.0
        model.Q_h_by_period[0][0][u].set_value(duty)

    rows = model.m.model.component_data_objects(pyo.Constraint, active=True)
    short = [min(row.lslack(), row.uslack()) for row in rows]
    # 150 degC is 10 K below the 160 at which the steam lets C1 go, and the
    # least approach is 5 K.
    assert [slack for slack in short if slack < -1e-6] == pytest.approx([-15.0])


def _ipopt_available() -> bool:
    try:
        require_solver_binary("ipopt", purpose="heaters in series")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_design_finds_a_bent_stream_between_two_heaters_on_its_curve() -> None:
    """The cooler steam is cheap and may give 225 kW, so the bent C1 is
    at 145 degC between its heaters, not at the 148.5 of a line."""
    model = _built(
        [
            {
                "zone": "Plant",
                "name": "C1",
                "segments": [
                    {
                        "t_supply": 40.0,
                        "t_target": 160.0,
                        "heat_flow": 1800.0,
                        "htc": 1.0,
                    },
                    {
                        "t_supply": 160.0,
                        "t_target": 200.0,
                        "heat_flow": 400.0,
                        "htc": 1.0,
                    },
                ],
            },
            _stream("H1", 150.0, 60.0, 1350.0),
        ],
        cooler_limit=225.0,
    )

    model.optimise(False)

    assert model.mSuccess == 1
    cooler = model.solver_arrays.axis_maps["hot_utilities"]["Hot Utility.LPS"]
    _enters, leaves = modelled_ends(model, "hot", 0, 0, cooler)
    assert _value(leaves) == pytest.approx(145.0 + K, abs=0.05)


@pytest.mark.solver
@pytest.mark.synthesis
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
@pytest.mark.parametrize("cut", [False, True], ids=["one line", "cut in two"])
def test_a_design_with_two_heaters_on_a_stream_runs_at_its_own_areas(cut) -> None:
    """300 kW of cheap steam, then the dearer one, by hand 4.2824 and 6.1332
    m2, whether or not C1's line is cut at 140 degC; the network then rated at
    those areas keeps its duties."""
    pytest.importorskip("highspy")
    line = {"zone": "P", "name": "C1", "dt_cont": 5.0, "htc": 1.0}
    if cut:
        line["segments"] = [
            {"t_supply": 40.0, "t_target": 140.0, "heat_flow": 1000.0, "htc": 1.0},
            {"t_supply": 140.0, "t_target": 200.0, "heat_flow": 600.0, "htc": 1.0},
        ]
    else:
        line |= {"t_supply": 40.0, "t_target": 200.0, "heat_flow": 1600.0}
    steam = {"type": "Hot", "dt_cont": 5.0, "htc": 5.0}
    problem = PinchProblem(
        source={
            "streams": [
                {**_stream("H1", 150.0, 60.0, 900.0), "zone": "P", "dt_cont": 5.0},
                line,
            ],
            "utilities": [
                {
                    **steam,
                    "name": "MP",
                    "t_supply": 230.0,
                    "t_target": 229.9,
                    "price": 30.0,
                    "maximum_heat_flow": 300.0,
                },
                {
                    **steam,
                    "name": "HP",
                    "t_supply": 260.0,
                    "t_target": 259.9,
                    "price": 60.0,
                },
                {
                    "name": "CW",
                    "type": "Cold",
                    "t_supply": 20.0,
                    "t_target": 30.0,
                    "price": 5.0,
                    "dt_cont": 5.0,
                    "htc": 1.0,
                },
            ],
            "options": {"HENS_MAX_PARALLEL": 1},
        }
    )

    designed = problem.design.pinch_design().selected_network
    rated = problem.design.optimise_duties(designed, objective="rating")

    for network in (designed, rated.selected_network):
        heaters = {
            exchanger.source_stream.rsplit(".")[-1]: exchanger
            for exchanger in network.exchangers
            if exchanger.source_stream.startswith("Hot Utility.")
        }
        assert heaters["MP"].state().duty == pytest.approx(300.0, rel=1e-3)
        assert heaters["HP"].state().duty == pytest.approx(400.0, rel=1e-3)
        assert heaters["MP"].area == pytest.approx(4.2824, rel=1e-3)
        assert heaters["HP"].area == pytest.approx(6.1332, rel=1e-3)
