"""Free streams in the stage-wise model.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.3)
lets a heat pump's stream move inside a box: its temperatures shift and its
duty scales by model variables. The model's bounds, big-M values and
feasibility flags are taken over the box, so a box of zero width is the
model of today.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
    FreeStream,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from tests.analysis.heat_exchanger_networks.test_heat_pump_case_pinch_split import (
    _half_load_case,
)

D_TMIN = 7.5
CONDENSER = "Plant.HP_H1"


def _moved_case(shift: float = 0.0, scale: float = 1.0) -> dict:
    """The half-load case with its condenser moved by ``shift`` K and its
    duty times ``scale``."""
    source = _half_load_case()
    (condenser,) = [s for s in source["streams"] if s["name"] == "HP_H1"]
    for end in ("t_supply", "t_target"):
        condenser[end]["value"] += shift
    condenser["heat_flow"]["value"] *= scale
    return source


def _model(
    free_streams=None, source=None, stages=2, staged_utilities=False
) -> StageWiseModel:
    return StageWiseModel(
        name="free",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(
            PinchProblem(source=source or _half_load_case(), project_name="half"),
            D_TMIN,
        ),
        stages=stages,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        staged_utilities=staged_utilities,
        **({} if free_streams is None else {"free_streams": free_streams}),
    )


def _nl(model: StageWiseModel, path) -> bytes:
    model.m.model.write(str(path), format="nl")
    return path.read_bytes()


def test_a_box_of_zero_width_builds_the_model_of_today(tmp_path):
    today = _nl(_model(), tmp_path / "today.nl")

    boxed = _nl(_model({CONDENSER: FreeStream()}), tmp_path / "boxed.nl")

    assert boxed == today


def test_duty_bounds_big_m_and_feasibility_flags_hold_over_the_box():
    # Each is the larger of today's values with the condenser at either
    # corner of its box: 5 K colder at half its duty, or 5 K hotter at one
    # and a half times it.
    corners = [
        _model(source=_moved_case(-5.0, 0.5)),
        _model(source=_moved_case(5.0, 1.5)),
    ]

    boxed = _model({CONDENSER: FreeStream(shift=5.0, scale=(0.5, 1.5))})

    largest = np.maximum(*(np.asarray(m.Q_max_period) for m in corners))
    assert np.asarray(boxed.Q_max_period) == pytest.approx(largest)
    largest = np.maximum(*(np.asarray(m.M_ij_period) for m in corners))
    assert np.asarray(boxed.M_ij_period) == pytest.approx(largest)
    assert (
        boxed.z_feasible
        == np.maximum(*(np.asarray(m.z_feasible) for m in corners)).tolist()
    )


def _upper_bounds(grid) -> list:
    return [
        theta.ub
        for by_hot in grid
        for by_cold in by_hot
        for by_stage in by_cold
        for theta in by_stage
        if hasattr(theta, "ub")
    ]


def test_each_matchs_approach_ranges_over_the_box():
    corners = [
        _model(source=_moved_case(-5.0, 0.5)),
        _model(source=_moved_case(5.0, 1.5)),
    ]

    boxed = _model({CONDENSER: FreeStream(shift=5.0, scale=(0.5, 1.5))})

    for grid in ("theta_1_by_period", "theta_2_by_period"):
        largest = np.maximum(
            *(np.asarray(_upper_bounds(getattr(m, grid))) for m in corners)
        )
        assert _upper_bounds(getattr(boxed, grid)) == pytest.approx(largest)


def _degc(value: float) -> dict:
    return {"value": value, "unit": "degC"}


def _one_condenser_case() -> dict:
    # A condenser at 150 degC heats one cold stream from 100 degC. It has
    # duty to spare for the stream at any point of a 10 K box, so moving it
    # only changes the match's driving force.
    contribution = {"value": 5.0, "unit": "delta_degC"}
    return {
        "streams": [
            {
                "zone": "Plant",
                "name": "C",
                "t_supply": _degc(100.0),
                "t_target": _degc(180.0),
                "heat_flow": {"value": 1000.0, "unit": "kW"},
                "dt_cont": contribution,
            },
            {
                "zone": "Plant",
                "name": "HP_H1",
                "t_supply": _degc(150.01),
                "t_target": _degc(150.0),
                "heat_flow": {"value": 300.0, "unit": "kW"},
                "dt_cont": contribution,
                "heat_pump": {"machine": "HP", "role": "condenser"},
            },
        ],
        "utilities": [
            {
                "name": "HU",
                "type": "Hot",
                "t_supply": _degc(250.0),
                "t_target": _degc(249.0),
                "dt_cont": contribution,
                "price": {"value": 50.0, "unit": "$/MWh"},
                "heat_flow": None,
            },
            {
                "name": "CU",
                "type": "Cold",
                "t_supply": _degc(20.0),
                "t_target": _degc(25.0),
                "dt_cont": contribution,
                "price": {"value": 5.0, "unit": "$/MWh"},
                "heat_flow": None,
            },
        ],
        "options": {"THERMAL_DT_CONT": 5.0},
    }


def test_a_stream_a_utility_may_meet_is_not_free_yet():
    # A heater's approach and area hold the cold stream's fixed target, so
    # only a stream that meets no utility, as a heat pump's condenser and
    # evaporator do, may move.
    with pytest.raises(ValueError, match="Plant.C may meet a utility"):
        _model(
            {"Plant.C": FreeStream(shift=5.0)},
            source=_one_condenser_case(),
            stages=1,
        )


def test_a_stream_its_network_heats_with_no_utility_may_move():
    # The heater is feasible but the network the free solve keeps has none
    # on the stream: the model does not offer one, so the stream may shift
    # (a refrigerator's condenser may always reject to cold utility, row
    # 10.8, whether its network does or not).
    source = _one_condenser_case()
    arrays = problem_to_solver_arrays(
        PinchProblem(source=source, project_name="half"), D_TMIN
    )
    cold = len(arrays.axis_maps["cold_process_streams"])
    hot_utilities = len(arrays.axis_maps["hot_utilities"])
    hot = len(arrays.axis_maps["hot_process_streams"])
    cold_utilities = len(arrays.axis_maps["cold_utilities"])

    model = StageWiseModel(
        name="free",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        stages=1,
        dTmin=D_TMIN,
        z_restriction=[
            None,
            [[0.0] * hot_utilities for _ in range(cold)],
            [[0.0] * cold_utilities for _ in range(hot)],
        ],
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams={"Plant.C": FreeStream(shift=5.0)},
    )

    assert model.free_cold


def test_a_stream_a_staged_utility_may_meet_is_not_free_yet():
    # The hot utility enters at 170 degC, below the cold stream's 180 degC
    # target, so no heater can sit at the stream's end; a staged heater
    # between stages still can, and it holds the stream's fixed flowrate
    # and temperatures (Codex review of #717).
    source = _one_condenser_case()
    (utility,) = [u for u in source["utilities"] if u["name"] == "HU"]
    utility["t_supply"] = _degc(170.0)
    utility["t_target"] = _degc(169.0)

    with pytest.raises(ValueError, match="Plant.C may meet a utility"):
        _model(
            {"Plant.C": FreeStream(shift=5.0)},
            source=source,
            stages=2,
            staged_utilities=True,
        )


def test_a_scaled_streams_staged_heater_may_carry_its_largest_duty():
    # W12 row 12.11: a stream that scales but does not shift may meet a
    # staged utility, as a site's utility heat pump streams do; the staged
    # heater's duty is bounded by the stream's largest duty over its box,
    # twice the given 1000 kW.
    source = _one_condenser_case()
    (utility,) = [u for u in source["utilities"] if u["name"] == "HU"]
    utility["t_supply"] = _degc(170.0)
    utility["t_target"] = _degc(169.0)

    model = _model(
        {"Plant.C": FreeStream(scale=(0.5, 2.0))},
        source=source,
        stages=2,
        staged_utilities=True,
    )

    cold = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.C"]
    heater = model.Q_hs_by_period[0][cold][0][1]
    assert heater.ub == pytest.approx(2000.0, rel=1e-9)


def test_a_scaled_streams_staged_cooler_may_carry_its_largest_duty():
    # As a staged heater: a hot stream that may grow to twice its size
    # carries up to twice its given 100 kW through a cooler between stages.
    model = _model(
        {"Plant.H": FreeStream(scale=(0.5, 2.0))},
        source=_cooled_case(),
        stages=2,
        staged_utilities=True,
    )

    hot = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.H"]
    staged = [
        q for row in model.Q_cs_by_period[0][hot] for q in row if hasattr(q, "ub")
    ]
    assert staged
    assert [q.ub for q in staged] == pytest.approx([200.0] * len(staged), rel=1e-9)


def test_a_staged_coolers_balance_follows_its_streams_scale():
    # A staged cooler's duty is the stream's heat capacity flowrate times
    # its temperature change across the unit: for a scaled stream, the
    # scaled flowrate, so the balance holds the stream's scale variable.
    from pyomo.core.expr.visitor import identify_variables

    model = _model(
        {"Plant.H": FreeStream(scale=(0.5, 2.0))},
        source=_cooled_case(),
        stages=2,
        staged_utilities=True,
    )

    hot = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.H"]
    scale = model.free_scale_h[0][hot]
    mids = {id(t) for t in model.T_h_mid_by_period[0][hot] if hasattr(t, "value")}
    balances = [
        constraint
        for constraint in model.m.model.constraints.values()
        if mids & {id(v) for v in identify_variables(constraint.body)}
        and any(
            id(q) in {id(v) for v in identify_variables(constraint.body)}
            for row in model.Q_cs_by_period[0][hot]
            for q in row
            if hasattr(q, "value")
        )
        and constraint.equality
    ]
    assert balances
    assert all(
        id(scale) in {id(v) for v in identify_variables(constraint.body)}
        for constraint in balances
    )


def _staged_balances(model, side: str, index: int) -> list:
    """The equalities linking a stream's staged duties to its mid
    temperatures."""
    from pyomo.core.expr.visitor import identify_variables

    mids = (model.T_h_mid_by_period if side == "hot" else model.T_c_mid_by_period)[0]
    duties = (model.Q_cs_by_period if side == "hot" else model.Q_hs_by_period)[0]
    mid_ids = {id(t) for t in mids[index] if hasattr(t, "value")}
    duty_ids = {id(q) for row in duties[index] for q in row if hasattr(q, "value")}
    found = []
    for constraint in model.m.model.constraints.values():
        held = {id(v) for v in identify_variables(constraint.body)}
        if constraint.equality and held & mid_ids and held & duty_ids:
            found.append(held)
    return found


def test_a_staged_heaters_balance_follows_its_streams_scale():
    # As a staged cooler's: the scaled flowrate times the temperature rise.
    source = _one_condenser_case()
    (utility,) = [u for u in source["utilities"] if u["name"] == "HU"]
    utility["t_supply"] = _degc(170.0)
    utility["t_target"] = _degc(169.0)
    model = _model(
        {"Plant.C": FreeStream(scale=(0.5, 2.0))},
        source=source,
        stages=2,
        staged_utilities=True,
    )

    cold = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.C"]
    scale = model.free_scale_c[0][cold]
    balances = _staged_balances(model, "cold", cold)
    assert balances
    assert all(id(scale) in held for held in balances)


def test_a_staged_heaters_match_lets_it_carry_its_streams_largest_duty():
    # The staged heater's duty is held under its stream's duty times its
    # match; for a stream that may grow to twice its 1000 kW, 1500 kW fits.
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.environ import value

    source = _one_condenser_case()
    (utility,) = [u for u in source["utilities"] if u["name"] == "HU"]
    utility["t_supply"] = _degc(170.0)
    utility["t_target"] = _degc(169.0)
    model = _model(
        {"Plant.C": FreeStream(scale=(0.5, 2.0))},
        source=source,
        stages=2,
        staged_utilities=True,
    )

    cold = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.C"]
    duties = [
        q for row in model.Q_hs_by_period[0][cold] for q in row if hasattr(q, "value")
    ]
    caps = []
    for constraint in model.m.model.constraints.values():
        held = list(identify_variables(constraint.body))
        if constraint.equality or len(held) > 2:
            continue
        if any(v is q for v in held for q in duties):
            caps.append(constraint)
    assert caps
    for q in duties:
        q.set_value(1500.0)
    assert all(value(c.body) <= value(c.upper) + 1e-9 for c in caps)


def test_a_staged_coolers_match_lets_it_carry_its_streams_largest_duty():
    # As a staged heater's: 150 kW fits a hot stream of 100 kW that may
    # grow to twice its size.
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.environ import value

    model = _model(
        {"Plant.H": FreeStream(scale=(0.5, 2.0))},
        source=_cooled_case(),
        stages=2,
        staged_utilities=True,
    )

    hot = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.H"]
    duties = [
        q for row in model.Q_cs_by_period[0][hot] for q in row if hasattr(q, "value")
    ]
    caps = [
        constraint
        for constraint in model.m.model.constraints.values()
        if not constraint.equality
        and len(list(identify_variables(constraint.body))) <= 2
        and any(v is q for v in identify_variables(constraint.body) for q in duties)
    ]
    assert caps
    for q in duties:
        q.set_value(150.0)
    assert all(value(c.body) <= value(c.upper) + 1e-9 for c in caps)


def test_a_stream_that_may_match_a_segmented_stream_is_not_free_yet():
    # A match with a segmented stream is sliced on both streams' given
    # profiles, which a moved stream leaves (Codex review of #717).
    source = _one_condenser_case()
    (cold,) = [s for s in source["streams"] if s["name"] == "C"]
    for end in ("t_supply", "t_target", "heat_flow"):
        del cold[end]
    cold["segments"] = [
        {"t_supply": 100.0, "t_target": 140.0, "heat_flow": 400.0},
        {"t_supply": 140.0, "t_target": 180.0, "heat_flow": 600.0},
    ]

    with pytest.raises(ValueError, match="Plant.HP_H1 may match segmented"):
        _model({"Plant.HP_H1": FreeStream(shift=5.0)}, source=source, stages=1)


def test_a_model_with_free_streams_is_not_verified():
    # Verification and extraction read each stream's given values; a free
    # model's network is solved again with its streams fixed at the solved
    # point (row 6.6), and that network is the one verified (Codex review
    # of #717).
    boxed = _model({CONDENSER: FreeStream(shift=5.0)})

    with pytest.raises(ValueError, match="fixed at the solved point"):
        boxed.verify()


def test_a_box_for_no_process_stream_is_refused():
    with pytest.raises(ValueError, match="Plant.HP_H2 names no process stream"):
        _model({"Plant.HP_H2": FreeStream(shift=5.0)})


def _ipopt_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_condenser_free_to_move_lowers_the_cost():
    # Nothing prices the heat pump's lift yet (row 6.4), so the condenser
    # moves to the hot end of its box, where the match needs least area.
    fixed = _model(source=_one_condenser_case(), stages=1)
    boxed = _model(
        {"Plant.HP_H1": FreeStream(shift=10.0)},
        source=_one_condenser_case(),
        stages=1,
    )

    fixed.optimise(False)
    boxed.optimise(False)

    assert fixed.mSuccess == boxed.mSuccess == 1
    assert boxed.solver_run.objective_value < fixed.solver_run.objective_value
    condenser = boxed.solver_arrays.axis_maps["hot_process_streams"]["Plant.HP_H1"]
    assert boxed.T_h_by_period[0][condenser][0].value == pytest.approx(
        fixed.T_h_in_period[0][condenser] + 10.0, abs=1e-4
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_solved_model_reports_where_its_free_streams_moved():
    # Each free stream's shift (K) and scale per period: the point its
    # streams are fixed at for the network that is verified.
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        solved_point,
    )

    boxed = _model(
        {"Plant.HP_H1": FreeStream(shift=10.0)},
        source=_one_condenser_case(),
        stages=1,
    )

    boxed.optimise(False)

    ((shift, scale),) = solved_point(boxed)["Plant.HP_H1"]
    assert shift == pytest.approx(10.0, abs=1e-4)
    assert scale == 1.0


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_condenser_free_to_grow_serves_more_of_the_cold_stream():
    # Nothing prices the heat pump's work yet (row 6.4), so a larger
    # condenser only saves hot utility: it grows until its approach to the
    # cold stream limits it, at 7.5 K below 150 degC, about 531 kW.
    fixed = _model(source=_one_condenser_case(), stages=1)
    boxed = _model(
        {"Plant.HP_H1": FreeStream(scale=(0.5, 2.0))},
        source=_one_condenser_case(),
        stages=1,
    )

    fixed.optimise(False)
    boxed.optimise(False)

    assert fixed.mSuccess == boxed.mSuccess == 1
    assert boxed.solver_run.objective_value < fixed.solver_run.objective_value
    condenser = boxed.solver_arrays.axis_maps["hot_process_streams"]["Plant.HP_H1"]
    recovered = sum(
        float(duty.value)
        for by_cold in boxed.Q_r_by_period[0][condenser]
        for duty in by_cold
    )
    assert 400.0 < recovered < 531.5


def _two_condenser_case() -> dict:
    # The one-condenser case with its condenser's duty split over two
    # levels, 150 and 140 degC, as a 2x1 machine's condensers.
    source = _one_condenser_case()
    (condenser,) = [s for s in source["streams"] if s["name"] == "HP_H1"]
    condenser["heat_flow"]["value"] = 150.0
    second = {
        **condenser,
        "name": "HP_H2",
        "t_supply": _degc(140.01),
        "t_target": _degc(140.0),
        "heat_flow": {"value": 150.0, "unit": "kW"},
    }
    source["streams"].append(second)
    return source


def test_the_streams_of_one_group_share_one_scale_per_period():
    # W12 row 12.2: a side of a machine with several levels moves as one.
    boxed = _model(
        {
            "Plant.HP_H1": FreeStream(scale=(0.5, 2.0), group="condensers"),
            "Plant.HP_H2": FreeStream(scale=(0.5, 2.0), group="condensers"),
        },
        source=_two_condenser_case(),
        stages=1,
    )

    hot = boxed.solver_arrays.axis_maps["hot_process_streams"]
    first, second = hot["Plant.HP_H1"], hot["Plant.HP_H2"]
    assert boxed.free_scale_h[0][first] is boxed.free_scale_h[0][second]


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_the_streams_of_one_group_end_with_one_shift():
    # Each condenser alone would rise to the top of its box, 10 K and 2 K;
    # tied, both rise by the 2 K the narrower box allows.
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        solved_point,
    )

    boxed = _model(
        {
            "Plant.HP_H1": FreeStream(shift=10.0, group="condensers"),
            "Plant.HP_H2": FreeStream(shift=2.0, group="condensers"),
        },
        source=_two_condenser_case(),
        stages=1,
    )

    boxed.optimise(False)

    point = solved_point(boxed)
    ((first, _),) = point["Plant.HP_H1"]
    ((second, _),) = point["Plant.HP_H2"]
    assert first == pytest.approx(second, abs=1e-4)


def _cooled_case() -> dict:
    # A hot stream from 150 to 50 degC that only the cold utility can cool:
    # the one cold stream, at 200 degC, is above it.
    source = _one_condenser_case()
    contribution = {"value": 5.0, "unit": "delta_degC"}
    source["streams"] = [
        {
            "zone": "Plant",
            "name": "H",
            "t_supply": _degc(150.0),
            "t_target": _degc(50.0),
            "heat_flow": {"value": 100.0, "unit": "kW"},
            "dt_cont": contribution,
        },
        {
            "zone": "Plant",
            "name": "C",
            "t_supply": _degc(200.0),
            "t_target": _degc(210.0),
            "heat_flow": {"value": 10.0, "unit": "kW"},
            "dt_cont": contribution,
        },
    ]
    return source


def test_a_scaled_streams_cooler_may_carry_its_largest_duty():
    # A cooler's duty is bounded by its stream's duty, which for a stream
    # that may grow to twice its size is twice the given 100 kW.
    scaled = _model(
        {"Plant.H": FreeStream(scale=(0.5, 2.0))}, source=_cooled_case(), stages=1
    )

    hot = scaled.solver_arrays.axis_maps["hot_process_streams"]["Plant.H"]
    (cooler,) = scaled.Q_c_by_period[0][hot]
    assert cooler.ub == pytest.approx(200.0, rel=1e-9)


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_scaled_stream_halves_its_coolers_duty_and_area():
    # W12 row 12.10: a stream that scales but does not shift may meet a
    # utility. Its cooler's duty follows the stream's scaled flowrate, while
    # its temperatures, the stream's and the utility's, stay where they
    # were, so the log-mean is unchanged and the area halves with the duty.
    fixed = _model(source=_cooled_case(), stages=1)
    scaled = _model(
        {"Plant.H": FreeStream(scale=(0.5, 0.5))}, source=_cooled_case(), stages=1
    )

    fixed.optimise(False)
    scaled.optimise(False)

    assert fixed.mSuccess == scaled.mSuccess == 1
    hot = scaled.solver_arrays.axis_maps["hot_process_streams"]["Plant.H"]
    (duty,) = [float(q.value) for q in scaled.Q_c_by_period[0][hot]]
    (given,) = [float(q.value) for q in fixed.Q_c_by_period[0][hot]]
    assert given == pytest.approx(100.0, rel=1e-6)
    assert duty == pytest.approx(0.5 * given, rel=1e-6)
    assert scaled.LMTD_cu_by_period[0][hot][0] == pytest.approx(
        fixed.LMTD_cu_by_period[0][hot][0], rel=1e-6
    )
    assert scaled.area_cu[hot][0] == pytest.approx(
        0.5 * fixed.area_cu[hot][0], rel=1e-6
    )
