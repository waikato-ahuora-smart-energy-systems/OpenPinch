"""Focused StageWise helper tests backed by static edge-case fixtures."""

from __future__ import annotations

import json
import math
import tempfile
from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.models._base import (
    alpha as base_alpha,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.execution import (
    _set_value,
)
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
    evolution as stagewise_evolution,
)
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
    verification as stagewise_verification,
)
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.evolution import (
    _evolution_candidate_spec,
    _get_source_net_benefit_evolution,
    _select_best_candidate,
    _select_source_best_candidate,
    _set_recovery_binary_value,
    _solve_evolution_candidates,
    _update_with_best_model,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from tests.support.paths import FIXTURES_ROOT

FIXTURE_PATH = FIXTURES_ROOT / "stagewise_helper_cases.json"


class _ObjectiveModel:
    def __init__(self):
        self.minimised = []
        self.maximised = []
        self.intermediates = []
        self.equations = []

    def sum(self, values):
        return sum(values)

    def Minimize(self, expression):
        self.minimised.append(expression)

    def Maximize(self, expression):
        self.maximised.append(expression)

    def Intermediate(self, expression):
        self.intermediates.append(expression)
        return expression

    def Equation(self, expression):
        self.equations.append(expression)
        return expression


class _VerifiedCandidate:
    def __init__(self, *, m_success: int, valid: bool = True, has_verify: bool = True):
        self.mSuccess = m_success
        self.name = "candidate"
        self._valid = valid
        if has_verify:
            self.verify = lambda: (self._valid, [] if self._valid else ["invalid"])


class _FloatOnly:
    def __init__(self, value: float):
        self.value = value

    def __float__(self):
        return self.value


def test_stagewise_setup_preserves_solver_construction_order():
    model = StageWiseModel.__new__(StageWiseModel)
    model.framework = "TDM"
    model.values_only = False
    calls = []
    ordered_steps = (
        "set_blank_input_parameters",
        "get_model_parameters_from_solver_arrays",
        "set_preprocessing",
        "set_match_restrictions",
        "set_stage_wise_superstructure",
        "set_dqda_equations",
        "set_obj",
    )
    for method_name in ordered_steps:
        if method_name == "set_match_restrictions":
            setattr(
                model,
                method_name,
                lambda restrictions, name=method_name: calls.append(
                    (name, restrictions)
                ),
            )
        else:
            setattr(
                model,
                method_name,
                lambda name=method_name: calls.append(name),
            )
    model.z_restriction = ["allowed"]

    model.setup()

    assert calls == [
        "set_blank_input_parameters",
        "get_model_parameters_from_solver_arrays",
        "set_preprocessing",
        ("set_match_restrictions", ["allowed"]),
        "set_stage_wise_superstructure",
        "set_dqda_equations",
        "set_obj",
    ]


class _SourceVariable:
    def __init__(self, value: float):
        self.value = value


class _PyomoLikeVariable:
    """A Pyomo-shaped variable: ``value``, bounds and ``set_value``/``fix``."""

    def __init__(self, value=None):
        self.lb = -1e9
        self.ub = 1e9
        self.fixed = False
        self.value = value

    def is_variable_type(self) -> bool:
        return True

    def set_value(self, value, skip_validation: bool = False) -> None:
        self.value = value

    def fix(self, value) -> None:
        self.fixed = True
        self.value = value


def _variables(shape: tuple[int, ...]):
    if not shape:
        return _PyomoLikeVariable()
    return [_variables(shape[1:]) for _ in range(shape[0])]


def _source_variables(values):
    if isinstance(values, list):
        return [_source_variables(value) for value in values]
    return _SourceVariable(float(values))


def _case(name: str) -> SimpleNamespace:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))[name]
    return SimpleNamespace(**data)


def _single_state_objective_case(goal: str) -> StageWiseModel:
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 1
    model.J = 1
    model.S = 1
    model.NHU = 1
    model.NCU = 1
    model.N_periods = 1
    model.minimisation_goal = goal
    model.m = _ObjectiveModel()
    # Heater and cooler grids are [stream][utility].
    model.Q_h = [[10.0]]
    model.Q_c = [[5.0]]
    model.Q_h_by_period = [model.Q_h]
    model.Q_c_by_period = [model.Q_c]
    model.Q_r = [[[7.0]]]
    model.hu_cost = [2.0]
    model.cu_cost = [3.0]
    model.HU_target = 2.0
    model.hu_unit_cost = [2.0]
    model.cu_unit_cost = [3.0]
    model.unit_cost = [4.0]
    model.z_hu = [[1]]
    model.z_cu = [[1]]
    model.z_hu_allowed = [[1]]
    model.z_cu_allowed = [[1]]
    model.z = [[[1]]]
    model.z_allowed = [[[1]]]
    model.A_coeff = [1.0]
    model.A_exp = [1.0]
    model.U_r = [[1.0]]
    model.theta_1 = [[[10.0]]]
    model.theta_2 = [[[20.0]]]
    model.hu_coeff = [1.0]
    model.hu_exp = [1.0]
    model.U_hu = [[1.0]]
    model.T_hu_in_period = [[200.0]]
    model.T_hu_out_period = [[180.0]]
    model.T_c_out_period = [[50.0]]
    model.T_c_by_period = [[[40.0, 60.0]]]
    model.cu_coeff = [1.0]
    model.cu_exp = [1.0]
    model.U_cu = [[1.0]]
    model.T_h_by_period = [[[100.0, 80.0]]]
    model.T_h_out_period = [[60.0]]
    model.T_cu_in_period = [[20.0]]
    model.T_cu_out_period = [[30.0]]
    model.hu_cost_total = 10.0
    model.cu_cost_total = 20.0
    model.recovery_area_cost_filtered = [[30.0]]
    model.hu_area_cost_total = 40.0
    model.cu_area_cost_total = 50.0
    return model


def _multi_state_objective_case(goal: str) -> StageWiseModel:
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 1
    model.J = 1
    model.S = 1
    model.N_periods = 2
    model.period_weights = [1.0, 3.0]
    model.period_weight_sum = 4.0
    model.minimisation_goal = goal
    model.m = _ObjectiveModel()
    model.NHU = 1
    model.NCU = 1
    model.Q_h_by_period = [[[10.0]], [[20.0]]]
    model.Q_c_by_period = [[[5.0]], [[15.0]]]
    model.Q_r_by_period = [[[[7.0]]], [[[9.0]]]]
    model.hu_cost_period = [[2.0], [4.0]]
    model.cu_cost_period = [[3.0], [6.0]]
    model.HU_target = 2.0
    return model


def _single_period_warm_start_model(*, stages: int = 2) -> StageWiseModel:
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 1
    model.J = 1
    model.S = stages
    model.K = stages + 1
    model.dTmin = 7.0
    model.non_isothermal_model = True
    model.z_allowed = [[[1 if index < stages - 1 else 0 for index in range(stages)]]]
    model.z_cu_allowed = [[0]]
    model.z_hu_allowed = [[0]]
    model.Q_r = _variables((1, 1, stages))
    model.z = _variables((1, 1, stages))
    model.theta_1 = _variables((1, 1, stages))
    model.theta_2 = _variables((1, 1, stages))
    model.T_h = _variables((1, stages + 1))
    model.T_c = _variables((1, stages + 1))
    model.Q_c = _variables((1, 1))
    model.z_cu = _variables((1, 1))
    model.Q_h = _variables((1, 1))
    model.z_hu = _variables((1, 1))
    model.X = _variables((1, 1, stages))
    model.Y = _variables((1, 1, stages))
    model.T_h_out_x = _variables((1, 1, stages))
    model.T_c_out_y = _variables((1, 1, stages))
    return model


def _single_period_source(*, non_isothermal: bool, q_values: list[float]):
    stages = len(q_values)
    return SimpleNamespace(
        non_isothermal_model=non_isothermal,
        Q_r=_source_variables([[q_values]]),
        z=[[[[1] for _ in range(stages)]]],
        theta_1=_source_variables([[[10.0 + index for index in range(stages)]]]),
        theta_2=_source_variables([[[20.0 + index for index in range(stages)]]]),
        T_h=_source_variables([[100.0 - 5.0 * index for index in range(stages + 1)]]),
        T_c=_source_variables([[40.0 + 5.0 * index for index in range(stages + 1)]]),
        Q_c=_source_variables([[5.0]]),
        z_cu=[[[1]]],
        Q_h=_source_variables([[6.0]]),
        z_hu=[[[1]]],
        X=_source_variables([[[0.25 + 0.1 * index for index in range(stages)]]]),
        Y=_source_variables([[[0.35 + 0.1 * index for index in range(stages)]]]),
        T_h_out_x=_source_variables(
            [[[80.0 - 5.0 * index for index in range(stages)]]]
        ),
        T_c_out_y=_source_variables(
            [[[60.0 + 5.0 * index for index in range(stages)]]]
        ),
    )


def _multi_period_warm_start_model() -> StageWiseModel:
    model = _single_period_warm_start_model(stages=2)
    model.N_periods = 2
    model.Q_r_by_period = _variables((2, 1, 1, 2))
    model.theta_1_by_period = _variables((2, 1, 1, 2))
    model.theta_2_by_period = _variables((2, 1, 1, 2))
    model.T_h_by_period = _variables((2, 1, 3))
    model.T_c_by_period = _variables((2, 1, 3))
    model.Q_c_by_period = _variables((2, 1, 1))
    model.Q_h_by_period = _variables((2, 1, 1))
    model.area_r_shared = _variables((1, 1, 2))
    model.area_hu_shared = _variables((1, 1))
    model.area_cu_shared = _variables((1, 1))
    model.X_by_period = _variables((2, 1, 1, 2))
    model.Y_by_period = _variables((2, 1, 1, 2))
    model.T_h_out_x_by_period = _variables((2, 1, 1, 2))
    model.T_c_out_y_by_period = _variables((2, 1, 1, 2))
    return model


def _asymmetric_warm_start_model(*, multiperiod: bool) -> StageWiseModel:
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 2
    model.J = 2
    model.S = 1
    model.K = 2
    model.dTmin = 7.0
    model.non_isothermal_model = True
    model.z_allowed = [[[1], [1]], [[1], [1]]]
    model.z_cu_allowed = [[0], [0]]
    model.z_hu_allowed = [[0], [0]]
    model.z = _variables((2, 2, 1))
    model.z_cu = _variables((2, 1))
    model.z_hu = _variables((2, 1))
    if not multiperiod:
        model.Q_r = _variables((2, 2, 1))
        model.theta_1 = _variables((2, 2, 1))
        model.theta_2 = _variables((2, 2, 1))
        model.T_h = _variables((2, 2))
        model.T_c = _variables((2, 2))
        model.Q_c = _variables((2, 1))
        model.Q_h = _variables((2, 1))
        model.X = _variables((2, 2, 1))
        model.Y = _variables((2, 2, 1))
        model.T_h_out_x = _variables((2, 2, 1))
        model.T_c_out_y = _variables((2, 2, 1))
        return model

    model.N_periods = 2
    model.Q_r_by_period = _variables((2, 2, 2, 1))
    model.theta_1_by_period = _variables((2, 2, 2, 1))
    model.theta_2_by_period = _variables((2, 2, 2, 1))
    model.T_h_by_period = _variables((2, 2, 2))
    model.T_c_by_period = _variables((2, 2, 2))
    model.Q_c_by_period = _variables((2, 2, 1))
    model.Q_h_by_period = _variables((2, 2, 1))
    model.X_by_period = _variables((2, 2, 2, 1))
    model.Y_by_period = _variables((2, 2, 2, 1))
    model.T_h_out_x_by_period = _variables((2, 2, 2, 1))
    model.T_c_out_y_by_period = _variables((2, 2, 2, 1))
    return model


def _asymmetric_isothermal_source() -> SimpleNamespace:
    duties = [[[10.0], [30.0]], [[20.0], [40.0]]]
    return SimpleNamespace(
        non_isothermal_model=False,
        Q_r=_source_variables(duties),
        z=[[[[1]], [[1]]], [[[1]], [[1]]]],
        theta_1=_source_variables([[[20.0], [20.0]], [[20.0], [20.0]]]),
        theta_2=_source_variables([[[15.0], [15.0]], [[15.0], [15.0]]]),
        T_h=_source_variables([[200.0, 150.0], [190.0, 140.0]]),
        T_c=_source_variables([[50.0, 100.0], [60.0, 110.0]]),
        Q_c=_source_variables([[0.0], [0.0]]),
        z_cu=[[[0]], [[0]]],
        Q_h=_source_variables([[0.0], [0.0]]),
        z_hu=[[[0]], [[0]]],
    )


def _source_area_case(*, model_area: float | None = None) -> SimpleNamespace:
    expected = 2.0 * (10.0 / ((10.0 * 20.0 * (10.0 + 20.0) / 2.0 + 1e-3) ** (1 / 3)))
    return SimpleNamespace(
        I=1,
        J=1,
        S=1,
        z_allowed=[[[1]]],
        Q_r=[[[[10.0]]]],
        U_r=[[1.0]],
        theta_1=[[[[10.0]]]],
        theta_2=[[[[20.0]]]],
        A_exp=[1.0],
        A_coeff=[2.0],
        recovery_area_cost_filtered=[[expected if model_area is None else model_area]],
    )


def _shared_area_case() -> SimpleNamespace:
    case = SimpleNamespace(
        I=1,
        J=1,
        S=1,
        N_periods=1,
        NHU=1,
        NCU=1,
        Q_r_by_period=[[[[10.0]]]],
        Q_h_by_period=[[[10.0]]],
        Q_c_by_period=[[[10.0]]],
        U_r_period=[[[1.0]]],
        U_hu_period=[[[1.0]]],
        U_cu_period=[[[1.0]]],
        theta_1_by_period=[[[[10.0]]]],
        theta_2_by_period=[[[[20.0]]]],
        T_hu_in_period=[[200.0]],
        T_hu_out_period=[[180.0]],
        T_c_out_period=[[50.0]],
        T_c_by_period=[[[40.0, 60.0]]],
        T_h_by_period=[[[100.0, 80.0]]],
        T_h_out_period=[[60.0]],
        T_cu_in_period=[[20.0]],
        T_cu_out_period=[[30.0]],
        area_r_shared=[[[100.0]]],
        area_hu_shared=[[100.0]],
        area_cu_shared=[[100.0]],
        A_coeff=[2.0],
        A_exp=[1.0],
        hu_coeff=[3.0],
        hu_exp=[1.0],
        cu_coeff=[4.0],
        cu_exp=[1.0],
        recovery_area_cost_total=200.0,
        hu_area_cost_total=300.0,
        cu_area_cost_total=400.0,
    )
    case._utility_solved_outlet_temperature = (
        lambda side, period_idx, match_index, utility, heat_duty: (
            case.T_hu_out_period[period_idx][utility]
            if side == "hot"
            else case.T_cu_out_period[period_idx][utility]
        )
    )
    return case


@pytest.mark.parametrize(
    ("case_name", "expected"),
    [
        ("source_temperature_valid", True),
        ("source_temperature_crossed", False),
        ("source_non_isothermal_valid", True),
        ("source_non_isothermal_inconsistent", False),
        ("state_temperature_valid", True),
        ("state_temperature_crossed", False),
        ("state_non_isothermal_valid", True),
    ],
)
def test_stagewise_temperature_verification_from_static_cases(case_name, expected):
    assert stagewise_verification._check_temperatures(_case(case_name)) is expected


def test_stagewise_utility_cost_verification_handles_source_and_period_cases():
    assert (
        stagewise_verification._check_utility_costs(_case("utility_cost_source"))
        is True
    )
    assert (
        stagewise_verification._check_utility_costs(_case("utility_cost_state")) is True
    )

    bad_source = _case("utility_cost_source")
    bad_source.hu_cost_solver_by_period = [999.0]
    assert stagewise_verification._check_utility_costs(bad_source) is False

    bad_state = _case("utility_cost_state")
    bad_state.cu_cost_solver_by_period = [15.0, 999.0]
    assert stagewise_verification._check_utility_costs(bad_state) is False


def test_stagewise_area_cost_verification_handles_source_and_shared_cases():
    assert stagewise_verification._check_area_costs(_source_area_case()) is True
    assert (
        stagewise_verification._check_area_costs(_source_area_case(model_area=0.0))
        is False
    )

    assert stagewise_verification._check_area_costs(_shared_area_case()) is True

    failed_recovery = _shared_area_case()
    failed_recovery.area_r_shared = [[[0.0]]]
    assert stagewise_verification._check_area_costs(failed_recovery) is False

    failed_hot_utility = _shared_area_case()
    failed_hot_utility.area_hu_shared = [[0.0]]
    assert stagewise_verification._check_area_costs(failed_hot_utility) is False

    failed_cold_utility = _shared_area_case()
    failed_cold_utility.area_cu_shared = [[0.0]]
    assert stagewise_verification._check_area_costs(failed_cold_utility) is False

    failed_total = _shared_area_case()
    failed_total.recovery_area_cost_total = 999.0
    assert stagewise_verification._check_area_costs(failed_total) is False


@pytest.mark.parametrize(
    ("goal", "expected", "method"),
    [
        ("cold utility", 12.5, "minimised"),
        ("utility costs", 136.25, "minimised"),
        ("heat recovery", 8.5, "maximised"),
        ("dQ/dA obj", 15.5, "minimised"),
    ],
)
def test_stagewise_multiperiod_objective_selection(goal, expected, method):
    model = _multi_state_objective_case(goal)

    model.set_obj()

    recorded = getattr(model.m, method)
    assert recorded == [pytest.approx(expected)]


@pytest.mark.parametrize(
    ("goal", "expected", "method"),
    [
        ("cold utility", 5.0, "minimised"),
        ("utility costs", 35.0, "minimised"),
        ("heat recovery", 7.0, "maximised"),
        ("dQ/dA obj", 8.0, "minimised"),
    ],
)
def test_stagewise_single_state_objective_selection(goal, expected, method):
    model = _single_state_objective_case(goal)

    model.set_obj()

    recorded = getattr(model.m, method)
    assert recorded == [pytest.approx(expected)]


@pytest.mark.parametrize(
    "case_builder", [_single_state_objective_case, _multi_state_objective_case]
)
def test_stagewise_set_obj_rejects_unsupported_goal(case_builder):
    model = case_builder("min units")

    with pytest.raises(ValueError, match="Unsupported StageWise minimisation goal"):
        model.set_obj()

    assert model.m.minimised == []
    assert model.m.maximised == []


def test_stagewise_single_state_total_cost_objective_records_minimisation():
    model = _single_state_objective_case("total cost")

    model.set_obj()

    assert len(model.m.minimised) == 1
    assert model.utility_unit_cost_total == pytest.approx(5.0)
    assert model.recovery_unit_cost[0][0] == pytest.approx(4.0)


def test_stagewise_single_period_dqda_equations_use_recovery_stage_grid():
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 1
    model.J = 1
    model.S = 2
    model.N_periods = 1
    model.m = _ObjectiveModel()
    model.min_dqda = 0.1
    model.T_h = [[100.0, 90.0, 80.0]]
    model.T_c = [[30.0, 40.0, 50.0]]
    model.theta_1 = [[[2.0, 3.0]]]
    model.theta_2 = [[[4.0, 5.0]]]
    model.U_r = [[0.5]]
    model.z_allowed = [[[1, 0]]]
    model.M_ij = [[10.0]]
    model.z = [[[1.0, 0.0]]]

    model.set_dqda_equations()

    assert model.min_dqda_int[0][0][0] == pytest.approx(2.0)
    assert model.min_dqda_int[0][0][1] is None
    assert model.min_dQ_dA_eqn[1] is None
    assert len(model.m.intermediates) == 1


def test_stagewise_multiperiod_dqda_equations_use_period_recovery_stage_grid():
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 1
    model.J = 1
    model.S = 2
    model.N_periods = 2
    model.m = _ObjectiveModel()
    model.min_dqda = 0.1
    model.T_h_by_period = [[[100.0, 90.0, 80.0]], [[120.0, 100.0, 80.0]]]
    model.T_c_by_period = [[[30.0, 40.0, 50.0]], [[35.0, 45.0, 55.0]]]
    model.theta_1_by_period = [[[[2.0, 3.0]]], [[[4.0, 5.0]]]]
    model.theta_2_by_period = [[[[4.0, 5.0]]], [[[6.0, 7.0]]]]
    model.U_r_period = [[[0.5]], [[0.25]]]
    model.z_allowed = [[[1, 0]]]
    model.M_ij_period = [[[10.0]], [[20.0]]]
    model.z = [[[1.0, 0.0]]]
    model.Q_max_period = [[[50.0]], [[50.0]]]
    model.tol = 1e-6

    model.set_dqda_equations()

    assert model.min_dqda_int[0][0][0][0] == pytest.approx(2.0)
    assert model.min_dqda_int[0][0][0][1] is None
    assert model.min_dqda_int[1][0][0][0] == pytest.approx(1.5)
    assert model.min_dqda_int[1][0][0][1] is None
    assert model.min_dQ_dA_eqn[1] is None
    assert model.min_dQ_dA_eqn[3] is None
    assert len(model.m.intermediates) == 2


def test_stagewise_single_period_initial_values_cover_inactive_utilities_and_noniso():
    model = _single_period_warm_start_model(stages=2)
    source = _single_period_source(non_isothermal=True, q_values=[10.0, 0.0])

    model.set_initial_values_for_variables(source)

    assert model.Q_r[0][0][0].value == pytest.approx(10.0)
    assert model.Q_r[0][0][1].value == pytest.approx(0.0)
    assert model.theta_1[0][0][1].value == pytest.approx(model.dTmin)
    assert model.Q_c[0][0].value == pytest.approx(0.0)
    assert model.z_cu[0][0].value == 0
    assert model.Q_h[0][0].value == pytest.approx(0.0)
    assert model.z_hu[0][0].value == 0
    assert model.X[0][0][0].value == pytest.approx(0.25)
    assert model.Y[0][0][0].value == pytest.approx(0.35)
    assert model.X[0][0][1].value == pytest.approx(0.0)
    assert model.Y[0][0][1].value == pytest.approx(0.0)
    assert model.T_h_out_x[0][0][1].value == pytest.approx(90.0)
    assert model.T_c_out_y[0][0][1].value == pytest.approx(45.0)


def test_stagewise_single_period_initial_values_derive_noniso_split_from_iso_source():
    model = _single_period_warm_start_model(stages=3)
    source = _single_period_source(non_isothermal=False, q_values=[10.0, 0.0, 0.0])

    model.set_initial_values_for_variables(source)

    assert model.X[0][0][0].value == pytest.approx(1.0)
    assert model.Y[0][0][0].value == pytest.approx(1.0)
    assert model.X[0][0][1].value == pytest.approx(0.0)
    assert model.Y[0][0][1].value == pytest.approx(0.0)
    assert model.X[0][0][2].value == pytest.approx(0.0)
    assert model.Y[0][0][2].value == pytest.approx(0.0)
    assert model.T_h_out_x[0][0][2].value == pytest.approx(85.0)
    assert model.T_c_out_y[0][0][2].value == pytest.approx(50.0)


def test_stagewise_multiperiod_initial_values_use_source_fallback_and_shared_area():
    model = _multi_period_warm_start_model()
    source = _single_period_source(non_isothermal=True, q_values=[10.0, 0.0])
    source.area_r_shared = [[[11.0, 12.0]]]
    source.area_hu_shared = [[13.0]]
    source.area_cu_shared = [[14.0]]

    model.set_initial_values_for_variables(source)

    assert model.Q_r_by_period[0][0][0][0].value == pytest.approx(10.0)
    assert model.Q_r_by_period[1][0][0][0].value == pytest.approx(10.0)
    assert model.Q_r_by_period[0][0][0][1].value == pytest.approx(0.0)
    assert model.theta_1_by_period[0][0][0][1].value == pytest.approx(model.dTmin)
    assert model.Q_c_by_period[0][0][0].value == pytest.approx(0.0)
    assert model.Q_h_by_period[0][0][0].value == pytest.approx(0.0)
    assert model.z[0][0][0].value == 1
    # The fixture disallows its heaters and coolers (z_cu_allowed and
    # z_hu_allowed are 0), so the warm start leaves them off, as the
    # single-period path does, rather than copying the source's flags.
    assert model.z_cu[0][0].value == 0
    assert model.z_hu[0][0].value == 0
    assert model.area_r_shared[0][0][0].value == pytest.approx(11.0)
    assert model.area_hu_shared[0][0].value == pytest.approx(13.0)
    assert model.area_cu_shared[0][0].value == pytest.approx(14.0)
    assert model.X_by_period[1][0][0][0].value == pytest.approx(0.25)
    assert model.Y_by_period[1][0][0][0].value == pytest.approx(0.35)
    assert model.T_h_out_x_by_period[1][0][0][0].value == pytest.approx(80.0)
    assert model.T_c_out_y_by_period[1][0][0][0].value == pytest.approx(60.0)


@pytest.mark.parametrize("multiperiod", [False, True])
def test_warm_start_split_normalization_uses_fixed_stream_totals(multiperiod: bool):
    model = _asymmetric_warm_start_model(multiperiod=multiperiod)
    model.set_initial_values_for_variables(_asymmetric_isothermal_source())

    x = model.X_by_period[1] if multiperiod else model.X
    y = model.Y_by_period[1] if multiperiod else model.Y
    assert x[0][0][0].value == pytest.approx(10.0 / 40.0)
    assert x[0][1][0].value == pytest.approx(30.0 / 40.0)
    assert x[1][0][0].value == pytest.approx(20.0 / 60.0)
    assert x[1][1][0].value == pytest.approx(40.0 / 60.0)
    assert y[0][0][0].value == pytest.approx(10.0 / 30.0)
    assert y[0][1][0].value == pytest.approx(20.0 / 30.0)
    assert y[1][0][0].value == pytest.approx(30.0 / 70.0)
    assert y[1][1][0].value == pytest.approx(40.0 / 70.0)


def test_stagewise_candidate_helpers_cover_invalid_and_verified_paths():
    assert stagewise_evolution._count_allowed_matches([[[1, [1], 0, [0]]]]) == 2
    assert stagewise_evolution._is_usable_evolution_candidate(None) is False
    assert (
        stagewise_evolution._is_usable_evolution_candidate(
            _VerifiedCandidate(m_success=0)
        )
        is False
    )
    assert (
        stagewise_evolution._is_usable_evolution_candidate(
            _VerifiedCandidate(m_success=1, has_verify=False)
        )
        is True
    )
    assert (
        stagewise_evolution._is_usable_evolution_candidate(
            _VerifiedCandidate(m_success=1, valid=False)
        )
        is False
    )
    assert (
        stagewise_evolution._is_usable_evolution_candidate(
            _VerifiedCandidate(m_success=1, valid=True)
        )
        is True
    )


def test_stagewise_value_coercion_accepts_solver_like_shapes():
    assert stagewise_verification._value(1) == 1.0
    assert stagewise_verification._value([2.5]) == 2.5
    assert stagewise_verification._value(SimpleNamespace(value=5.5)) == 5.5
    assert math.isclose(stagewise_verification._value(_FloatOnly(7.5)), 7.5)


def _evolution_model(*, tac: float = 100.0, success: int = 1) -> StageWiseModel:
    model = StageWiseModel.__new__(StageWiseModel)
    model.name = "root"
    model.TAC = tac
    model.mSuccess = success
    model.I = 1
    model.J = 1
    model.S = 1
    model.m = SimpleNamespace(_path=tempfile.mkdtemp(prefix="openpinch-test-"))
    return model


def test_stagewise_evolution_skips_unsuccessful_and_empty_frontiers(monkeypatch):
    failed = _evolution_model(success=0)
    assert failed.get_net_benefit_evolution(print_output=False) is failed

    empty = _evolution_model()
    monkeypatch.setattr(
        stagewise_evolution, "_evolution_candidate_specs", lambda *args, **kwargs: []
    )

    assert (
        empty.get_net_benefit_evolution(
            print_output=False,
            n_ad_branches=2,
        )
        is empty
    )
    assert empty.m._openpinch_cleaned_up is True


def test_stagewise_evolution_prunes_unusable_and_stale_candidates(monkeypatch):
    model = _evolution_model(tac=100.0)
    spec = stagewise_evolution._EvolutionCandidateSpec(
        kind="plus",
        unit=0,
        branch_index=0,
        rank=1,
        prev_case=model,
        position=(0, 0, 0),
        z_allowed=[[[1]]],
        signature=((0, 0, 0),),
    )
    unusable = _VerifiedCandidate(m_success=0)
    stale = _VerifiedCandidate(m_success=1)
    stale.TAC = 150.0
    stale.name = "stale"

    monkeypatch.setattr(
        stagewise_evolution,
        "_evolution_candidate_specs",
        lambda *args, **kwargs: [spec, spec],
    )
    monkeypatch.setattr(
        stagewise_evolution,
        "_solve_evolution_candidates",
        lambda *args, **kwargs: [(spec, unusable), (spec, stale)],
    )

    assert (
        model.get_net_benefit_evolution(
            print_output=False,
            n_ad_branches=2,
            no_improvement_patience=1,
        )
        is model
    )
    assert model.m._openpinch_cleaned_up is True


def test_stagewise_source_evolution_and_candidate_selection_edges():
    model = _evolution_model(tac=100.0)
    model.get_n_minus_one_evolution = lambda **kwargs: None
    model.get_n_plus_one_evolution = lambda **kwargs: None

    assert (
        _get_source_net_benefit_evolution(
            model,
            print_output=False,
            max_depth=1,
        )
        is model
    )
    assert _select_source_best_candidate(model, model, None, None) is None

    minus = SimpleNamespace(mSuccess=1, TAC=80.0)
    plus = SimpleNamespace(mSuccess=0, TAC=70.0)
    assert _select_source_best_candidate(model, model, minus, plus) is minus
    assert _select_source_best_candidate(model, model, plus, minus) is minus


def test_stagewise_candidate_spec_duplicate_and_parallel_solve_edges(monkeypatch):
    model = _evolution_model()

    assert (
        _evolution_candidate_spec(
            model,
            kind="plus",
            unit=0,
            branch_index=0,
            rank=1,
            prev_case=model,
            position=(0, 0),
            z_value=1,
            seen_signatures=set(),
        )
        is None
    )

    monkeypatch.setattr(
        stagewise_evolution,
        "_z_allowed_with_candidate",
        lambda *args, **kwargs: [[[1]]],
    )
    monkeypatch.setattr(
        stagewise_evolution,
        "_topology_signature_from_z",
        lambda owner, z_values: ((0, 0, 0),),
    )
    assert (
        _evolution_candidate_spec(
            model,
            kind="plus",
            unit=0,
            branch_index=0,
            rank=1,
            prev_case=model,
            position=(0, 0, 0),
            z_value=1,
            seen_signatures={((0, 0, 0),)},
        )
        is None
    )

    first = stagewise_evolution._EvolutionCandidateSpec(
        kind="plus",
        unit=0,
        branch_index=0,
        rank=1,
        prev_case=model,
        position=(0, 0, 0),
        z_allowed=[[[1]]],
        signature=((0, 0, 0),),
    )
    second = stagewise_evolution._EvolutionCandidateSpec(
        kind="minus",
        unit=0,
        branch_index=0,
        rank=2,
        prev_case=model,
        position=(0, 0, 0),
        z_allowed=[[[0]]],
        signature=(),
    )

    def solve(owner, kind, **kwargs):
        if kind == "plus":
            raise RuntimeError("failed branch")
        return SimpleNamespace(mSuccess=1, TAC=90.0)

    monkeypatch.setattr(stagewise_evolution, "_build_and_solve_evolution", solve)
    solved = _solve_evolution_candidates(
        model,
        [first, second],
        print_output=False,
        max_parallel=2,
    )

    assert solved == [(second, solved[0][1])]


def test_stagewise_select_best_candidate_update_and_binary_value_edges(monkeypatch):
    model = _evolution_model()
    plus = _VerifiedCandidate(m_success=1)
    plus.TAC = 90.0
    minus = _VerifiedCandidate(m_success=0)

    assert _select_best_candidate(model, model, minus, plus) is plus

    target = StageWiseModel.__new__(StageWiseModel)
    target.I = 1
    target.J = 1
    target.S = 1
    target.z_allowed = [[[1]]]
    calls = []
    target.set_initial_values_for_variables = lambda best: calls.append(
        ("initial", None)
    )
    target.get_post_process = lambda: calls.append(("post", None))
    best = SimpleNamespace(
        verify=lambda: (True, []),
        alpha=[[[[0.1]]]],
        z_allowed=[[[1]]],
        hu_cost_total=1.0,
        cu_cost_total=2.0,
        recovery_area_cost_filtered=3.0,
        recovery_area_cost_total=4.0,
        capital_cost_total=5.0,
        weighted_operating_cost=6.0,
        area_r_shared=7.0,
        area_hu_shared=8.0,
        area_cu_shared=9.0,
        hu_area_cost_total=10.0,
        cu_area_cost_total=11.0,
    )

    _update_with_best_model(target, best)

    assert target.alpha == [[[[0.1]]]]
    assert target.z_allowed == [[[1]]]
    assert calls == [("initial", None), ("post", None)]

    z_values = [[[[0]]]]
    _set_recovery_binary_value(target, z_values, (0, 0, 0), 1)
    assert z_values[0][0][0] == [1]

    z_values = [[[_PyomoLikeVariable(0)]]]
    _set_recovery_binary_value(target, z_values, (0, 0, 0), 1)
    assert z_values[0][0][0].value == 1

    class NoMutation:
        def __setitem__(self, key, value):
            raise TypeError("immutable")

    z_values = [[[NoMutation()]]]
    _set_recovery_binary_value(target, z_values, (0, 0, 0), 1)
    assert z_values[0][0][0] == 1


def test_stagewise_post_process_and_verify_failure_edges(monkeypatch):
    model = StageWiseModel.__new__(StageWiseModel)
    model.mSuccess = 0
    assert model.get_post_process() is None

    verify_model = StageWiseModel.__new__(StageWiseModel)
    verify_model.minimisation_goal = "total cost"
    monkeypatch.setattr(
        stagewise_verification, "_check_temperatures", lambda case: False
    )
    monkeypatch.setattr(
        stagewise_verification, "_check_utility_costs", lambda case: False
    )
    monkeypatch.setattr(stagewise_verification, "_check_area_costs", lambda case: False)

    assert verify_model.verify() == (False, ["temperature", "cost", "area"])


def test_stagewise_verify_rejects_network_feasibility_failures(monkeypatch):
    model = StageWiseModel.__new__(StageWiseModel)
    model.minimisation_goal = "total cost"
    for check in ("_check_temperatures", "_check_utility_costs", "_check_area_costs"):
        monkeypatch.setattr(stagewise_verification, check, lambda case: True)
    monkeypatch.setattr(
        stagewise_verification,
        "_check_network_feasibility",
        lambda case: (
            "R1 minimum approach 4 is below its required approach 10",
            "hot stream H1 heat removed 90 does not match required heat load 100",
        ),
    )

    assert model.verify() == (
        False,
        [
            "network: R1 minimum approach 4 is below its required approach 10",
            "network: hot stream H1 heat removed 90 does not match required "
            "heat load 100",
        ],
    )

    monkeypatch.setattr(
        stagewise_verification, "_check_network_feasibility", lambda case: ()
    )
    assert model.verify() == (True, [])


def _benefit_model(alpha) -> StageWiseModel:
    model = StageWiseModel.__new__(StageWiseModel)
    model.I = 1
    model.J = 2
    model.S = 1
    model.tol = 1e-3
    model.alpha = alpha
    model.z = [[[[1]], [[1]]]]
    model.Q_r = [[[[100.0]], [[60.0]]]]
    model.area_r = [[[10.0], [10.0]]]
    model.hu_cost_period = [[1.0]]
    model.cu_cost_period = [[1.0]]
    model.Q_hu_by_utility_by_period = [[0.0]]
    model.Q_cu_by_utility_by_period = [[0.0]]
    model.unit_cost = [0.0]
    model.A_coeff = [1.0]
    model.A_exp = [1.0]
    return model


def test_benefit_ranking_uses_neutral_alpha_when_alpha_is_unavailable():
    # Solved alpha reverses the duty order: the bigger match has less flow-on.
    solved = _benefit_model([[[[0.1]], [[1.0]]]])
    assert solved.get_lowest_benefit_HX_candidates(2) == [[0, 0, 0], [0, 1, 0]]

    # A failed alpha solve leaves alpha empty; ranking treats every alpha as 1.
    unavailable = _benefit_model([])
    assert unavailable.get_lowest_benefit_HX_candidates(2) == [
        [0, 1, 0],
        [0, 0, 0],
    ]
    assert unavailable.net_benefit[0][0][0] == pytest.approx(190.0)


def test_update_with_best_model_keeps_unavailable_alpha_empty():
    target = StageWiseModel.__new__(StageWiseModel)
    target.I = 1
    target.J = 1
    target.S = 1
    target.z_allowed = [[[1]]]
    target.alpha = [[[[0.5]]]]
    target.set_initial_values_for_variables = lambda best: None
    target.get_post_process = lambda: None
    best = SimpleNamespace(
        verify=lambda: (True, []),
        alpha=[],
        z_allowed=[[[1]]],
        hu_cost_total=1.0,
        cu_cost_total=2.0,
        hu_area_cost_total=10.0,
        cu_area_cost_total=11.0,
    )

    _update_with_best_model(target, best)

    # Empty, so get_post_process solves alpha again for the adopted topology.
    assert target.alpha == []


def test_update_with_best_model_adopts_the_candidates_own_alpha():
    # A candidate's alpha is solved only when it is ranked, so an unranked
    # winner has none yet: the owner takes the alpha solved from the
    # candidate's values, not one solved later from its own.
    target = StageWiseModel.__new__(StageWiseModel)
    target.I = 1
    target.J = 1
    target.S = 1
    target.z_allowed = [[[1]]]
    target.alpha = []
    target.set_initial_values_for_variables = lambda best: None
    target.get_post_process = lambda: None
    best = SimpleNamespace(
        verify=lambda: (True, []),
        alpha=[],
        _ranking_alpha_pending=True,
        get_alpha_values=lambda: [[[[0.25]]]],
        I=1,
        J=1,
        S=1,
        dqda=[[[2.0]]],
        z_allowed=[[[1]]],
        hu_cost_total=1.0,
        cu_cost_total=2.0,
        hu_area_cost_total=10.0,
        cu_area_cost_total=11.0,
    )

    _update_with_best_model(target, best)

    assert target.alpha == [[[[0.25]]]]


def test_update_with_best_model_adopts_the_candidates_site_balance():
    # The adopted duties are the candidate's, and a site level's balance
    # closes only with the imports, dumps and letdowns solved with them.
    # Left at this model's own, two levels miss by equal and opposite
    # amounts and the adopted network fails its site balance check.
    from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
        SiteBalancePeriod,
    )

    def period(imported, dumped, let_down):
        return SiteBalancePeriod(
            period_idx=0,
            use=(),
            generation=(),
            imports={0: _PyomoLikeVariable(imported)},
            dumps={1: _PyomoLikeVariable(dumped)},
            flows={(0, 1): _PyomoLikeVariable(let_down)},
            hot_cost=0.0,
            cold_cost=0.0,
        )

    target = StageWiseModel.__new__(StageWiseModel)
    target.I = 1
    target.J = 1
    target.S = 1
    target.z_allowed = [[[1]]]
    target.alpha = []
    target.set_initial_values_for_variables = lambda best: None
    target.get_post_process = lambda: None
    target._site_balance_blocks = {0: period(40.0, 10.0, 0.0)}
    best = SimpleNamespace(
        verify=lambda: (True, []),
        alpha=[],
        z_allowed=[[[1]]],
        hu_cost_total=1.0,
        cu_cost_total=2.0,
        hu_area_cost_total=10.0,
        cu_area_cost_total=11.0,
        _site_balance_blocks={0: period(55.0, 0.0, 25.0)},
    )

    _update_with_best_model(target, best)

    block = target._site_balance_blocks[0]
    assert block.imports[0].value == 55.0
    assert block.dumps[1].value == 0.0
    assert block.flows[(0, 1)].value == 25.0


def test_update_with_best_model_keeps_solved_cost_values_not_expressions():
    # Copying a Pyomo expression copies the whole model behind it; verify()
    # only reads the solved values, so those are what the owner keeps.
    pyo = pytest.importorskip("pyomo.environ")
    solved = pyo.ConcreteModel()
    solved.x = pyo.Var(initialize=2.0)
    target = StageWiseModel.__new__(StageWiseModel)
    target.I = 1
    target.J = 1
    target.S = 1
    target.z_allowed = [[[1]]]
    target.set_initial_values_for_variables = lambda best: None
    target.get_post_process = lambda: None
    best = SimpleNamespace(
        verify=lambda: (True, []),
        alpha=[],
        z_allowed=[[[1]]],
        hu_cost_total=1.0,
        cu_cost_total=2.0,
        hu_cost_solver_by_period=[3 * solved.x],
        cu_cost_solver_by_period=[4 * solved.x, 5.0],
        recovery_area_cost_filtered=[[6 * solved.x, 0]],
        hu_area_cost_total=10.0,
        cu_area_cost_total=11.0,
    )

    _update_with_best_model(target, best)

    assert target.hu_cost_solver_by_period == [6.0]
    assert target.cu_cost_solver_by_period == [8.0, 5.0]
    assert target.recovery_area_cost_filtered == [[12.0, 0.0]]
    assert all(
        type(value) is float
        for value in (
            *target.hu_cost_solver_by_period,
            *target.cu_cost_solver_by_period,
            *target.recovery_area_cost_filtered[0],
        )
    )


def test_evolution_skips_a_child_that_did_not_converge():
    # Its TAC is not a converged optimum, so it can't replace any network.
    candidate = _VerifiedCandidate(m_success=1)
    candidate.solver_run = SimpleNamespace(converged=False)

    assert stagewise_evolution._is_usable_evolution_candidate(candidate) is False


def test_update_with_best_model_adopts_the_solver_run():
    # The outcome is judged on the adopted network's solve, not the start's.
    target = StageWiseModel.__new__(StageWiseModel)
    target.I = 1
    target.J = 1
    target.S = 1
    target.z_allowed = [[[1]]]
    target.solver_run = SimpleNamespace(converged=False)
    target.set_initial_values_for_variables = lambda best: None
    target.get_post_process = lambda: None
    best = SimpleNamespace(
        verify=lambda: (True, []),
        alpha=[],
        z_allowed=[[[1]]],
        hu_cost_total=1.0,
        cu_cost_total=2.0,
        hu_area_cost_total=10.0,
        cu_area_cost_total=11.0,
        solver_run=SimpleNamespace(converged=True),
    )

    _update_with_best_model(target, best)

    assert target.solver_run is best.solver_run


@pytest.mark.parametrize(
    "kind",
    ["minus", "plus"],
)
def test_evolution_child_uses_configured_evm_solver(monkeypatch, kind):
    created: list[dict] = []

    class _FakeChild:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.Q_r = [[[_PyomoLikeVariable()]]]
            self.z = [[[_PyomoLikeVariable()]]]
            self.theta_1 = [[[_PyomoLikeVariable()]]]
            self.theta_2 = [[[_PyomoLikeVariable()]]]
            self.optimised = False

        def set_initial_values_for_variables(self, parent):
            # Candidates are warm-started from their parent before the move.
            pass

        def optimise(self, *, print_output):
            self.optimised = True

    monkeypatch.setattr(
        stagewise_evolution, "_stagewise_model_class", lambda: _FakeChild
    )

    owner = StageWiseModel.__new__(StageWiseModel)
    owner.name = "root"
    owner.solver = "couenne"
    owner.solver_options = {"max_iter": 7}
    monkeypatch.setattr(
        stagewise_evolution._approach,
        "_recovery_approach_temperature",
        lambda owner, i, j: 5.0,
    )
    prev_case = SimpleNamespace(
        framework="ESM",
        solver="highs",
        solver_arrays=object(),
        stages=1,
        dTmin=10.0,
        min_dqda=0.0,
        minimisation_goal="variable total cost",
        non_isothermal_model=False,
    )

    child = stagewise_evolution._build_and_solve_evolution(
        owner,
        kind,
        print_output=False,
        unit=0,
        prev_case=prev_case,
        position=(0, 0, 0),
        z_allowed=[[[1]]],
    )

    assert child.optimised
    assert created[0]["solver"] == "couenne"
    assert created[0]["solver_options"] == {"max_iter": 7}
    assert created[0]["name"] == f"root-n_{kind} 1 evolution model 0"
    assert child.z[0][0][0].value == (0 if kind == "minus" else 1)


def test_evolution_solves_a_topology_once_per_search(monkeypatch):
    # The single-path search cycles through the same add and remove moves,
    # and re-solved one infeasible removal at every depth.
    created: list[dict] = []

    class _FakeChild:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.z = [[[_PyomoLikeVariable()]]]

        def set_initial_values_for_variables(self, parent):
            pass

        def optimise(self, *, print_output):
            pass

    monkeypatch.setattr(
        stagewise_evolution, "_stagewise_model_class", lambda: _FakeChild
    )
    owner = _evolution_model()
    owner.solver = "ipopt-pyomo"
    owner.solver_options = None
    owner.tol = 1e-3
    prev_case = SimpleNamespace(
        framework="ESM",
        solver_arrays=object(),
        stages=1,
        dTmin=10.0,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=True,
    )
    solved: dict = {}

    children = [
        stagewise_evolution._build_and_solve_evolution(
            owner,
            "plus",
            print_output=False,
            unit=unit,
            prev_case=prev_case,
            position=(0, 0, 0),
            z_allowed=[[[1]]],
            solved=solved,
        )
        for unit in range(2)
    ]

    assert len(created) == 1
    assert children[0] is children[1]


def test_source_evolution_shares_its_solved_topologies_across_depths():
    model = _evolution_model(tac=100.0)
    seen = []

    def candidate(**kwargs):
        seen.append(kwargs["solved"])
        return None

    model.get_n_minus_one_evolution = candidate
    model.get_n_plus_one_evolution = candidate

    _get_source_net_benefit_evolution(model, print_output=False, max_depth=1)

    assert len(seen) == 2
    assert seen[0] is seen[1]


def test_an_evolution_past_its_deadline_solves_no_more_candidates():
    # A site design's time limit (HENS_SITE_TIME_LIMIT) reaches each
    # evolution: past it, no further step is started and the best so far
    # stands, flagged so the result can say so (review finding 49).
    import time

    model = _evolution_model(tac=100.0)
    solved = []
    model.get_n_minus_one_evolution = lambda **kwargs: solved.append(1)
    model.get_n_plus_one_evolution = lambda **kwargs: solved.append(1)

    stagewise_evolution.get_net_benefit_evolution(
        model, print_output=False, max_depth=3, deadline=time.time() - 1.0
    )

    assert solved == []
    assert model.evolution_stopped_at_deadline is True


def _unconverged_start_with_dearer_candidate(monkeypatch):
    # IPOPT stopped at its iteration limit; the solve still passes, and the
    # objective (100) is lower than any real network can cost.
    model = _evolution_model(tac=100.0)
    model.solver_run = SimpleNamespace(converged=False)
    candidate = _VerifiedCandidate(m_success=1)
    candidate.TAC = 150.0
    adopted = []
    monkeypatch.setattr(
        stagewise_evolution,
        "_update_with_best_model",
        lambda owner, best_model: adopted.append(best_model),
    )
    return model, candidate, adopted


def test_source_evolution_does_not_benchmark_an_unconverged_start(monkeypatch):
    model, candidate, adopted = _unconverged_start_with_dearer_candidate(monkeypatch)
    model.get_n_minus_one_evolution = lambda **kwargs: candidate
    model.get_n_plus_one_evolution = lambda **kwargs: None

    _get_source_net_benefit_evolution(model, print_output=False, max_depth=1)

    assert adopted == [candidate]


def test_branched_evolution_does_not_benchmark_an_unconverged_start(monkeypatch):
    model, candidate, adopted = _unconverged_start_with_dearer_candidate(monkeypatch)
    spec = stagewise_evolution._EvolutionCandidateSpec(
        kind="minus",
        unit=0,
        branch_index=0,
        rank=1,
        prev_case=model,
        position=(0, 0, 0),
        z_allowed=[[[0]]],
        signature=(),
    )
    specs = iter([[spec]])
    monkeypatch.setattr(
        stagewise_evolution,
        "_evolution_candidate_specs",
        lambda *args, **kwargs: next(specs, []),
    )
    monkeypatch.setattr(
        stagewise_evolution,
        "_solve_evolution_candidates",
        lambda *args, **kwargs: [(spec, candidate)],
    )

    model.get_net_benefit_evolution(print_output=False, n_ad_branches=2)

    assert adopted == [candidate]


def test_evolution_keeps_a_converged_start_cheaper_than_every_candidate(monkeypatch):
    model, candidate, adopted = _unconverged_start_with_dearer_candidate(monkeypatch)
    model.solver_run = SimpleNamespace(converged=True)
    model.get_n_minus_one_evolution = lambda **kwargs: candidate
    model.get_n_plus_one_evolution = lambda **kwargs: None

    _get_source_net_benefit_evolution(model, print_output=False, max_depth=1)

    assert adopted == []


def test_chen_mean_is_real_and_positive_for_a_negative_base():
    # A heater or cooler at zero duty is free to violate its approach, which
    # can make the base negative; its cube root must stay real for the solver.
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.objectives import (
        _chen_mean,
    )

    value = _chen_mean(-5.0, 20.0)

    assert isinstance(value, float)
    assert 0.0 < value < 1.0


def test_chen_mean_is_unchanged_for_an_exchanger_in_use():
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.objectives import (
        _chen_mean,
    )

    exact = (20.0 * 10.0 * 30.0 / 2 + 1e-3) ** (1 / 3)

    assert _chen_mean(20.0, 10.0) == pytest.approx(exact, rel=1e-9)


class _UnreadValue:
    """A solved value that post-processing must not need."""

    @property
    def value(self):
        raise AssertionError("an inactive match's approach was read")


def _built_two_stage_model(monkeypatch, **options) -> StageWiseModel:
    """The four-stream case built, not solved: two hot and two cold streams.

    Nothing is solved, so no solver executable is needed.
    """
    pytest.importorskip("pyomo.environ")
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        problem_to_solver_arrays,
    )
    from OpenPinch.application.problem import PinchProblem

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    monkeypatch.setattr(backend, "_require_pyomo_solver_available", lambda *_a: None)

    problem = PinchProblem("Four-stream-Yee-and-Grossmann-1990-1.json")
    problem.target.all_heat_integration()
    model = StageWiseModel(
        name="post-process reads",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        stages=2,
        dTmin=10.0,
        min_dqda=0.0,
        minimisation_goal="total cost",
        integers=True,
        tol=1e-6,
        **{"non_isothermal_model": False, "z_restriction": None, **options},
    )
    model.solver_run = SimpleNamespace(objective_value=1.0)
    return model


def test_post_process_skips_the_approaches_of_inactive_matches(monkeypatch):
    # An inactive match has no log-mean whatever its approaches, and on the
    # pulp mill all but about 67 of 8,800 slots are inactive: reading both
    # approaches of every slot was most of post-processing's 17 million reads.
    model = _built_two_stage_model(monkeypatch)
    model.Q_r_by_period[0][0][0][1].set_value(0.0)
    model.theta_1_by_period[0][0][0][1] = _UnreadValue()
    model.theta_2_by_period[0][0][0][1] = _UnreadValue()

    model._get_multiperiod_post_process()

    assert model.LMTD_r_by_period[0][0][0][1] == 0.0
    assert model.LMTD_r_by_period[0][0][0][0] > 0.0


class _CountedValue:
    """A solved value that counts its reads."""

    def __init__(self, number: float) -> None:
        self._number = number
        self.reads = 0

    @property
    def value(self) -> float:
        self.reads += 1
        return self._number


def test_post_process_reads_each_stream_temperature_once(monkeypatch):
    # The dQ/dA loop read T_h[i][k] and T_c[j][k + 1] twice for every
    # (hot, cold, stage) slot, and the solved alpha step reads them again;
    # a temperature depends on its stream and stage only.
    model = _built_two_stage_model(monkeypatch)
    counted = []
    for grid in (model.T_h_by_period[0], model.T_c_by_period[0]):
        for row in grid:
            for k, variable in enumerate(row):
                row[k] = _CountedValue(variable.value)
                counted.append(row[k])

    model._get_multiperiod_post_process()

    # Once for dQ/dA, once for the alpha solve and at most twice for heater
    # and cooler areas; it was twice per partner in every stage.
    assert max(value.reads for value in counted) <= 4


def test_post_process_leaves_the_alpha_solve_to_benefit_ranking(monkeypatch):
    # Only evolution's benefit ranking reads alpha, and most solved models
    # (pinch design variants, rejected evolution candidates) are never
    # ranked: the alpha solve was over half of pulp mill post-processing.
    model = _built_two_stage_model(monkeypatch)
    solves = []
    solve = base_alpha._solve_flow_on_system
    monkeypatch.setattr(
        base_alpha,
        "_solve_flow_on_system",
        lambda owner: solves.append(owner) or solve(owner),
    )

    model._get_multiperiod_post_process()
    assert solves == []

    model.get_max_benefit_HX_candidates(1)
    model.get_lowest_benefit_HX_candidates(1)
    assert solves == [model]


def test_a_build_looks_up_each_recovery_approach_once_per_step(monkeypatch):
    # The approach depends on the period and the pair, not the stage, but the
    # theta grids looked it up four times per stage slot: about 1 s of each
    # pulp mill design's amalgamated builds alone.
    from OpenPinch.analysis.heat_exchanger_networks.models._base import (
        approach as base_approach,
    )

    lookups = []
    approach = base_approach._recovery_approach_temperature
    monkeypatch.setattr(
        base_approach,
        "_recovery_approach_temperature",
        lambda owner, *pair: lookups.append(pair) or approach(owner, *pair),
    )

    _built_two_stage_model(monkeypatch)

    # Once each for the duty bounds, the big-M bounds and the theta grids,
    # whatever the number of stages.
    assert max(lookups.count(pair) for pair in lookups) == 3


@pytest.mark.parametrize("non_isothermal_model", [False, True])
def test_a_values_only_model_has_the_same_variables_and_no_constraints(
    monkeypatch, non_isothermal_model
):
    # An amalgamated pinch design network only holds the sides' solved
    # values: building its constraints and objective was about a quarter of
    # a pulp mill design and nothing read them.
    pyo = pytest.importorskip("pyomo.environ")

    full = _built_two_stage_model(
        monkeypatch, non_isothermal_model=non_isothermal_model
    )
    values_only = _built_two_stage_model(
        monkeypatch, non_isothermal_model=non_isothermal_model, values_only=True
    )

    def numbers(model):
        return [
            (variable.value, variable.lb, variable.ub, variable.fixed)
            for variable in model.m.model.component_data_objects(pyo.Var)
        ]

    assert numbers(values_only) == numbers(full)
    assert list(values_only.m.model.component_data_objects(pyo.Constraint)) == []
    assert values_only.m.objective is None


@pytest.mark.parametrize("non_isothermal_model", [False, True])
def test_a_values_only_model_builds_no_constraint_expressions(
    monkeypatch, non_isothermal_model
):
    # A values-only model keeps no constraints, so building their expressions
    # only to drop them was most of building an amalgamated network.
    from OpenPinch.analysis.heat_exchanger_networks.solver.pyomo_model import (
        PyomoModel,
    )

    built = []
    for name in ("Equation", "Equations"):
        method = getattr(PyomoModel, name)
        monkeypatch.setattr(
            PyomoModel,
            name,
            lambda self, expressions, method=method: (
                built.append(self) if not self.adds_constraints else None,
                method(self, expressions),
            )[1],
        )

    _built_two_stage_model(
        monkeypatch, non_isothermal_model=non_isothermal_model, values_only=True
    )

    assert built == []


def test_a_values_only_model_cannot_be_solved(monkeypatch):
    # With no constraints, a solver would return any values in the bounds.
    model = _built_two_stage_model(monkeypatch, values_only=True)

    with pytest.raises(RuntimeError, match="values-only"):
        model.optimise(print_output=False)


def test_refusing_a_values_only_solve_still_removes_its_run_directory(monkeypatch):
    # optimise always removes the model's run directory, which Couenne and
    # Ipopt configuration create for their option file.
    from OpenPinch.analysis.heat_exchanger_networks.models._base import (
        execution as base_execution,
    )

    model = _built_two_stage_model(monkeypatch, values_only=True)
    cleaned = []
    monkeypatch.setattr(base_execution, "cleanup_model", cleaned.append)

    with pytest.raises(RuntimeError, match="values-only"):
        model.optimise(print_output=False)

    assert cleaned == [model]


def test_a_disallowed_match_slot_holds_plain_numbers(monkeypatch):
    # Disallowed slots were fixed Pyomo parameters: about 14 million per
    # pulp mill design, each costly to build and to hand to HiGHS.
    z_allowed = [[[1, 1], [1, 1]], [[1, 0], [1, 1]]]
    model = _built_two_stage_model(monkeypatch, z_restriction=[z_allowed, None, None])

    slot = (1, 0, 1)
    for grid in (model.Q_r, model.theta_1, model.theta_2, model.z):
        i, j, k = slot
        assert grid[i][j][k].__class__ is float
        assert hasattr(grid[0][0][0], "is_variable_type")
    i, j, k = slot
    assert model.Q_r[i][j][k] == 0.0
    assert model.z[i][j][k] == 0.0
    assert model.theta_1[i][j][k] == pytest.approx(model.theta_1_by_period[0][i][j][k])


@pytest.mark.parametrize("non_isothermal_model", [False, True])
def test_adopting_a_network_with_an_added_match_opens_its_slots(
    monkeypatch, non_isothermal_model
):
    # A disallowed match's slots are plain numbers. Evolution adopts a
    # network that may add the match and then copies its values in, so the
    # slots must take them.
    z_allowed = [[[1, 1], [1, 1]], [[1, 0], [1, 1]]]
    model = _built_two_stage_model(
        monkeypatch,
        z_restriction=[z_allowed, None, None],
        non_isothermal_model=non_isothermal_model,
    )

    stagewise_evolution._open_added_match_slots(
        model, [[[1, 1], [1, 1]], [[1, 1], [1, 1]]]
    )

    grids = [model.Q_r, model.theta_1, model.theta_2, model.z]
    if non_isothermal_model:
        grids += [model.X, [list(row) for row in zip(*model.Y, strict=True)]]
    for grid in grids:
        slot = grid[1][0][1]
        _set_value(model, slot, 0.25)
        assert slot.value == pytest.approx(0.25)


def test_a_multiperiod_warm_start_leaves_a_removed_match_binary_at_zero(
    monkeypatch,
):
    # Evolution's minus move warm-starts the child from a parent that still
    # has the match on; the child's binary for it is the plain number 0.0.
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        warm_start,
    )

    parent = _built_two_stage_model(monkeypatch)
    for row in parent.z:
        for binaries in row:
            for binary in binaries:
                binary.set_value(1)
    z_allowed = [[[1, 1], [1, 1]], [[1, 0], [1, 1]]]
    child = _built_two_stage_model(monkeypatch, z_restriction=[z_allowed, None, None])

    warm_start._set_multiperiod_initial_values(child, parent)

    assert child.z[1][0][1] == 0.0
    assert child.z[0][0][0].value == pytest.approx(1.0)
