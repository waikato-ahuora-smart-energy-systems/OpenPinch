"""Tests for energy-transfer diagram and surplus/deficit table helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.energy_transfer.cascade import (
    compile_temperature_intervals as _compile_temperature_intervals,
)
from OpenPinch.analysis.energy_transfer.cascade import (
    cross_pinch_flags as _cross_pinch_flags,
)
from OpenPinch.analysis.energy_transfer.cascade import (
    has_problem_table_values as _has_problem_table_values,
)
from OpenPinch.analysis.energy_transfer.cascade import (
    pinch_weights as _pinch_weights,
)
from OpenPinch.analysis.energy_transfer.cascade import (
    stack_cascades as _stack_cascades,
)
from OpenPinch.analysis.energy_transfer.cascade import (
    transpose_operation_cascades as _transpose_operation_cascades,
)
from OpenPinch.analysis.energy_transfer.diagram import (
    create_energy_transfer_diagram,
    create_heat_surplus_deficit_table,
)
from OpenPinch.analysis.energy_transfer.diagram import (
    empty_diagram as _empty_diagram,
)
from OpenPinch.analysis.energy_transfer.diagram import (
    get_base_problem_table as _get_base_problem_table,
)
from OpenPinch.analysis.energy_transfer.diagram import (
    operation_mode as _operation_mode,
)
from OpenPinch.analysis.energy_transfer.diagram import (
    operation_name as _operation_name,
)
from OpenPinch.analysis.energy_transfer.diagram import (
    pinch_temperatures as _pinch_temperatures,
)
from OpenPinch.analysis.energy_transfer.selection import (
    ensure_base_target as _ensure_energy_transfer_base_target,
)
from OpenPinch.analysis.energy_transfer.selection import (
    normalize_base_target_type as _normalize_energy_transfer_base_target_type,
)
from OpenPinch.analysis.energy_transfer.service import (
    run_energy_transfer_analysis_service,
)
from OpenPinch.domain.enums import GraphType, ProblemTableLabel, TargetType
from OpenPinch.domain.problem_table import ProblemTable


def _sample_problem_table() -> ProblemTable:
    # Consistent with the problem table: CP_NET = CP_cold - CP_hot and
    # H_NET = H_NET[0] - cumsum(dT * CP_NET). The top interval is hot-dominated.
    return ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.0, 100.0],
            ProblemTableLabel.CP_NET: [0.0, -1.0, 1.2],
            ProblemTableLabel.H_NET: [15.0, 65.0, 5.0],
        }
    )


def test_create_heat_surplus_deficit_table_reports_operation_delta_hnet():
    table = create_heat_surplus_deficit_table(_sample_problem_table())

    assert table == [
        {
            "temperature": 200.0,
            "interval": 0.0,
            "Process": 0.0,
            "total_delta_hnet": 0.0,
            "heat_surplus": 0.0,
            "heat_deficit": 0.0,
        },
        {
            "temperature": 150.0,
            "interval": 1.0,
            "Process": 50.0,
            "total_delta_hnet": 50.0,
            "heat_surplus": 50.0,
            "heat_deficit": 0.0,
        },
        {
            "temperature": 100.0,
            "interval": 2.0,
            "Process": -60.0,
            "total_delta_hnet": -60.0,
            "heat_surplus": 0.0,
            "heat_deficit": 60.0,
        },
    ]


def test_create_energy_transfer_diagram_builds_stacked_operation_profile():
    pt = _sample_problem_table()
    diagram = create_energy_transfer_diagram(pt)

    assert diagram["temperatures"] == [200.0, 150.0, 100.0]
    assert len(diagram["operations"]) == 1
    operation = diagram["operations"][0]
    assert operation["interval_heat"] == [50.0, -60.0]
    assert operation["cascade_heat"] == [15.0, 65.0, 5.0]
    assert operation["stacked_heat"] == [15.0, 65.0, 5.0]


def test_create_energy_transfer_diagram_prefers_the_unrounded_problem_table():
    # Audit M16: the saved GCC graph is rounded to 4 dp, which put the
    # pulp_mill Digestion cascade 8.3 kW off. The target's own table wins.
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.00004, 100.0],
            ProblemTableLabel.H_NET: [0.0, 25.0, -10.0],
        }
    )
    rounded_gcc = ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.0, 100.0],
            ProblemTableLabel.H_NET: [0.0, 25.0, -10.0],
        }
    )
    target = SimpleNamespace(
        zone_name="NestedUnit",
        type=TargetType.DI.value,
        pt=pt,
        graphs={GraphType.GCC.value: rounded_gcc},
        hot_utility_target=0.0,
        cold_utility_target=0.0,
    )

    diagram = create_energy_transfer_diagram([target])

    assert diagram["temperatures"] == [200.0, 150.00004, 100.0]


def test_create_energy_transfer_diagram_falls_back_to_the_saved_gcc_payload():
    gcc = ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.0, 100.0],
            ProblemTableLabel.H_NET: [0.0, 25.0, -10.0],
        }
    )
    target = SimpleNamespace(
        zone_name="NestedUnit",
        type=TargetType.DI.value,
        pt=None,
        graphs={GraphType.GCC.value: gcc},
        hot_utility_target=0.0,
        cold_utility_target=0.0,
    )

    diagram = create_energy_transfer_diagram([target])

    assert diagram["temperatures"] == [200.0, 150.0, 100.0]
    assert diagram["operations"][0]["name"] == "NestedUnit"
    assert diagram["operations"][0]["interval_heat"] == [25.0, -35.0]
    assert diagram["operations"][0]["cascade_heat"] == [0.0, 25.0, -10.0]


def test_empty_energy_transfer_inputs_return_empty_diagram_and_table():
    base_target = SimpleNamespace(
        name="Base",
        type=TargetType.DI.value,
        hot_pinch=120.0,
        cold_pinch=90.0,
    )

    diagram = create_energy_transfer_diagram([], base_target=base_target)

    assert diagram == _empty_diagram(base_target)
    assert (
        create_heat_surplus_deficit_table({"temperatures": [], "operations": []}) == []
    )


def test_energy_transfer_service_handles_period_context_and_error_paths():
    class FakeZone:
        def __init__(self):
            self.name = "Plant"
            self.config = None
            self.targets = {}
            self.subzones = {}
            self.period_ids = {"peak": 1}

        def add_target(self, target):
            self.targets[target.type] = target

    zone = FakeZone()
    target = SimpleNamespace(
        type=TargetType.DI.value,
        period_id="peak",
        period_idx=1,
    )
    zone.targets[TargetType.DI.value] = target

    result_target = SimpleNamespace(type=TargetType.ET.value)
    out = run_energy_transfer_analysis_service(
        zone,
        {"period_id": "peak"},
        refresh_services={},
        compute_func=lambda base_target, source_targets=None: result_target,
    )

    assert out is zone
    assert zone._selected_period_id == "peak"
    assert zone.targets[TargetType.ET.value] is result_target

    with pytest.raises(ValueError, match="Unsupported energy-transfer"):
        _normalize_energy_transfer_base_target_type("unsupported")

    with pytest.raises(RuntimeError, match="could not produce base target"):
        run_energy_transfer_analysis_service(
            FakeZone(),
            {"base_target_type": TargetType.II.value},
            refresh_services={
                TargetType.II.value: lambda target_zone, args=None: target_zone
            },
            compute_func=lambda base_target, source_targets=None: result_target,
        )

    with pytest.raises(RuntimeError, match="could not find a compatible target"):
        run_energy_transfer_analysis_service(
            FakeZone(),
            None,
            refresh_services={},
            compute_func=lambda base_target, source_targets=None: result_target,
        )


def test_the_diagram_says_why_it_cannot_stand_on_a_heat_pump():
    # The refusal named the target's type and not what is wrong with it.
    with pytest.raises(ValueError, match="leaves a machine's streams out"):
        _normalize_energy_transfer_base_target_type(TargetType.DHP.value)


def test_ensure_energy_transfer_base_target_reports_missing_and_stale_refreshes():
    zone = SimpleNamespace(
        name="Plant",
        config=None,
        targets={},
        subzones={},
        period_ids={"peak": 0},
    )

    assert (
        _ensure_energy_transfer_base_target(
            zone,
            target_type=TargetType.DI.value,
            refresh_args={},
            compare_args={},
            refresh_services={},
        )
        is None
    )
    assert (
        _ensure_energy_transfer_base_target(
            zone,
            target_type=TargetType.II.value,
            refresh_args={},
            compare_args={},
            refresh_services={TargetType.II.value: lambda target_zone, args=None: None},
        )
        is None
    )

    def stale_refresh(target_zone, args=None):
        target_zone.targets[TargetType.DI.value] = SimpleNamespace(
            type=TargetType.DI.value,
            period_id="off-peak",
        )

    assert (
        _ensure_energy_transfer_base_target(
            zone,
            target_type=TargetType.DI.value,
            refresh_args={"period_id": "peak"},
            compare_args={"period_id": "peak"},
            refresh_services={TargetType.DI.value: stale_refresh},
        )
        is None
    )


def test_energy_transfer_interval_helpers_handle_degenerate_and_one_point_tables():
    empty_pt = ProblemTable({ProblemTableLabel.T: [], ProblemTableLabel.H_NET: []})
    temperatures = _compile_temperature_intervals(
        [{"name": "Empty", "mode": "R", "pt": empty_pt}],
        base_table=None,
    )
    assert temperatures.size == 0

    one_point = ProblemTable(
        {ProblemTableLabel.T: [200.0], ProblemTableLabel.H_NET: [25.0]}
    )
    names, modes, interval_heat, cascades = _transpose_operation_cascades(
        [{"name": "One", "mode": "R", "pt": one_point}],
        np.array([200.0, 150.0]),
    )

    assert names == ["One"]
    assert modes == ["R"]
    np.testing.assert_allclose(interval_heat, np.array([[0.0]]))
    np.testing.assert_allclose(cascades, np.array([[25.0, 25.0]]))


def test_energy_transfer_pinch_sorting_and_stack_helpers_cover_edge_branches():
    weights = _pinch_weights(
        np.array([200.0, 120.0, 60.0]),
        hot_pinch=150.0,
        cold_pinch=90.0,
    )
    assert weights[0] < 1.0
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] < 1.0

    crosses = _cross_pinch_flags(
        np.array([[0.0, 5.0, 0.0], [0.0, 0.0, 0.0]]),
        np.array([180.0, 120.0, 80.0]),
        hot_pinch=130.0,
        cold_pinch=90.0,
    )
    np.testing.assert_array_equal(crosses, np.array([True, False]))
    np.testing.assert_array_equal(_stack_cascades(np.array([])), np.array([]))


def test_energy_transfer_target_naming_modes_and_problem_table_guards():
    assert _pinch_temperatures(
        SimpleNamespace(hot_pinch=140.0, cold_pinch=None),
        base_table=None,
    ) == (140.0, None)
    assert _operation_name(
        SimpleNamespace(zone_name=None, name=None, type=TargetType.DI.value), 2
    ) == ("Operation 3")
    assert (
        _operation_name(
            SimpleNamespace(
                zone_name="Plant/Direct Integration", type=TargetType.DI.value
            ),
            0,
        )
        == "Plant"
    )
    assert _operation_mode(SimpleNamespace(hot_utility_target=1.0)) == "H"
    assert (
        _operation_mode(
            SimpleNamespace(hot_utility_target=0.0, cold_utility_target=2.0)
        )
        == "C"
    )

    with pytest.raises(TypeError, match="requires a base target"):
        _get_base_problem_table(SimpleNamespace(pt=None))

    class MissingColumnTable:
        def __getitem__(self, column):
            raise KeyError(column)

    assert (
        _has_problem_table_values(MissingColumnTable(), ProblemTableLabel.H_NET)
        is False
    )
    invalid_pt = ProblemTable({ProblemTableLabel.T: [100.0, 80.0]})
    assert _has_problem_table_values(invalid_pt, ProblemTableLabel.H_NET) is False
    nan_pt = ProblemTable({ProblemTableLabel.H_NET: [np.nan, np.nan]})
    assert _has_problem_table_values(nan_pt, ProblemTableLabel.H_NET) is False


def test_cp_net_and_interpolation_branches_give_the_same_cascade():
    with_cp = _sample_problem_table()
    without_cp = ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.0, 100.0],
            ProblemTableLabel.H_NET: [15.0, 65.0, 5.0],
        }
    )
    temperatures = np.array([200.0, 175.0, 150.0, 100.0])

    results = [
        _transpose_operation_cascades(
            [{"name": "Process", "mode": "R", "pt": table}], temperatures
        )
        for table in (with_cp, without_cp)
    ]

    np.testing.assert_allclose(results[0][2], results[1][2])
    np.testing.assert_allclose(results[0][3], results[1][3])
    np.testing.assert_allclose(results[0][2], [[25.0, 25.0, -60.0]])


def test_real_problem_table_labels_hot_dominated_interval_as_surplus():
    from OpenPinch.analysis.targeting.cascade import get_process_heat_cascade
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    hot = StreamCollection()
    hot.add(
        Stream(
            "H1", supply_temperature=200.0, target_temperature=150.0, heat_flow=100.0
        )
    )
    cold = StreamCollection()
    cold.add(
        Stream("C1", supply_temperature=50.0, target_temperature=100.0, heat_flow=60.0)
    )
    pt = get_process_heat_cascade(hot_streams=hot, cold_streams=cold, is_shifted=False)

    for table in (
        pt,
        ProblemTable(
            {
                ProblemTableLabel.T: pt[ProblemTableLabel.T],
                ProblemTableLabel.H_NET: pt[ProblemTableLabel.H_NET],
            }
        ),
    ):
        rows = create_heat_surplus_deficit_table(table)
        by_temperature = {row["temperature"]: row for row in rows}
        # 200 -> 150 is hot only (surplus); 100 -> 50 is cold only (deficit).
        assert by_temperature[150.0]["heat_surplus"] == pytest.approx(100.0)
        assert by_temperature[150.0]["heat_deficit"] == pytest.approx(0.0)
        assert by_temperature[50.0]["heat_deficit"] == pytest.approx(60.0)
        assert by_temperature[50.0]["heat_surplus"] == pytest.approx(0.0)
