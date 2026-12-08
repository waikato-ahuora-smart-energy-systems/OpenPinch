"""Presentation edge cases (review finding 79, row 9.7b)."""

from __future__ import annotations

from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from OpenPinch.presentation.network_grid.geometry import build_grid_model


def _recovery(cold: str, stage: int, duty: float) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"R:H1-{cold}:S{stage}",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream=cold,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=stage,
        area=10.0,
        period_states=(
            HeatExchangerPeriodState(
                period_id="0", period_idx=0, duty=duty, active=True
            ),
        ),
    )


def test_a_recovery_exchanger_beyond_the_stage_count_is_drawn():
    # Stage 2 of a network with stage_count=1 was left off the diagram: 900
    # kW of recovery drew 600 (G-PRES-11).
    network = HeatExchangerNetwork(
        stage_count=1,
        exchangers=(_recovery("C1", 1, 600.0), _recovery("C2", 2, 300.0)),
    )

    model = build_grid_model(network)

    assert model.stages == (1, 2)
    assert sum(match.duty for match in model.recovery_matches) == 900.0


def test_a_problem_table_sheet_names_its_units(tmp_path):
    # The sheets carried no units, and stayed in kW and degC whatever the
    # Summary used (G-PRES-12).
    import openpyxl

    from OpenPinch import PinchProblem

    problem = PinchProblem("basic_pinch.json")
    problem.target.direct_heat_integration()
    workbook = openpyxl.load_workbook(
        problem.export_excel(tmp_path / "out.xlsx"), data_only=True
    )
    sheet = next(workbook[name] for name in workbook.sheetnames if "(Shifted)" in name)

    headers = [cell.value for cell in sheet[3]]
    units = dict(zip(headers, (cell.value for cell in sheet[2]), strict=True))
    assert units["T"] == "degC"
    assert units["ΔT"] == "K"
    assert units["ΣCP(hot)"] == "kW/K"
    assert units["H(net)"] == "kW"


def test_a_problem_table_sheet_keeps_full_precision(tmp_path):
    # Two-decimal rounding moved small CP and heat-flow values by more than
    # 5 % (G-PRES-12).
    import openpyxl
    import pytest

    from OpenPinch import PinchProblem
    from OpenPinch.presentation.reporting.problem_table import problem_table_frame

    problem = PinchProblem("basic_pinch.json")
    problem.target.direct_heat_integration()
    workbook = openpyxl.load_workbook(
        problem.export_excel(tmp_path / "out.xlsx"), data_only=True
    )
    zone = problem.master_zone
    target = next(iter(zone.targets.values()))
    sheet = next(
        workbook[title]
        for title in workbook.sheetnames
        if title.startswith(f"{zone.name} - ") and title.endswith("(Shifted)")
    )

    headers = [cell.value for cell in sheet[3]]
    column = headers.index("H(net)")
    written = [row[column].value for row in sheet.iter_rows(min_row=4)]
    expected = list(problem_table_frame(target.pt)["H(net)"])
    assert written == pytest.approx(expected, abs=1e-9)


def test_a_weighted_average_export_labels_its_problem_tables_with_their_period(
    tmp_path,
):
    # After an all-periods run and then a run of one period, the weighted
    # Summary sat beside that one period's problem tables with no period
    # label (G-PRES-13).
    import openpyxl

    from OpenPinch import PinchProblem
    from tests.application.test_commands_and_summaries import _payload

    problem = PinchProblem(
        _payload(PROBLEM_PERIOD_IDS=["lo", "hi"], PROBLEM_PERIOD_WEIGHTS=[0.5, 0.5])
    )
    problem.target.all_periods.direct_heat_integration()
    problem.target.direct_heat_integration(period_id="hi")

    workbook = openpyxl.load_workbook(
        problem.export_excel(tmp_path / "out.xlsx", include_weighted_average=True)
    )
    tables = [
        name for name in workbook.sheetnames if name.endswith(("(Shifted)", "(Real)"))
    ]

    assert tables
    assert all(name.startswith("_hi_ ") for name in tables)


def test_an_exported_stream_collection_reads_back_as_numbers(tmp_path):
    # It wrote "250.0 degC" and, for a stream of several periods,
    # "[236. 250. 260.] degC" (G-PRES-14).
    import csv

    from OpenPinch import PinchProblem
    from OpenPinch.presentation.reporting.stream_collection import (
        export_stream_collection,
    )

    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    streams = problem.hot_streams
    first = list(streams)[0]

    path = export_stream_collection(streams, "streams", output_dir=tmp_path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["name"] == first.name]

    assert [row["period_id"] for row in rows] == list(problem.period_ids)
    assert [float(row["t_supply"]) for row in rows] == list(
        first.supply_temperature.to("degC").period_values
    )


def test_balanced_film_resistance_columns_carry_resistance_units():
    # HTC_hot_balanced and HTC_cold_balanced hold (rCP * dT) / dH, a film
    # resistance, not a coefficient (Codex review of #702).
    from OpenPinch.presentation.reporting.problem_table import problem_table_unit

    assert problem_table_unit("HTC_hot_balanced") == "m^2*K/kW"
    assert problem_table_unit("HTC_cold_balanced") == "m^2*K/kW"


def test_streams_of_one_name_keep_their_own_values_in_the_csv(tmp_path):
    # Values keyed by name wrote the last stream's numbers on both rows
    # (Codex review of #702).
    import csv

    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection
    from OpenPinch.presentation.reporting.stream_collection import (
        export_stream_collection,
    )

    streams = StreamCollection()
    streams.add(
        Stream(name="H", supply_temperature=150, target_temperature=100, heat_flow=1),
        key="first",
    )
    streams.add(
        Stream(name="H", supply_temperature=180, target_temperature=120, heat_flow=1),
        key="second",
    )

    path = export_stream_collection(streams, "streams", output_dir=tmp_path)
    with path.open(newline="", encoding="utf-8") as handle:
        supplies = [float(row["t_supply"]) for row in csv.DictReader(handle)]

    assert sorted(supplies) == [150.0, 180.0]


def test_a_collection_of_several_periods_exports_a_row_per_period(tmp_path):
    # Scalar streams in a collection of two periods wrote one row each and no
    # period_id (Codex review of #702).
    import csv

    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection
    from OpenPinch.presentation.reporting.stream_collection import (
        export_stream_collection,
    )

    streams = StreamCollection()
    streams.add(
        Stream(name="H", supply_temperature=150, target_temperature=100, heat_flow=1)
    )
    streams.set_period_context(period_ids={"lo": 0, "hi": 1}, weights=[0.5, 0.5])

    path = export_stream_collection(streams, "streams", output_dir=tmp_path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["period_id"] for row in rows] == ["lo", "hi"]
    assert [float(row["t_supply"]) for row in rows] == [150.0, 150.0]


def test_period_rows_follow_the_collections_period_indices(tmp_path):
    # {"hi": 1, "lo": 0} labelled the rows by insertion order, so "hi" took
    # period 0's 150 C (Codex review of #702).
    import csv

    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection
    from OpenPinch.presentation.reporting.stream_collection import (
        export_stream_collection,
    )

    streams = StreamCollection()
    streams.add(
        Stream(
            name="H",
            supply_temperature=[150.0, 180.0],
            target_temperature=[100.0, 120.0],
            heat_flow=[1.0, 1.0],
        )
    )
    streams.set_period_context(period_ids={"hi": 1, "lo": 0}, weights=[0.5, 0.5])

    path = export_stream_collection(streams, "streams", output_dir=tmp_path)
    with path.open(newline="", encoding="utf-8") as handle:
        supply = {
            row["period_id"]: float(row["t_supply"]) for row in csv.DictReader(handle)
        }

    assert supply == {"lo": 150.0, "hi": 180.0}
