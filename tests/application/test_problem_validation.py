"""Validation edge-case tests for problem input reporting."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application._problem.input import semantics, validation
from OpenPinch.contracts.input import TargetInput
from OpenPinch.domain.value import Value
from tests.support.paths import FIXTURES_ROOT

FIXTURE_PATH = FIXTURES_ROOT / "problem_validation_cases.json"


@pytest.fixture(scope="module")
def validation_cases() -> dict[str, dict]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_validate_problem_inputs_reports_schema_semantic_and_success_cases(
    validation_cases,
):
    valid = validation.validate_problem_inputs(validation_cases["valid_problem"])
    assert isinstance(valid, TargetInput)

    with pytest.raises(ValueError, match="At least one stream"):
        validation.validate_problem_inputs(validation_cases["empty_stream_problem"])

    with pytest.raises(ValueError, match="Input validation failed"):
        validation.validate_problem_inputs(validation_cases["schema_invalid_problem"])


def test_validation_report_and_warning_semantics(validation_cases):
    assert (
        validation.build_validation_context("not a mapping", source_kind="json") == {}
    )

    report = validation.build_validation_report(validation_cases["warning_problem"])
    assert report.valid is True
    assert [issue.severity for issue in report.issues] == ["warning", "warning"]

    validated = TargetInput.model_validate(validation_cases["warning_problem"])
    with pytest.warns(UserWarning, match="warning"):
        validation.validate_problem_semantics(validated, context={})


def test_validation_warning_carries_its_issues(validation_cases):
    data = validation_cases["warning_problem"]
    validated = TargetInput.model_validate(data)
    context = validation.build_validation_context(data, source_kind="json")

    with pytest.warns(validation.InputValidationWarning) as caught:
        validation.validate_problem_semantics(validated, context=context)

    report = validation.build_validation_report(data)
    assert caught[0].message.issues == report.issues


@pytest.mark.parametrize(
    ("t_supply", "path", "message"),
    [
        ("warm", "streams[0].t_supply", "unable to parse string as a number"),
        (
            {"value": "warm", "unit": "degC"},
            "streams[0].t_supply.value",
            "unable to parse string as a number",
        ),
        (
            {"values": [20.0, "warm"], "unit": "degC"},
            "streams[0].t_supply.values[1]",
            "unable to parse string as a number",
        ),
    ],
)
def test_validation_report_gives_one_issue_for_a_bad_union_field(
    t_supply, path, message
):
    payload = {
        "streams": [
            {
                "zone": "Site",
                "name": "H1",
                "t_supply": t_supply,
                "t_target": 40.0,
                "heat_flow": 100.0,
            }
        ],
        "utilities": [],
    }

    issues = validation.build_validation_report(payload).issues

    assert [(issue.path, issue.field) for issue in issues] == [
        (path, path.removeprefix("streams[0].").replace("[1]", ".1"))
    ]
    assert message in issues[0].message
    assert issues[0].record_label == "Stream 1 'H1'"


_BOGUS = {"value": 150.0, "unit": "bogus"}


@pytest.mark.parametrize(
    ("thermal", "path"),
    [
        (
            {"t_supply": _BOGUS, "t_target": 40.0, "heat_flow": 100.0},
            "streams[0].t_supply",
        ),
        (
            {
                "segments": [
                    {"t_supply": _BOGUS, "t_target": 60.0, "heat_flow": 50.0},
                    {"t_supply": 60.0, "t_target": 40.0, "heat_flow": 50.0},
                ]
            },
            "streams[0].segments[0].t_supply",
        ),
        (
            {
                "profile": {
                    "points": [
                        {"temperature": _BOGUS, "cumulative_heat": 0.0},
                        {"temperature": 40.0, "cumulative_heat": 100.0},
                    ]
                }
            },
            "streams[0].profile.points[0].temperature",
        ),
    ],
    ids=["stream", "segment", "profile"],
)
def test_validation_report_gives_an_issue_for_an_undefined_unit(thermal, path):
    stream = {"zone": "Site", "name": "H1", "dt_cont": 10.0, "htc": 1.0}
    payload = {"streams": [stream | thermal], "utilities": []}

    report = validation.build_validation_report(payload)

    assert report.valid is False
    assert any(
        issue.path == path and "bogus" in issue.message for issue in report.issues
    )


@pytest.mark.parametrize(
    ("thermal", "path"),
    [
        (
            {
                "t_supply": 150.0,
                "t_target": 40.0,
                "heat_flow": {"value": 100.0, "unit": "1/0"},
            },
            "streams[0].heat_flow",
        ),
        (
            {
                "segments": [
                    {
                        "t_supply": {"value": 150.0, "unit": "1/0"},
                        "t_target": 60.0,
                        "heat_flow": 50.0,
                    },
                    {"t_supply": 60.0, "t_target": 40.0, "heat_flow": 50.0},
                ]
            },
            "streams[0].segments[0].t_supply",
        ),
        (
            {
                "profile": {
                    "points": [
                        {
                            "temperature": {"value": 150.0, "unit": "1/0"},
                            "cumulative_heat": 0.0,
                        },
                        {"temperature": 40.0, "cumulative_heat": 100.0},
                    ]
                }
            },
            "streams[0].profile.points[0].temperature",
        ),
    ],
    ids=["stream", "segment", "profile"],
)
def test_a_unit_that_divides_by_zero_is_a_validation_issue(thermal, path):
    # Review finding 73 (E-PKG-3): pint evaluates "1/0" and raised
    # ZeroDivisionError out of validate on every unit-carrying field.
    stream = {"zone": "Site", "name": "H1", "dt_cont": 10.0, "htc": 1.0}
    payload = {"streams": [stream | thermal], "utilities": []}

    report = validation.build_validation_report(payload)

    assert report.valid is False
    assert any(issue.path == path and "1/0" in issue.message for issue in report.issues)


def test_validation_report_rejects_duplicate_sibling_zone_names():
    stream = {"name": "H1", "t_supply": 150.0, "t_target": 40.0, "heat_flow": 100.0}
    payload = {
        "streams": [stream | {"zone": "Area"}],
        "utilities": [],
        "zone_tree": {
            "name": "Site",
            "type": "Site",
            "children": [
                {"name": "Area", "type": "Process Zone"},
                {"name": "Area", "type": "Process Zone"},
            ],
        },
    }

    report = validation.build_validation_report(payload)

    assert report.valid is False
    assert any(
        issue.path.startswith("zone_tree.children")
        and "Duplicate zone name 'Area'" in issue.message
        for issue in report.issues
    )


def test_validation_report_rejects_discontinuous_segmented_utility_before_loading():
    payload = {
        "streams": [
            {
                "zone": "Site",
                "name": "C1",
                "t_supply": 20.0,
                "t_target": 80.0,
                "heat_flow": 60.0,
            }
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "segments": [
                    {
                        "t_supply": 300.0,
                        "t_target": 250.0,
                        "heat_flow": 50.0,
                    },
                    {
                        "t_supply": 240.0,
                        "t_target": 200.0,
                        "heat_flow": 40.0,
                    },
                ],
            }
        ],
    }

    report = validation.build_validation_report(payload)

    assert report.valid is False
    assert any(
        issue.path == "utilities[0].segments[1].t_supply"
        and "previous segment" in issue.message
        for issue in report.issues
    )
    with pytest.raises(
        ValueError,
        match=r"utilities\[0\]\.segments\[1\]\.t_supply",
    ):
        validation.validate_problem_inputs(payload)


def test_validation_report_rejects_segmented_parent_aggregate_mismatch():
    payload = {
        "streams": [
            {
                "zone": "Site",
                "name": "H1",
                "t_supply": 200.0,
                "t_target": 100.0,
                "heat_flow": 999.0,
                "segments": [
                    {
                        "t_supply": 200.0,
                        "t_target": 150.0,
                        "heat_flow": 50.0,
                    },
                    {
                        "t_supply": 150.0,
                        "t_target": 100.0,
                        "heat_flow": 100.0,
                    },
                ],
            }
        ],
        "utilities": [],
    }

    report = validation.build_validation_report(payload)

    assert report.valid is False
    assert any(
        issue.path == "streams[0].heat_flow"
        and "authoritative profile" in issue.message
        for issue in report.issues
    )
    with pytest.raises(ValueError, match=r"streams\[0\]\.heat_flow"):
        validation.validate_problem_inputs(payload)


def test_schema_error_formatting_and_record_context_helpers():
    context = {
        "streams": [
            {"name": "", "row": 4, "sheet": "Streams"},
        ],
        "utilities": [
            {"name": "Steam", "entry": "utilities[0]"},
        ],
    }

    assert "Field 'options.bad'" in validation.format_single_validation_error(
        {"loc": ("options", "bad"), "msg": "Bad option"},
        problem_data={},
        context=context,
    )
    assert validation.path_from_loc((0, "name")) == "[0].name"
    assert validation.validation_record_label(None, None, context) is None
    assert validation.validation_record_label("streams", 0, context) == "Stream 1"
    assert validation.lookup_record_context({}, "streams", 3) == {
        "index": 3,
        "section": "streams",
    }
    assert validation.describe_record("streams", 0, context["streams"][0]) == (
        "Stream 1 (Streams row 4)"
    )
    assert validation.describe_record("utilities", 0, context["utilities"][0]) == (
        "Utility 1 'Steam' (entry utilities[0])"
    )
    schema_report = validation.build_validation_report(
        {"streams": "not a list", "utilities": []}
    )
    assert schema_report.valid is False
    assert schema_report.issues[0].severity == "error"
    assert (
        validation.build_validation_context(
            {"streams": "not a list"},
            source_kind="json",
        )
        == {}
    )
    issue = validation.schema_issue_to_view(
        {"loc": ("streams", 2, "t_supply"), "msg": "Missing field"},
        context={"streams": [{"name": "H1"}]},
    )
    assert issue.path == "streams[2].t_supply"
    assert issue.field == "t_supply"
    assert issue.record_label == "Stream 3"
    assert validation.path_from_loc(("streams", 0, "name")) == "streams[0].name"
    assert validation._build_record_context(
        "streams",
        0,
        {"name": "H1", "zone": "Site"},
        source_kind="excel",
    ) == {
        "index": 0,
        "section": "streams",
        "name": "H1",
        "zone": "Site",
        "sheet": "Stream Data",
        "row": 3,
    }
    assert (
        validation._build_record_context(
            "utilities",
            0,
            {"name": "Steam"},
            source_kind="json",
        )["entry"]
        == 1
    )


def test_value_coercion_and_missing_raw_value_edges():
    record = SimpleNamespace(t_supply={"value": 10.0, "unit": "not-a-unit"})
    values, issues = semantics._coerce_validation_values(
        record,
        section="streams",
        record_index=0,
        record_label="Stream 1",
        field_names=("t_supply",),
        optional_field_names=(),
        config={},
    )

    assert values["t_supply"] is None
    assert issues[0].path == "streams[0].t_supply"

    class DumpValue:
        def model_dump(self, *, mode):
            assert mode == "python"
            return {"values": [None, None]}

    assert semantics._raw_value_is_missing(None) is True
    assert semantics._raw_value_is_missing(DumpValue()) is True
    assert semantics._raw_value_is_missing({"value": None}) is True
    assert semantics._raw_value_is_missing({"values": None}) is True
    assert semantics._raw_value_is_missing({"values": [None, None]}) is True
    assert semantics._raw_value_is_missing({}) is False
    assert semantics._raw_value_is_missing(12.0) is False

    optional_values, optional_issues = semantics._coerce_validation_values(
        SimpleNamespace(dt_cont={"value": None}),
        section="streams",
        record_index=0,
        record_label="Stream 1",
        field_names=("dt_cont",),
        optional_field_names=("dt_cont",),
        config={},
    )
    assert optional_values["dt_cont"] is None
    assert optional_issues == []


def test_stream_value_state_validation_edges():
    values = {
        "t_supply": Value([None, float("nan"), 100.0], "degC"),
        "t_target": Value([10.0, 20.0, 100.0], "degC"),
        "heat_flow": Value([1.0, 2.0, 3.0], "kW"),
        "dt_cont": Value([1.0, 2.0, 3.0], "delta_degC"),
        "htc": Value([1.0, 2.0, 3.0], "kW/m^2/K"),
    }

    issues = semantics._validate_stream_record_states(
        values,
        section="streams",
        record_index=0,
        record_label="Stream 1",
        period_ids=("a", "b", "c"),
    )

    assert any("must differ" in issue.message for issue in issues)
    assert (
        semantics._validate_stream_record_states(
            {"t_supply": None, "t_target": values["t_target"]},
            section="streams",
            record_index=0,
            record_label="Stream 1",
            period_ids=("a", "b", "c"),
        )
        == []
    )


def test_stream_classification_and_utility_state_edges():
    class PeriodValues:
        def __init__(self, values):
            self.period_values = values

        def __getitem__(self, index):
            return self.period_values[index]

    values = {
        "t_supply": PeriodValues([None, float("nan"), 110.0, 20.0]),
        "t_target": PeriodValues([10.0, 20.0, 50.0, 80.0]),
        "heat_flow": Value([1.0, 1.0, 1.0, 1.0], "kW"),
        "dt_cont": Value([1.0, 1.0, 1.0, 1.0], "delta_degC"),
        "htc": Value([1.0, 1.0, 1.0, 1.0], "kW/m^2/K"),
    }

    issues = semantics._validate_stream_record_states(
        values,
        section="streams",
        record_index=0,
        record_label="Stream 1",
        period_ids=("a", "b", "c", "d"),
    )
    utility_issues = semantics._validate_utility_record_states(
        {
            "t_supply": Value([180.0, 181.0], "degC"),
            "t_target": Value([120.0, 121.0], "degC"),
            "dt_cont": Value([1.0, 1.0], "delta_degC"),
            "price": Value([1.0, 1.0], "USD/kWh"),
            "heat_flow": Value([1.0, 1.0], "kW"),
            "htc": Value([1.0, 1.0], "kW/m^2/K"),
        },
        section="utilities",
        record_index=0,
        record_label="Utility 1",
        period_ids=("a", "b"),
    )

    assert any("classify consistently" in issue.message for issue in issues)
    assert utility_issues == []


def test_finiteness_non_negative_and_period_suffix_helpers():
    class PeriodValues:
        def __init__(self, values):
            self.period_values = values

        def __getitem__(self, index):
            return self.period_values[index]

    finite_issues = semantics._validate_value_finiteness(
        PeriodValues([None, float("inf"), 1.0]),
        section="streams",
        record_index=0,
        record_label="Stream 1",
        field_name="heat_flow",
    )
    non_negative_issues = semantics._validate_non_negative_states(
        PeriodValues([None, float("inf"), -1.0, 0.0]),
        section="streams",
        record_index=0,
        record_label="Stream 1",
        field_name="heat_flow",
        severity="error",
        message="Value must be non-negative.",
    )

    # Without declared period ids, the positional index is the only label.
    assert finite_issues[0].message == "Value must be finite for period_id '1'."
    assert non_negative_issues[0].message == (
        "Value must be non-negative for period_id '2'."
    )
    assert semantics._period_suffix(None) == ""
    assert semantics._with_period_suffix("No period.", None) == "No period."

    labelled_issues = semantics._validate_non_negative_states(
        PeriodValues([None, float("inf"), -1.0, 0.0]),
        section="streams",
        record_index=0,
        record_label="Stream 1",
        field_name="heat_flow",
        severity="error",
        message="Value must be non-negative.",
        period_ids=("base", "winter", "summer", "shutdown"),
    )
    assert labelled_issues[0].message == (
        "Value must be non-negative for period_id 'summer'."
    )


def test_semantic_issues_report_declared_non_numeric_period_ids():
    problem = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Zone A",
                    "name": "H1",
                    "t_supply": {"values": [150.0, 140.0, 130.0], "unit": "degC"},
                    "t_target": {"values": [60.0, 140.0, 50.0], "unit": "degC"},
                    "heat_flow": {"values": [100.0, 90.0, -5.0], "unit": "kW"},
                    "dt_cont": 10.0,
                    "htc": 1.0,
                }
            ],
            "utilities": [],
            "options": {"PROBLEM_PERIOD_IDS": ["winter", "summer", "shutdown"]},
        }
    )

    messages = [
        issue.message for issue in semantics.semantic_issues(problem, context={})
    ]

    assert any(
        message.startswith(
            "Supply and target temperatures must differ for period_id 'summer'."
        )
        for message in messages
    )
    assert "Value must be non-negative for period_id 'shutdown'." in messages
    assert not any("period_id '1'" in message for message in messages)
    assert not any("period_id '2'" in message for message in messages)


def _price_issues(utility_type: str, price: float, **extra) -> list[str]:
    data = {
        "streams": [
            {
                "zone": "Site",
                "name": "H1",
                "t_supply": 150.0,
                "t_target": 60.0,
                "heat_flow": 100.0,
                "dt_cont": 5.0,
                "htc": 1.0,
            }
        ],
        "utilities": [
            {
                "name": "LP",
                "type": utility_type,
                "t_supply": 125.0,
                "t_target": 124.0,
                "dt_cont": 5.0,
                "price": price,
                **extra,
            }
        ],
    }
    report = validation.build_validation_report(data)
    return [issue.path for issue in report.issues if "price" in issue.path]


def test_a_cold_utility_credit_price_passes_validation_silently():
    """A negative price on a cold utility is a credit for heat it takes
    (steam raised), which site design supports; it is not warned of. A
    negative hot utility price is still warned of."""
    assert _price_issues("Cold", -50.0) == []
    assert _price_issues("Hot", -50.0) == ["utilities[0].price"]


def test_a_steam_main_with_an_export_price_passes_validation_silently():
    """The guide gives a main a negative price for the steam it exports."""
    assert _price_issues("Both", -10.0) == []


def test_a_profiled_cold_utility_credit_price_still_warns():
    """A segmented utility's profile takes non-negative prices only, so a
    credit on one is still warned of."""
    segments = [
        {"t_supply": 125.0, "t_target": 124.5, "heat_flow": 1.0, "htc": 1.0},
        {"t_supply": 124.5, "t_target": 124.0, "heat_flow": 1.0, "htc": 1.0},
    ]
    issues = _price_issues("Cold", -50.0, segments=segments)
    assert "utilities[0].price" in issues


def _isothermal_errors(**stream) -> list:
    data = {
        "streams": [
            {
                "zone": "P",
                "name": "Steam cond",
                "t_supply": 120.0,
                "t_target": 120.0,
                "heat_flow": 1000.0,
                **stream,
            },
            {
                "zone": "P",
                "name": "C",
                "t_supply": 20.0,
                "t_target": 90.0,
                "heat_flow": 700.0,
            },
        ],
        "utilities": [],
    }
    report = validation.build_validation_report(data)
    return [issue for issue in report.issues if issue.severity == "error"]


def test_a_stream_at_one_temperature_whose_enthalpy_falls_is_accepted():
    """A condenser at 120 degC was refused (review finding 12); its falling
    enthalpy says it gives heat, so it is a hot stream."""
    assert _isothermal_errors(h_supply=2706.0, h_target=503.8) == []


def test_a_stream_at_one_temperature_without_enthalpies_says_how_to_give_one():
    """Nothing else says whether it condenses or boils, so it is still
    refused, but the message says what would be accepted."""
    [issue] = _isothermal_errors()
    assert "h_supply and h_target" in issue.message


def _direction_issues(utility_type: str, t_supply: float, t_target: float) -> list:
    data = {
        "streams": [
            {
                "zone": "Site",
                "name": "H1",
                "t_supply": 150.0,
                "t_target": 60.0,
                "heat_flow": 100.0,
            }
        ],
        "utilities": [
            {
                "name": "CW",
                "type": utility_type,
                "t_supply": t_supply,
                "t_target": t_target,
                "price": 5.0,
            }
        ],
    }
    report = validation.build_validation_report(data)
    return [issue for issue in report.issues if issue.path.endswith("t_supply")]


def test_a_utility_whose_temperatures_run_against_its_type_is_refused():
    """Cooling water 15 to 25 degC typed Hot would be turned round and serve
    nothing; it is refused, naming the type and the way it runs."""
    issues = _direction_issues("Hot", 15.0, 25.0)
    assert [issue.severity for issue in issues] == ["error"]
    assert "A Hot utility cools from t_supply to t_target" in issues[0].message


_WARMING_IN_PIECES = {
    "segments": [
        {"t_supply": 15.0, "t_target": 20.0, "heat_flow": 1.0},
        {"t_supply": 20.0, "t_target": 25.0, "heat_flow": 1.0},
    ],
    "profile": {
        "points": [
            {"cumulative_heat": 0.0, "temperature": 15.0},
            {"cumulative_heat": 1.0, "temperature": 20.0},
            {"cumulative_heat": 2.0, "temperature": 25.0},
        ]
    },
}


@pytest.mark.parametrize("form", ["segments", "profile"])
def test_a_utility_in_pieces_that_runs_against_its_type_is_refused(form):
    """Cooling water 15 to 25 degC typed Hot loaded in either form, and the
    default cooler took its 500 kW at 50 $/h instead of 1 $/h."""

    def case(utility_type):
        return {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 150.0,
                    "t_target": 60.0,
                    "heat_flow": 500.0,
                }
            ],
            "utilities": [
                {
                    "name": "CW",
                    "type": utility_type,
                    "price": 2.0,
                    form: _WARMING_IN_PIECES[form],
                }
            ],
        }

    target = PinchProblem(case("Cold")).target.direct_heat_integration()
    assert target.utility_cost == pytest.approx(1.0)
    with pytest.raises(ValueError, match="CW.*A Hot utility cools"):
        PinchProblem(case("Hot"))


def test_the_direction_check_leaves_unequal_period_lengths_to_their_own_issue():
    """Two supply temperatures against three targets cannot be compared; the
    report says so rather than raising (review of #809)."""
    issues = _direction_issues(
        "Hot",
        {"values": [15.0, 15.0], "unit": "degC"},
        {"values": [25.0, 25.0, 25.0], "unit": "degC"},
    )
    assert not any("utility cools" in issue.message for issue in issues)
