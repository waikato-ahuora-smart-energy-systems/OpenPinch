"""The rule that decides whether a notebook's declared result is empty."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import pytest

from tests.support import notebook_results
from tests.support.notebook_results import (
    by_period,
    is_empty,
    is_raw_output,
    unexplained_warnings,
    wrong_figures,
)


@pytest.mark.parametrize(
    ("value", "empty"),
    [
        (None, True),
        (False, True),
        (True, False),
        (0.0, True),
        (math.nan, True),
        (13.9, False),
        ("", True),
        ("water", False),
        ({}, True),
        ({"summer": None}, True),
        ({"summer": 2.0, "winter": None}, True),
        ({"summer": 2.0, "winter": 3.0}, False),
        ([], True),
        ([1.0, 2.0], False),
        (pd.DataFrame(), True),
        (pd.DataFrame({"work": [None, None]}), True),
        (pd.DataFrame({"work": [None, 2.0]}), False),
        (go.Figure(), True),
        (go.Figure(go.Scatter(x=[], y=[])), True),
        (go.Figure(go.Scatter(x=[1.0], y=[2.0])), False),
    ],
    ids=repr,
)
def test_a_result_is_empty_when_it_holds_nothing_to_read(value, empty):
    assert is_empty(value) is empty


def test_a_period_with_no_figure_reads_as_none():
    def output(*areas):
        return SimpleNamespace(targets=[SimpleNamespace(area=area) for area in areas])

    outputs = {"summer": output(None, 12.0), "winter": output(None)}

    assert by_period(outputs, "area") == {"summer": 12.0, "winter": None}


def test_a_result_object_is_refused_because_it_never_looks_empty():
    with pytest.raises(TypeError, match="name the figure to read from it"):
        is_empty(object())


def test_a_notebook_is_held_to_each_result_it_declares(monkeypatch):
    declared = {"99_cogeneration.ipynb": ("target.work", "table")}
    monkeypatch.setattr(notebook_results, "NOTEBOOK_RESULTS", declared)
    namespace = {"target": SimpleNamespace(work=None), "table": [1.0]}

    assert notebook_results.empty_results("99_cogeneration.ipynb", namespace) == [
        "target.work"
    ]


def test_a_warning_the_notebook_explains_is_not_a_stray_one(monkeypatch):
    monkeypatch.setitem(
        notebook_results.EXPECTED_WARNINGS, "a.ipynb", ("outside its range",)
    )
    stage, price = "stage 1 is outside its range", "Steam has no price"

    assert unexplained_warnings("a.ipynb", [stage, price, price]) == [price]
    assert unexplained_warnings("b.ipynb", [stage]) == [stage]


class _Diagram:
    # What a notebook shows is what the object draws, not a figure it holds.
    def __init__(self) -> None:
        self.points = list(range(500))

    def __repr__(self) -> str:
        return f"_Diagram({self.points})"

    def _ipython_display_(self) -> None: ...


@pytest.mark.parametrize(
    ("value", "raw"),
    [
        (pd.DataFrame({"work": range(500)}), False),
        (go.Figure(go.Scatter(x=list(range(500)), y=list(range(500)))), False),
        (_Diagram(), False),
        (SimpleNamespace(fig=go.Figure([go.Scatter(x=[1, 2])] * 20)), True),
        ("x" * 500, False),
        ({"work": 2.0}, False),
        ({"work": list(range(500))}, True),
        (SimpleNamespace(work=list(range(500))), True),
    ],
    ids=[
        "frame",
        "figure",
        "drawn",
        "holds a figure",
        "text",
        "small dict",
        "long dict",
        "object",
    ],
)
def test_a_long_object_dump_is_raw_output(value, raw):
    assert is_raw_output(value) is raw


def test_a_quoted_figure_must_be_in_the_text_and_match_the_run():
    text = "The target costs $246,000/y and recovers 5.2 MW."
    names = {"cost": 246_483.0, "recovery": 5.9}

    assert wrong_figures((("$246,000/y", "cost", 0.01),), text, names) == []
    assert wrong_figures((("5.2 MW", "recovery", 0.01),), text, names) == [
        "5.2 MW: the run gives 5.9"
    ]
    assert wrong_figures((("$250,000/y", "cost", 0.1),), text, names) == [
        "$250,000/y: not in the text"
    ]
