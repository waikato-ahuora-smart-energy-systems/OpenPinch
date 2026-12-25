"""The rule that decides whether a notebook's declared result is empty."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import pytest

from tests.support import notebook_results
from tests.support.notebook_results import by_period, is_empty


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
