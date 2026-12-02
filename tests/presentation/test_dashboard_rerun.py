"""The dashboard keeps its widgets' state across Streamlit's reruns.

Streamlit reruns the app script on every interaction, so the documented
``app.py`` builds a new problem and zone each time. Every widget key held
``id(zone)``, which changed on each rerun, so the zone selector went back to
its first target and the save path and button did nothing (review finding
11). The unit tests' Streamlit stub ignores keys, so this runs the real one.
"""

from __future__ import annotations

from importlib.util import find_spec

import pytest

pytestmark = pytest.mark.skipif(
    find_spec("streamlit") is None, reason="Streamlit is not installed"
)

_APP = """
from OpenPinch import PinchProblem

problem = PinchProblem("basic_pinch.json")
problem.target.all_heat_integration()
problem.show_dashboard()
"""


def test_a_chosen_target_survives_the_rerun_that_follows(tmp_path):
    from streamlit.testing.v1 import AppTest

    app = tmp_path / "app.py"
    app.write_text(_APP)
    test = AppTest.from_file(str(app), default_timeout=300)
    test.run()
    selector = test.sidebar.selectbox[0]
    chosen = selector.options[-1]
    assert chosen != selector.value

    selector.select(chosen).run()

    assert test.sidebar.selectbox[0].value == chosen
