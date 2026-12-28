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


def test_a_multiperiod_case_renders(tmp_path):
    # Each utility's heat flow is a value per period, and the utility cards
    # formatted it as one number: "Cannot convert multiperiod Value to
    # float" on every multiperiod case (review finding 62).
    from streamlit.testing.v1 import AppTest

    app = tmp_path / "app.py"
    app.write_text(
        _APP.replace(
            "basic_pinch.json", "crude_preheat_train_multiperiod.json"
        ).replace("integration()", 'integration(period_id="turndown")')
    )
    test = AppTest.from_file(str(app), default_timeout=300)

    test.run()

    assert [error.value for error in test.exception] == []


def test_the_dashboard_opens_after_an_all_periods_run(tmp_path):
    # It refused a problem with only an all-periods run: "No target analysis
    # is available" (review finding 33). Each period's targets are shown, the
    # period chosen in the sidebar.
    from streamlit.testing.v1 import AppTest

    app = tmp_path / "app.py"
    multiperiod = _APP.replace(
        "basic_pinch.json", "crude_preheat_train_multiperiod.json"
    )
    app.write_text(
        multiperiod.replace(
            "problem.target.all_heat_integration()",
            "problem.target.all_periods.all_heat_integration()",
        )
    )
    test = AppTest.from_file(str(app), default_timeout=300)

    test.run()

    assert [error.value for error in test.exception] == []
    labels = [selector.label for selector in test.sidebar.selectbox]
    assert labels[0] == "Select period"


def test_heat_flows_in_mw_keep_their_value(tmp_path):
    # With OUTPUT_UNIT_HEAT_FLOW="MW" the overview printed 0.75, 1.00 and
    # 5.15 MW as "1 MW", "1 MW" and "5 MW" (review finding 62).
    import html
    import re

    from streamlit.testing.v1 import AppTest

    app = tmp_path / "app.py"
    app.write_text(
        _APP.replace(
            "problem.target",
            'problem.update_options({"OUTPUT_UNIT_HEAT_FLOW": "MW"})\nproblem.target',
        )
    )
    test = AppTest.from_file(str(app), default_timeout=300)

    test.run()

    text = html.unescape("\n".join(m.value for m in test.sidebar.markdown))
    metrics = dict(
        re.findall(
            r'op-metric-label">([^<]+)</div>\s*<div class="op-metric-value">\s*'
            r"([^<]+?)\s*</div>",
            text,
        )
    )
    assert metrics["Hot utility"].replace("\xa0", " ") == "0.75 MW"
    assert metrics["Heat recovery"].replace("\xa0", " ") == "5.15 MW"


def test_two_dashboards_on_one_page_are_told_apart_by_their_keys(tmp_path):
    # Keyed by the zone's address alone, two problems whose root zones share
    # a name would register the same widgets (raised by the review of #600).
    from streamlit.testing.v1 import AppTest

    app = tmp_path / "app.py"
    app.write_text(
        _APP.replace(
            "problem.show_dashboard()",
            'problem.show_dashboard(key="first")\nproblem.show_dashboard(key="second")',
        )
    )
    test = AppTest.from_file(str(app), default_timeout=300)

    test.run()

    assert [error.value for error in test.exception] == []
    assert len(test.sidebar.selectbox) == 2
