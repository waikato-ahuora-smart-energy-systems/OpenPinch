"""A unit the plant already has on a pair ``HENS_FORBIDDEN_MATCHES`` names.

Synthesis keeps the pairs the option names out of a network, and a retrofit
proposes none of them. What is installed stays, and one warning names it.
"""

from __future__ import annotations

import warnings

import pytest

from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    EXISTING,
    levels_problem,
    solvers_available,
)

FORBIDDEN = {"HENS_FORBIDDEN_MATCHES": [["H1", "C1"], ["H1", "CW"]]}


def _forbidden_warnings(solve, *args, **kwargs) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solve(*args, **kwargs)
    messages = [str(w.message) for w in caught]
    return [m for m in messages if "HENS_FORBIDDEN_MATCHES" in m]


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not solvers_available(), reason="needs ipopt")
def test_a_retrofit_names_the_installed_units_on_forbidden_pairs():
    (message,) = _forbidden_warnings(
        levels_problem().design.retrofit,
        EXISTING,
        max_modifications=0,
        options=FORBIDDEN,
    )

    # The steam heater E2 is on no listed pair.
    assert "E1 (H1 to C1), E3 (H1 to CW)" in message
    assert "E2" not in message


@pytest.mark.parametrize("method", ["retrofit", "optimise_duties"])
def test_a_list_with_an_unknown_stream_is_refused_as_synthesis_refuses_it(method):
    options = {"HENS_FORBIDDEN_MATCHES": [["H9", "C1"]]}

    with pytest.raises(ValueError) as refused:
        getattr(levels_problem().design, method)(EXISTING, options=options)

    assert str(refused.value) == (
        "HENS_FORBIDDEN_MATCHES: 'H9' is not a hot stream or hot utility of "
        "this problem."
    )


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not solvers_available(), reason="needs ipopt")
@pytest.mark.parametrize(
    "settings",
    [
        {"objective": "utility"},
        {"objective": "area", "max_hot_utility": 250.0},
        {"objective": "cost"},
        {"objective": "rating"},
    ],
    ids=lambda settings: settings["objective"],
)
def test_a_duty_optimisation_names_them_too(settings):
    messages = _forbidden_warnings(
        levels_problem().design.optimise_duties, EXISTING, options=FORBIDDEN, **settings
    )

    assert len(messages) == 1
    assert "E1 (H1 to C1), E3 (H1 to CW)" in messages[0]
