"""Every test runs in some CI lane.

The unit lane has Ipopt (``openpinch-solvers``) and HiGHS but no Couenne,
and the solver lane selects ``-m solver``, so a test gated on Couenne with
no ``solver`` mark ran in no lane: four instances of
``test_total_cost_prices_a_staged_heaters_area`` (review finding 71).
"""

from __future__ import annotations


def _gated_on_couenne(item) -> bool:
    for marker in item.iter_markers("skipif"):
        text = " ".join(str(arg) for arg in marker.args)
        text += " " + str(marker.kwargs.get("reason", ""))
        if "couenne" in text.lower():
            return True
    return False


def test_a_test_gated_on_couenne_carries_the_solver_mark(request):
    # The run's own items: in a lane that deselects the solver tests, any
    # left that need Couenne would only ever be skipped.
    unmarked = [
        item.nodeid
        for item in request.session.items
        if _gated_on_couenne(item) and item.get_closest_marker("solver") is None
    ]

    assert unmarked == []


def test_an_unknown_mark_stops_the_run(request):
    # A misspelt mark (``solvr``) is otherwise only a warning, and the test
    # it was meant to send to a lane runs in another or in none.
    assert request.config.getoption("strict_markers")
