"""Targets with ``include_subzones=True`` on a region and on a community."""

import pytest

from OpenPinch import PinchProblem


def _two_sites(level: str) -> PinchProblem:
    """``level`` over the sites S1 (processes A and B) and S2 (C and D)."""

    def zone(name, kind, *children):
        return {"name": name, "type": kind, "children": list(children)}

    def site(name, *processes):
        return zone(name, "Site", *(zone(p, "Process Zone") for p in processes))

    film = {"dt_cont": 5.0, "htc": 1.0}
    streams = (
        ("Top/S1/A", "H1", 200.0, 100.0, 1000.0),
        ("Top/S1/B", "C1", 50.0, 150.0, 800.0),
        ("Top/S2/C", "H2", 180.0, 80.0, 900.0),
        ("Top/S2/D", "C2", 60.0, 220.0, 1200.0),
    )
    utilities = (("HPS", "Hot", 280.0, 279.0, 40.0), ("CW", "Cold", 15.0, 20.0, 2.0))
    return PinchProblem(
        {
            "streams": [
                dict(
                    zip(
                        ("zone", "name", "t_supply", "t_target", "heat_flow"),
                        s,
                        strict=True,
                    )
                )
                | film
                for s in streams
            ],
            "utilities": [
                dict(
                    zip(
                        ("name", "type", "t_supply", "t_target", "price"),
                        u,
                        strict=True,
                    )
                )
                | film
                for u in utilities
            ],
            "zone_tree": zone("Top", level, site("S1", "A", "B"), site("S2", "C", "D")),
        }
    )


@pytest.mark.parametrize("level", ["Region", "Community"])
@pytest.mark.parametrize(
    "method", ["direct_heat_integration", "heat_exchanger_area_and_cost"]
)
def test_a_call_with_subzones_answers_for_a_zone_of_sites_too(level, method):
    problem = _two_sites(level)

    target = getattr(problem.target, method)(include_subzones=True)

    # By hand: what the streams together lack and leave, one row for each zone.
    assert target.hot_utility_target == pytest.approx(225.0)
    assert target.cold_utility_target == pytest.approx(125.0)
    assert len(problem.results.targets) == 7
