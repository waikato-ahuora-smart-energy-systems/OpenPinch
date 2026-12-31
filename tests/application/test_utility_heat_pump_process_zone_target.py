"""A utility heat pump targeted on one process is refused.

A heat pump on the utility system joins a site as process zones beside
the site's processes. Targeted on one process zone it would have to be
added inside that process, which holds unit operations, not processes.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.analysis.heat_pumps.two_level_site import (
    two_level_site,
    two_level_site_source,
    utility_heat_pump_target,
)


def test_a_utility_heat_pump_targeted_on_a_process_zone_is_refused():
    problem = two_level_site()
    target = utility_heat_pump_target(problem, zone="B")

    with pytest.raises(ValueError, match="process zone 'two level site/B'.*site"):
        problem.with_heat_pump_streams(target)


def _one_process(*operations: str) -> PinchProblem:
    """The site's two streams in its one process, inside ``operations`` if any."""
    source = two_level_site_source()
    place = "/".join(("Site", "P", *operations))
    children = [{"name": name, "type": "Unit Operation"} for name in operations]
    process = {"name": "P", "type": "Process Zone", "children": children}
    return PinchProblem(
        source
        | {
            "streams": [stream | {"zone": place} for stream in source["streams"]],
            "zone_tree": {"name": "Site", "type": "Site", "children": [process]},
        }
    )


@pytest.mark.parametrize("operations", [(), ("Dryer",)])
def test_a_process_is_its_own_part_where_it_has_none(operations):
    # Its utility base held 0 kW, so a utility heat pump found nothing to serve;
    # with one unit operation around the same streams it held them all.
    target = utility_heat_pump_target(_one_process(*operations), zone="P")

    # What the process needs by itself (two_level_site.py).
    assert target.no_machine_reason is None
    assert target.hpr_load.selected == pytest.approx(400.0)


@pytest.mark.parametrize("include_subzones", [False, True])
def test_a_unit_operation_is_served_with_and_without_the_zones_below(
    include_subzones,
):
    # With them it ended in "Targeting did not produce target ..." (review of
    # #880). A load of 0 kW needs no search.
    target = _one_process("Dryer").target.carnot_heat_pump(
        zone="Dryer",
        is_utility_heat_pump=True,
        load_fraction=0.0,
        include_subzones=include_subzones,
    )

    assert target.scope == "Site/P/Dryer"
    assert "is asked for 0 kW of its 400 kW" in target.no_machine_reason
