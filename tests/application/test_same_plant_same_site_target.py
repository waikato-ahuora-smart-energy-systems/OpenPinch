"""The same plant gives the same site target however its zones are written."""

import warnings

import pytest

from OpenPinch import PinchProblem

STEAM = {"name": "HPS", "type": "Hot", "t_supply": 280, "t_target": 279}
WATER = {"name": "CW", "type": "Cold", "t_supply": 15, "t_target": 20}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat_flow,
        "dt_cont": 5.0,
    }


def _tree(kind, *processes):
    children = [{"name": name, "type": "Process Zone"} for name in processes]
    return {"name": "Site", "type": kind, "children": children}


def _problem(streams, zone_tree=None):
    return PinchProblem(
        {
            "streams": streams,
            "utilities": [STEAM, WATER],
            "zone_tree": zone_tree,
        }
    )


def _total_site(problem):
    target = problem.target.indirect_heat_integration()
    return float(target.hot_utility_target), float(target.cold_utility_target)


@pytest.mark.parametrize(
    ("zone", "zone_tree"),
    [
        ("P", None),
        ("Site", None),
        ("Site/P", _tree("Site", "P")),
        ("Site", _tree("Site")),
        ("Site", _tree("Site", "P")),
        ("Site", _tree("Site", "Site")),
        ("Site", _tree("Process Zone")),
    ],
)
def test_streams_on_the_site_itself_are_one_process(zone, zone_tree):
    # One process recovers 960 kW and rejects 40. Beside a tree each stream on
    # its top zone stood alone: 960 kW of heating and 1,000 of cooling.
    streams = [
        _stream(zone, "H", 150.0, 50.0, 1000.0),
        _stream(zone, "C", 40.0, 120.0, 960.0),
    ]
    assert _total_site(_problem(streams, zone_tree)) == pytest.approx(
        (0.0, 40.0), abs=1e-6
    )


def test_a_warning_names_the_labels_when_only_some_start_with_the_sites_name():
    # Read as written, as the process Mill beside the process Paper. Nothing
    # said that Mill is not taken for the site here.
    source = {
        "streams": [
            _stream("Mill/Digester", "HA", 200.0, 100.0, 1000.0),
            _stream("Paper", "HX", 90.0, 60.0, 100.0),
        ],
        "utilities": [STEAM, WATER],
    }
    with pytest.warns(UserWarning, match="'Mill/Digester'.*'Paper'"):
        PinchProblem(source, project_name="Mill")


def test_a_process_with_the_sites_name_leaves_the_others_to_be_found():
    # Each stream of B gave "Subzone 'B/O1' not found", though it was found.
    streams = [
        _stream("Site", "H", 150.0, 50.0, 1000.0),
        _stream("B", "C", 40.0, 120.0, 960.0),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _problem(streams)
    assert [w for w in caught if "not found" in str(w.message)] == []


@pytest.mark.parametrize(
    ("first", "second", "zone_tree"),
    [
        ("A", "B", None),
        ("Site/A", "Site/B", None),
        ("Site/A", "Site/B", _tree("Site", "A", "B")),
        ("A", "B", _tree("Site", "A", "B")),
    ],
)
def test_a_label_that_starts_with_the_sites_name_is_a_process_of_it(
    first, second, zone_tree
):
    # A has 1,000 kW to give and B needs 800, and steam at 280 degC is too hot
    # for A to raise. Without a tree, 'Site/A' and 'Site/B' made one process
    # 'Site' that held both: 0 kW of heating and 200 of cooling.
    streams = [
        _stream(first, "HA", 200.0, 100.0, 1000.0),
        _stream(second, "CB", 50.0, 150.0, 800.0),
    ]
    assert _total_site(_problem(streams, zone_tree)) == pytest.approx(
        (800.0, 1000.0), abs=1e-6
    )
