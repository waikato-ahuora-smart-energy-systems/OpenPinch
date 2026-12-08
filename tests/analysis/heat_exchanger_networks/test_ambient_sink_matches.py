"""The air a condenser rejects to meets the machine's condensers only.

An ambient sink (row 10.7, review finding 38) is the cold stream of the air
a refrigerator's condenser rejects to. Like the air an evaporator draws on,
it is not for the process: a process hot stream cooled into it would be
cooled for free, and no hot utility heats it.
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    _heat_pump_match_rules,
)


def test_an_ambient_sink_meets_condensers_only():
    roles = {"HP_H1": "condenser", "HP_AIR": "ambient_sink"}

    forbidden = _heat_pump_match_rules(
        roles,
        hot=["HP_H1", "H1"],
        cold=["HP_AIR", "C1"],
        hot_utilities=["HU"],
        cold_utilities=["CU"],
    )

    assert ("H1", "HP_AIR") in forbidden
    assert ("HU", "HP_AIR") in forbidden
    assert ("HP_H1", "HP_AIR") not in forbidden


def test_a_refrigerators_condenser_may_reject_to_cold_utility():
    # A heat pump's condenser heat is its product: no cold utility cools it.
    # A refrigerator's is a by-product it rejects, to process, air or cold
    # utility as synthesis chooses (row 10.8, decided 2026-12-08).
    roles = {"HP_H1": "condenser", "R_H1": "condenser"}

    forbidden = _heat_pump_match_rules(
        roles,
        hot=["HP_H1", "R_H1"],
        cold=["C1"],
        hot_utilities=["HU"],
        cold_utilities=["CU"],
        duties={"R_H1": "refrigeration"},
    )

    assert ("HP_H1", "CU") in forbidden
    assert ("R_H1", "CU") not in forbidden


def test_a_refrigerators_ambient_source_still_meets_no_cold_utility():
    # Only a refrigerator's condenser may reject to cold utility; the air
    # its evaporators draw on still meets evaporators only (Codex review of
    # #713).
    forbidden = _heat_pump_match_rules(
        {"R_AIR": "ambient_source"},
        hot=["R_AIR"],
        cold=["C1"],
        hot_utilities=["HU"],
        cold_utilities=["CU"],
        duties={"R_AIR": "refrigeration"},
    )

    assert ("R_AIR", "CU") in forbidden
