"""What ``heat_pump=`` takes: a cycle name, or a mapping of the target's
arguments. Anything else is refused by name, before any design runs."""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_design import heat_pump_request


def test_a_cycle_name_and_a_mapping_both_name_the_cycle():
    assert heat_pump_request("vapour_compression") == {"cycle": "vapour_compression"}
    assert heat_pump_request({"levels": {"condensers": 2}}) == {
        "cycle": "carnot",
        "levels": {"condensers": 2},
    }


def test_an_argument_the_target_does_not_take_is_refused_by_name():
    with pytest.raises(ValueError, match="'condensers'.*cycle, duty, load, levels"):
        heat_pump_request({"cycle": "carnot", "condensers": 2})


def test_a_name_that_is_no_cycle_is_refused_before_any_design():
    with pytest.raises(ValueError, match="nonsense"):
        heat_pump_request("nonsense")


def test_anything_but_a_name_or_a_mapping_is_refused():
    with pytest.raises(TypeError, match="cycle name or a mapping"):
        heat_pump_request(True)


@pytest.mark.parametrize(
    ("cycle", "options", "reason"),
    [
        ("carnot", {"compressor_efficiency": 0.7}, "give second_law_efficiency"),
        ("vapour_compression", {"nonsense": 0.7}, "nonsense"),
    ],
)
def test_an_option_the_cycle_refuses_is_refused_before_any_design(
    cycle, options, reason
):
    # A site design took the refusal for a size without a network, and returned
    # one with no machine.
    with pytest.raises(ValueError, match=f"(?s){cycle} cycle.*{reason}"):
        heat_pump_request({"cycle": cycle, "cycle_options": options})
