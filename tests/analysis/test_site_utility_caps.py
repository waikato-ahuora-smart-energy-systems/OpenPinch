"""A site honours a utility's ``maximum_heat_flow``.

Two sink processes each drew 100 kW of LPS capped at 100 kW site-wide, so
the Total Site target reported LPS at 200 kW where the pooled direct
target gave 100 (review finding 18, G-SITE/t18_caps_debug.py).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _value(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "heat_flow": _value(heat_flow, "kW"),
        "dt_cont": _value(5.0, "degC"),
        "htc": _value(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target, price, **extra):
    return {
        "name": name,
        "type": kind,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "dt_cont": _value(5.0, "degC"),
        "price": _value(price, "$/MWh"),
        "htc": _value(1.0, "kW/m^2/degC"),
        **extra,
    }


def _site():
    return PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "C2", 40, 95, 300),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0),
                _utility("MPS", "Both", 150, 149.9, 30.0),
                _utility(
                    "LPS",
                    "Both",
                    110,
                    109.9,
                    25.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
        },
        project_name="Site",
    )


def _duties(utilities):
    return {u.name: float(u.heat_flow[0]) for u in utilities}


def test_the_total_site_target_holds_a_capped_utility_to_its_cap():
    problem = _site()
    problem.target.all_heat_integration()
    site = problem.master_zone.targets["Indirect"]

    hot = _duties(site.hot_utilities)
    assert hot["LPS"] == pytest.approx(100.0)
    assert hot["MPS"] == pytest.approx(500.0)


def test_overflow_beyond_the_hottest_utilitys_cap_goes_to_the_backup():
    # HPS (250 degC) is the only hot utility hot enough for streams to 230
    # degC, so a default HU is added as the backup, placed just above the
    # process and so colder than HPS. A temperature-only order put the
    # backup first and left HPS's overflow above its cap (raised by the
    # review of #623).
    problem = PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 200, 230, 150),
                _stream("B2", "C2", 200, 230, 150),
            ],
            "utilities": [
                _utility(
                    "HPS",
                    "Hot",
                    250,
                    249.9,
                    40.0,
                    maximum_heat_flow=_value(200.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    hot = _duties(problem.master_zone.targets["Indirect"].hot_utilities)
    assert hot["HPS"] == pytest.approx(200.0)
    assert sum(hot.values()) == pytest.approx(300.0)


def test_overflow_goes_only_to_a_utility_that_can_serve_its_temperatures():
    # A utility from 200 to 100 degC served demand up to 200 degC; one at 160
    # to 159 degC cannot take its overflow, though its mean temperature is
    # higher (raised by the review of #623).
    from OpenPinch.analysis.targeting.indirect import _pass_over_caps
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    sensible = Stream(
        name="Hot oil",
        supply_temperature=200.0,
        target_temperature=100.0,
        heat_flow=1.0,
        maximum_heat_flow=200.0,
        is_process_stream=False,
    )
    level = Stream(
        name="Steam",
        supply_temperature=160.0,
        target_temperature=159.0,
        heat_flow=1.0,
        is_process_stream=False,
    )
    utilities = StreamCollection()
    utilities.add(sensible)
    utilities.add(level)

    duties = _pass_over_caps(utilities, [300.0, 0.0], None, hotter_first=False)

    assert duties == [300.0, 0.0]


def test_overflow_goes_to_a_utility_with_the_same_profile():
    # Two levels at 150 to 149.9 degC, one capped: the other replaces it
    # exactly, but the rule wanted its lowest temperature at or above the
    # capped one's highest (raised by the review of #623).
    from OpenPinch.analysis.targeting.indirect import _pass_over_caps
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    capped = Stream(
        name="MPS1",
        supply_temperature=150.0,
        target_temperature=149.9,
        heat_flow=1.0,
        maximum_heat_flow=100.0,
        is_process_stream=False,
    )
    twin = Stream(
        name="MPS2",
        supply_temperature=150.0,
        target_temperature=149.9,
        heat_flow=0.0,
        is_process_stream=False,
    )
    utilities = StreamCollection()
    utilities.add(capped)
    utilities.add(twin)

    duties = _pass_over_caps(utilities, [200.0, 100.0], None, hotter_first=False)

    assert duties == [100.0, 200.0]


def test_segmented_utilities_with_the_same_ends_are_not_twins():
    # Both run 300 to 200 to 100 degC, but one gives 90 % of its heat above
    # 200 degC and the other 10 %: the second cannot replace the first
    # (raised by the review of #623).
    from OpenPinch.analysis.targeting.indirect import _pass_over_caps
    from OpenPinch.domain._stream.segment import StreamSegment
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    def oil(name, upper, lower, **extra):
        return Stream(
            name=name,
            segments=[
                StreamSegment(
                    supply_temperature=300.0, target_temperature=200.0, heat_flow=upper
                ),
                StreamSegment(
                    supply_temperature=200.0, target_temperature=100.0, heat_flow=lower
                ),
            ],
            is_process_stream=False,
            **extra,
        )

    utilities = StreamCollection()
    utilities.add(oil("Oil1", 90.0, 10.0, maximum_heat_flow=100.0))
    utilities.add(oil("Oil2", 10.0, 90.0))

    duties = _pass_over_caps(utilities, [200.0, 0.0], None, hotter_first=False)

    assert duties == [200.0, 0.0]


def test_an_idle_segmented_twin_takes_the_overflow():
    # A segmented utility set to no duty keeps its shares; reading them from
    # its zero segment duties rejected an identical twin (raised by the
    # review of #623).
    from OpenPinch.analysis.targeting.indirect import _pass_over_caps
    from OpenPinch.domain._stream.segment import StreamSegment
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    def oil(name, **extra):
        return Stream(
            name=name,
            segments=[
                StreamSegment(
                    supply_temperature=300.0, target_temperature=200.0, heat_flow=90.0
                ),
                StreamSegment(
                    supply_temperature=200.0, target_temperature=100.0, heat_flow=10.0
                ),
            ],
            is_process_stream=False,
            **extra,
        )

    idle = oil("Oil2")
    idle._set_segmented_total_heat_flow_at_idx(0.0, idx=0)
    utilities = StreamCollection()
    utilities.add(oil("Oil1", maximum_heat_flow=100.0))
    utilities.add(idle)

    duties = _pass_over_caps(utilities, [200.0, 0.0], None, hotter_first=False)

    assert duties == [100.0, 100.0]
