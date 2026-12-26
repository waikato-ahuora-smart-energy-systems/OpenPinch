"""One process's network, or every process's, given to a site's heat pump targets.

The ideal target pooled every process of the problem. One process's network
was compared with that pooled target: a network gap of 68,777 $/y where the
process alone gives 32,937 (review finding V-51).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from tests.application import test_site_heat_exchanger_network as site

KELVIN = 273.15

# Each exchanger's (duty, source in, source out, sink in, sink out) in the
# base period and at the peak, kW and degC.
HEATING = {
    ("H1", "C1"): [(60, 220, 160, 90, 150), (60, 220, 160, 85, 135)],
    ("H2", "C1"): [(30, 100, 70, 60, 90), (30, 100, 70, 60, 85)],
    ("LPS", "C1"): [(50, 140, 139.9, 150, 200), (78, 140, 139.9, 135, 200)],
    ("H1", "CW"): [(10, 160, 150, 20, 25), (10, 160, 150, 20, 25)],
}
COOLING = {
    ("H3", "C3"): [(30, 200, 170, 160, 190), (30, 200, 175, 160, 190)],
    ("H3", "C2"): [(70, 170, 100, 50, 120), (70, 175, 116.7, 50, 120)],
    ("H3", "CW"): [(40, 100, 60, 20, 25), (68, 116.7, 60, 20, 25)],
}


def _solved(structure: HeatExchangerNetwork, states: dict, periods: tuple):
    """``structure``'s exchangers with their solved ``states``."""

    def solved(exchanger):
        ends = states[(exchanger.source_stream, exchanger.sink_stream)]
        return exchanger.model_copy(
            update={
                "period_states": tuple(
                    HeatExchangerPeriodState(
                        period_id=period,
                        period_idx=index,
                        duty=ends[index][0],
                        source_inlet_temperature=ends[index][1] + KELVIN,
                        source_outlet_temperature=ends[index][2] + KELVIN,
                        sink_inlet_temperature=ends[index][3] + KELVIN,
                        sink_outlet_temperature=ends[index][4] + KELVIN,
                    )
                    for index, period in enumerate(periods)
                )
            }
        )

    return tuple(solved(exchanger) for exchanger in structure.exchangers)


def _heating_network(periods: tuple = ("0",)) -> HeatExchangerNetwork:
    """The Heating process's network: 60 kW from H1 and 30 kW from H2 to C1,
    which LPS heats, and CW on H1."""
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1), ("H2", "C1", 2)],
        heaters=["C1"],
        coolers=["H1"],
        hot_utility="LPS",
        cold_utility="CW",
    )
    return structure.model_copy(
        update={"exchangers": _solved(structure, HEATING, periods)}
    )


def _site_network(periods: tuple) -> HeatExchangerNetwork:
    """Heating's network and Cooling's, no match between the two: H3 heats
    C3 and C2, and CW cools it."""
    heating = _heating_network(periods)
    cooling = HeatExchangerNetwork.from_structure(
        recovery=[("H3", "C3", 1), ("H3", "C2", 2)],
        heaters=[],
        coolers=["H3"],
        hot_utility="LPS",
        cold_utility="CW",
    )
    return heating.model_copy(
        update={"exchangers": heating.exchangers + _solved(cooling, COOLING, periods)}
    )


def test_one_processs_network_is_refused_without_its_zone(monkeypatch):
    monkeypatch.setattr(
        heat_pump_targets, "compute_profile_heat_pump_target", lambda **_settings: None
    )

    with pytest.raises(ValueError, match="zone=") as refused:
        site._site().design.retrofit_heat_pumps(_heating_network())

    # The streams of the other process, which no exchanger serves.
    assert all(name in str(refused.value) for name in ("H3", "C2", "C3"))


@pytest.mark.parametrize("periods", [("0",), ("base", "peak")], ids=["one", "two"])
def test_with_its_zone_a_process_is_targeted_as_on_its_own(monkeypatch, periods):
    """``zone=`` gives what a problem holding only that process gives, for
    its needs and the profiles its heat pumps are designed on."""
    seen = []

    def solve(**settings):
        one = [settings.get(name) for name in ("T_vals", "H_hot", "H_cold")]
        seen.append(settings.get("profiles", {"0": one}))
        return SimpleNamespace(period_outputs={}) if "profiles" in settings else None

    monkeypatch.setattr(heat_pump_targets, "compute_profile_heat_pump_target", solve)
    monkeypatch.setattr(
        heat_pump_targets, "compute_shared_profile_heat_pump_target", solve
    )
    several = len(periods) > 1
    network = _heating_network(periods)

    zoned = site._site(periods=several).design.retrofit_heat_pumps(
        network, zone="Heating"
    )
    alone = site._site(("Heating",), periods=several).design.retrofit_heat_pumps(
        network
    )

    assert zoned == alone
    assert zoned.ideal.hot_utility_before == pytest.approx(54.0 if several else 40.0)
    assert len(seen) == 4
    for with_zone, on_its_own in zip(seen[:2], seen[2:], strict=True):
        for period, profile in on_its_own.items():
            np.testing.assert_allclose(with_zone[period], profile)


@pytest.mark.parametrize("periods", [("0",), ("base", "peak")], ids=["one", "two"])
def test_the_ideal_of_several_processes_is_what_each_still_needs(monkeypatch, periods):
    """Heating needs 40 kW (68 at the peak) of heat and Cooling rejects as
    much. Pooled the site needs none, but a retrofit matches streams only
    within a process, so its ideal does too."""
    monkeypatch.setattr(
        heat_pump_targets, "compute_profile_heat_pump_target", lambda **_settings: None
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **_settings: SimpleNamespace(period_outputs={}),
    )

    ideal = (
        site._site(periods=len(periods) > 1)
        .design.retrofit_heat_pumps(_site_network(periods))
        .ideal
    )

    needed = 40.0 if len(periods) == 1 else (40.0 + 68.0) / 2.0
    assert (ideal.hot_utility_before, ideal.cold_utility_before) == pytest.approx(
        (needed, needed)
    )
