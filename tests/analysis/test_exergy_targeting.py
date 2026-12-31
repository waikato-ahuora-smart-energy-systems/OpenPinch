"""Regression tests for exergy targeting analysis routines."""

import math

import pytest

from OpenPinch.analysis.exergy.service import (
    compute_exergetic_temperature,
)

"""Test cases for the compute_exergetic_temperature function."""


def test_exergetic_temp_celsius_input():
    """Basic test with Celsius input."""
    result = compute_exergetic_temperature(100, T_ref_in_C=15, units_of_T="C")
    assert isinstance(result, float)
    assert result > 0


def test_exergetic_temp_kelvin_input():
    """Basic test with Kelvin input."""
    result = compute_exergetic_temperature(373.15, T_ref_in_C=15, units_of_T="K")
    assert isinstance(result, float)
    assert result > 0


def test_exergetic_temp_at_reference_returns_zero():
    """When T = T_ref, should return 0 exergetic temp."""
    result = compute_exergetic_temperature(15, T_ref_in_C=15, units_of_T="C")
    assert math.isclose(result, 0.0, abs_tol=1e-9)


def test_exergetic_temp_invalid_unit_raises():
    """Should raise for invalid temperature units."""
    with pytest.raises(ValueError, match="units must be either 'C' or 'K'"):
        compute_exergetic_temperature(100, units_of_T="F")


def test_exergetic_temp_below_absolute_zero_raises():
    """Should raise when temperature is below 0 K."""
    with pytest.raises(ValueError, match="Absolute temperature must be > 0 K"):
        compute_exergetic_temperature(-300, units_of_T="C")


def _exergy_changes(T_celsius, H, T0_kelvin, steps=2000):
    """Independent (gain, loss) of exergy along a piecewise-linear T-H curve.

    Each interval is cut into ``steps`` slices and dX = dH (1 - T0/T) is
    summed, keeping increases and decreases apart, so a curve crossing
    ambient is not netted out.
    """
    import numpy as np

    T = np.asarray(T_celsius, dtype=float) + 273.15
    H = np.asarray(H, dtype=float)
    gain = loss = 0.0
    for t_u, t_l, h_u, h_l in zip(T[:-1], T[1:], H[:-1], H[1:]):
        fractions = (np.arange(steps) + 0.5) / steps
        t_mid = t_u + (t_l - t_u) * fractions
        dX = (h_u - h_l) / steps * (1.0 - T0_kelvin / t_mid)
        gain += float(dX[dX > 0].sum())
        loss += float(-dX[dX < 0].sum())
    return gain, loss


def _balanced_curve_oracle(T_celsius, H_hot, H_cold, T0_kelvin):
    """Return (exergy released, ETE) of hot and cold balanced composites.

    Above ambient the hot curve gives up exergy and the cold curve gains it;
    below ambient the roles swap (cooling a hot stream raises its exergy).
    """
    hot_up, hot_down = _exergy_changes(T_celsius, H_hot, T0_kelvin)
    cold_up, cold_down = _exergy_changes(T_celsius, H_cold, T0_kelvin)
    released = hot_up + cold_down
    gained = cold_up + hot_down
    return released, gained / released


@pytest.mark.parametrize(
    "case, previous_ete",
    [
        ("basic_pinch.json", 1.0051),
        ("pulp_mill.json", 4.5867),
        ("chocolate_factory.json", 1.0888),
        ("Four-stream-Yee-and-Grossmann-1990-1.json", 0.2879),
    ],
)
def test_ete_is_the_exergy_transfer_effectiveness_of_the_balanced_curves(
    case, previous_ete
):
    # Audit M9: ETE was the above-pinch deficit exergy over the below-pinch
    # surplus exergy (458 % on pulp_mill). It is now the exergy gained by the
    # cold Balanced Composite Curve over the exergy released by the hot one,
    # relative to ENV_TEMPERATURE with utilities included, so it is bounded
    # by 100 % and its shortfall is the exergy destroyed in heat transfer.
    import warnings

    from OpenPinch import PinchProblem
    from OpenPinch.domain.enums import ProblemTableLabel as L

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        problem = PinchProblem(case, project_name="M9")
        problem.target.direct_heat_integration()
        internal = problem._master_zone.targets
    target = next(
        t for t in internal.values() if getattr(t, "type", None) == "Direct Integration"
    )
    from OpenPinch.analysis.exergy.service import apply_exergy_targeting

    apply_exergy_targeting(target, zone=problem.master_zone)

    pt = target.pt_real
    T0 = target.config.environment.temperature + 273.15
    released, ete = _balanced_curve_oracle(
        pt[L.T], pt[L.H_HOT] + pt[L.H_HOT_UT], pt[L.H_COLD] + pt[L.H_COLD_UT], T0
    )
    assert target.exergy_released == pytest.approx(released, rel=1e-5)
    assert target.ETE == pytest.approx(ete, rel=1e-5)
    assert 0.0 < target.ETE <= 1.0
    assert target.ETE != pytest.approx(previous_ete, abs=1e-3)


def test_ete_of_a_sub_ambient_problem_counts_exergy_sources_below_ambient():
    # Codex review on PR #191: below ENV_TEMPERATURE both balanced composites
    # change exergy with the opposite sign, so a plain signed sum gave a
    # negative "released" exergy and ETE 0 for a refrigeration problem.
    import warnings

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.exergy.service import apply_exergy_targeting
    from OpenPinch.domain.enums import ProblemTableLabel as L

    data = {
        "streams": [
            {
                "zone": "Cold",
                "name": "H1",
                "t_supply": -5.0,
                "t_target": -35.0,
                "heat_flow": 300.0,
                "htc": 1.0,
            },
            {
                "zone": "Cold",
                "name": "C1",
                "t_supply": -45.0,
                "t_target": -15.0,
                "heat_flow": 240.0,
                "htc": 1.0,
            },
        ],
        "utilities": [],
        "options": {"ENV_TEMPERATURE": 15.0},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        problem = PinchProblem(data, project_name="Cold")
        problem.target.direct_heat_integration()
    target = next(
        t
        for t in problem._master_zone.targets.values()
        if getattr(t, "type", None) == "Direct Integration"
    )

    apply_exergy_targeting(target, zone=problem.master_zone)

    pt = target.pt_real
    T0 = target.config.environment.temperature + 273.15
    released, ete = _balanced_curve_oracle(
        pt[L.T], pt[L.H_HOT] + pt[L.H_HOT_UT], pt[L.H_COLD] + pt[L.H_COLD_UT], T0
    )
    assert target.exergy_released == pytest.approx(released, rel=1e-5)
    assert target.ETE == pytest.approx(ete, rel=1e-5)
    assert 0.0 < target.ETE <= 1.0


def _case(streams, utilities, **options):
    """A case of ``streams`` (zone, name, supply and target in degC, kW,
    contribution in K) and ``utilities`` (name, type, supply, target,
    contribution)."""
    from OpenPinch import PinchProblem

    return PinchProblem(
        {
            "streams": [
                {
                    "zone": zone,
                    "name": name,
                    "t_supply": supply,
                    "t_target": target,
                    "heat_flow": heat,
                    "dt_cont": contribution,
                    "htc": 1.0,
                }
                for zone, name, supply, target, heat, contribution in streams
            ],
            "utilities": [
                {
                    "name": name,
                    "type": kind,
                    "t_supply": supply,
                    "t_target": target,
                    "dt_cont": contribution,
                    "price": 10.0,
                    "htc": 1.0,
                }
                for name, kind, supply, target, contribution in utilities
            ],
            "options": {"ENV_TEMPERATURE": 15.0, **options},
        },
        project_name="Site",
    )


def _streams(*rows):
    """A collection of streams (name, supply and target in degC, kW)."""
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    collection = StreamCollection()
    for name, supply, target, heat in rows:
        collection.add(
            Stream(
                name=name,
                supply_temperature=supply,
                target_temperature=target,
                heat_flow=heat,
            )
        )
    return collection


def _a_process_with_a_heat_pump():
    """The process zone and the target of a given heat pump, not searched for.

    The process gives 2,000 kW from 90 to 45 degC and takes 1,500 kW from 60 to
    100 degC. The heat pump takes 467.193 kW at 56.6 degC, makes 595.453 kW at
    101.9 degC of it with 128.260 kW of work, and leaves 154.547 kW to steam at
    150 degC and 782.807 kW to cooling water: 2,750 kW on both sides.
    """
    from types import SimpleNamespace

    problem = _case(
        [("P1", "H1", 90.0, 45.0, 2000.0, 5.0), ("P1", "C1", 60.0, 100.0, 1500.0, 5.0)],
        [("LPS", "Hot", 150.0, 149.0, 10.0), ("CW", "Cold", 20.0, 30.0, 10.0)],
    )
    base = problem.target.direct_heat_integration(zone="P1")
    # What the heat pump leaves of the process's load, on shifted temperatures.
    temperatures = (105.0, 100.878758, 85.0, 68.125, 57.613157, 40.0)
    heating = (154.547, 0.0, 0.0, 0.0, 0.0, 0.0)
    cooling = (0.0, 0.0, 0.0, 0.0, 0.0, 782.807)
    target = SimpleNamespace(
        type="Direct Heat Pump",
        config=base.config,
        period_idx=0,
        pt=base.pt,
        graphs={},
        hot_utilities=_streams(("LPS", 150.0, 149.0, 154.547)),
        cold_utilities=_streams(("CW", 20.0, 30.0, 782.807)),
        hpr_hot_streams=_streams(("HP_H1", 101.878758, 101.868758, 595.453)),
        hpr_cold_streams=_streams(("HP_C1", 56.603157, 56.613157, 467.193)),
        hpr_residual=SimpleNamespace(
            profile=SimpleNamespace(
                temperature_basis="shifted",
                temperatures=temperatures,
                heating=heating,
                cooling=cooling,
                net=tuple(h + c for h, c in zip(heating, cooling)),
            )
        ),
    )
    return problem.master_zone.get_subzone("P1"), target


def test_ete_with_a_heat_pump_counts_the_utilities_that_it_leaves():
    # Exergy of q kW between T1 and T2 at 288.15 K: q (1 - T0 ln(T1/T2)/(T1-T2)).
    # Hot side: H1 305.77, steam 49.18, condenser 137.94 kW, together 492.9;
    # cold side: C1 274.78, water 26.18, evaporator 58.95 kW, together 359.9.
    from OpenPinch.analysis.exergy.service import apply_exergy_targeting

    zone, target = _a_process_with_a_heat_pump()

    apply_exergy_targeting(target, zone=zone)

    assert target.exergy_released == pytest.approx(492.885, abs=0.01)
    assert target.ETE == pytest.approx(0.73021, abs=1e-5)
    destroyed = target.exergy_released * (1.0 - target.ETE)
    assert destroyed == pytest.approx(132.975, abs=0.01)


def test_ete_of_a_site_counts_the_exergy_its_processes_destroy():
    # P1 cools 1,000 kW from 180 to 80 degC, P2 heats 700 kW from 60 to 130.
    # The site buys 440 kW of steam at 250 degC and rejects 740 kW to cooling
    # water, with 260 kW passing between them as steam at 140 degC, which is
    # neither bought nor sold: 1,440 kW on both sides. By hand, the ambient
    # 288.15 K times the entropy made by the four: 246.45 of 421.65 kW.
    problem = _case(
        [
            ("P1", "H1", 180.0, 80.0, 1000.0, 10.0),
            ("P2", "C2", 60.0, 130.0, 700.0, 10.0),
        ],
        [
            ("HPS", "Hot", 250.0, 249.0, 5.0),
            ("LPS", "Both", 140.0, 139.0, 5.0),
            ("CW", "Cold", 20.0, 30.0, 5.0),
        ],
    )
    base = problem.target.total_site_heat_integration()

    target = problem.target.exergy(base_target=base)

    assert target.exergy_released == pytest.approx(421.6547, abs=1e-3)
    assert target.ETE == pytest.approx(0.415518, abs=1e-6)


def test_the_exergy_sources_of_a_site_are_the_heat_its_processes_give():
    # One process that only cools, 1,000 kW from 180 to 80 degC, raises steam at
    # 140 degC and gives the rest to cooling water: a source on the site as on
    # the process, and nothing on the site is a sink.
    problem = _case(
        [("P1", "H1", 180.0, 80.0, 1000.0, 10.0)],
        [("LPS", "Both", 140.0, 139.0, 5.0), ("CW", "Cold", 20.0, 30.0, 5.0)],
    )
    process = problem.target.exergy(
        base_target=problem.target.direct_heat_integration(zone="P1"), zone="P1"
    )
    site = problem.target.exergy(
        base_target=problem.target.total_site_heat_integration()
    )

    assert process.exergy_sources > site.exergy_sources > 0.0
    assert process.exergy_sinks == site.exergy_sinks == 0.0


def test_the_exergy_a_heat_pump_leaves_is_that_of_the_remaining_load():
    # The heat pump leaves 154.547 kW of heating, from 100.878758 to 105 degC
    # shifted, and 782.807 kW of cooling, from 57.613157 to 40 degC shifted.
    # On real temperatures, each 5 K from there: 95.878758 to 100 degC and
    # 62.613157 to 45 degC, on the net load of the streams that are left.
    from OpenPinch.analysis.exergy.service import apply_exergy_targeting

    zone, target = _a_process_with_a_heat_pump()

    apply_exergy_targeting(target, zone=zone)

    def exergy(heat, warm, cool):
        warm, cool = warm + 273.15, cool + 273.15
        return heat * (1.0 - 288.15 * math.log(warm / cool) / (warm - cool))

    needed = exergy(154.547, 100.0, 95.878758)
    left = exergy(782.807, 62.613157, 45.0)
    assert target.exergy_req_min == pytest.approx(needed, rel=1e-6)
    assert target.exergy_sinks == pytest.approx(needed, rel=1e-6)
    assert target.exergy_des_min == pytest.approx(left, rel=1e-6)
    assert target.exergy_sources == pytest.approx(left, rel=1e-6)


@pytest.mark.parametrize("kind", ["Direct Refrigeration", "Indirect Refrigeration"])
def test_a_refrigerator_is_counted_as_a_heat_pump_of_the_same_streams(kind):
    from OpenPinch.analysis.exergy.service import (
        _normalize_exergy_base_target_type,
        apply_exergy_targeting,
    )

    zone, target = _a_process_with_a_heat_pump()
    target.type = kind

    apply_exergy_targeting(target, zone=zone)

    assert getattr(target, "ETE", None) == pytest.approx(0.73021, abs=1e-5)
    assert _normalize_exergy_base_target_type(kind) == kind


def test_an_orc_is_counted_with_its_evaporator_and_its_condenser():
    # A process cools 2,000 kW from 160 to 60 degC. A given ORC takes 1,000 kW
    # of it at 100 degC, makes 120 kW of power and rejects 880 kW at 40 degC to
    # cooling water, which takes the other 1,000 kW of the process too.
    from types import SimpleNamespace

    from OpenPinch.analysis.exergy.service import (
        _normalize_exergy_base_target_type,
        apply_exergy_targeting,
    )
    from OpenPinch.domain.enums import ProblemTableLabel as L
    from OpenPinch.domain.problem_table import ProblemTable

    problem = _case(
        [("P1", "H1", 160.0, 60.0, 2000.0, 5.0)], [("CW", "Cold", 20.0, 30.0, 5.0)]
    )
    base = problem.target.direct_heat_integration(zone="P1")
    target = SimpleNamespace(
        type="Direct ORC",
        config=base.config,
        period_idx=0,
        pt=base.pt,
        # The surplus and what the ORC takes of it, on shifted temperatures.
        graphs={
            "Net Load Profiles with ORC": ProblemTable(
                {
                    L.T: [155.0, 105.0, 104.99, 55.0],
                    L.H_NET_HOT: [0.0, -1000.0, -1000.2, -2000.0],
                    L.H_NET_COLD: [0.0, 0.0, 0.0, 0.0],
                    L.H_COLD_ORC: [0.0, 0.0, -1000.0, -1000.0],
                }
            )
        },
        hot_utilities=_streams(),
        cold_utilities=_streams(("CW", 20.0, 30.0, 1880.0)),
        orc_hot_streams=_streams(("ORC_H1", 40.0, 39.99, 880.0)),
        orc_cold_streams=_streams(("ORC_C1", 99.99, 100.0, 1000.0)),
    )

    apply_exergy_targeting(target, zone=problem.master_zone.get_subzone("P1"))

    def exergy(heat, warm, cool):
        warm, cool = warm + 273.15, cool + 273.15
        return heat * (1.0 - 288.15 * math.log(warm / cool) / (warm - cool))

    released = exergy(2000.0, 160.0, 60.0) + exergy(880.0, 40.0, 39.99)
    gained = exergy(1880.0, 30.0, 20.0) + exergy(1000.0, 100.0, 99.99)
    assert getattr(target, "exergy_released", None) == pytest.approx(released, rel=1e-6)
    assert target.ETE == pytest.approx(gained / released, rel=1e-6)
    # It leaves the 1,000 kW below its evaporator, from 110 to 60 degC.
    left = exergy(1000.0, 110.0, 60.0)
    assert target.exergy_sources == pytest.approx(left, rel=1e-3)
    assert target.exergy_des_min == pytest.approx(left, rel=1e-3)
    assert target.exergy_sinks == target.exergy_req_min == 0.0
    assert _normalize_exergy_base_target_type("Direct ORC") == "Direct ORC"


def test_an_orc_that_takes_part_of_the_surplus_leaves_the_hottest_of_it():
    # Of 2,000 kW from 160 to 60 degC an ORC takes 500 kW at 100 degC. What is
    # left is 500 kW from 160 to 135 degC and 1,000 kW from 110 to 60 degC. The
    # point at 135 degC is no row of the ORC's graph (Codex review of #879).
    from types import SimpleNamespace

    from OpenPinch.analysis.exergy.service import apply_exergy_targeting
    from OpenPinch.domain.enums import ProblemTableLabel as L
    from OpenPinch.domain.problem_table import ProblemTable

    problem = _case(
        [("P1", "H1", 160.0, 60.0, 2000.0, 5.0)], [("CW", "Cold", 20.0, 30.0, 5.0)]
    )
    profiles = ProblemTable(
        {
            L.T: [155.0, 105.0, 104.99, 55.0],
            L.H_NET_HOT: [0.0, -1000.0, -1000.2, -2000.0],
            L.H_NET_COLD: [0.0, 0.0, 0.0, 0.0],
            L.H_COLD_ORC: [0.0, 0.0, -500.0, -500.0],
        }
    )
    target = SimpleNamespace(
        type="Direct ORC",
        config=problem.master_zone.config,
        period_idx=0,
        graphs={"Net Load Profiles with ORC": profiles},
        hot_utilities=_streams(),
        cold_utilities=_streams(("CW", 20.0, 30.0, 1940.0)),
        orc_hot_streams=_streams(("ORC_H1", 40.0, 39.99, 440.0)),
        orc_cold_streams=_streams(("ORC_C1", 99.99, 100.0, 500.0)),
    )

    apply_exergy_targeting(target, zone=problem.master_zone.get_subzone("P1"))

    def exergy(heat, warm, cool):
        warm, cool = warm + 273.15, cool + 273.15
        return heat * (1.0 - 288.15 * math.log(warm / cool) / (warm - cool))

    left = exergy(500.0, 160.0, 135.0) + exergy(1000.0, 110.0, 60.0)
    assert target.exergy_sources == pytest.approx(left, rel=1e-3)
    assert target.exergy_des_min == pytest.approx(left, rel=1e-3)


def test_exergy_of_a_site_target_balances_with_streams_of_the_zone_itself():
    # Process A holds two units and a stream of its own. Its Total Site target
    # left that stream out and the account counted it: 1,000 kW hot against
    # 1,900 kW cold, and an effectiveness of 1.23 (review of #879).
    from OpenPinch import PinchProblem

    def stream(zone, name, supply, target, heat):
        return {
            "zone": zone,
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": heat,
            "dt_cont": 5.0,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": price,
        }

    units = [{"name": name, "type": "Unit Operation"} for name in ("U1", "U2")]
    process = {"name": "A", "type": "Process Zone", "children": units}
    problem = PinchProblem(
        {
            "streams": [
                stream("Top/A/U1", "H1", 200.0, 100.0, 1000.0),
                stream("Top/A/U2", "C1", 50.0, 150.0, 300.0),
                stream("Top/A", "C2", 50.0, 150.0, 900.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 280.0, 279.0, 40.0),
                utility("LPS", "Both", 125.0, 124.0, 30.0),
                utility("CW", "Cold", 20.0, 30.0, 2.0),
            ],
            "zone_tree": {"name": "Top", "type": "Site", "children": [process]},
        },
        project_name="Top",
    )
    base = problem.target.indirect_heat_integration(zone="A")

    target = problem.target.exergy(base_target=base, zone="A")

    assert base.hot_utility_target - base.cold_utility_target == pytest.approx(200.0)
    assert 0.0 < target.ETE < 1.0
