"""Regression tests for the core-targeting audit fixes (area 2)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.targeting.utilities import _warn_on_unmet_utility_demand
from OpenPinch.application._problem.targeting.execution import (
    _require_subzones_for_indirect_target,
)
from OpenPinch.domain.enums import TargetType
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.zone import Zone


def _single_zone_payload(**utility_overrides) -> dict:
    steam = {"name": "Steam", "type": "Hot", "t_supply": 200.0, "price": 30.0}
    steam |= utility_overrides
    return {
        "streams": [
            {
                "zone": "Site",
                "name": "C1",
                "t_supply": 50.0,
                "t_target": 150.0,
                "heat_flow": 200.0,
                "dt_cont": 5.0,
            }
        ],
        "utilities": [
            steam,
            {"name": "CW", "type": "Cold", "t_supply": 10.0, "price": 5.0},
        ],
    }


# 2.2 Indirect targeting on a zone without subzones


def test_indirect_targeting_on_a_single_zone_points_to_direct_targeting():
    # Stream-derived zone trees always give each stream an operation subzone,
    # so a zone without subzones is checked directly.
    with pytest.raises(ValueError, match="has no subzones"):
        _require_subzones_for_indirect_target(Zone(name="Leaf"), TargetType.II.value)

    _require_subzones_for_indirect_target(Zone(name="Leaf"), TargetType.DI.value)


def test_indirect_targeting_on_a_site_with_subzones_still_runs():
    problem = PinchProblem("zonal_site.json", project_name="Site")

    target = problem.target.indirect_heat_integration()

    assert target.hot_utility_target >= 0.0


# 2.3 Unmet utility demand


def test_capped_utility_shortfall_goes_to_the_default_hot_utility():
    problem = PinchProblem(
        _single_zone_payload(maximum_heat_flow=50.0), project_name="Site"
    )

    # The shortfall is served, so the one warning is of who serves it.
    with pytest.warns(UserWarning) as caught:
        target = problem.target.direct_heat_integration()

    (said,) = caught
    assert "default hot utility HU carries 150 kW" in str(said.message)
    by_name = {u.name: float(u.heat_flow.value) for u in target.hot_utilities}
    assert by_name["Steam"] == pytest.approx(50.0)
    assert by_name["HU"] == pytest.approx(150.0)
    assert sum(by_name.values()) == pytest.approx(target.hot_utility_target)


def test_unmet_utility_demand_is_reported():
    hot = StreamCollection()
    hot.add(
        Stream(
            "Steam",
            supply_temperature=200.0,
            target_temperature=199.9,
            heat_flow=50.0,
            is_process_stream=False,
        )
    )

    with pytest.warns(UserWarning, match="150 is unmet"):
        _warn_on_unmet_utility_demand(
            hot_required=200.0,
            cold_required=0.0,
            hot_utilities=hot,
            cold_utilities=StreamCollection(),
            idx=0,
        )


def test_cascade_residue_far_below_the_problem_duty_is_not_reported():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _warn_on_unmet_utility_demand(
            hot_required=0.0,
            cold_required=0.02,
            hot_utilities=StreamCollection(),
            cold_utilities=StreamCollection(),
            idx=0,
            scale=50_000.0,
        )

    with pytest.warns(UserWarning, match="is unmet"):
        _warn_on_unmet_utility_demand(
            hot_required=0.0,
            cold_required=200.0,
            hot_utilities=StreamCollection(),
            cold_utilities=StreamCollection(),
            idx=0,
            scale=50_000.0,
        )


# 2.4 Near-isothermal streams


def test_near_isothermal_stream_keeps_its_duty():
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Condensing vapour",
                    "t_supply": 100.0,
                    "t_target": 100.0 - 5e-6,
                    "heat_flow": 50.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [],
        },
        project_name="Site",
    )

    stream = problem.hot_streams[0]
    span = float(stream.supply_temperature.value - stream.target_temperature.value)
    assert span == pytest.approx(0.01)
    assert float(stream.heat_flow.value) == pytest.approx(50.0)
    target = problem.target.direct_heat_integration()
    assert target.cold_utility_target == pytest.approx(50.0)


# 2.5 Zero approach and 2.6 negative dt_cont in area targeting


def _two_stream_payload(*, dt_cont=None, options=None) -> dict:
    # Equal CPs overlapping from 100 to 150 degC: at zero approach the curves
    # touch over that whole range. Targets: 50 kW hot and 50 kW cold utility.
    streams = [
        {
            "zone": "Site",
            "name": "H1",
            "t_supply": 150.0,
            "t_target": 50.0,
            "heat_flow": 100.0,
            "htc": 1.0,
        },
        {
            "zone": "Site",
            "name": "C1",
            "t_supply": 100.0,
            "t_target": 200.0,
            "heat_flow": 100.0,
            "htc": 1.0,
        },
    ]
    if dt_cont is not None:
        for stream in streams:
            stream["dt_cont"] = dt_cont
    return {"streams": streams, "utilities": [], "options": options or {}}


def test_zero_approach_fails_area_targeting_but_not_energy_targeting():
    # An infinite area has no JSON form, so area targeting refuses it rather
    # than report it (it was written as null and reloaded as NaN). The energy
    # targets come from direct heat integration, which needs no area.
    problem = PinchProblem(
        _two_stream_payload(options={"THERMAL_DT_CONT": 0.0}), project_name="Site"
    )

    with pytest.raises(ValueError, match="area and capital cost targets"):
        problem.target.heat_exchanger_area_and_cost()

    direct = problem.target.direct_heat_integration()
    assert direct.hot_utility_target == pytest.approx(50.0)


def test_negative_dt_cont_runs_direct_targeting_and_fails_area_targeting():
    problem = PinchProblem(_two_stream_payload(dt_cont=-2.0), project_name="Site")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        direct = problem.target.direct_heat_integration()
        with pytest.raises(ValueError, match="area and capital cost targets"):
            problem.target.heat_exchanger_area_and_cost()

    assert direct.hot_utility_target >= 0.0


def test_negative_dt_cont_warning_states_its_consequence():
    # Audit M13: a negative dt_cont stays a warning, but the warning must say
    # what it does. Here the reported recovery (degree of integration 1.08)
    # exceeds what the streams can exchange.
    with pytest.warns(UserWarning) as record:
        PinchProblem(_two_stream_payload(dt_cont=-2.0), project_name="Site")

    messages = " ".join(str(w.message) for w in record)
    assert "dt_cont" in messages
    assert "heat recovery can exceed the thermodynamic limit" in messages


@pytest.mark.parametrize(
    ("case", "hot_utility", "cold_utility", "area", "capital_cost"),
    [
        ("basic_pinch.json", 750.0, 1000.0, 554.1173, 1066247.46),
        ("pulp_mill.json", 155528.905, 58413.668, 29372.936, 28744945.11),
        (
            "Four-stream-Yee-and-Grossmann-1990-1.json",
            450.0,
            2100.0,
            337.2019,
            83580.281,
        ),
    ],
)
def test_area_targets_integrate_refreshed_interval_widths(
    case, hot_utility, cold_utility, area, capital_cost
):
    # Before the stale-width fix, inserted temperature intervals kept the
    # wrong DELTA_T, so these areas were 5-22 % low (basic_pinch 475.40,
    # pulp_mill 28175.8, Four-stream 264.26). The corrected basic_pinch area
    # matches an independent fine-slice Bath-formula integration of the
    # balanced composite curves. Energy targets were never affected.
    # A later fix dropped the discontinuity rule that replaced a slice's end
    # driving force at a composite temperature step with the next slice's;
    # it put pulp_mill at 29689.089 and Four-stream at 341.0759 (1-6 % high
    # against the Bath integration in tests/analysis/test_area_bath_oracle.py).
    # Capital costs price the unit count. It was 0 on basic_pinch and 13 on
    # pulp_mill (442752.48 and 13376546.14) until the balanced-curve zero
    # test became duty-relative; it is now 9 and 88, N = S - 1 per region.
    # Flattening the pocket-exit row removed 0.17 kW of excess utility on
    # pulp_mill, moving its area from 29372.737 to 29372.936.
    problem = PinchProblem(case, project_name="Site")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        target = problem.target.heat_exchanger_area_and_cost()

    assert target.hot_utility_target == pytest.approx(hot_utility, rel=1e-6)
    assert target.cold_utility_target == pytest.approx(cold_utility, rel=1e-6)
    assert target.area == pytest.approx(area, rel=1e-6)
    assert target.capital_cost == pytest.approx(capital_cost, rel=1e-6)


# 2.7 Exergy on real temperatures


def test_exergetic_gcc_breaks_at_the_real_ambient_temperature():
    from OpenPinch.analysis.exergy.service import build_exergy_gcc_curve
    from OpenPinch.domain.enums import ProblemTableLabel

    # A hot-dominated GCC interval from 30 to 0 degC on shifted temperatures
    # is 35 to 5 degC on real temperatures with a 5 K contribution.
    curve = build_exergy_gcc_curve(
        temperatures=[30.0, 0.0],
        heat_loads=[0.0, 30.0],
        t_env=15.0,
        dt_cont_shift=5.0,
    )
    temperatures = curve[ProblemTableLabel.T.value]

    assert 0.0 in temperatures  # the exergetic temperature is 0 at ambient
    assert len(temperatures) == 3


def test_exergy_nlp_curves_move_hot_branches_to_real_temperatures():
    from OpenPinch.analysis.exergy.service import build_exergy_nlp_curves

    # A hot branch from 12 to 2 degC shifted is 17 to 7 degC real: part of it
    # is above the 15 degC ambient, so it is partly an exergy source.
    kwargs = {
        "temperatures": [12.0, 2.0],
        "branches": [("hot", [0.0, 10.0])],
        "t_env": 15.0,
    }

    unshifted = build_exergy_nlp_curves(**kwargs)
    shifted = build_exergy_nlp_curves(**kwargs, dt_cont_shift=5.0)

    assert unshifted["source_total"] == pytest.approx(0.0)
    assert shifted["source_total"] > 0.0


# 2.9 Utility priority by shifted level


def test_hot_utilities_are_used_in_shifted_temperature_order():
    # Real order: LP (180) is colder than HP (200). Shifted order: HP drops by
    # its 30 K contribution to 170, below LP at 179, so HP is used first.
    payload = _single_zone_payload()
    payload["utilities"] = [
        {"name": "HP", "type": "Hot", "t_supply": 200.0, "dt_cont": 30.0},
        {"name": "LP", "type": "Hot", "t_supply": 180.0, "dt_cont": 1.0},
        {"name": "CW", "type": "Cold", "t_supply": 10.0},
    ]
    problem = PinchProblem(payload, project_name="Site")

    target = problem.target.direct_heat_integration()

    by_name = {u.name: float(u.heat_flow.value) for u in target.hot_utilities}
    assert by_name["HP"] == pytest.approx(target.hot_utility_target)
    assert by_name["LP"] == pytest.approx(0.0)


# 2.10 Small robustness items


def test_composite_curve_with_a_small_duty_is_kept():
    from OpenPinch.analysis.graphs.composite import clean_composite_curve_ends

    temperatures, duties = clean_composite_curve_ends(
        [100.0, 90.0, 80.0], [0.0, 0.0005, 0.001]
    )

    assert len(duties) == 3


def test_secondary_pinch_is_found_at_megawatt_scale():
    from OpenPinch.domain.enums import ProblemTableLabel
    from OpenPinch.domain.problem_table import ProblemTable

    table = ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0, 100.0],
            ProblemTableLabel.H_NET: [5.0e6, 1.0e-4, 2.0e6],
        }
    )

    hot_row, cold_row, valid = table.pinch_idx(ProblemTableLabel.H_NET)

    assert (hot_row, cold_row, valid) == (1, 1, True)


def test_single_row_table_gives_no_net_streams():
    from OpenPinch.analysis.targeting.direct import (
        _create_net_hot_and_cold_stream_collections_for_site_analysis,
    )

    hot_utilities = StreamCollection()
    hot_utilities.add(
        Stream(
            "HU",
            supply_temperature=200.0,
            target_temperature=199.0,
            heat_flow=10.0,
            is_process_stream=False,
        )
    )

    net_hot, net_cold = _create_net_hot_and_cold_stream_collections_for_site_analysis(
        T_vals=np.asarray([100.0]),
        H_vals=np.asarray([0.0]),
        hot_utilities=hot_utilities,
        cold_utilities=StreamCollection(),
        idx=0,
    )

    assert len(net_hot) == 0 and len(net_cold) == 0


def test_exergy_curves_unshift_each_interval_by_its_own_contribution():
    from OpenPinch.analysis.exergy.service import (
        build_exergy_nlp_curves,
        compute_exergetic_temperature,
    )

    # A 1 kW/K hot branch from 120 to 80 degC shifted, whose streams have a
    # 10 K contribution while THERMAL_DT_CONT is 5 K: real 130 to 90 degC.
    kwargs = {
        "temperatures": [120.0, 80.0],
        "branches": [("hot", [0.0, 40.0])],
        "t_env": 15.0,
        "dt_cont_shift": 5.0,
    }

    own = build_exergy_nlp_curves(**kwargs, hot_shifts=[10.0])
    unknown = build_exergy_nlp_curves(**kwargs, hot_shifts=[float("nan")])

    expected = compute_exergetic_temperature(
        130.0, T_ref_in_C=15.0
    ) - compute_exergetic_temperature(90.0, T_ref_in_C=15.0)
    assert own["source_total"] == pytest.approx(expected)
    # Without stream data the global contribution is used.
    assert unknown["source_total"] == pytest.approx(
        build_exergy_nlp_curves(**kwargs)["source_total"]
    )


def test_only_an_added_default_utility_is_treated_as_the_backup():
    from OpenPinch.analysis.targeting.utilities import is_default_utility

    # A capped Steam utility gets a default HU added behind it.
    capped = PinchProblem(
        _single_zone_payload(maximum_heat_flow=50.0), project_name="Site"
    )
    added = {u.name: is_default_utility(u) for u in capped.master_zone.hot_utilities}
    assert added == {"Steam": False, "HU": True}

    # A user utility that is merely named HU is an ordinary utility.
    payload = _single_zone_payload()
    payload["utilities"][0]["name"] = "HU"
    named = PinchProblem(payload, project_name="Site")
    assert [is_default_utility(u) for u in named.master_zone.hot_utilities] == [False]


def test_exergy_curves_already_on_real_temperatures_are_not_moved():
    from OpenPinch.analysis.exergy.service import (
        build_exergy_gcc_curve,
        build_exergy_nlp_curves,
    )

    # A Total Site utility profile is on real temperatures: a 5 K default
    # contribution must not move it.
    gcc = {"temperatures": [30.0, 0.0], "heat_loads": [0.0, 30.0], "t_env": 15.0}
    real = build_exergy_gcc_curve(**gcc, dt_cont_shift=5.0, is_real_temperature=True)
    assert real == build_exergy_gcc_curve(**gcc)

    nlp = {"temperatures": [12.0, 2.0], "t_env": 15.0, "dt_cont_shift": 5.0}
    real_branch = build_exergy_nlp_curves(**nlp, branches=[("hot", [0.0, 10.0], True)])
    shifted_branch = build_exergy_nlp_curves(**nlp, branches=[("hot", [0.0, 10.0])])
    # 12 to 2 degC is below the 15 degC ambient; un-shifted it is not a source.
    assert real_branch["source_total"] == pytest.approx(0.0)
    assert shifted_branch["source_total"] > 0.0


@pytest.mark.parametrize(
    ("target_type", "gcc_is_real", "real_columns"),
    [
        (TargetType.DI.value, False, set()),
        (TargetType.II.value, True, {"H_HOT_UT", "H_COLD_UT"}),
        # What a heat pump leaves of the process is on shifted temperatures,
        # and of the site's mains on real ones.
        (TargetType.DHP.value, False, set()),
        (TargetType.IHP.value, True, {"H_NET_HOT", "H_NET_COLD"}),
    ],
)
def test_exergy_spec_marks_curves_built_on_real_temperatures(
    target_type, gcc_is_real, real_columns
):
    from types import SimpleNamespace

    from OpenPinch.analysis.exergy.service import _resolve_target_exergy_spec
    from OpenPinch.domain.enums import ProblemTableLabel

    columns = (
        "H_NET",
        "H_NET_A",
        "H_NET_UT",
        "H_NET_W_AIR",
        "H_NET_HP",
        "H_NET_HOT",
        "H_NET_COLD",
        "H_HOT_UT",
        "H_COLD_UT",
        "H_HOT_HP",
        "H_COLD_HP",
    )
    # Each column gets its own distinct profile so branches can be identified.
    pt = {ProblemTableLabel.T: np.array([100.0, 50.0, 0.0])}
    for offset, name in enumerate(columns, start=1):
        pt[ProblemTableLabel[name]] = np.array([0.0, float(offset), 2.0 * offset])
    left = SimpleNamespace(
        temperatures=pt[ProblemTableLabel.T],
        net=pt[ProblemTableLabel.H_NET],
        cooling=pt[ProblemTableLabel.H_NET_HOT],
        heating=pt[ProblemTableLabel.H_NET_COLD],
        temperature_basis="real" if gcc_is_real else "shifted",
    )
    target = SimpleNamespace(
        type=target_type,
        pt=pt,
        config=None,
        hpr_residual=SimpleNamespace(profile=left),
    )

    spec = _resolve_target_exergy_spec(target)

    assert spec["gcc_is_real"] is gcc_is_real
    marked = {
        name
        for name in columns
        for branch in spec["branches"]
        if len(branch) > 2
        and branch[2]
        and np.array_equal(branch[1], pt[ProblemTableLabel[name]])
    }
    assert marked == real_columns


def test_fully_balanced_problem_reports_the_pinch_band_ends():
    # With zero approach and matching streams the GCC is zero over the whole
    # range: every temperature is a pinch, so the hot pinch is the top and the
    # cold pinch the bottom of the band. Both used to be None.
    payload = _two_stream_payload(options={"THERMAL_DT_CONT": 0.0})
    payload["streams"][1]["t_supply"] = 50.0
    payload["streams"][1]["t_target"] = 150.0

    target = PinchProblem(payload, project_name="Site").target.direct_heat_integration()

    assert target.hot_utility_target == pytest.approx(0.0)
    assert target.cold_utility_target == pytest.approx(0.0)
    assert target.hot_pinch == pytest.approx(150.0)
    assert target.cold_pinch == pytest.approx(50.0)


def _balanced_payload_with_utilities() -> dict:
    # H 200 to 100 and C 90 to 190, 1000 kW each, at a 5 K contribution,
    # with steam at 250 C and cooling water at 20 C that neither needs.
    return {
        "streams": [
            {
                "zone": "Site",
                "name": "H",
                "t_supply": 200.0,
                "t_target": 100.0,
                "heat_flow": 1000.0,
                "dt_cont": 5.0,
                "htc": 1.0,
            },
            {
                "zone": "Site",
                "name": "C",
                "t_supply": 90.0,
                "t_target": 190.0,
                "heat_flow": 1000.0,
                "dt_cont": 5.0,
                "htc": 1.0,
            },
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": 250.0,
                "t_target": 249.0,
                "price": 20.0,
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": 20.0,
                "t_target": 30.0,
                "price": 4.0,
            },
        ],
        "options": {},
    }


def test_a_balanced_problem_needs_one_unit_and_is_charged_for_one():
    # Review finding 73 (G-CORE-8): the balanced net curve is zero on every
    # row, so the minimum units came out 0 while capital was charged for one.
    target = PinchProblem(
        _balanced_payload_with_utilities(), project_name="Site"
    ).target.heat_exchanger_area_and_cost()

    assert target.num_units == pytest.approx(1.0)


def test_a_balanced_problems_pinch_band_is_the_process_streams_not_the_utilities():
    # Review finding 73 (G-CORE-8): with steam at 250 C and cooling water at
    # 20 C the band ends were the utilities' (250 and 20); the test above
    # passed only because the default utilities sit on the process ends.
    # H 200 to 100 and C 90 to 190 at a 5 K contribution: shifted 195 to 95.
    payload = {
        "streams": [
            {
                "zone": "Site",
                "name": "H",
                "t_supply": 200.0,
                "t_target": 100.0,
                "heat_flow": 1000.0,
                "dt_cont": 5.0,
                "htc": 1.0,
            },
            {
                "zone": "Site",
                "name": "C",
                "t_supply": 90.0,
                "t_target": 190.0,
                "heat_flow": 1000.0,
                "dt_cont": 5.0,
                "htc": 1.0,
            },
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": 250.0,
                "t_target": 249.0,
                "price": 20.0,
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": 20.0,
                "t_target": 30.0,
                "price": 4.0,
            },
        ],
        "options": {},
    }

    target = PinchProblem(payload, project_name="Site").target.direct_heat_integration()

    assert target.hot_utility_target == pytest.approx(0.0)
    assert target.hot_pinch == pytest.approx(195.0)
    assert target.cold_pinch == pytest.approx(95.0)


def test_two_separate_balanced_bands_count_as_two_subnetworks():
    # Codex review of #687: H1 200 to 150 with C1 140 to 190, and H2 100 to
    # 50 with C2 40 to 90, balance in two bands with no heat between them;
    # taken as one band they counted 4 - 1 = 3 units, not 2.
    def stream(name, supply, target):
        return {
            "zone": "Site",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": 500.0,
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    payload = _balanced_payload_with_utilities()
    payload["streams"] = [
        stream("H1", 200.0, 150.0),
        stream("C1", 140.0, 190.0),
        stream("H2", 100.0, 50.0),
        stream("C2", 40.0, 90.0),
    ]

    target = PinchProblem(
        payload, project_name="Site"
    ).target.heat_exchanger_area_and_cost()

    assert target.hot_utility_target == pytest.approx(0.0)
    assert target.num_units == pytest.approx(2.0)


# A recovery that is rounding (review of 2026-12-25, G-CORE-32)


def test_a_case_with_nothing_to_recover_reports_none():
    # Every hot stream lies below every cold one. The recovery came out at
    # -1.1e-13 kW and its limit likewise, a degree of integration of -200 %.
    def record(name, supply, target, heat_flow):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": heat_flow,
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    problem = PinchProblem(
        {
            "streams": [
                record("H", 61.3, 47.9, 333.3),
                record("C", 88.7, 121.1, 777.7),
                record("C2", 93.1, 140.3, 411.7),
            ],
            "utilities": [],
            "options": {},
        },
        project_name="Site",
    )

    target = problem.target.direct_heat_integration()

    assert target.heat_recovery_target == 0.0
    assert target.heat_recovery_limit == 0.0
    assert target.degree_of_int == 1.0

    # Through the utilities as well: -3.4e-9 kW, a difference of two loads.
    site = problem.target.indirect_heat_integration()

    assert site.heat_recovery_target == 0.0
    assert site.degree_of_int == 1.0
