"""What a utility placement says about prices and default utilities."""

from __future__ import annotations

import warnings

from OpenPinch import PinchProblem

_OPTIONS = {
    "iteration_limit": 3,
    "evaluation_limit": 6,
    "candidate_limit": 1,
    "run_count": 1,
    "seed": 20260715,
}


def _priced_case():
    """One feed heated by 2,150 kW beside a product cooled by 1,000 kW, its
    steam and cooling water priced."""

    def stream(name, supply, target, duty):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 5.0,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": {"value": 5.0, "unit": "delta_degC"},
        }

    return PinchProblem(
        {
            "streams": [
                stream("Feed", 100.0, 160.0, 2150.0),
                stream("Product", 80.0, 40.0, 1000.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 250.0, 249.0, 40.0),
                utility("CW", "Cold", 15.0, 25.0, 5.0),
            ],
        },
        project_name="Site",
    )


def test_a_placement_period_says_what_it_leaves_to_the_default_utilities():
    # R-NUM-4: hot levels held to 700 kW on a demand of 2,150 kW leave
    # 1,450 kW to the default HU; the result only showed it in its rows.
    (limited, free) = (
        _priced_case().target.utility_placement(
            isothermal=2, zone="P", maximum_duties=limits, options=_OPTIONS
        )
        for limits in ({"hot_iso_1": 700.0, "hot_iso_2": 0.0}, None)
    )

    (short,) = limited.utility_placement_result.best.period_results
    left = getattr(short, "fallback_hot_duty", None)
    assert left is not None and abs(left.value - 1450.0) < 1e-6
    # On either side it is what the process needs beyond the placed levels.
    (whole,) = free.utility_placement_result.best.period_results
    for needed, levels, fallback in (
        (short.residual_cold_duty, short.cold_levels, short.fallback_cold_duty),
        (whole.residual_hot_duty, whole.hot_levels, whole.fallback_hot_duty),
    ):
        placed = sum(x.allocated_duty.value for x in levels if not x.is_fallback)
        assert abs(needed.value - placed - fallback.value) < 1e-6


def test_placement_does_not_say_what_a_trial_rejects_heat_to():
    # The product ends at 60 degC, so every trial level that cools it starts
    # above the reach of cooling water and air, and each trial named its
    # default CU as the utility taken to reject heat to ambient.
    source = _priced_case().to_problem_json()
    source["streams"][1]["t_target"] = 60.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PinchProblem(source).target.utility_placement(
            isothermal=2, zone="P", options=_OPTIONS
        )

    assert [w for w in caught if "ENV_TEMPERATURE" in str(w.message)] == []


def test_placement_does_not_call_its_own_trial_levels_unpriced():
    # E-PKG-12 (package review of 2026-12-25): the levels a search tries have
    # no price of the user's, and each trial said so for each of them, 1,793
    # warnings in one call.
    problem = _priced_case()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.target.utility_placement(isothermal=2, zone="P", options=_OPTIONS)

    assert [w for w in caught if "has no price" in str(w.message)] == []
