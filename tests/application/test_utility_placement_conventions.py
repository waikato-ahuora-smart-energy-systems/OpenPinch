"""Utility placement conventions: bounds, ambient, entropy basis and outputs."""

import math

import pytest

from OpenPinch import PinchProblem, PinchWorkspace

_OPTIONS = {
    "iteration_limit": 3,
    "evaluation_limit": 6,
    "candidate_limit": 1,
    "run_count": 1,
    "seed": 20260715,
}


@pytest.mark.parametrize(("isothermal", "sensible"), [(2, 1), (3, 2), (2, 3)])
def test_yee_grossmann_places_with_sensible_levels(isothermal, sensible):
    # HP steam at 680 K and cooling water at 300 K made the span bound reach
    # below absolute zero from the lowest supply temperature.
    problem = PinchProblem("Four-stream-Yee-and-Grossmann-1990-1.json")

    placed = problem.target.utility_placement(
        isothermal=isothermal,
        sensible=sensible,
        period_ids=("0",),
        options=_OPTIONS,
    )

    (period,) = placed.utility_placement_result.best.period_results
    assert [level.kind.value for level in period.hot_levels].count(
        "sensible"
    ) == sensible
    for level in period.hot_levels + period.cold_levels:
        assert level.target_temperature.unit == "degC"
        assert level.target_temperature.value > -273.15


@pytest.fixture(scope="module")
def placed_basic_pinch():
    problem = PinchProblem("basic_pinch.json")
    problem.update_options({"ENV_TEMPERATURE": 30.0})
    return problem.target.utility_placement(
        isothermal=2, sensible=1, period_ids=("0",), options=_OPTIONS
    )


def test_placement_exergy_uses_the_problem_ambient(placed_basic_pinch):
    (period,) = placed_basic_pinch.utility_placement_result.best.period_results
    thermodynamic = period.thermodynamic

    assert thermodynamic.ambient_temperature.value == pytest.approx(303.15)
    assert thermodynamic.exergy_destruction.value == pytest.approx(
        303.15 * thermodynamic.total_entropy_generation.value
    )


def _level_entropy_change(level) -> float:
    duty = level.allocated_duty.value
    inlet = level.supply_temperature.value + 273.15
    outlet = level.target_temperature.value + 273.15
    # Cooling (hot utility) lowers its entropy, heating raises it.
    return duty / abs(outlet - inlet) * math.log(outlet / inlet)


def test_placement_entropy_breakdown_uses_one_basis(placed_basic_pinch):
    (period,) = placed_basic_pinch.utility_placement_result.best.period_results
    thermodynamic = period.thermodynamic
    levels = [
        level
        for level in period.hot_levels + period.cold_levels
        if level.allocated_duty.value > 0.0
    ]

    utility_entropy = math.fsum(_level_entropy_change(level) for level in levels)

    assert thermodynamic.utility_entropy.value == pytest.approx(
        utility_entropy, rel=1e-6
    )
    assert (
        thermodynamic.process_entropy.value + thermodynamic.utility_entropy.value
    ) == pytest.approx(thermodynamic.total_entropy_generation.value, rel=1e-9)


def test_placement_local_method_is_a_closed_choice():
    from OpenPinch.contracts.utility_placement import (
        UtilityPlacementLocalMethod,
        UtilityPlacementOptions,
    )
    from OpenPinch.optimisation.models import LOCAL_METHODS

    assert tuple(method.value for method in UtilityPlacementLocalMethod) == (
        LOCAL_METHODS
    )
    assert UtilityPlacementOptions(local_method="Powell").local_method == "Powell"
    with pytest.raises(ValueError, match="local_method"):
        UtilityPlacementOptions(local_method="BFGS")


def test_direct_case_keeps_the_nearest_original_utility_properties():
    problem = PinchWorkspace(source="chocolate_factory.json").use_case("baseline")
    original = problem.to_problem_json()["utilities"]

    # A process zone places against its Direct Integration target.
    placed = problem.target.utility_placement(
        isothermal=2, sensible=2, zone="Almond", period_ids=("0",), options=_OPTIONS
    )

    best = placed.utility_placement_result.best
    levels = {
        level.template_key.name: level for level in best.hot_levels + best.cold_levels
    }
    for utility in placed.to_problem_json()["utilities"]:
        level = levels[utility["name"]]
        source = min(
            (item for item in original if item["type"] in (utility["type"], "Both")),
            key=lambda item: (
                item["name"] != utility["name"],
                abs(item["t_supply"]["value"] - level.supply_temperature.value),
            ),
        )
        assert utility["price"] == source["price"]
        assert utility["htc"] == source["htc"]
        # The case holds each level as it was tried, with THERMAL_DT_CONT and
        # not its source's own 2 K.
        assert utility["dt_cont"]["value"] == 5.0
        assert utility["t_supply"]["value"] == pytest.approx(
            level.supply_temperature.value
        )
        assert utility["t_target"]["value"] == pytest.approx(
            level.target_temperature.value
        )


@pytest.mark.parametrize(
    ("given", "same_as"),
    [({"dt_cont": 0.0}, 0.0), ({"dt_cont": 5.0}, 5.0), ({}, 5.0)],
    ids=["zero", "plain number", "left out, so THERMAL_DT_CONT"],
)
def test_an_approach_places_the_same_levels_however_it_is_given(given, same_as):
    """A plain number raised AttributeError; one left out counted as 0 K."""

    def installed(approach):
        source = PinchProblem("basic_pinch.json").to_problem_json()
        source["utilities"] = [
            {
                "name": name,
                "type": side,
                "t_supply": supply,
                "t_target": end,
                "price": 20.0,
                **approach,
            }
            for name, side, supply, end in (
                ("HPS", "Hot", 250.0, 249.0),
                ("LPS", "Hot", 200.0, 199.0),
                ("CW", "Cold", 15.0, 25.0),
            )
        ]
        problem = PinchProblem(source)
        zone = next(iter(problem.master_zone.subzones))
        placed = problem.target.utility_placement(zone=zone, options=_OPTIONS)
        placed_zone = placed.master_zone.get_subzone(zone)
        return {
            f"{utility.name} {field}": float(getattr(utility, field).value)
            for utility in (*placed_zone.hot_utilities, *placed_zone.cold_utilities)
            for field in (
                "supply_temperature",
                "effective_delta_t_contribution",
                "heat_flow",
            )
        }

    expected = installed({"dt_cont": {"value": same_as, "unit": "delta_degC"}})
    assert installed(given) == pytest.approx(expected)


@pytest.mark.parametrize("zone", [None, "Unit"], ids=["site", "process"])
def test_a_placed_level_reaches_what_it_serves_across_its_approach(zone):
    # The reboiler runs from 138 to 138.5 degC with a contribution of 5 K, and
    # so does a placed level (THERMAL_DT_CONT): it is met from 148.5 degC up,
    # and the condenser's 60 to 59.5 degC from 49.5 degC down. A site's levels
    # were tried and kept without one, so 143.5 degC was thought enough, and
    # the headline of a process counted levels 5 K from the case's own.
    def stream(name, supply, target, duty):
        return {
            "zone": "Unit",
            "name": name,
            "t_supply": {"value": supply, "unit": "degC"},
            "t_target": {"value": target, "unit": "degC"},
            "heat_flow": {"value": duty, "unit": "kW"},
            "dt_cont": {"value": 5.0, "unit": "delta_degC"},
        }

    problem = PinchProblem(
        {
            "streams": [
                stream("Reboiler", 138.0, 138.5, 1000.0),
                stream("Condenser", 60.0, 59.5, 800.0),
            ],
            "utilities": [
                {
                    "name": name,
                    "type": side,
                    "t_supply": {"value": supply, "unit": "degC"},
                    "t_target": {"value": target, "unit": "degC"},
                    "price": {"value": price, "unit": "$/MWh"},
                }
                for name, side, supply, target, price in (
                    ("Steam", "Hot", 200.0, 199.0, 30.0),
                    ("Water", "Cold", 15.0, 20.0, 2.0),
                )
            ],
        },
        project_name="Site",
    )

    placed = problem.target.utility_placement(
        isothermal=2, zone=zone, options={**_OPTIONS, "evaluation_limit": 200}
    )

    best = placed.utility_placement_result.best
    (period,) = best.period_results
    hot, cold = (
        [
            level.supply_temperature.value
            for level in levels
            if level.allocated_duty.value > 0.0 and not level.is_fallback
        ]
        for levels in (period.hot_levels, period.cold_levels)
    )
    assert hot and min(hot) >= 148.5 - 1e-6
    assert cold and max(cold) <= 49.5 + 1e-6
    assert best.thermodynamic_total.value == pytest.approx(
        period.thermodynamic.total_entropy_generation.value
    )
    assert {
        utility["dt_cont"]["value"]
        for utility in placed.to_problem_json()["utilities"]
        if utility["name"] not in {"HU", "CU"}
    } == {5.0}


def test_a_placed_case_targets_its_utilities_by_temperature():
    # The user's answer of 2026-12-21 (R4.6): targeting orders by price,
    # but placement places its levels as a temperature cascade and each
    # level takes the price of its nearest utility, so the case it writes
    # keeps that order; by price its levels would disagree with the
    # placement's allocation.
    problem = PinchProblem("basic_pinch.json")

    placed = problem.target.utility_placement(isothermal=2, options=_OPTIONS)

    options = placed.to_problem_json().get("options") or {}
    assert options.get("DIRECT_UTILITY_ORDER") == "temperature"


def test_total_site_case_keeps_price_and_htc_with_the_default_approach():
    problem = PinchProblem("basic_pinch.json")
    original = {
        utility["type"]: utility for utility in problem.to_problem_json()["utilities"]
    }

    placed = problem.target.utility_placement(
        isothermal=2, sensible=1, period_ids=("0",), options=_OPTIONS
    )

    (period,) = placed.utility_placement_result.best.period_results
    levels = {
        level.template_key.name: level
        for level in period.hot_levels + period.cold_levels
    }
    for utility in placed.to_problem_json()["utilities"]:
        source = original[utility["type"]]
        assert utility["price"] == source["price"]
        assert utility["htc"] == source["htc"]
        assert utility["dt_cont"]["value"] == 5.0
        level = levels[utility["name"]]
        assert utility["t_supply"]["value"] == pytest.approx(
            level.supply_temperature.value
        )


def test_a_placed_level_keeps_its_source_utilitys_emission_factor():
    # A placed level is the source utility at another temperature: it emits
    # as that utility does, not at COSTING_UTILITY_EMISSION_FACTOR.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.utility_placement import _optimized_utility
    from OpenPinch.contracts.utility_placement import (
        QuantityValue,
        UtilityPlacementBaseTarget,
    )

    level = SimpleNamespace(
        template_key=SimpleNamespace(name="hot_iso_1"),
        supply_temperature=QuantityValue(value=150.0, unit="degC"),
        target_temperature=QuantityValue(value=149.99, unit="degC"),
    )
    result = SimpleNamespace(
        request=SimpleNamespace(
            base_target=UtilityPlacementBaseTarget.DIRECT, maximum_duties=()
        ),
        units=SimpleNamespace(heat_flow="kW", temperature_difference="delta_degC"),
    )
    raw = {
        "price": {"value": 10.0, "unit": "$/MWh"},
        "emission_factor": {"value": 0.2, "unit": "kg/kWh"},
    }

    utility = _optimized_utility(level, "Hot", ("HU", 200.0, 1.0, raw), result, 5.0)

    assert utility.get("emission_factor") == raw["emission_factor"]


def test_source_utilities_are_matched_by_side_as_well_as_name():
    # A hot and a cold utility may share a name; each side's placed levels
    # must copy that side's price, htc and dt_cont, not the other side's.
    import json

    from OpenPinch.application.workflows.utility_placement import _utility_sources
    from OpenPinch.resources import read_sample_case

    case = json.loads(read_sample_case("basic_pinch.json"))
    hot = next(u for u in case["utilities"] if u["type"] == "Hot")
    cold = next(u for u in case["utilities"] if u["type"] == "Cold")
    case["utilities"] = [
        dict(hot, price={"value": 10.0, "unit": "$/MWh"}),
        dict(cold, name=hot["name"], price={"value": 99.0, "unit": "$/MWh"}),
    ]
    problem = PinchProblem(case)

    sources = _utility_sources(
        problem, problem.master_zone, problem.to_problem_json()["utilities"]
    )

    assert [raw["price"]["value"] for *_, raw in sources["Hot"]] == [10.0]
    assert [raw["price"]["value"] for *_, raw in sources["Cold"]] == [99.0]
