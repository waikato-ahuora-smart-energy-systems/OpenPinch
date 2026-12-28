"""Only net heating and cooling are charged (user rule, 2026-11-27).

Every rejected heat ends at ambient. The coldest cold utility that is not
refrigeration (its supply above ``ENV_TEMPERATURE``) rejects to ambient and
its price is the cooling price. Any other cold utility above ambient, steam
raising included, costs that price: raising steam is not a cost in itself,
and steam no one uses is vented or condensed on cooling water. A negative
price on steam raising is an export credit, which the steam exported earns
(user, 2026-12-08). Refrigeration
costs its own price (the work) plus the ambient price on the heat it takes
and that work, the work per unit of heat being its price over
``COSTING_HPR_ELE_PRICE``. Hot utilities keep their own price.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.application.problem import PinchProblem

pytestmark = pytest.mark.carnot_lift_unlimited


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, t_supply, t_target, heat_flow):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": _quantity(t_supply, "degC"),
        "t_target": _quantity(t_target, "degC"),
        "heat_flow": _quantity(heat_flow, "kW"),
        "dt_cont": _quantity(5.0, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _utility(name, kind, t_supply, t_target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _quantity(t_supply, "degC"),
        "t_target": _quantity(t_target, "degC"),
        "price": _quantity(price, "$/MWh"),
        "dt_cont": _quantity(2.5, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _problem() -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("H1", 200.0, 0.0, 200.0),
                _stream("C1", 30.0, 160.0, 100.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPS", "Both", 140.0, 139.9, 30.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
                _utility("ChW", "Cold", 5.0, 10.0, 25.0),
            ],
            "options": {"ENV_TEMPERATURE": 15.0, "COSTING_HPR_ELE_PRICE": 100.0},
        }
    )


def _prices(utilities) -> dict[str, float]:
    return {u.name: float(u.price.to("$/MW/h").value) for u in utilities}


def test_cold_utilities_above_ambient_cost_the_ambient_price():
    root = _problem()._require_prepared_root_zone()

    cold = _prices(root.cold_utilities)

    assert cold["CW"] == pytest.approx(5.0)
    assert cold["LPS"] == pytest.approx(5.0)
    assert _prices(root.hot_utilities)["LPS"] == pytest.approx(30.0)


def test_refrigeration_costs_its_work_and_the_rejection_of_heat_and_work():
    cold = _prices(_problem()._require_prepared_root_zone().cold_utilities)

    # 25 for the work, and 5 on the heat plus 0.25 of work per unit of heat.
    assert cold["ChW"] == pytest.approx(25.0 + 5.0 * 1.25)


def test_with_none_above_ambient_the_warmest_cold_utility_rejects_to_it():
    """Water at 10 and 5 C reaches the process's cold end, so no default CU
    is added and no cold utility is above ambient (15 C). The warmest is
    taken as the one rejecting to ambient (cooling water as given, as in
    ``basic_pinch``, whose only cold utility is at 10 C): it keeps its
    price, and the colder one is refrigeration rejecting through it."""
    problem = PinchProblem(
        {
            "streams": [_stream("H1", 200.0, 40.0, 160.0)],
            "utilities": [
                _utility("CW", "Cold", 10.0, 15.0, 4.0),
                _utility("ChW", "Cold", 5.0, 10.0, 25.0),
            ],
            "options": {"ENV_TEMPERATURE": 15.0, "COSTING_HPR_ELE_PRICE": 100.0},
        }
    )

    cold = _prices(problem._require_prepared_root_zone().cold_utilities)

    assert set(cold) == {"CW", "ChW"}
    assert cold["CW"] == pytest.approx(4.0)
    assert cold["ChW"] == pytest.approx(25.0 + 4.0 * 1.25)


def test_a_capped_rejector_leaves_the_marginal_price_to_the_default_utility():
    """Cooling water is capped at 50 kW, so a default CU is added for the
    rest. Heat beyond the cap ends at ambient through the default CU, so its
    price, not cooling water's, is what other cold utilities cost; cooling
    water keeps its own (Codex review of #552)."""
    source = _problem().to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "CW":
            utility["maximum_heat_flow"] = _quantity(50.0, "kW")
    problem = PinchProblem(source)

    cold = _prices(problem._require_prepared_root_zone().cold_utilities)

    assert cold["CW"] == pytest.approx(5.0)
    assert cold["CU"] == pytest.approx(100.0)
    assert cold["LPS"] == pytest.approx(100.0)


def test_a_limit_sets_the_cooling_price_only_where_the_case_needs_more():
    """The process needs 100 kW of cooling. By day the cooling water may give
    150 kW, so every price is the one without a limit, also that of the
    default CU, which is there for H1's last kelvins. By night it may give
    50 kW, the rest leaves through the default CU, and that one's price is
    the cooling price."""
    source = _problem().to_problem_json()
    free = _prices(PinchProblem(source)._require_prepared_root_zone().cold_utilities)
    source["options"]["PROBLEM_PERIOD_IDS"] = ["day", "night"]
    for utility in source["utilities"]:
        if utility["name"] == "CW":
            utility["maximum_heat_flow"] = {"values": [150.0, 50.0], "unit": "kW"}

    root = PinchProblem(source)._require_prepared_root_zone()

    cold = {
        u.name: np.broadcast_to(u.price.to("$/MW/h").value, 2)
        for u in root.cold_utilities
    }
    assert {name: by_period[0] for name, by_period in cold.items()} == (
        pytest.approx(free)
    )
    assert cold["LPS"][1] == pytest.approx(100.0)
    assert cold["ChW"][1] == pytest.approx(25.0 + 100.0 * 1.25)
    assert cold["CW"][1] == pytest.approx(5.0)
    assert cold["CU"][1] == pytest.approx(100.0)


def test_a_limit_is_compared_with_what_each_process_needs_on_its_own():
    """C1 is heated in another process, so H1 needs 200 kW of cooling, more
    than the 150 kW the water may give, though the two together would need
    100 kW. Heat leaves through the default CU, whose price is the cooling
    price."""
    source = _problem().to_problem_json()
    source.pop("zone_tree", None)
    for stream in source["streams"]:
        stream["zone"] = "Heating" if stream["name"] == "C1" else "Cooling"
    for utility in source["utilities"]:
        if utility["name"] == "CW":
            utility["maximum_heat_flow"] = _quantity(150.0, "kW")

    cold = _prices(PinchProblem(source)._require_prepared_root_zone().cold_utilities)

    assert cold["LPS"] == pytest.approx(100.0)


def test_a_residual_case_keeps_the_input_prices():
    """A residual case is written from a target's prepared utilities. Their
    prices include the rejection charge, and preparing the residual case
    charged it again: chilled water at 25 $/MWh came back at 37.5 and grew
    with each round trip (Codex review of #552)."""
    source = PinchProblem("basic_pinch.json").to_problem_json()
    source["utilities"].append(_utility("ChW", "Cold", 5.0, 10.0, 25.0))
    problem = PinchProblem(source)
    heat_pump = problem.target.carnot_heat_pump(
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    residual = problem.residual_utility(base_target=heat_pump)

    (chw,) = [u for u in residual.to_problem_json()["utilities"] if u["name"] == "ChW"]
    assert chw["price"]["value"] == pytest.approx(25.0)


def test_a_residual_case_prices_a_limit_as_the_case_it_comes_from():
    """The cooling water may give far more than either case needs, so its
    price is the cooling price in both. The residual case has no streams, and
    took any limit as reached."""
    source = PinchProblem("basic_pinch.json").to_problem_json()
    source["utilities"].append(_utility("ChW", "Cold", 5.0, 10.0, 25.0))
    for utility in source["utilities"]:
        if utility["name"] == "CU":
            utility["maximum_heat_flow"] = _quantity(1.0e6, "kW")
    problem = PinchProblem(source)
    heat_pump = problem.target.carnot_heat_pump(
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    residual = problem.residual_utility(base_target=heat_pump)

    given = _prices(problem._require_prepared_root_zone().cold_utilities)
    left = _prices(residual._require_prepared_root_zone().cold_utilities)
    assert left["ChW"] == pytest.approx(given["ChW"])


def test_a_targets_provenance_names_the_utility_that_sets_the_ambient_price():
    """Nothing told a user which utility the costs took as rejecting heat to
    ambient; every result's provenance now names it, period by period."""
    target = _problem().target.direct_heat_integration()

    sink = target.provenance.effective_settings["AMBIENT_SINK"]

    assert sink == {"0": {"utility": "CW", "price": pytest.approx(5.0)}}


def test_a_case_with_no_cold_utility_above_ambient_is_warned():
    """With none at or above ENV_TEMPERATURE, the warmest cold utility is
    assumed to reject heat to ambient; the user is told which, and that
    ENV_TEMPERATURE decides it."""
    with pytest.warns(UserWarning, match=r"CW.*ENV_TEMPERATURE"):
        PinchProblem(
            {
                "streams": [_stream("H1", 200.0, 40.0, 160.0)],
                "utilities": [
                    _utility("CW", "Cold", 10.0, 15.0, 4.0),
                    _utility("ChW", "Cold", 5.0, 10.0, 25.0),
                ],
                "options": {"ENV_TEMPERATURE": 15.0},
            }
        )._require_prepared_root_zone()


def test_a_lone_cold_utility_below_ambient_is_not_warned():
    """``basic_pinch`` cools on one utility at 10 C, below the 15 C default
    ambient. Alone it keeps its own price, so the assumption prices nothing
    else and is not worth a warning on every use of the case."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PinchProblem("basic_pinch.json")._require_prepared_root_zone()

    assert not [w for w in caught if "ENV_TEMPERATURE" in str(w.message)]


def test_a_capped_lone_utility_below_ambient_is_not_taken_as_the_sink():
    """Cooling water at 10 C, capped, is the only cold utility given, so a
    default CU is added and sets the price at the margin. The warning that
    the warmest given utility was assumed named the water, which sets no
    price there (Codex review of #559)."""
    import warnings

    water = {
        **_utility("CW", "Cold", 10.0, 15.0, 4.0),
        "maximum_heat_flow": _quantity(50.0, "kW"),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PinchProblem(
            {
                "streams": [_stream("H1", 200.0, 40.0, 160.0)],
                "utilities": [water],
                "options": {"ENV_TEMPERATURE": 15.0},
            }
        )._require_prepared_root_zone()

    assert not [w for w in caught if "ENV_TEMPERATURE" in str(w.message)]


def test_a_lone_utility_that_never_reaches_its_limit_is_not_warned():
    """The default CU the limit adds is there for the heat beyond it, at its
    own price, so taking the lone utility to reject heat to ambient still
    prices nothing else."""
    import warnings

    source = PinchProblem("basic_pinch.json").to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "CU":
            utility["maximum_heat_flow"] = _quantity(1.0e6, "kW")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        root = PinchProblem(source)._require_prepared_root_zone()

    assert not [w for w in caught if "ENV_TEMPERATURE" in str(w.message)]
    assert _prices(root.cold_utilities) == pytest.approx({"CU": 10.0, "CU_1": 100.0})


def test_a_capped_ambient_sink_is_warned():
    """Cooling water capped at 50 kW leaves the default CU to set the price
    of heat rejected beyond the cap; the user is told so."""
    source = _problem().to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "CW":
            utility["maximum_heat_flow"] = _quantity(50.0, "kW")

    with pytest.warns(UserWarning, match=r"CW.*capped.*CU"):
        PinchProblem(source)._require_prepared_root_zone()


def test_a_steam_main_never_sets_the_cooling_price():
    """Cooling water at 10 C, below the 15 C ambient, was priced as a chiller
    whose heat leaves through the steam main at 40: 47.00 $/h for heat it
    takes at 5. The main was the only cold utility above ambient."""
    source = {
        "streams": [_stream("H1", 60.0, 30.0, 1000.0)],
        "utilities": [
            _utility("LPS", "Both", 140.0, 139.9, 40.0),
            _utility("CW", "Cold", 10.0, 15.0, 5.0),
        ],
    }

    with pytest.warns(UserWarning, match=r"CW .* taken to reject heat to ambient"):
        target = PinchProblem(source).target.direct_heat_integration()

    assert target.utility_cost == pytest.approx(5.0)


@pytest.mark.parametrize("ambient", [15.0, 5.0, -20.0])
def test_a_chiller_pays_for_its_heat_and_work_in_cold_weather_too(ambient):
    """Chilled water at 6 C counted as cooling water when it is 5 C outside,
    so its heat and its work were rejected for nothing: 12.50 $/h. The
    cooling water sets the ambient price in any weather (user, 2026-12-26)."""
    target = PinchProblem(
        {
            "streams": [_stream("H1", 30.0, 20.0, 500.0)],
            "utilities": [
                _utility("CW", "Cold", 25.0, 35.0, 2.0),
                _utility("ChW", "Cold", 6.0, 12.0, 25.0),
            ],
            "options": {"ENV_TEMPERATURE": ambient, "COSTING_HPR_ELE_PRICE": 100.0},
        }
    ).target.direct_heat_integration()

    assert target.utility_cost == pytest.approx(0.5 * (25.0 + 2.0 * 1.25))


def test_steam_raised_for_export_earns_its_credit():
    """A negative price on steam raising is the price a neighbour pays for
    it, earned on the steam exported (user, 2026-12-08: "Credit is only
    earned when exporting the utility outside the site ... costed
    everywhere, net per level"; row 10.3). It was replaced by the ambient
    price with a warning (decided 2026-11-27). A cold utility alone at its
    level is all exported; the site balance credits only dumps of raised
    steam."""
    source = _problem().to_problem_json()
    source["utilities"].append(_utility("LPG", "Cold", 120.0, 120.1, -10.0))

    root = PinchProblem(source)._require_prepared_root_zone()

    assert _prices(root.cold_utilities)["LPG"] == pytest.approx(-10.0)


def test_a_network_design_earns_the_export_credit_too():
    """Targets and designs agree: synthesis prices the steam a process
    raises for export at its credit, over the annual operating time."""
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        problem_to_solver_arrays,
    )

    source = _problem().to_problem_json()
    source["utilities"].append(_utility("LPG", "Cold", 120.0, 120.1, -10.0))
    problem = PinchProblem(source)

    arrays = problem_to_solver_arrays(problem, 10.0)

    hours = problem.master_zone.config.costing.annual_op_time / 1000.0
    lpg = arrays.axis_maps["cold_utilities"]["Cold Utility.LPG"]
    assert arrays.arrays["cu_cost_period"][0][lpg] == pytest.approx(-10.0 * hours)


def test_the_ambient_rejector_keeps_its_own_segment_prices():
    from tests.analysis.heat_exchanger_networks.test_segmented_streams import (
        _segmented_problem,
    )

    root = _segmented_problem(segmented_cold_utility=True)
    (cu,) = root._require_prepared_root_zone().cold_utilities

    assert [float(s.price.to("$/MW/h").value) for s in cu.segments] == [30.0, 90.0]


def test_the_cheapest_utility_rejecting_to_ambient_sets_the_cooling_price():
    # Air at 1 $/MWh beside cooling water at 5: the coldest (cooling water)
    # set the price, so the air cooler cost 5. The cheapest of the cold
    # utilities near ambient now sets it; steam raised at 0 $/MWh is not one
    # of them, so cooling is not free (review finding 48, answer 7, decided
    # 2026-12-03). Heat the air does not take costs the cooling water's own
    # price: it was charged at 1 as if it left through the air (P5.2 of 0.13.1).
    problem = PinchProblem(
        {
            "streams": [_stream("H1", 200.0, 30.0, 100.0)],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPS", "Cold", 120.0, 120.1, 0.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
                _utility("Air", "Cold", 25.0, 35.0, 1.0),
            ],
            "options": {"ENV_TEMPERATURE": 15.0},
        }
    )

    cold = _prices(problem._require_prepared_root_zone().cold_utilities)

    assert [cold[name] for name in ("LPS", "Air", "CW")] == pytest.approx(
        [1.0, 1.0, 5.0]
    )


def test_a_capped_cheapest_rejector_leaves_the_margin_to_an_uncapped_one():
    # Air at 1 $/MWh is capped at 50 kW beside uncapped cooling water at 5,
    # which reaches the stream's cold end, so no default CU is added. Heat beyond the air's cap leaves through
    # the cooling water, whose price is the cooling price at the margin;
    # the air keeps its own (raised by the review of #605).
    air = _utility("Air", "Cold", 25.0, 35.0, 1.0)
    air["maximum_heat_flow"] = _quantity(50.0, "kW")
    problem = PinchProblem(
        {
            "streams": [_stream("H1", 200.0, 40.0, 100.0)],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPS", "Cold", 120.0, 120.1, 0.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
                air,
            ],
            "options": {"ENV_TEMPERATURE": 15.0},
        }
    )

    cold = _prices(problem._require_prepared_root_zone().cold_utilities)

    assert "CU" not in cold
    assert cold["Air"] == pytest.approx(1.0)
    assert cold["CW"] == pytest.approx(5.0)
    assert cold["LPS"] == pytest.approx(5.0)


def test_an_uncapped_cooler_sets_the_margin_before_the_default_cu():
    # Cooling water is capped beside air, whose cooling cannot reach the
    # stream's cold end, so a default CU is there too. Heat beyond the
    # water's cap leaves through the air (row S2.1: the other coolers, then
    # the default), so its price is the cooling price at the margin; the
    # default CU's 100 $/MWh was, for the steam raised and the brine's heat.
    water = _utility("CW", "Cold", 20.0, 25.0, 5.0)
    water["maximum_heat_flow"] = _quantity(50.0, "kW")
    problem = PinchProblem(
        {
            "streams": [_stream("H1", 200.0, 20.0, 200.0)],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPS", "Cold", 120.0, 120.1, 0.0),
                water,
                _utility("Air", "Cold", 25.0, 35.0, 9.0),
                _utility("Brine", "Cold", -5.0, 0.0, 40.0),
            ],
            "options": {"ENV_TEMPERATURE": 15.0, "COSTING_HPR_ELE_PRICE": 100.0},
        }
    )

    cold = _prices(problem._require_prepared_root_zone().cold_utilities)

    assert [cold[name] for name in ("CW", "Air", "CU")] == [5.0, 9.0, 100.0]
    assert cold["LPS"] == pytest.approx(9.0)
    assert cold["Brine"] == pytest.approx(40.0 + 9.0 * 1.4)


def test_a_default_cu_behind_a_given_cold_utility_that_cannot_reach_is_warned():
    """Review finding 73 (G-CORE-12): cooling water at 16 C cannot cool a hot
    stream to 10 C, so a 0 C default CU takes 120 of 800 kW at the default
    price, charged as refrigeration, and nothing said so."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PinchProblem(
            {
                "streams": [
                    _stream("H1", 150.0, 10.0, 1400.0),
                    _stream("C1", 60.0, 120.0, 600.0),
                ],
                "utilities": [
                    _utility("HU", "Hot", 300.0, 299.0, 20.0),
                    _utility("CW", "Cold", 16.0, 17.0, 4.0),
                ],
            }
        )._require_prepared_root_zone()

    messages = [str(w.message) for w in caught if "CW" in str(w.message)]
    assert len(messages) == 1
    assert "default cold utility CU" in messages[0]


def test_no_default_cu_warning_beside_cooling_water_that_takes_all_the_cooling():
    """Review G-APP-4: cooling water 15 to 25 C reaches the coldest hot
    stream's limit at its cold end and takes all the cooling, so the backup
    CU takes nothing; the warning that it cannot reach was false."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem = PinchProblem(
            {
                "streams": [
                    _stream("H1", 170.0, 60.0, 330.0),
                    _stream("H2", 150.0, 30.0, 180.0),
                    _stream("C1", 20.0, 135.0, 230.0),
                    _stream("C2", 80.0, 140.0, 240.0),
                ],
                "utilities": [
                    _utility("Steam", "Hot", 250.0, 249.0, 40.0),
                    _utility("CW", "Cold", 15.0, 25.0, 5.0),
                ],
            }
        )
        problem.target.direct_heat_integration()

    target = problem.results.targets[0]
    cooling = {u.name: u.heat_flow.value for u in target.cold_utilities}
    assert cooling["CW"] == pytest.approx(target.Qc.value, abs=1e-6)
    assert not [w for w in caught if "default cold utility" in str(w.message)]


@pytest.mark.parametrize("zone", ["Process", "Other"])
def test_outside_air_hides_no_process_heat_on_the_default_cooler(zone):
    """K5 (second review of 0.13.1): cooling water limited to 200 kW leaves 450
    kW of process heat to the default CU. 50 kW of a heat pump's outside air,
    in any zone, silenced the warning of it."""
    air = {"machine": "HP", "duty": "heat_pump", "role": "ambient_source"}
    problem = PinchProblem(
        {
            "streams": [
                {**_stream("H", 150.0, 60.0, 750.0), "zone": "Process"},
                {**_stream("C", 80.0, 120.0, 100.0), "zone": "Process"},
                {**_stream("Air", 15.0, 10.0, 50.0), "zone": zone, "heat_pump": air},
            ],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.0, 40.0),
                _utility("CW", "Cold", 20.0, 30.0, 2.0) | {"maximum_heat_flow": 200.0},
            ],
        },
        project_name="Works",
    )

    with pytest.warns(UserWarning, match="utility CU carries 450 kW"):
        problem.target.direct_heat_integration(zone="Process")


def test_outside_air_that_a_heat_pump_leaves_is_no_cooling_to_warn_of():
    """The outside air a machine draws on is a hot stream of its case. What the
    machine leaves of it, at the contributions of a target, is no heat to
    remove, so it is no reason to name the backup cooler."""
    import warnings

    machine = {"machine": "HP", "duty": "heat_pump"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem = PinchProblem(
            {
                "streams": [
                    _stream("C1", 40.0, 90.0, 600.0),
                    {
                        **_stream("Air", 15.0, 14.0, 400.0),
                        "heat_pump": {**machine, "role": "ambient_source"},
                    },
                    {
                        **_stream("Evaporator", 12.0, 12.1, 400.0),
                        "heat_pump": {**machine, "role": "evaporator"},
                    },
                ],
                "utilities": [
                    _utility("Steam", "Hot", 250.0, 249.0, 40.0),
                    _utility("CW", "Cold", 15.0, 20.0, 5.0),
                ],
            }
        )
        target = problem.target.direct_heat_integration()

    assert target.cold_utility_target == pytest.approx(400.0)
    assert not [w for w in caught if "carries" in str(w.message)]
