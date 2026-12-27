"""Process components survive JSON export, bundles and workspace copies."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from OpenPinch.application._problem.targeting.provenance import input_fingerprint
from OpenPinch.application.commands import run_command
from OpenPinch.application.problem import PinchProblem
from OpenPinch.application.workspace import PinchWorkspace
from OpenPinch.contracts.input import TargetInput

pytest.importorskip("CoolProp")

SAMPLE_CASE = "process_mvr.json"
SOURCE = "Evaporator vapour"
# Replaying the same call on the same input is the same arithmetic.
TARGET_REL_TOL = 1e-9


def _vapour(zone: str, *, heat_flow: float = 100.0) -> dict:
    return {
        "zone": zone,
        "name": SOURCE,
        "t_supply": 120.0,
        "t_target": 80.0,
        "p_supply": 101.325,
        "heat_flow": heat_flow,
        "dt_cont": 0.0,
        "htc": 1.0,
        "fluid_name": "Air",
        "fluid_phase": "gas",
    }


def _product(zone: str) -> dict:
    return {
        "zone": zone,
        "name": f"Product {zone}",
        "t_supply": 30.0,
        "t_target": 100.0,
        "heat_flow": 120.0,
        "dt_cont": 0.0,
        "htc": 1.0,
    }


def _two_train_payload() -> dict:
    return {
        "streams": [
            _vapour("Site/Train A"),
            _product("Site/Train A"),
            _vapour("Site/Train B", heat_flow=60.0),
            _product("Site/Train B"),
        ],
        "utilities": [],
        "zone_tree": {
            "name": "Site",
            "type": "Site",
            "children": [
                {"name": "Train A", "type": "Process Zone"},
                {"name": "Train B", "type": "Process Zone"},
            ],
        },
        "options": {},
    }


def _with_mvr(**kwargs) -> PinchProblem:
    problem = PinchProblem(SAMPLE_CASE)
    problem.components.add_process_mvr(
        SOURCE, **{"mvr_stage_t_lift": 10.0, "liquid_injection": False, **kwargs}
    )
    return problem


def _direct_targets(problem: PinchProblem) -> tuple[float, float, float]:
    target = problem.target.direct_heat_integration()
    return (
        float(target.hot_utility_target),
        float(target.cold_utility_target),
        # A case without components leaves this unset.
        float(target.process_component_work_target or 0.0),
    )


def _assert_same_targets(copied: PinchProblem, original: PinchProblem) -> None:
    assert _direct_targets(copied) == pytest.approx(
        _direct_targets(original), rel=TARGET_REL_TOL
    )


def _reloaded(problem: PinchProblem) -> PinchProblem:
    """Pass the export through real JSON text, as a saved file does."""
    return PinchProblem(json.loads(json.dumps(problem.to_problem_json())))


def test_json_round_trip_keeps_the_component_and_its_targets():
    original = _with_mvr(mvr_id="evaporator", n_stages=2)

    copied = _reloaded(original)

    assert list(copied.process_components) == ["evaporator"]
    component = copied.process_components["evaporator"]
    assert component.problem is copied
    assert component.active is True
    assert component.settings == original.process_components["evaporator"].settings
    _assert_same_targets(copied, original)
    # Without the MVR the same case targets different utilities.
    assert _direct_targets(PinchProblem(SAMPLE_CASE))[:2] != pytest.approx(
        _direct_targets(original)[:2], rel=TARGET_REL_TOL
    )


def test_export_records_the_call_in_json_values():
    record = _with_mvr(
        mvr_id="evaporator",
        compressor_efficiency=0.73,
    ).to_problem_json()["process_components"][0]

    assert record == {
        "type": "process_mvr",
        "id": "evaporator",
        "source_streams": record["source_streams"],
        "n_stages": 1,
        "liquid_injection": False,
        "mvr_stage_t_lift": 10.0,
        "mvr_stage_pressure_ratio": None,
        "compressor_efficiency": 0.73,
        "motor_efficiency": None,
        "active": True,
    }
    assert [source["name"] for source in record["source_streams"]] == [SOURCE]


def test_round_trip_keeps_pressure_ratio_and_stream_object_selector():
    original = PinchProblem(SAMPLE_CASE)
    source = next(s for s in original.hot_streams if s.name == SOURCE)
    original.components.add_process_mvr(
        source, mvr_stage_pressure_ratio=1.5, liquid_injection=True
    )

    copied = _reloaded(original)

    assert copied.process_components["mvr_1"].settings == (
        original.process_components["mvr_1"].settings
    )
    _assert_same_targets(copied, original)


def test_efficiencies_left_unset_still_follow_the_options_after_a_round_trip():
    copied = _reloaded(_with_mvr(motor_efficiency=0.9))

    copied.update_options({"PROCESS_MVR_ETA_COMP": 0.6, "PROCESS_MVR_ETA_MOTOR": 0.5})

    settings = copied.process_components["mvr_1"].settings
    assert settings.eta_mvr_comp == pytest.approx(0.6)
    assert settings.eta_motor == pytest.approx(0.9)


def test_round_trip_picks_the_same_stream_when_display_names_repeat():
    original = PinchProblem(_two_train_payload())
    original.components.add_process_mvr(
        "Site/Train B.Evaporator vapour", mvr_stage_t_lift=10.0, mvr_id="b_only"
    )
    original.components.add_process_mvr(
        "Site/Train A.Evaporator vapour", mvr_stage_t_lift=5.0, mvr_id="a_only"
    )

    copied = _reloaded(original)

    assert list(copied.process_components) == ["b_only", "a_only"]
    for key, component in original.process_components.items():
        assert copied.process_components[key].affected_zone_paths == (
            component.affected_zone_paths
        )
    _assert_same_targets(copied, original)


def test_round_trip_keeps_every_stream_a_name_selector_matched():
    original = PinchProblem(_two_train_payload())
    original.components.add_process_mvr(SOURCE, mvr_stage_t_lift=10.0)

    copied = _reloaded(original)

    assert len(copied.process_components["mvr_1"].stream_records) == 2
    _assert_same_targets(copied, original)


def test_round_trip_finds_duplicate_names_in_one_zone():
    payload = _two_train_payload()
    payload["streams"].append(_vapour("Site/Train A", heat_flow=40.0))
    original = PinchProblem(payload)
    original.components.add_process_mvr("Evaporator vapour_1", mvr_stage_t_lift=10.0)

    copied = _reloaded(original)

    record = copied.process_components["mvr_1"].stream_records[0]
    assert record.original_stream.name == "Evaporator vapour_1"
    _assert_same_targets(copied, original)


def test_round_trip_keeps_a_later_component_on_a_released_source():
    original = _with_mvr(mvr_id="first")
    original.process_components["first"].deactivate()
    original.components.add_process_mvr(
        SOURCE, mvr_id="second", mvr_stage_t_lift=5.0, liquid_injection=False
    )

    copied = _reloaded(original)

    assert copied.process_components["first"].active is False
    assert copied.process_components["second"].active is True
    _assert_same_targets(copied, original)


def test_round_trip_keeps_a_component_fed_by_another_component():
    original = _with_mvr(mvr_id="first")
    replacement = original.process_components["first"].replacement_streams[0]
    original.components.add_process_mvr(
        replacement.name, mvr_id="second", mvr_stage_t_lift=5.0, liquid_injection=False
    )

    copied = _reloaded(original)

    assert list(copied.process_components) == ["first", "second"]
    _assert_same_targets(copied, original)


def test_export_of_a_reloaded_case_is_stable():
    first = _reloaded(_with_mvr())
    second = _reloaded(first)

    assert second.to_problem_json() == first.to_problem_json()
    assert input_fingerprint(second) == input_fingerprint(first)


def test_multiperiod_round_trip_matches_each_period():
    payload = _two_train_payload()
    payload["options"] = {"PROBLEM_PERIOD_IDS": ["low", "high"]}
    payload["streams"][0]["heat_flow"] = {"values": [100.0, 130.0], "unit": "kW"}
    original = PinchProblem(payload)
    original.components.add_process_mvr(
        "Site/Train A.Evaporator vapour", mvr_stage_t_lift=10.0
    )

    copied = _reloaded(original)

    for period_id in ("low", "high"):
        work = [
            problem.target.direct_heat_integration(
                period_id=period_id
            ).process_component_work_target
            for problem in (copied, original)
        ]
        assert work[0] == pytest.approx(work[1], rel=TARGET_REL_TOL)
        assert work[0] > 0.0


def test_saving_a_loaded_file_keeps_the_component(tmp_path):
    original = _with_mvr()
    path = tmp_path / "case.json"
    path.write_text(json.dumps(original.to_problem_json()), encoding="utf-8")

    copied = PinchProblem(path)

    assert list(copied.process_components) == ["mvr_1"]
    _assert_same_targets(copied, original)


def test_a_target_input_source_keeps_the_component():
    original = _with_mvr()

    copied = PinchProblem(TargetInput.model_validate(original.to_problem_json()))

    assert list(copied.process_components) == ["mvr_1"]
    _assert_same_targets(copied, original)


@pytest.mark.parametrize("read", [lambda p: p.problem_data, lambda p: p.validate()])
def test_input_snapshots_can_rebuild_the_case_with_its_components(read):
    original = _with_mvr()

    copied = PinchProblem(read(original))

    assert list(copied.process_components) == ["mvr_1"]
    _assert_same_targets(copied, original)


def test_option_change_after_a_round_trip_keeps_one_component_handle():
    copied = _reloaded(_with_mvr())
    handle = copied.process_components["mvr_1"]

    copied.update_options({"ENV_TEMPERATURE": 30.0})

    assert list(copied.process_components) == ["mvr_1"]
    assert copied.process_components["mvr_1"] is handle
    assert len(copied.to_problem_json()["process_components"]) == 1


def test_bundle_round_trip_keeps_the_component(tmp_path):
    original = _with_mvr()
    workspace = PinchWorkspace(project_name="Site")
    workspace.load(original, case_name="baseline")
    path = workspace.save_bundle(tmp_path / "study.json")

    reopened = PinchWorkspace.load_bundle(path)

    case = reopened.case("baseline")
    assert list(case.process_components) == ["mvr_1"]
    _assert_same_targets(case, original)


def test_a_deleted_source_stream_fails_the_load_and_keeps_the_prior_case():
    exported = _with_mvr().to_problem_json()
    exported["process_components"][0]["source_streams"][0]["name"] = "Missing"
    problem = PinchProblem(SAMPLE_CASE)
    before = problem.to_problem_json()

    with pytest.raises(ValueError, match="Missing"):
        problem.load(exported)

    assert problem.process_components == {}
    assert problem.to_problem_json() == before


def test_utility_placement_result_keeps_the_component():
    original = _with_mvr()

    optimized = original.target.utility_placement(
        isothermal=2,
        options={"iteration_limit": 2, "evaluation_limit": 20, "seed": 20260715},
    )

    assert list(optimized.process_components) == ["mvr_1"]


def test_bundle_keeps_a_component_added_to_a_live_case():
    workspace = PinchWorkspace(project_name="Site")
    workspace.load(PinchProblem(SAMPLE_CASE), case_name="baseline")
    workspace.case("baseline").components.add_process_mvr(
        SOURCE, mvr_stage_t_lift=10.0, liquid_injection=False
    )

    reopened = PinchWorkspace.from_bundle(workspace.to_bundle())

    assert list(reopened.case("baseline").process_components) == ["mvr_1"]
    _assert_same_targets(reopened.case("baseline"), workspace.case("baseline"))


def test_a_case_without_components_exports_as_before():
    problem = PinchProblem(SAMPLE_CASE)

    assert "process_components" not in problem.to_problem_json()
    assert "process_components" not in problem.validate().model_dump()
    assert "process_components" not in problem.problem_data
    assert problem.process_components == {}


def test_session_export_and_reopen_keep_the_component():
    session = run_command({"command": "open", "problem": {"sample_case": SAMPLE_CASE}})[
        "session"
    ]
    run_command(
        {
            "command": "components.add_process_mvr",
            "session": session,
            "arguments": {"source_streams": SOURCE, "mvr_stage_t_lift": 10.0},
        }
    )
    data = run_command({"command": "to_problem_json", "session": session})["value"]

    reopened = run_command({"command": "open", "problem": {"data": data}})["session"]

    inventory = run_command({"command": "components.inventory", "session": reopened})
    assert list(inventory["value"]) == ["mvr_1"]


def test_a_missing_source_stream_is_a_validation_report_error():
    exported = _with_mvr().to_problem_json()
    exported["process_components"][0]["source_streams"][0]["zone"] = "Nowhere"

    report = PinchProblem.source_validation_report(exported)

    assert report.valid is False


def test_process_component_records_reject_unknown_fields():
    exported = _with_mvr().to_problem_json()
    exported["process_components"][0]["unknown"] = 1

    with pytest.raises(ValidationError):
        TargetInput.model_validate(exported)


def test_export_after_a_project_rename_still_reloads():
    original = _with_mvr()
    original.project_name = "Renamed"

    copied = PinchProblem(original.to_problem_json(), project_name="Renamed")

    assert list(copied.process_components) == ["mvr_1"]
    _assert_same_targets(copied, original)


def test_scenario_keeps_the_base_case_component():
    original = _with_mvr()
    workspace = PinchWorkspace(project_name="Site")
    workspace.load(original, case_name="baseline")

    scenario = workspace.scenario("copy", base="baseline")

    assert list(scenario.process_components) == ["mvr_1"]
    assert scenario.process_components["mvr_1"].problem is scenario
    _assert_same_targets(scenario, original)


def test_scenario_option_change_re_solves_the_copied_component_only():
    workspace = PinchWorkspace(project_name="Site")
    workspace.load(_with_mvr(), case_name="baseline")

    scenario = workspace.scenario(
        "efficient", base="baseline", options={"PROCESS_MVR_ETA_COMP": 0.5}
    )

    base_settings = workspace.case("baseline").process_components["mvr_1"].settings
    scenario_settings = scenario.process_components["mvr_1"].settings
    assert scenario_settings.eta_mvr_comp == pytest.approx(0.5)
    assert base_settings.eta_mvr_comp != pytest.approx(0.5)


def test_a_file_written_before_this_field_loads_without_components():
    exported = PinchProblem(SAMPLE_CASE).to_problem_json()

    reloaded = PinchProblem(exported)

    assert reloaded.process_components == {}
    assert reloaded.to_problem_json() == exported


def test_deactivating_a_component_leaves_a_source_another_one_replaced_off():
    problem = _with_mvr(mvr_id="first")
    first = problem.process_components["first"]
    first.deactivate()
    second = problem.components.add_process_mvr(
        SOURCE, mvr_id="second", mvr_stage_t_lift=5.0, liquid_injection=False
    )
    first.activate()

    first.deactivate()

    source = first.stream_records[0].original_stream
    assert source.is_active is False
    assert second.active is True
    _assert_same_targets(_reloaded(problem), problem)


def test_round_trip_keeps_an_inactive_component_inactive():
    original = _with_mvr()
    original.process_components["mvr_1"].deactivate()

    copied = _reloaded(original)

    component = copied.process_components["mvr_1"]
    assert component.active is False
    assert all(stream.is_active for stream in component.original_streams)
    assert not any(stream.is_active for stream in component.replacement_streams)
    _assert_same_targets(copied, original)
    assert _direct_targets(copied)[2] == pytest.approx(0.0, abs=1e-12)


def _utilities_alone(target) -> float:
    """What a target's utilities cost ($/h), without any machine."""
    return sum(
        float(utility.utility_cost.to("$/h").value)
        for utility in target.utility_streams
    )


def test_a_target_charges_the_components_electricity_once():
    # Review of 0.13.0 (V-18): 52.2 kW of compressor work were in no cost, so
    # the target read 3.018 $/h where 8.239 $/h is right at 100 $/MWh. Work
    # that a component takes is not work_target, the work a turbine makes.
    problem = PinchProblem(SAMPLE_CASE)
    component = problem.components.add_process_mvr(
        SOURCE,
        liquid_injection=False,
        compressor_efficiency=0.72,
        motor_efficiency=0.96,
    )

    for _call in range(2):
        target = problem.target.direct_heat_integration()

        work = component.work_for_zone(problem.master_zone)
        assert work == pytest.approx(52.214, abs=1e-3)
        assert target.process_component_work_target == pytest.approx(work)
        assert target.work_target is None
        assert target.utility_cost == pytest.approx(8.239, abs=1e-3)
        assert target.utility_cost == pytest.approx(
            _utilities_alone(target) + work * 100.0 / 1000.0
        )


def test_a_site_sum_holds_a_trains_electricity_once():
    # The trains' costs are summed after a call that charged Train A's own:
    # its electricity was then in the sum and charged on it again.
    problem = PinchProblem(_two_train_payload(), project_name="Site")
    problem.components.add_process_mvr(
        SOURCE, mvr_stage_t_lift=20.0, liquid_injection=False
    )
    problem.target.direct_heat_integration(zone="Train A")

    problem.target.total_site_heat_integration()

    total = problem.master_zone.targets["Subzone Aggregate"]
    work = total.process_component_work_target
    assert work == pytest.approx(84.424, abs=1e-3)
    assert total.utility_cost == pytest.approx(
        _utilities_alone(total) + work * 100.0 / 1000.0
    )


def test_an_area_target_and_its_co2_count_the_components_electricity():
    # The area target's running part left the electricity out as its hourly
    # cost did, and no emissions held its CO2 (V-18).
    problem = PinchProblem(SAMPLE_CASE)
    problem.update_options(
        {"COSTING_ELE_EMISSION_FACTOR": 0.5, "COSTING_CARBON_PRICE": 40.0}
    )
    problem.components.add_process_mvr(SOURCE, liquid_injection=False)

    target = problem.target.heat_exchanger_area_and_cost()

    work = target.process_component_work_target
    hours = target.config.costing.annual_op_time
    # 100 $/MWh and 40 $/t on 0.5 kg/kWh: 120 $/MWh.
    assert target.utility_cost == pytest.approx(
        _utilities_alone(target) + work * 120.0 / 1000.0
    )
    assert target.utility_emissions.to("t/y").value == pytest.approx(
        work * 0.5 * hours / 1000.0
    )
    assert target.total_cost == pytest.approx(
        target.annualized_capital_cost + target.utility_cost * hours
    )


@pytest.mark.parametrize("machine", ["component", "heat pump"])
def test_calc_utility_cost_keeps_the_machines_electricity(machine):
    # The call wrote back the utilities' cost alone, so a heat pump target's
    # cost lost its electricity on being asked for (V-18).
    if machine == "component":
        target = _with_mvr().target.direct_heat_integration()
    else:
        target = PinchProblem("basic_pinch.json").target.carnot_heat_pump(
            load_fraction=1.0, maximum_restarts=0, maximum_evaluations=200
        )
    reported = target.utility_cost
    assert reported > _utilities_alone(target) + 1.0

    assert target.calc_utility_cost() == pytest.approx(reported)
    assert target.utility_cost == pytest.approx(reported)


@pytest.mark.parametrize("kind", ["Subzone Aggregate", "Energy Transfer Analysis"])
def test_a_target_made_of_others_keeps_their_machine_electricity(kind):
    # Both take over costs that hold the electricity already, so they take
    # over the record of it too: the cost asked for again is the same.
    problem = PinchProblem(_two_train_payload(), project_name="Site")
    problem.components.add_process_mvr(
        SOURCE, mvr_stage_t_lift=20.0, liquid_injection=False
    )
    problem.target.direct_heat_integration(zone="Train A")
    if kind == "Subzone Aggregate":
        problem.target.total_site_heat_integration()
        target = problem.master_zone.targets[kind]
    else:
        target = problem.target.energy_transfer(zone="Train A")
    reported = target.utility_cost
    assert reported == pytest.approx(
        _utilities_alone(target) + target.process_component_work_target * 0.1
    )

    assert target.calc_utility_cost() == pytest.approx(reported)


def _two_period_case_without_recovery() -> PinchProblem:
    """1,000 kW and 500 kW of vapour, a quarter and three quarters of the
    year, and a heater far above what 10 K of lift gives: the network is
    utilities alone, which needs no solver."""
    level = {"dt_cont": 1.0, "htc": 1.0}
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "Plant",
                    "name": "Vapour",
                    "t_supply": 100.0,
                    "t_target": 99.9,
                    "heat_flow": {"values": [1000.0, 500.0], "unit": "kW"},
                    "fluid_name": "Water",
                    "fluid_phase": "vapour",
                    **level,
                },
                {
                    "zone": "Plant",
                    "name": "Heater",
                    "t_supply": 200.0,
                    "t_target": 201.0,
                    "heat_flow": 1000.0,
                    **level,
                },
            ],
            "utilities": [
                {
                    "name": "Steam",
                    "type": "Hot",
                    "t_supply": 250.0,
                    "t_target": 249.0,
                    "price": 10.0,
                    **level,
                },
                {
                    "name": "CW",
                    "type": "Cold",
                    "t_supply": 20.0,
                    "t_target": 25.0,
                    "price": 2.0,
                    **level,
                },
            ],
            "options": {
                "COSTING_ELE_EMISSION_FACTOR": 0.5,
                "COSTING_ANNUAL_OP_TIME": 8000.0,
                "PROBLEM_PERIOD_IDS": ["a", "b"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0],
            },
        },
        project_name="Site",
    )


def test_a_designed_network_costs_the_components_electricity():
    # A network took no notice of the component's compressor: at 40 K of lift
    # its total read 21,453 $/y where 160,704 $/y is right (V-18).
    problem = _two_period_case_without_recovery()
    component = problem.components.add_process_mvr(
        "Vapour", mvr_stage_t_lift=10.0, liquid_injection=False
    )
    zone = problem.master_zone
    work = 0.25 * component.work_for_zone(
        zone, period_id="a", period_idx=0
    ) + 0.75 * component.work_for_zone(zone, period_id="b", period_idx=1)

    view = problem.design.pinch_design()

    network = view.selected_network
    duty = {"hot_utility": 0.0, "cold_utility": 0.0}
    for exchanger in network.exchangers:
        for state, share in zip(exchanger.period_states, (0.25, 0.75), strict=True):
            duty[exchanger.kind.value] += share * state.duty
    # 10 $/MWh of steam, 2 of cooling water and 100 of electricity.
    utilities = (duty["hot_utility"] * 10.0 + duty["cold_utility"] * 2.0) * 8.0
    assert network.utility_cost == pytest.approx(utilities + work * 100.0 * 8.0)
    assert network.process_component_work == pytest.approx(work)
    assert network.total_annual_cost == pytest.approx(
        network.utility_cost + network.capital_cost
    )
    assert view.result.objective_values["total_annual_cost"] == pytest.approx(
        network.total_annual_cost
    )
    assert view.utility_emissions().value == pytest.approx(work * 0.5 * 8.0)


def test_a_designed_networks_objective_holds_the_components_electricity():
    # The total took the electricity and the objective, which is that total,
    # did not (join review J19).
    problem = _two_period_case_without_recovery()
    problem.components.add_process_mvr(
        "Vapour", mvr_stage_t_lift=10.0, liquid_injection=False
    )

    network = problem.design.pinch_design().selected_network

    assert network.process_component_electricity_cost > 0.0
    assert network.objective_value == pytest.approx(network.total_annual_cost)


def test_the_live_record_costs_the_components_electricity_as_the_result_does():
    # The electricity went on the finished result alone, so a reader of the
    # record saw each network cheaper than the design call returned it (join
    # review J11).
    problem = _two_period_case_without_recovery()
    problem.components.add_process_mvr(
        "Vapour", mvr_stage_t_lift=10.0, liquid_injection=False
    )
    record = problem.design.network_record()

    view = problem.design.heat_exchanger_network(
        design_basis="all", width=0, depth=0, record=record
    )

    recorded = [outcome.network.total_annual_cost for outcome in record.outcomes()]
    ranked = [o.network.total_annual_cost for o in view.result.ranked_networks]
    assert record.status == "complete"
    assert recorded == pytest.approx(ranked)
    assert view.selected_network.process_component_electricity_cost > 0.0


def test_a_retrofits_designs_cost_the_components_electricity(monkeypatch):
    # The network as built was rated at its utilities alone, so it read
    # cheaper than the design it came from (V-18). The search is stubbed: it
    # gives back the network it is given, which holds no electricity, as the
    # networks it solves hold none.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
    from OpenPinch.contracts.synthesis.retrofit import (
        HeatExchangerNetworkRetrofitDesign,
        HeatExchangerNetworkRetrofitResult,
    )

    def as_built(problem, existing, settings):
        assert existing.process_component_work == 0.0
        design = HeatExchangerNetworkRetrofitDesign(
            network=existing,
            hot_utility=0.0,
            cold_utility=0.0,
            utility_cost=existing.utility_cost,
            annual_savings=0.0,
            capital_cost=0.0,
            annualised_capital_cost=0.0,
            net_annual_benefit=0.0,
        )
        return HeatExchangerNetworkRetrofitResult(
            frontier=(design,), evaluated_designs=1
        )

    monkeypatch.setattr(search, "run_retrofit_search", as_built)
    problem = _two_period_case_without_recovery()
    problem.components.add_process_mvr(
        "Vapour", mvr_stage_t_lift=10.0, liquid_injection=False
    )
    view = problem.design.pinch_design()
    designed = view.selected_network

    (design,) = problem.design.retrofit(designed).frontier

    assert design.utility_cost == pytest.approx(designed.utility_cost)
    assert design.network.total_annual_cost == pytest.approx(designed.total_annual_cost)
    assert design.network.process_component_work == designed.process_component_work
    assert design.utility_emissions == pytest.approx(view.utility_emissions().value)


def test_rating_a_network_of_hot_streams_alone_keeps_the_components_electricity():
    # With nothing to recover the given network took the problem's utility
    # cost and kept its record of the electricity, so none was added: the
    # rating read cheaper than the design by just that (join review J10).
    level = {"dt_cont": 5.0, "htc": 1.0}
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Plant",
                    "name": "Vapour",
                    "t_supply": 100.0,
                    "t_target": 99.9,
                    "heat_flow": 1000.0,
                    "fluid_name": "Water",
                    "fluid_phase": "vapour",
                    **level,
                }
            ],
            "utilities": [
                {
                    "name": "CW",
                    "type": "Cold",
                    "t_supply": 20.0,
                    "t_target": 25.0,
                    "price": 2.0,
                    **level,
                }
            ],
        },
        project_name="Site",
    )
    problem.components.add_process_mvr(
        "Vapour", mvr_stage_t_lift=10.0, liquid_injection=False
    )
    designed = problem.design.pinch_design().selected_network

    rated = problem.design.optimise_duties(
        designed, objective="rating"
    ).selected_network

    assert rated.process_component_electricity_cost > 0.0
    assert rated.utility_cost == pytest.approx(designed.utility_cost)
    assert rated.total_annual_cost == pytest.approx(designed.total_annual_cost)


@pytest.mark.parametrize("result", ["area target", "network"])
def test_a_total_cost_says_that_the_compressors_capital_is_not_in_it(result):
    # The electricity is priced, the compressor itself is not yet: a total
    # that left it out in silence would read as complete.
    problem = _two_period_case_without_recovery()
    problem.components.add_process_mvr(
        "Vapour", mvr_id="Recompression", mvr_stage_t_lift=10.0, liquid_injection=False
    )

    with pytest.warns(UserWarning, match="'Recompression'.*capital is not priced"):
        if result == "area target":
            problem.target.heat_exchanger_area_and_cost()
        else:
            problem.design.pinch_design()
