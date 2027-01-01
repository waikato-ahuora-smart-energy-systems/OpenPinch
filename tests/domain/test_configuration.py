"""Additional coverage tests for config and enum helpers."""

import dataclasses
import json

import pytest

import OpenPinch.domain.enums as enums
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.configuration_fields import (
    CONFIG_FIELD_SPECS,
    configuration_option_status,
)
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle, TargetType, ZoneType
from OpenPinch.domain.fluids import build_coolprop_abstract_state
from OpenPinch.presentation.configuration import configuration_options
from tests.support.paths import FIXTURES_ROOT

FIXTURE_PATH = FIXTURES_ROOT / "config_cases.json"


def test_retired_enum_identity_aliases_are_absent():
    for name in (
        "ZT",
        "TT",
        "ST",
        "SID",
        "PT",
        "GT",
        "ResultsType",
        "HPRcycle",
        "HENDesignMethod",
        "SynthesisMethod",
        "SynthesisDesignMethod",
    ):
        assert not hasattr(enums, name)


def _config_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_the_heat_pump_search_defaults_to_five_restarts():
    # With idle levels revived, five restarts missed the best design found
    # by no more than ten did on any of seven sample cases and eight seeds,
    # at some 40 % less time (scripts/benchmark_hpr_search.py, #742).
    assert Configuration().hpr.max_multistart == 5


def test_configuration_parses_refrigerant_list_option():
    cfg = Configuration(options={"HPR_REFRIGERANTS": ["water", "ammonia", "co2"]})
    assert cfg.hpr.refrigerants == ["water", "ammonia", "co2"]
    assert not hasattr(cfg, "HPR_REFRIGERANTS")


def test_configuration_exposes_normalised_hpr_backend_options():
    cfg = Configuration(
        options={
            "HPR_REFRIGERANTS": ["water", "ammonia", "co2"],
            "HPR_MVR_FLUIDS": ["ammonia", "r600a"],
            "HPR_HE_ETA_II_CARNOT": 0.4,
            "HPR_INTEGRATED_EXPANDER_ENABLED": True,
        }
    )

    assert cfg.hpr.normalised_refrigerants == ["WATER", "AMMONIA", "CO2"]
    assert cfg.hpr.normalised_mvr_fluids == ["AMMONIA", "R600A"]
    assert cfg.hpr.effective_eta_ii_he_carnot == pytest.approx(0.4)
    assert not hasattr(cfg, "hpr_refrigerants")
    assert not hasattr(cfg, "hpr_mvr_fluids")
    assert not hasattr(cfg, "effective_eta_ii_he_carnot")


def test_mvr_fluids_default_to_none_so_the_refrigerant_list_applies():
    assert Configuration().hpr.mvr_fluids == []
    assert Configuration().hpr.normalised_mvr_fluids == []


@pytest.mark.parametrize("water", ["Water", " water ", "H2O", "R718", "HEOS::Water"])
def test_mvr_fluids_reject_water_as_the_mvr_stages_always_use_it(water):
    with pytest.raises(ValueError, match="HPR_MVR_FLUIDS.*water"):
        Configuration(options={"HPR_MVR_FLUIDS": ["ammonia", water]})


@pytest.mark.parametrize("name", ["PROPAN", "R-290"])
def test_an_unknown_refrigerant_is_refused_with_a_near_name(name):
    # The name went on in capitals and failed in the search, with CoolProp's
    # "key [PROPAN] was not found in string_to_index_map" (P-RES-15).
    cfg = Configuration(options={"HPR_REFRIGERANTS": ["water", name]})

    with pytest.raises(ValueError, match=f"Unknown fluid '{name}'.*n-Propane"):
        _ = cfg.hpr.normalised_refrigerants


def test_an_unknown_mvr_fluid_is_left_to_the_targets_preflight():
    # The target refuses it before its search with HPRTargetingError and its
    # diagnostics; a ValueError when the option is read comes before that.
    cfg = Configuration(options={"HPR_MVR_FLUIDS": ["propan"]})

    assert cfg.hpr.normalised_mvr_fluids == ["PROPAN"]


def test_configuration_refrigerant_names_resolve_in_coolprop():
    # CoolProp 8 has no R1233ZD(E) key but accepts R1233zd(E); CoolProp 7.2
    # (Pyodide) accepts both, so check that each name resolves, not its case.
    cfg = Configuration(
        options={"HPR_REFRIGERANTS": ["R1233zd(E)", "r1234ze(e)", "HEOS::R1233zd(E)"]}
    )

    names = cfg.hpr.normalised_refrigerants
    for name in names:
        build_coolprop_abstract_state(name)
    assert [name.casefold() for name in names] == [
        "r1233zd(e)",
        "r1234ze(e)",
        "heos::r1233zd(e)",
    ]
    assert names[1] == "R1234ZE(E)"


def test_configuration_disables_effective_hpr_heat_engine_efficiency_by_default():
    cfg = Configuration(
        options={
            "HPR_HE_ETA_II_CARNOT": 0.4,
            "HPR_INTEGRATED_EXPANDER_ENABLED": False,
        }
    )

    assert cfg.hpr.effective_eta_ii_he_carnot == pytest.approx(0.0)


def test_configuration_accepts_input_and_output_unit_maps():
    cfg = Configuration(options=_config_fixture()["period_config"])

    assert cfg.input_unit_overrides["temperature"] == "K"
    assert cfg.output_unit_overrides["heat_flow"] == "MW"


def test_configuration_constructor_helpers_and_catalog_use_static_fixture():
    fixture = _config_fixture()["period_config"]

    with pytest.raises(TypeError, match="provided as a dict"):
        Configuration(options=[("THERMAL_DT_CONT", 5.0)])

    cfg = Configuration.from_options(
        fixture,
        top_zone_name="Custom Site",
        top_zone_identifier=ZoneType.S.value,
    )

    assert cfg.problem.top_zone_name == "Custom Site"
    assert cfg.problem.top_zone_identifier == ZoneType.S.value
    assert "THERMAL_DT_CONT" in Configuration._known_option_keys()
    assert any(field.name == "THERMAL_DT_CONT" for field in configuration_options())


def test_configuration_for_period_resolves_ids_indexes_and_default_weights():
    cfg = Configuration(options=_config_fixture()["period_config"])

    default_context = cfg.for_period()
    peak_context = cfg.for_period(period_id="peak")
    index_context = cfg.for_period(period_idx=1)

    assert default_context.period_id == "base"
    assert default_context.period_idx == 0
    assert default_context.weight == pytest.approx(0.25)
    assert peak_context.period_id == "peak"
    assert peak_context.period_idx == 1
    assert peak_context.weight == pytest.approx(0.75)
    assert index_context.period_id == "peak"
    assert index_context.period_idx == 1
    assert index_context.weight == pytest.approx(0.75)

    missing_weight_cfg = Configuration(
        options=_config_fixture()["missing_weight_config"]
    )
    assert missing_weight_cfg.for_period(period_idx=1).weight == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Unknown period_id"):
        cfg.for_period(period_id="missing")
    with pytest.raises(ValueError, match="Unknown period index"):
        cfg.for_period(period_idx=10)


def test_configuration_rejects_unknown_option_keys():
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Configuration(options={"NOT_A_REAL_OPTION": 1})


def test_configuration_rejects_removed_legacy_turbine_gateway():
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Configuration(options={"turbine": [{"key": "PROP_TOP_0", "value": 450.0}]})


def test_configuration_rejects_removed_condensate_alias():
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Configuration(options={"HP_CONDESATE": True})


def test_a_stored_case_with_the_removed_boiler_efficiency_still_loads():
    # Row S6.1 (the user, 30 December 2026): the option is gone, and a case
    # stored with it loads, with a warning that says what holds instead.
    with pytest.warns(UserWarning, match="POWER_BOILER_EFFICIENCY.*steam's own price"):
        cfg = Configuration(
            options={"POWER_BOILER_EFFICIENCY": 0.85, "POWER_ELE_PRICE": 120.0}
        )

    assert cfg.power.ele_price == 120.0
    assert not hasattr(cfg.power, "boiler_efficiency")


def test_configuration_option_status_classifies_runtime_roles():
    assert configuration_option_status("THERMAL_DT_CONT").runtime_status == "supported"
    assert (
        configuration_option_status("TARGETING_EXERGY_ENABLED").runtime_status == "dead"
    )
    assert configuration_option_status("HP_CONDESATE").runtime_status == "dead"
    assert configuration_option_status("PROP_TOP_0").runtime_status == "dead"
    assert configuration_option_status("NOT_A_REAL_OPTION").runtime_status == "dead"


def test_zone_and_target_enum_str_methods():
    assert str(ZoneType.S) == ZoneType.S.value
    assert str(TargetType.DI) == TargetType.DI.value


def test_hpr_cycle_enum_remains_internal_and_configuration_rejects_selectors():
    assert [cycle.name for cycle in HeatPumpAndRefrigerationCycle] == [
        "CascadeCarnot",
        "ParallelCarnot",
        "Brayton",
        "CascadeVapourComp",
        "ParallelVapourComp",
        "VapourCompMVR",
    ]
    assert [cycle.value for cycle in HeatPumpAndRefrigerationCycle] == [
        "Cascade Carnot cycles",
        "Parallel Carnot cycles",
        "Brayton cycle",
        "Cascade vapour compression cycles",
        "Parallel vapour compression cycles",
        "Vapour compression with MVR cascade",
    ]
    assert Configuration().hpr.type == HeatPumpAndRefrigerationCycle.CascadeCarnot.value
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Configuration(
            options={"HPR_TYPE": HeatPumpAndRefrigerationCycle.ParallelCarnot.value}
        )
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Configuration(options={"POWER_TURB_MODEL": "Sun-Smith"})


@pytest.mark.parametrize(
    "legacy_key",
    [
        "REFRIGERANTS",
        "MVR_FLUIDS",
        "ETA_II_HE_CARNOT",
        "ALLOW_INTEGRATED_EXPANDER",
        "INPUT_UNITS",
        "OUTPUT_UNITS",
        "DT_CONT",
        "DO_EXERGY_TARGETING",
    ],
)
def test_configuration_rejects_retired_flat_option_names(legacy_key):
    with pytest.raises(ValueError, match="Unknown configuration option"):
        Configuration(options={legacy_key: None})


def test_configuration_builds_two_layer_runtime_config_from_flat_options():
    cfg = Configuration(
        options={
            "PROBLEM_TOP_ZONE_NAME": "Plant",
            "PROBLEM_TOP_ZONE_IDENTIFIER": ZoneType.S.value,
            "COSTING_ANNUAL_OP_TIME": 7000.0,
            "ENV_TEMPERATURE": 20.0,
            "POWER_TURB_P_IN": 110.0,
            "COSTING_HX_UNIT_COST": 5000.0,
            "HENS_SOLVER_EVM": "ipopt-pyomo",
            "THERMAL_DT_CONT": 8.0,
            "THERMAL_DT_PHASE_CHANGE": 0.02,
        }
    )

    assert cfg.problem.top_zone_name == "Plant"
    assert cfg.problem.top_zone_identifier == ZoneType.S.value
    assert cfg.costing.annual_op_time == pytest.approx(7000.0)
    assert cfg.environment.temperature == pytest.approx(20.0)
    assert cfg.power.turb_p_in == pytest.approx(110.0)
    assert cfg.costing.hx_unit_cost == pytest.approx(5000.0)
    assert cfg.hens.solver_evm == "ipopt-pyomo"
    assert not hasattr(cfg, "targeting")
    assert cfg.thermal.dt_cont == pytest.approx(8.0)
    assert cfg.thermal.dt_phase_change == pytest.approx(0.02)
    assert not hasattr(cfg, "COSTING_ANNUAL_OP_TIME")
    assert not hasattr(cfg, "POWER_TURB_P_IN")
    assert not hasattr(cfg, "PROBLEM_TOP_ZONE_NAME")
    assert not hasattr(cfg, "PROBLEM_TOP_ZONE_IDENTIFIER")
    assert not hasattr(cfg, "THERMAL_DT_CONT")
    assert not hasattr(cfg, "THERMAL_DT_PHASE_CHANGE")


def test_configuration_groups_are_typed_dataclasses_matching_field_table():
    cfg = Configuration()
    groups = {spec.config_path[0] for spec in CONFIG_FIELD_SPECS.values()}

    for group in groups:
        group_obj = getattr(cfg, group)
        assert dataclasses.is_dataclass(group_obj)
        assert [field.name for field in dataclasses.fields(group_obj)] == [
            spec.config_path[1]
            for spec in CONFIG_FIELD_SPECS.values()
            if spec.config_path[0] == group
        ]

    for group, field in (("hpr", "n_cond"), ("thermal", "dt_cont")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(getattr(cfg, group), field, 4)


def test_update_values_survives_group_rebuilds():
    cfg = Configuration()
    cfg.update_values(THERMAL_DT_CONT=7.0, PROBLEM_TOP_ZONE_NAME="Mill")

    assert cfg.thermal.dt_cont == 7.0
    cfg._build_groups(cfg._values)
    assert cfg.thermal.dt_cont == 7.0
    assert cfg.problem.top_zone_name == "Mill"
    with pytest.raises(KeyError, match="NOT_AN_OPTION"):
        cfg.update_values(NOT_AN_OPTION=1)


def test_update_values_does_not_keep_the_callers_objects():
    cfg = Configuration()
    refrigerants = ["water", "ammonia"]
    cfg.update_values(HPR_REFRIGERANTS=refrigerants)

    refrigerants.append("co2")
    cfg.update_values(THERMAL_DT_CONT=7.0)

    assert cfg._values["HPR_REFRIGERANTS"] == ["water", "ammonia"]
    assert list(cfg.hpr.refrigerants) == ["water", "ammonia"]


def test_pinch_design_solver_defaults_to_highs():
    # The pinch design model is linear for unsegmented streams, so the MILP
    # solver HiGHS is the default; nonlinear models still go to Couenne.
    assert Configuration().hens.solver_pdm == "highs"


def test_minimum_stage_lift_defaults_to_twenty_kelvin():
    # Each heat pump stage, vapour compression or cascade Carnot, lifts at
    # least 20 K unless HPR_MIN_STAGE_LIFT says otherwise (user, 2026-12-18;
    # it was 10 K).
    assert Configuration().hpr.min_stage_lift == pytest.approx(20.0, abs=0.0)


def test_an_mvr_stage_lifts_at_least_five_kelvin_by_default():
    # An MVR stage lifts at most 20 K, so it keeps its own minimum lift
    # (HPR_MIN_MVR_STAGE_LIFT, user 2026-12-18), 5 K by default.
    assert Configuration().hpr.min_mvr_stage_lift == pytest.approx(5.0, abs=0.0)


def test_no_option_picks_how_a_free_machines_levels_move():
    # User 2026-12-18: "There shouldn't be two ways to move." Each level
    # moves on its own, bounded by the minimum lift, so the tied or each
    # option is gone.
    with pytest.raises(ValueError, match="HENS_HEAT_PUMP_LEVELS"):
        Configuration.from_options({"HENS_HEAT_PUMP_LEVELS": "each"})


def test_the_free_heat_pump_is_on_with_the_measured_passes():
    # Review row 10.10, plan row 6.9 (user, 2026-12-10, after the
    # benchmark): on by default, with the drop rule; each pass may move
    # each temperature 10 K and the duty a quarter, at most fifteen passes
    # (the settling cases took 3 to 16), a point unmoved within 0.1 K and
    # 0.1 %.
    hens = Configuration().hens
    assert (
        hens.heat_pump_free,
        hens.heat_pump_temperature_range,
        hens.heat_pump_size_range,
        hens.heat_pump_passes,
        hens.heat_pump_tolerance_temperature,
        hens.heat_pump_tolerance_size,
    ) == (True, 10.0, 0.25, 15, 0.1, 0.001)


def test_the_free_heat_pump_moves_on_within_a_percent_of_its_best():
    # W12b (user 2026-12-21, exposed as a key): a pass dearer than the
    # best by less than 1 %, the scatter of the check on the crude preheat
    # train, moves the point on at the same range.
    assert Configuration().hens.heat_pump_cost_tolerance == 0.01


@pytest.mark.parametrize("own", [None, 0.0, 30.0])
def test_power_made_is_worth_the_electricity_price_unless_it_has_its_own(own):
    options = {
        "COSTING_HPR_ELE_PRICE": 80.0,
        "COSTING_ORC_ELE_PRICE": own,
        "POWER_ELE_PRICE": own,
    }
    config = Configuration(options=options)
    config.update_values(COSTING_HPR_ELE_PRICE=60.0)

    worth = 60.0 if own is None else own
    assert (config.costing.orc_ele_price, config.power.ele_price) == (worth, worth)
