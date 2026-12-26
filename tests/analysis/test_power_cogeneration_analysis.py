"""Tests for power cogeneration analysis helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.power.service as pca
import OpenPinch.analysis.power.steam_turbine as turbine_mod
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.enums import ProblemTableLabel, TargetType
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.targets import DirectHeatPumpTarget


def _make_zone_config(
    *,
    model: str = "Fixed Isentropic Turbine",
    load: float = 0.8,
    mech_eff: float = 0.9,
    is_high_p_cond_flash: bool = False,
):
    config = Configuration(
        options={
            "POWER_TURB_P_IN": 20.0,
            "POWER_TURB_T_IN": 300.0,
            "POWER_MIN_EFF": 0.5,
            "POWER_LOAD_FRACTION": load,
            "POWER_ETA_MECH": mech_eff,
            "POWER_HIGH_P_COND_FLASH_ENABLED": is_high_p_cond_flash,
            "ENV_TEMPERATURE": 15.0,
        }
    )
    config.update_values(POWER_TURB_MODEL=model)
    return config


def _make_zone(config: Configuration, utilities: StreamCollection | None = None):
    return SimpleNamespace(
        name="Plant",
        period_id=None,
        config=config,
        hot_utilities=utilities or StreamCollection(),
        work_target=0.0,
        turbine_efficiency_target=0.0,
    )


def _steam_utility(
    name: str,
    *,
    t_supply: float,
    t_target: float,
    q: float,
    dt_cont: float = 3.0,
):
    return Stream(
        name=name,
        supply_temperature=t_supply,
        target_temperature=t_target,
        heat_flow=q,
        delta_t_contribution=dt_cont,
        is_process_stream=False,
    )


def _patch_steam_properties(monkeypatch):
    monkeypatch.setattr(pca, "T_CRIT", 1_000.0)
    monkeypatch.setattr(pca, "psat_T", lambda t: max(1.0, t * 0.05))

    monkeypatch.setattr(turbine_mod, "h_pT", lambda p, t: 3_000.0 + p + t * 0.01)
    monkeypatch.setattr(turbine_mod, "hL_p", lambda p: 1_000.0 + p)
    monkeypatch.setattr(turbine_mod, "hV_p", lambda p: 2_500.0 + p)
    monkeypatch.setattr(turbine_mod, "psat_T", lambda t: max(1.0, t * 0.05))
    monkeypatch.setattr(turbine_mod, "s_ph", lambda p, h: 2.0 + p * 0.01 + h * 1e-5)
    monkeypatch.setattr(turbine_mod, "h_ps", lambda p, s: 2_000.0 + p * 0.1 + s * 5.0)
    monkeypatch.setattr(turbine_mod, "Tsat_p", lambda p: 100.0 + p * 0.5)


def test_prepare_turbine_parameters_leaves_fractions_for_the_solver_to_check():
    cfg = _make_zone_config(load=2.0, mech_eff=1.3)
    params = pca._prepare_turbine_parameters(cfg)

    assert params["P_in"] == 20.0
    assert params["T_in"] == 300.0
    # The solver holds them to 1 and warns (``steam_turbine._fraction``).
    assert params["load_frac"] == 2.0
    assert params["mech_eff"] == 1.3
    assert params["model"] == "Fixed Isentropic Turbine"


def test_prepare_turbine_parameters_reads_canonical_config_fields():
    cfg = _make_zone_config(
        model="Medina-Flores et al. (2010)",
        load=0.6,
        mech_eff=0.85,
        is_high_p_cond_flash=True,
    )
    cfg.update_values(POWER_TURB_P_IN=42.0, POWER_TURB_T_IN=365.0)
    params = pca._prepare_turbine_parameters(cfg)

    assert params == {
        "P_in": 42.0,
        "T_in": 365.0,
        "min_eff": 0.5,
        "model": "Medina-Flores et al. (2010)",
        "load_frac": 0.6,
        "mech_eff": 0.85,
        "is_high_p_cond_flash": True,
    }


def test_preprocess_utilities_returns_none_when_no_viable_hot_utility(monkeypatch):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    utilities = StreamCollection()
    utilities.add(_steam_utility("bad", t_supply=120.0, t_target=110.0, q=0.0))
    zone = _make_zone(cfg, utilities)

    out = pca._preprocess_utilities(zone, {"P_in": 20.0, "T_in": 300.0})
    assert out is None


def test_preprocess_utilities_skips_stage_above_inlet_pressure(monkeypatch):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    utilities = StreamCollection()
    utilities.add(
        _steam_utility("HU_high_pressure", t_supply=180.0, t_target=140.0, q=120.0)
    )
    zone = _make_zone(cfg, utilities)

    out = pca._preprocess_utilities(zone, {"P_in": 1.0, "T_in": 300.0})

    assert out is None


def test_preprocess_utilities_builds_stage_arrays(monkeypatch):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    utilities = StreamCollection()
    utilities.add(_steam_utility("HU1", t_supply=180.0, t_target=140.0, q=120.0))
    utilities.add(_steam_utility("HU2", t_supply=170.0, t_target=165.0, q=80.0))
    zone = _make_zone(cfg, utilities)

    out = pca._preprocess_utilities(zone, {"P_in": 20.0, "T_in": 300.0})

    assert out is not None
    assert np.allclose(out["stage_heat_flows"], [120.0, 80.0])
    # Each sensible utility condenses at its supply (hot end) plus twice its
    # 3 K contribution, hot enough to heat it; the return end was used
    # before, colder than the utility (review finding 23).
    assert np.allclose(out["stage_temperatures"], [186.0, 176.0])
    assert np.array_equal(out["source_indices"], np.array([0, 1]))


def test_get_power_cogeneration_above_pinch_updates_zone_targets(monkeypatch):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    utilities = StreamCollection()
    utilities.add(_steam_utility("HU1", t_supply=180.0, t_target=140.0, q=120.0))
    utilities.add(_steam_utility("HU2", t_supply=170.0, t_target=165.0, q=80.0))
    zone = _make_zone(cfg, utilities)

    out = pca.get_power_cogeneration_above_pinch(zone)

    assert out is zone
    assert out.work_target > 0.0
    assert out.turbine_efficiency_target >= cfg.power.min_eff


def test_stage_source_index_points_at_the_hot_utility_when_one_is_skipped():
    cfg = _make_zone_config()
    utilities = StreamCollection()
    utilities.add(_steam_utility("Oil", t_supply=400.0, t_target=399.5, q=500.0))
    utilities.add(_steam_utility("LP", t_supply=120.0, t_target=119.5, q=80.0))
    utilities.add(_steam_utility("MP", t_supply=150.0, t_target=149.5, q=120.0))
    zone = _make_zone(cfg, utilities)

    out = pca.get_power_cogeneration_above_pinch(zone)

    named = [
        (list(utilities)[stage.source_index].name, stage.process_duty)
        for stage in out.turbine_result.stages
    ]
    assert named == [("MP", pytest.approx(120.0)), ("LP", pytest.approx(80.0))]


def test_get_power_cogeneration_above_pinch_accepts_heat_pump_targets(monkeypatch):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    hot_utilities = StreamCollection()
    hot_utilities.add(_steam_utility("HU1", t_supply=180.0, t_target=140.0, q=120.0))
    target = DirectHeatPumpTarget(
        zone_name="Plant",
        type=TargetType.DHP.value,
        parent_zone=None,
        config=cfg,
        pt=ProblemTable({ProblemTableLabel.T: [180.0, 140.0]}),
        hot_utilities=hot_utilities,
        cold_utilities=StreamCollection(),
        hot_utility_target=120.0,
        cold_utility_target=0.0,
        heat_recovery_target=0.0,
        hpr_cycle="stub",
        hpr_utility_total=0.0,
        hpr_work=0.0,
        hpr_external_utility=0.0,
        hpr_ambient_hot=0.0,
        hpr_ambient_cold=0.0,
        hpr_cop=0.0,
        hpr_eta_he=0.0,
        hpr_success=True,
        hpr_hot_streams=StreamCollection(),
        hpr_cold_streams=StreamCollection(),
        hpr_details={},
    )

    out = pca.get_power_cogeneration_above_pinch(target, args={"period_idx": 0})

    assert out is target
    assert out.work_target > 0.0
    assert out.turbine_efficiency_target >= cfg.power.min_eff


def test_get_power_cogeneration_above_pinch_returns_zone_when_no_viable_stage(
    monkeypatch,
):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    zone = _make_zone(cfg, StreamCollection())
    zone.name = "Plant/Direct Integration"
    zone.period_id = "summer"

    with pytest.warns(
        UserWarning,
        match=(
            "Cogeneration target 'Plant/Direct Integration' for period_id 'summer' "
            "has no turbine work: no hot utility has a heat flow"
        ),
    ):
        out = pca.get_power_cogeneration_above_pinch(zone)
    assert out is zone
    assert out.work_target is None
    assert out.turbine_efficiency_target is None


def test_cogeneration_names_the_utilities_that_cannot_drive_the_turbine():
    # The 20 bar inlet condenses at 212 degC and water is critical at 374 degC.
    utilities = StreamCollection()
    utilities.add(_steam_utility("Hot oil", t_supply=390.0, t_target=340.0, q=50.0))
    utilities.add(_steam_utility("HP steam", t_supply=240.5, t_target=240.0, q=50.0))
    utilities.add(_steam_utility("Unused", t_supply=150.5, t_target=150.0, q=0.0))
    zone = _make_zone(_make_zone_config(), utilities)
    zone.name = "Plant/Direct Integration"
    zone.period_id = None

    with pytest.warns(UserWarning) as caught:
        pca.get_power_cogeneration_above_pinch(zone)

    assert [str(warning.message) for warning in caught] == [
        "Cogeneration target 'Plant/Direct Integration' has no turbine work: "
        "'Hot oil' needs steam condensing at 396 degC, outside water's saturation "
        "range; 'HP steam' needs steam condensing at 240 degC, which the 20 bar "
        "turbine inlet (POWER_TURB_P_IN) cannot give."
    ]


def test_get_power_cogeneration_below_pinch_uses_environment_default(monkeypatch):
    _patch_steam_properties(monkeypatch)

    cfg = _make_zone_config()
    total_work, details = pca.get_power_cogeneration_below_pinch(
        np.array([180.0, 140.0]),
        np.array([200.0, 80.0]),
        config=cfg,
    )

    assert total_work == pytest.approx(details["total_work"])
    assert details["sink_temperature"] == pytest.approx(cfg.environment.temperature)
    assert len(details["stages"]) == 2


def test_cogeneration_service_and_target_refresh_edge_paths():
    zone = SimpleNamespace(
        name="Area",
        type="Process Zone",
        subzones={},
        config=_make_zone_config(),
        targets={},
        period_ids=None,
    )

    assert (
        pca._ensure_cogeneration_target(
            zone,
            target_type=TargetType.II.value,
            refresh_args={},
            compare_args={},
            refresh_services={},
        )
        is None
    )

    with pytest.raises(RuntimeError, match="could not produce target 'Direct"):
        pca.run_power_cogeneration_service(zone, refresh_services={})


def test_work_models_and_coeff_setter(monkeypatch):
    _patch_steam_properties(monkeypatch)

    assert np.isfinite(turbine_mod._work_MedinaModel(10.0, 4.0, 100.0))

    w_sun = turbine_mod._work_SunModel(
        P_in=10.0,
        h_in=3_000.0,
        P_out=5.0,
        h_sat=10_000.0,
        m=2.0,
        m_max=3.0,
        dh_is=120.0,
        n_mech=0.9,
        t_type=1,
    )
    assert np.isfinite(w_sun)

    # A turbine with no capacity does no work. The comparison was bound to a
    # name and only its isfinite asserted (review finding 81, G-CI-8).
    assert (
        turbine_mod._predict_stage_work(
            model="Sun & Smith (2015)",
            pressure_in=10.0,
            enthalpy_in=3_000.0,
            pressure_out=5.0,
            saturation_enthalpy=2_000.0,
            mass_flow=2.0,
            mass_flow_max=0.0,
            dh_isentropic=120.0,
            mech_eff=0.9,
            min_eff=0.5,
        )
        == 0.0
    )
    assert turbine_mod._predict_stage_work(
        model="Sun & Smith (2015)",
        pressure_in=10.0,
        enthalpy_in=3_000.0,
        pressure_out=5.0,
        saturation_enthalpy=2_000.0,
        mass_flow=2.0,
        mass_flow_max=3.0,
        dh_isentropic=120.0,
        mech_eff=0.9,
        min_eff=0.5,
    )

    w_thm = turbine_mod._work_THM(
        P_in=30.0,
        h_in=3_000.0,
        P_out=5.0,
        h_sat=5_000.0,
        m=50.0,
        dh_is=150.0,
        n_mech=0.9,
        t_size=1,
        t_type=1,
    )
    assert np.isfinite(w_thm)

    with pytest.raises(ValueError, match="Unsupported Sun model turbine type"):
        turbine_mod._work_SunModel(
            10.0, 3_000.0, 5.0, 2_000.0, 2.0, 3.0, 120.0, 0.9, "bad"
        )

    with pytest.raises(ValueError, match="Unsupported THM turbine type"):
        turbine_mod._work_THM(10.0, 3_000.0, 5.0, 2_000.0, 2.0, 120.0, 0.9, 1, "bad")

    with pytest.raises(ValueError, match="Unsupported THM turbine size"):
        turbine_mod._work_THM(10.0, 3_000.0, 5.0, 2_000.0, 2.0, 120.0, 0.9, "bad", 1)
