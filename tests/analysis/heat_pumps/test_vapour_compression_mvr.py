import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.cycles.vapour_compression_mvr_cascade as vcmvr_cascade_mod
import OpenPinch.analysis.heat_pumps.service as hp
import OpenPinch.analysis.heat_pumps.targeting.vapour_compression_mvr as hp_vc_mvr
import OpenPinch.analysis.targeting.cascade as target_cascade
from OpenPinch.analysis.heat_pumps.common.bundles import (
    HPRBackendResult,
    HPRThermoArtifacts,
)
from OpenPinch.analysis.heat_pumps.common.encoding import (
    DutyAllocationRequest,
    StageDutyRequest,
    decode_available_fractions,
)
from OpenPinch.analysis.heat_pumps.common.preprocessing import (
    construct_HPRTargetInputs,
)
from OpenPinch.analysis.heat_pumps.common.streams import (
    get_carnot_hpr_cycle_streams,
)
from OpenPinch.analysis.heat_pumps.cycles.mechanical_vapour_recompression_cycle import (
    MechanicalVapourRecompressionCycle,
)
from OpenPinch.analysis.heat_pumps.cycles.vapour_compression_mvr_cascade import (
    VapourCompressionMvrCascade,
)
from OpenPinch.analysis.heat_pumps.optimisation_adapter import evaluate_hpr_candidate
from OpenPinch.contracts.hpr import HPREvaluationMode
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

from .helpers import (
    _base_args,
    _patch_output_model_validate,
    _pt_with_hnet,
    _sc,
    _stream,
)


class _ThermoState:
    def __init__(self, *, h: float, s: float = 1.0, p: float = 1.0, t: float = 300.0):
        self._h = h
        self._s = s
        self._p = p
        self._t = t

    def hmass(self):
        return self._h

    def smass(self):
        return self._s

    def p(self):
        return self._p

    def T(self):
        return self._t


def _patch_placement(monkeypatch, handler):
    """Make the registry's placement lookup return ``handler`` for any cycle."""
    monkeypatch.setattr(hp, "_placement_handler", lambda _hpr_type: handler)


def _specific_mvr_payload(*, q_shaft: float = 100.0) -> dict[str, object]:
    return {
        "state_points": [
            {"H": 100.0, "S": 1.0, "P": 10.0, "T": 350.0},
            {"H": 200.0, "S": 1.1, "P": 20.0, "T": 390.0},
            {"H": 50.0, "S": 0.9, "P": 20.0, "T": 360.0},
            {"H": 150.0, "S": 1.0, "P": 20.0, "T": 370.0},
        ],
        "T_evap_sat_vap": 350.0,
        "T_cond_sat_liq": 370.0,
        "dT_subcool": 5.0,
        "q_source": 80.0,
        "q_desuperheat": 10.0,
        "q_liquid_injection": 0.0,
        "q_latent_condense": 70.0,
        "q_subcool_process": 20.0,
        "q_condense": 90.0,
        "q_cond": 100.0,
        "q_shaft": q_shaft,
        "gas_mass_factor": 1.0,
        "liquid_injection_ratio": 0.0,
    }


def test_mvr_water_default_solves_and_balances_energy():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()

    assert not callable(mvr.solve)

    work = mvr.solve_from_source_heat(
        T_evap=80.0,
        T_cond=95.0,
        Q_source=1000.0,
    )

    assert mvr.solved is True
    assert work > 0.0
    assert mvr.Q_evap == pytest.approx(1000.0)
    assert mvr.Q_cond > 0.0
    assert mvr.work == pytest.approx(work)
    assert mvr.COP_h == pytest.approx(mvr.Q_cond / mvr.work)
    assert mvr.COP_r == pytest.approx(mvr.Q_evap / mvr.work)
    assert mvr.cycle_states[0]["T"] == pytest.approx(80.0 + 273.15)


def test_mvr_properties_and_cop_guards_on_fake_solved_cycle():
    mvr = MechanicalVapourRecompressionCycle()
    mvr._solved = True
    mvr._cycle_states = [
        {"H": 1.0, "S": 2.0, "T": 3.0, "P": 4.0},
        {"H": 5.0, "S": 6.0, "T": 7.0, "P": 8.0},
        {"H": 9.0, "S": 10.0, "T": 11.0, "P": 12.0},
        {"H": 13.0, "S": 14.0, "T": 15.0, "P": 16.0},
    ]
    mvr._work = 0.0
    mvr._Q_cond = 100.0
    mvr._Q_evap = 50.0
    mvr._m_dot_source = 0.0

    assert mvr.Ss == [2.0, 6.0, 10.0, 14.0]
    assert mvr.eta_mvr_comp == pytest.approx(0.7)
    assert mvr.q_condense is None
    assert mvr.process_heat_components(0.5) == {
        "desuperheat": 0.0,
        "latent": 0.0,
        "subcool": 0.0,
        "total": 0.0,
    }
    with pytest.raises(ZeroDivisionError, match="COP_h"):
        _ = mvr.COP_h
    with pytest.raises(ZeroDivisionError, match="COP_process_h"):
        _ = mvr.COP_process_h
    with pytest.raises(ZeroDivisionError, match="COP_r"):
        _ = mvr.COP_r


def test_mvr_invalid_inputs_return_finite_penalties(monkeypatch):
    source = MechanicalVapourRecompressionCycle()
    assert source.solve_from_source_heat(80.0, 95.0, Q_source=-2.0) == pytest.approx(
        2000.0
    )

    source_none = MechanicalVapourRecompressionCycle()
    monkeypatch.setattr(source_none, "_get_state_points", lambda **_kwargs: None)
    assert source_none.solve_from_source_heat(80.0, 95.0, Q_source=1.0) == 0.0

    source_zero = MechanicalVapourRecompressionCycle()
    monkeypatch.setattr(
        source_zero,
        "_get_state_points",
        lambda **_kwargs: {"q_source": 0.0},
    )
    assert source_zero.solve_from_source_heat(80.0, 95.0, Q_source=2.0) == 2000.0

    mass = MechanicalVapourRecompressionCycle()
    assert mass.solve_from_mass_flow(80.0, 95.0, m_dot=-0.5) == pytest.approx(1000.0)


def test_mvr_state_point_guards_and_scaling_edges(monkeypatch):
    mvr = MechanicalVapourRecompressionCycle()
    assert mvr._get_state_points(80.0, 95.0, dT_superheat=-1.0) is None
    assert mvr._get_state_points(80.0, 95.0, dT_subcool=-1.0) is None
    assert mvr._get_state_points(80.0, 95.0, eta_mvr_comp=0.0) is None
    assert mvr._get_state_points(100.0, 90.0) is None

    pressure_guard = MechanicalVapourRecompressionCycle()
    pressure_guard._T_evap = 350.0
    pressure_guard._T_cond = 360.0
    pressure_guard._dT_superheat = 0.0
    pressure_guard._dT_subcool = 0.0
    pressure_guard._eta_mvr_comp = 0.7
    pressure_guard._max_work = 1.0
    monkeypatch.setattr(pressure_guard, "_validate_solve_inputs", lambda _fluid: None)
    monkeypatch.setattr(
        pressure_guard,
        "_get_P_sat_from_T",
        lambda _temperature, Q: 10.0 if Q == 1.0 else 9.0,
    )
    assert pressure_guard._compute_open_stage_compression_states("Water") is None

    subcool_guard = MechanicalVapourRecompressionCycle()
    subcool_guard._T_evap = 350.0
    subcool_guard._T_cond = 360.0
    subcool_guard._dT_superheat = 0.0
    subcool_guard._dT_subcool = 400.0
    subcool_guard._eta_mvr_comp = 0.7
    subcool_guard._eta_comp = 0.7
    subcool_guard._max_work = 1.0
    monkeypatch.setattr(subcool_guard, "_validate_solve_inputs", lambda _fluid: None)
    monkeypatch.setattr(
        subcool_guard,
        "_get_P_sat_from_T",
        lambda _temperature, Q: 10.0 if Q == 1.0 else 20.0,
    )
    monkeypatch.setattr(
        subcool_guard,
        "_compute_state_from_pressure_quality",
        lambda _pressure, quality: _ThermoState(h=100.0 + quality, t=100.0),
    )
    monkeypatch.setattr(
        subcool_guard,
        "_compute_state_from_pressure_temperature",
        lambda **_kwargs: _ThermoState(h=120.0, t=100.0),
    )
    monkeypatch.setattr(
        subcool_guard,
        "_compute_compressor_outlet_state",
        lambda **_kwargs: _ThermoState(h=150.0, t=110.0),
    )
    assert subcool_guard._compute_open_stage_compression_states("Water") is None

    scale_guard = MechanicalVapourRecompressionCycle()
    assert (
        scale_guard._scale_open_stage_solution(
            _specific_mvr_payload(),
            m_dot=1.0,
            process_split=1.5,
            source_heat_is_external=True,
        )
        == 1000.0
    )

    negative_work = MechanicalVapourRecompressionCycle()
    assert (
        negative_work._scale_open_stage_solution(
            _specific_mvr_payload(q_shaft=-5.0),
            m_dot=1.0,
            process_split=1.0,
            source_heat_is_external=True,
        )
        == 5.0
    )
    assert negative_work.solved is False

    compression_payload = {
        "state0": _ThermoState(h=100.0),
        "state1": _ThermoState(h=150.0),
        "state2": _ThermoState(h=160.0),
        "state2_sat": _ThermoState(h=150.0),
        "state3": _ThermoState(h=150.0),
        "state_low_liq": _ThermoState(h=120.0),
        "T_evap_sat_vap": 350.0,
        "T_cond_sat_liq": 370.0,
    }

    desuperheat_failure = MechanicalVapourRecompressionCycle()
    monkeypatch.setattr(
        desuperheat_failure,
        "_compute_open_stage_compression_states",
        lambda _fluid: compression_payload,
    )
    monkeypatch.setattr(
        desuperheat_failure,
        "_compute_liquid_injection_desuperheating",
        lambda **_kwargs: None,
    )
    assert desuperheat_failure._get_state_points(80.0, 95.0) is None

    non_positive_heat = MechanicalVapourRecompressionCycle()
    monkeypatch.setattr(
        non_positive_heat,
        "_compute_open_stage_compression_states",
        lambda _fluid: compression_payload,
    )
    monkeypatch.setattr(
        non_positive_heat,
        "_compute_liquid_injection_desuperheating",
        lambda **_kwargs: {
            "gas_mass_factor": 1.0,
            "q_desuperheat": 0.0,
            "q_liquid_injection": 0.0,
            "liquid_injection_ratio": 0.0,
        },
    )
    assert non_positive_heat._get_state_points(80.0, 95.0) is None


def test_mvr_liquid_injection_and_process_stream_edge_branches():
    mvr = MechanicalVapourRecompressionCycle()
    bad_injection = mvr._compute_liquid_injection_desuperheating(
        state1=_ThermoState(h=200.0),
        state3=_ThermoState(h=150.0),
        state_injection_liq=_ThermoState(h=200.0),
        liquid_injection=True,
    )
    assert bad_injection is None

    dry = MechanicalVapourRecompressionCycle()
    dry_result = dry._compute_liquid_injection_desuperheating(
        state1=_ThermoState(h=200.0),
        state3=_ThermoState(h=150.0),
        state_injection_liq=_ThermoState(h=100.0),
        liquid_injection=False,
    )
    assert dry_result["q_desuperheat"] == pytest.approx(50.0)
    assert dry_result["liquid_injection_ratio"] == pytest.approx(0.0)

    streams_cycle = MechanicalVapourRecompressionCycle()
    streams_cycle._solved = True
    streams_cycle._cycle_states = [
        {"H": 0.0, "S": 0.0, "T": 350.0, "P": 1.0},
        {"H": 0.0, "S": 0.0, "T": 390.0, "P": 1.0},
        {"H": 0.0, "S": 0.0, "T": 360.0, "P": 1.0},
        {"H": 0.0, "S": 0.0, "T": 370.0, "P": 1.0},
    ]
    streams_cycle._T_cond = 373.15
    streams_cycle._dT_subcool = 5.0
    streams_cycle._dtcont = 2.0
    streams_cycle._process_heat_components = {
        "desuperheat": 10.0,
        "latent": 20.0,
        "subcool": 30.0,
        "total": 60.0,
    }

    streams = streams_cycle._build_process_condenser_streams(stage_index=2)

    assert [stream.name for stream in streams] == ["MVR_process_H2"]
    assert streams[0].segment_count == 3


def test_mvr_accepts_generic_coolprop_fluid_and_motor_efficiency_changes_work():
    pytest.importorskip("CoolProp")
    ideal_motor = MechanicalVapourRecompressionCycle()
    lossy_motor = MechanicalVapourRecompressionCycle()

    ideal_motor.solve_from_mass_flow(
        T_evap=-20.0,
        T_cond=10.0,
        m_dot=0.01,
        eta_mvr_comp=0.75,
        eta_motor=1.0,
        fluid="R134A",
    )
    lossy_motor.solve_from_mass_flow(
        T_evap=-20.0,
        T_cond=10.0,
        m_dot=0.01,
        eta_mvr_comp=0.75,
        eta_motor=0.5,
        fluid="R134A",
    )

    assert ideal_motor.solved is True
    assert lossy_motor.solved is True
    assert lossy_motor.shaft_work == pytest.approx(ideal_motor.shaft_work)
    assert lossy_motor.work == pytest.approx(ideal_motor.work / 0.5)


def test_mvr_supports_superheated_inlet_and_subcooled_liquid_outlet():
    pytest.importorskip("CoolProp")
    base = MechanicalVapourRecompressionCycle()
    modified = MechanicalVapourRecompressionCycle()

    base.solve_from_mass_flow(T_evap=80.0, T_cond=95.0, m_dot=0.01)
    modified.solve_from_mass_flow(
        T_evap=80.0,
        T_cond=95.0,
        m_dot=0.01,
        dT_superheat=8.0,
        dT_subcool=6.0,
    )

    assert modified.solved is True
    assert modified.dT_superheat == pytest.approx(8.0)
    assert modified.dT_subcool == pytest.approx(6.0)
    assert modified.cycle_states[0]["T"] == pytest.approx(80.0 + 273.15 + 8.0)
    assert modified.cycle_states[2]["T"] == pytest.approx(95.0 + 273.15 - 6.0)
    assert modified.Q_cond != pytest.approx(base.Q_cond)


def test_mvr_open_stage_source_heat_and_heat_components_balance():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()

    mvr.solve_from_source_heat(
        T_evap=90.0,
        T_cond=105.0,
        Q_source=1000.0,
        dT_subcool=4.0,
        eta_mvr_comp=0.75,
        eta_motor=0.95,
        process_split=0.35,
    )

    assert mvr.solved is True
    assert mvr.Q_evap == pytest.approx(1000.0)
    assert mvr.q_source > 0.0
    assert mvr.q_desuperheat == pytest.approx(0.0)
    assert mvr.q_liquid_injection > 0.0
    assert mvr.liquid_injection_ratio > 0.0
    assert mvr.m_dot > mvr.source_m_dot
    assert mvr.q_latent_condense > 0.0
    assert mvr.q_subcool_process > 0.0
    assert mvr.Q_cond == pytest.approx(
        mvr.source_m_dot
        * (mvr.q_desuperheat + mvr.q_latent_condense + mvr.q_subcool_process)
    )
    components = mvr.process_heat_components()
    assert mvr.process_split == pytest.approx(0.35)
    assert components["desuperheat"] == pytest.approx(0.0)
    assert components["latent"] == pytest.approx(
        mvr.source_m_dot * 0.35 * mvr.q_latent_condense
    )
    # Only the net condensate is subcooled: the stage condenses 0.35 of its
    # discharge, 0.35 * (1 + r) per kg of source vapour, and draws r of it as
    # injection water (review finding 75, G-HPC-10).
    r = mvr.liquid_injection_ratio
    assert components["subcool"] == pytest.approx(
        mvr.source_m_dot * (0.35 * (1.0 + r) - r) * mvr.q_subcool_process
    )
    assert components["total"] == pytest.approx(
        components["desuperheat"] + components["latent"] + components["subcool"]
    )
    assert mvr.process_heat == pytest.approx(components["total"])
    assert mvr.COP_process_h == pytest.approx(mvr.process_heat / mvr.work)
    assert mvr.process_m_dot_out == pytest.approx(mvr.m_dot * 0.65)
    assert mvr.shaft_work == pytest.approx(mvr.work * mvr.eta_motor)


def test_mvr_source_heat_supports_superheated_inlet():
    pytest.importorskip("CoolProp")
    base = MechanicalVapourRecompressionCycle()
    superheated = MechanicalVapourRecompressionCycle()

    base.solve_from_source_heat(T_evap=85.0, T_cond=100.0, Q_source=1000.0)
    superheated.solve_from_source_heat(
        T_evap=85.0,
        T_cond=100.0,
        Q_source=1000.0,
        dT_superheat=6.0,
    )

    assert superheated.solved is True
    assert superheated.dT_superheat == pytest.approx(6.0)
    assert superheated.cycle_states[0]["T"] == pytest.approx(85.0 + 273.15 + 6.0)
    assert superheated.Q_evap == pytest.approx(1000.0)
    assert superheated.source_m_dot != pytest.approx(base.source_m_dot)
    assert superheated.work != pytest.approx(base.work)


def test_mvr_liquid_injection_changes_vapour_mass_and_external_desuperheat():
    pytest.importorskip("CoolProp")
    dry = MechanicalVapourRecompressionCycle()
    injected = MechanicalVapourRecompressionCycle()

    dry.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        eta_mvr_comp=0.75,
        liquid_injection=False,
    )
    injected.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        eta_mvr_comp=0.75,
        liquid_injection=True,
    )

    assert dry.solved is True
    assert injected.solved is True
    assert dry.source_m_dot == pytest.approx(dry.m_dot)
    assert dry.liquid_injection_ratio == pytest.approx(0.0)
    assert dry.q_desuperheat > 0.0
    assert dry.q_liquid_injection == pytest.approx(0.0)
    assert injected.source_m_dot == pytest.approx(dry.source_m_dot)
    assert injected.m_dot > injected.source_m_dot
    assert injected.q_desuperheat == pytest.approx(0.0)
    assert injected.q_liquid_injection == pytest.approx(dry.q_desuperheat)
    assert injected.q_latent_condense > dry.q_latent_condense
    assert injected.Q_cond == pytest.approx(dry.Q_cond)
    # Injection recycles saturated condensate, so only the source vapour
    # leaves as subcooled product: the balance matches the dry stage.
    assert injected.Q_cond == pytest.approx(
        injected.source_m_dot * (injected.Hs[1] - injected.Hs[2])
    )


def test_mvr_liquid_injection_is_post_compression_desuperheating():
    pytest.importorskip("CoolProp")
    dry = MechanicalVapourRecompressionCycle()
    injected = MechanicalVapourRecompressionCycle()

    dry.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        eta_mvr_comp=0.75,
        liquid_injection=False,
    )
    injected.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        eta_mvr_comp=0.75,
        liquid_injection=True,
    )

    assert injected.source_m_dot == pytest.approx(dry.source_m_dot)
    assert injected.Hs[1] == pytest.approx(dry.Hs[1])
    assert injected.shaft_work == pytest.approx(dry.shaft_work)
    assert injected.m_dot > dry.m_dot
    assert injected.Q_cond == pytest.approx(dry.Q_cond)


def test_mvr_dry_desuperheat_respects_process_split():
    pytest.importorskip("CoolProp")
    no_process = MechanicalVapourRecompressionCycle()
    partial_process = MechanicalVapourRecompressionCycle()

    no_process.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        liquid_injection=False,
        process_split=0.0,
    )
    partial_process.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        liquid_injection=False,
        process_split=0.25,
    )

    assert no_process.solved is True
    assert partial_process.solved is True
    assert no_process.q_desuperheat > 0.0
    assert no_process.process_heat_components()["desuperheat"] == pytest.approx(0.0)
    assert no_process.process_heat == pytest.approx(0.0)
    assert no_process.process_m_dot_out == pytest.approx(no_process.m_dot)
    assert (
        len(
            list(
                no_process.build_stream_collection(
                    include_cond=True,
                    include_evap=False,
                )
            )
        )
        == 0
    )

    partial_components = partial_process.process_heat_components()
    assert partial_components["desuperheat"] == pytest.approx(
        partial_process.source_m_dot * 0.25 * partial_process.q_desuperheat
    )
    assert partial_process.process_m_dot_out == pytest.approx(
        partial_process.m_dot * 0.75
    )


def test_mvr_process_heat_components_rejects_invalid_split():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()
    mvr.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        liquid_injection=False,
    )

    with pytest.raises(ValueError, match="process_split"):
        mvr.process_heat_components(-0.1)
    with pytest.raises(ValueError, match="process_split"):
        mvr.process_heat_components(1.1)


def test_mvr_liquid_injection_mixer_conserves_enthalpy():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()

    mvr.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        eta_mvr_comp=0.75,
        liquid_injection=True,
    )

    assert mvr.solved is True
    h_injection_liq = mvr.Hs[2]
    injection_ratio = mvr.liquid_injection_ratio

    assert injection_ratio > 0.0
    assert mvr.Hs[1] + injection_ratio * h_injection_liq == pytest.approx(
        (1.0 + injection_ratio) * mvr.Hs[3],
        rel=1e-8,
    )
    assert mvr.q_liquid_injection == pytest.approx(
        injection_ratio * (mvr.Hs[3] - h_injection_liq),
        rel=1e-8,
    )


def test_mvr_source_heat_and_compressor_work_follow_enthalpy_balances():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()

    mvr.solve_from_source_heat(
        T_evap=85.0,
        T_cond=100.0,
        Q_source=1500.0,
        eta_mvr_comp=0.72,
        eta_motor=0.92,
    )

    assert mvr.solved is True
    h_low_liq = mvr._compute_state_from_pressure_quality(mvr.Ps[0], 0.0).hmass()
    assert mvr.q_source == pytest.approx(mvr.Hs[0] - h_low_liq)
    assert mvr.source_m_dot == pytest.approx(1500.0 / mvr.q_source)
    assert mvr.Q_evap == pytest.approx(1500.0)
    assert mvr.shaft_work == pytest.approx(mvr.source_m_dot * (mvr.Hs[1] - mvr.Hs[0]))
    assert mvr.work == pytest.approx(mvr.shaft_work / mvr.eta_motor)


def test_mvr_condenser_heat_uses_source_mass_basis_with_and_without_injection():
    pytest.importorskip("CoolProp")
    dry = MechanicalVapourRecompressionCycle()
    injected = MechanicalVapourRecompressionCycle()

    dry.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        eta_mvr_comp=0.75,
        liquid_injection=False,
    )
    injected.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
        eta_mvr_comp=0.75,
        liquid_injection=True,
    )

    assert dry.solved is True
    assert injected.solved is True
    assert dry.Q_cond == pytest.approx(dry.source_m_dot * (dry.Hs[1] - dry.Hs[2]))
    # Injection recycles saturated condensate, so only the source vapour
    # leaves as subcooled product: the balance matches the dry stage.
    assert injected.Q_cond == pytest.approx(
        injected.source_m_dot * (injected.Hs[1] - injected.Hs[2])
    )


def test_mvr_invalid_lift_returns_finite_unsolved_work():
    mvr = MechanicalVapourRecompressionCycle()

    work = mvr.solve_from_mass_flow(T_evap=120.0, T_cond=80.0, m_dot=0.01)

    assert mvr.solved is False
    assert np.isfinite(work)
    assert mvr.work == pytest.approx(work)


def test_mvr_invalid_state_returns_finite_unsolved_work():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()

    work = mvr.solve_from_mass_flow(T_evap=370.0, T_cond=380.0, m_dot=0.01)

    assert mvr.solved is False
    assert np.isfinite(work)
    assert mvr.work == pytest.approx(work)


def test_mvr_stream_collection_splits_condenser_and_evaporator_profiles():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()
    mvr.solve_from_source_heat(
        T_evap=80.0,
        T_cond=95.0,
        Q_source=1000.0,
    )

    cond_streams = mvr.build_stream_collection(include_cond=True, include_evap=False)
    evap_streams = mvr.build_stream_collection(include_cond=False, include_evap=True)

    assert cond_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        mvr.process_heat,
    )
    # The streams carry the evaporator duty itself, so they agree to round-off
    # (1000.000000 kW both); 2 % had no reason (review finding 81, G-CI-10).
    assert evap_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        mvr.Q_evap,
        rel=1e-9,
    )


def test_mvr_stream_collection_returns_only_process_heating_streams():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()
    mvr.solve_from_source_heat(
        T_evap=90.0,
        T_cond=105.0,
        Q_source=1000.0,
        dT_subcool=4.0,
        process_split=0.35,
    )

    cond_streams = mvr.build_stream_collection(include_cond=True, include_evap=False)

    assert mvr.process_heat < mvr.Q_cond
    assert mvr.process_m_dot_out > 0.0
    assert cond_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        mvr.process_heat
    )
    assert cond_streams.sum_stream_attribute("heat_flow") != pytest.approx(mvr.Q_cond)


def test_mvr_open_stage_stream_collection_uses_source_profile():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()
    mvr.solve_from_source_heat(
        T_evap=90.0,
        T_cond=105.0,
        Q_source=1000.0,
        dT_subcool=4.0,
    )

    evap_streams = mvr.build_stream_collection(include_cond=False, include_evap=True)

    # The streams carry the evaporator duty itself, so they agree to round-off
    # (1000.000000 kW both); 2 % had no reason (review finding 81, G-CI-10).
    assert evap_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        mvr.Q_evap,
        rel=1e-9,
    )


def test_mvr_mass_flow_stream_collection_does_not_emit_serial_source_heat():
    pytest.importorskip("CoolProp")
    mvr = MechanicalVapourRecompressionCycle()
    mvr.solve_from_mass_flow(
        T_evap=90.0,
        T_cond=105.0,
        m_dot=0.01,
        dT_subcool=4.0,
    )

    evap_streams = mvr.build_stream_collection(include_cond=False, include_evap=True)

    assert len(evap_streams) == 0


def test_a_water_stage_feeds_the_mvr_with_no_approach():
    # The MVR stages run on water: a water VC stage below them is one fluid,
    # so its link has no approach (user 2026-12-18).
    pytest.importorskip("CoolProp")
    cascade = VapourCompressionMvrCascade()
    cascade.solve(
        T_evap_vc=np.array([60.0]),
        T_cond_vc=np.array([100.0]),
        dT_lift_mvr=np.array([15.0]),
        Q_heat_vc=np.array([1000.0]),
        mvr_source_split=0.25,
        refrigerant=["water"],
        dt_cascade_hx=5.0,
    )

    assert cascade.solved
    assert cascade.T_evap_mvr == pytest.approx([100.0])
    assert cascade.vc_cycles[0].shares_circuit_above


def test_vc_mvr_cascade_routes_split_and_excludes_internal_streams():
    pytest.importorskip("CoolProp")
    cascade = VapourCompressionMvrCascade()

    cascade.solve(
        T_evap_vc=np.array([20.0, 30.0]),
        T_cond_vc=np.array([90.0, 80.0]),
        dT_lift_mvr=np.array([15.0, 12.0]),
        Q_heat_vc=np.array([1000.0, 500.0]),
        mvr_source_split=0.25,
        mvr_process_split=np.array([0.4]),
        dT_subcool_vc=np.array([0.0, 0.0]),
        dT_subcool_mvr=np.array([4.0, 3.0]),
        dT_ihx_gas_side_vc=np.array([0.0, 0.0]),
        eta_comp=0.75,
        eta_mvr_comp=0.75,
        eta_motor=0.9,
        refrigerant=["R134A", "R134A"],
        dt_cascade_hx=5.0,
    )

    assert cascade.solved is True
    assert [cycle.refrigerant for cycle in cascade.mvr_cycles] == ["Water", "Water"]
    assert cascade.mvr_cycles[0].dT_superheat == pytest.approx(0.0)
    assert cascade.mvr_cycles[0].dT_subcool == pytest.approx(4.0)
    np.testing.assert_allclose(cascade.internal_heat, np.array([250.0, 0.0]))
    np.testing.assert_allclose(cascade.direct_vc_heat, np.array([750.0, 500.0]))
    # Top VC stage condenses at 90 C; the MVR source evaporates 5 K below it.
    expected_mvr_evap_0 = 90.0 - 5.0
    np.testing.assert_allclose(
        cascade.T_evap_mvr,
        np.array([expected_mvr_evap_0, expected_mvr_evap_0 + 15.0]),
    )
    np.testing.assert_allclose(cascade.T_cond_mvr, cascade.T_evap_mvr + [15.0, 12.0])
    assert cascade.mvr_stage_mass_out[0] == pytest.approx(cascade.mvr_stage_mass_in[1])
    assert cascade.mvr_cycles[0].m_dot > cascade.mvr_stage_mass_in[0]
    assert cascade.mvr_stage_mass_out[-1] == pytest.approx(0.0)
    assert cascade.Q_heat_arr[-1] > 0.0
    assert cascade.COP_h == pytest.approx(cascade.Q_heat / cascade.work)

    external_streams = cascade.build_stream_collection(
        include_cond=True,
        include_evap=True,
    )
    internal_streams = cascade.build_stream_collection(
        include_cond=True,
        include_evap=True,
        include_internal=True,
    )
    assert external_streams.sum_stream_attribute(
        "heat_flow"
    ) < internal_streams.sum_stream_attribute("heat_flow")
    mvr_process_streams = [
        stream for stream in external_streams if str(stream.name).startswith("MVR_")
    ]
    assert mvr_process_streams
    assert all(
        str(stream.name).startswith("MVR_process") for stream in mvr_process_streams
    )
    assert all(stream.has_segments for stream in mvr_process_streams)
    assert sum(stream.heat_flow.value for stream in mvr_process_streams) == (
        pytest.approx(cascade.mvr_stage_heat.sum())
    )


def test_vc_mvr_cascade_propagates_post_injection_mass_and_component_heat():
    pytest.importorskip("CoolProp")
    cascade = VapourCompressionMvrCascade()

    cascade.solve(
        T_evap_vc=np.array([20.0]),
        T_cond_vc=np.array([90.0]),
        dT_lift_mvr=np.array([15.0, 12.0]),
        Q_heat_vc=np.array([1000.0]),
        mvr_source_split=0.25,
        mvr_process_split=np.array([0.35]),
        dT_subcool_vc=np.array([0.0]),
        dT_subcool_mvr=np.array([4.0, 3.0]),
        eta_comp=0.75,
        eta_mvr_comp=0.75,
        eta_motor=0.9,
        refrigerant=["R134A"],
        dt_cascade_hx=5.0,
    )

    assert cascade.solved is True
    for j, cycle in enumerate(cascade.mvr_cycles):
        split = cascade.process_split[j]
        components = cycle.process_heat_components()
        assert cycle.process_split == pytest.approx(split)
        assert cascade.mvr_stage_mass_in[j] == pytest.approx(cycle.source_m_dot)
        assert cascade.mvr_stage_mass_out[j] == pytest.approx(cycle.process_m_dot_out)
        assert cycle.process_m_dot_out == pytest.approx(cycle.m_dot * (1.0 - split))
        assert cascade.mvr_stage_heat[j] == pytest.approx(components["total"])
        assert cascade._mvr_stage_latent_heat[j] == pytest.approx(components["latent"])
        assert cascade._mvr_stage_subcool_heat[j] == pytest.approx(
            components["subcool"]
        )

    assert cascade.mvr_stage_mass_in[1] == pytest.approx(cascade.mvr_stage_mass_out[0])
    assert cascade.mvr_stage_mass_out[-1] == pytest.approx(0.0)


def test_vc_mvr_cascade_returns_its_condensate_so_heat_in_meets_heat_out():
    # Review 2026-12-16 G-HPC-6: the open stages were fed saturated liquid
    # at the first MVR pressure while the condensate left at 120 and 140
    # degC, so source heat plus shaft work beat the process heat by 46 kW.
    # The condensate now returns as the feed and the first law closes.
    pytest.importorskip("CoolProp")
    cascade = VapourCompressionMvrCascade()

    cascade.solve(
        T_evap_vc=np.array([60.0]),
        T_cond_vc=np.array([105.0]),
        dT_lift_mvr=np.array([20.0, 20.0]),
        Q_heat_vc=np.array([1000.0]),
        mvr_source_split=0.8,
        mvr_process_split=np.array([0.5]),
        dT_subcool_mvr=np.array([0.0, 0.0]),
        eta_comp=0.7,
        eta_mvr_comp=0.7,
        eta_motor=0.95,
        eta_vc_motor=0.95,
        refrigerant="water",
        dt_cascade_hx=5.0,
    )

    assert cascade.solved is True
    shaft = sum(cycle.shaft_power for cycle in cascade.vc_cycles) + sum(
        cycle.shaft_work for cycle in cascade.mvr_cycles
    )
    assert cascade.Q_evap + shaft == pytest.approx(cascade.Q_heat, abs=0.05)


def test_vc_mvr_cascade_infeasible_ordering_returns_finite_penalty():
    cascade = VapourCompressionMvrCascade()

    work = cascade.solve(
        T_evap_vc=np.array([60.0]),
        T_cond_vc=np.array([80.0]),
        dT_lift_mvr=np.array([25.0]),
        Q_heat_vc=np.array([1000.0]),
        mvr_source_split=0.5,
        dt_cascade_hx=5.0,
    )

    assert cascade.solved is False
    assert np.isfinite(work)
    assert any(penalty > 0.0 for penalty in cascade.penalty)


def test_an_mvr_stage_lifting_less_than_its_minimum_is_penalised():
    # HPR_MIN_MVR_STAGE_LIFT (user, 2026-12-18): at a 5 K minimum an MVR
    # stage lifting 3 K is penalised, one lifting 6 K is not.
    from OpenPinch.analysis.heat_pumps.cycles.limits import CycleLimits

    def penalised(lift: float) -> bool:
        cascade = VapourCompressionMvrCascade()
        cascade.solve(
            T_evap_vc=np.array([20.0]),
            T_cond_vc=np.array([90.0]),
            dT_lift_mvr=np.array([lift]),
            Q_heat_vc=np.array([1000.0]),
            mvr_source_split=0.25,
            dT_subcool_vc=np.array([0.0]),
            dT_subcool_mvr=np.array([0.0]),
            dT_ihx_gas_side_vc=np.array([0.0]),
            refrigerant=["R134A"],
            dt_cascade_hx=5.0,
            limits=CycleLimits(min_mvr_lift=5.0),
        )
        return any(penalty > 0.0 for penalty in cascade.penalty)

    assert not penalised(6.0)
    assert penalised(3.0)


def test_vc_mvr_cascade_propagates_unsolved_vc_child_cycle(monkeypatch):
    class _UnsolvedCycle:
        solved = False
        work = -5.0

        def solve(self, **kwargs):
            return self.work

    monkeypatch.setattr(vcmvr_cascade_mod, "VapourCompressionCycle", _UnsolvedCycle)

    cascade = VapourCompressionMvrCascade()
    work = cascade.solve(
        T_evap_vc=np.array([20.0]),
        T_cond_vc=np.array([80.0]),
        dT_lift_mvr=np.array([10.0]),
        Q_heat_vc=np.array([1000.0]),
        mvr_source_split=0.25,
        dT_subcool_vc=np.array([0.0]),
        dT_subcool_mvr=np.array([0.0]),
        dT_ihx_gas_side_vc=np.array([0.0]),
        refrigerant=["R134A"],
    )

    assert cascade.solved is False
    assert work > 0.0
    assert any(penalty > 0.0 for penalty in cascade.penalty)


def test_vc_mvr_cascade_properties_and_normalisers_cover_edge_cases():
    class _Cycle:
        def __init__(
            self,
            *,
            q_evap: float,
            work: float,
            t_evap: float,
            t_cond: float,
            penalty=None,
        ):
            self.Q_evap = q_evap
            self.work = work
            self.T_evap = t_evap
            self.T_cond = t_cond
            self.penalty = penalty

    unsolved = VapourCompressionMvrCascade()
    assert unsolved.work == pytest.approx(0.0)
    with pytest.raises(RuntimeError, match="Solve the cycle"):
        _ = unsolved.Q_evap

    cascade = VapourCompressionMvrCascade()
    cascade._solved = True
    cascade._source_split = 0.25
    cascade._vc_cycles = [
        _Cycle(q_evap=10.0, work=0.0, t_evap=1.0, t_cond=2.0, penalty=None)
    ]
    cascade._mvr_cycles = [
        _Cycle(q_evap=0.0, work=0.0, t_evap=3.0, t_cond=4.0, penalty=[5.0])
    ]
    cascade._direct_vc_heat = np.array([20.0])
    cascade._mvr_stage_heat = np.array([30.0])
    cascade._T_evap_mvr = np.array([80.0])
    cascade._T_cond_mvr = np.array([95.0])

    assert cascade.source_split == pytest.approx(0.25)
    assert cascade.Q_evap == pytest.approx(10.0)
    np.testing.assert_allclose(cascade.Q_cond_arr, np.array([20.0, 30.0]))
    assert cascade.Q_cool == pytest.approx(10.0)
    assert cascade.Q_heat == pytest.approx(50.0)
    np.testing.assert_allclose(cascade.T_evap, np.array([1.0, 3.0]))
    np.testing.assert_allclose(cascade.T_cond, np.array([2.0, 4.0]))
    assert cascade.penalty == [5.0]
    with pytest.raises(ZeroDivisionError, match="COP_h"):
        _ = cascade.COP_h

    np.testing.assert_allclose(
        cascade._normalise_stage_array(2.0, 3),
        np.array([2.0, 2.0, 2.0]),
    )
    with pytest.raises(ValueError, match="Expected 3 stage values"):
        cascade._normalise_stage_array([1.0, 2.0], 3)

    np.testing.assert_allclose(
        cascade._normalise_process_split(None, 3),
        np.array([0.0, 0.0, 1.0]),
    )
    np.testing.assert_allclose(
        cascade._normalise_process_split(0.4, 3),
        np.array([0.4, 0.4, 1.0]),
    )
    np.testing.assert_allclose(
        cascade._normalise_process_split([0.2, 0.3], 3),
        np.array([0.2, 0.3, 1.0]),
    )
    np.testing.assert_allclose(
        cascade._normalise_process_split([0.2, 0.3, 0.4], 3),
        np.array([0.2, 0.3, 1.0]),
    )
    with pytest.raises(ValueError, match="Expected 2 MVR process split values"):
        cascade._normalise_process_split([0.1, 0.2, 0.3, 0.4], 3)

    assert cascade._normalise_fluid_list([], 3) == ["Water", "Water", "Water"]
    assert cascade._normalise_fluid_list(["R134A", "Water"], 4) == [
        "R134A",
        "Water",
        "Water",
        "Water",
    ]


def test_vc_mvr_cascade_input_validation_guards():
    cascade = VapourCompressionMvrCascade()

    with pytest.raises(ValueError, match="Either Q_heat_vc"):
        cascade.solve(
            T_evap_vc=np.array([20.0]),
            T_cond_vc=np.array([80.0]),
            dT_lift_mvr=np.array([10.0]),
        )

    with pytest.raises(ValueError, match="at least one VC and MVR"):
        cascade.solve(
            T_evap_vc=np.array([]),
            T_cond_vc=np.array([]),
            dT_lift_mvr=np.array([10.0]),
            Q_heat_vc=np.array([]),
        )

    with pytest.raises(ValueError, match="at least one VC and MVR"):
        cascade.solve(
            T_evap_vc=np.array([20.0]),
            T_cond_vc=np.array([80.0]),
            dT_lift_mvr=np.array([]),
            Q_heat_vc=np.array([100.0]),
        )

    with pytest.raises(ValueError, match="input shapes"):
        cascade.solve(
            T_evap_vc=np.array([20.0, 30.0]),
            T_cond_vc=np.array([80.0]),
            dT_lift_mvr=np.array([10.0]),
            Q_heat_vc=np.array([100.0]),
        )


def test_vc_mvr_cascade_propagates_unsolved_mvr_child_cycle(monkeypatch):
    class _SolvedVcCycle:
        solved = True
        work = 10.0
        penalty = None
        T_cond_sat_liq = 80.0
        Ts = (0.0, 0.0, 0.0, 0.0, 400.0)

        def solve(self, **kwargs):
            return self.work

    class _UnsolvedMvrCycle:
        solved = False
        work = -7.0
        penalty = None

        def solve_from_source_heat(self, **kwargs):
            return self.work

        def solve_from_mass_flow(self, **kwargs):
            return self.work

    monkeypatch.setattr(vcmvr_cascade_mod, "VapourCompressionCycle", _SolvedVcCycle)
    monkeypatch.setattr(
        vcmvr_cascade_mod,
        "MechanicalVapourRecompressionCycle",
        _UnsolvedMvrCycle,
    )

    cascade = VapourCompressionMvrCascade()
    work = cascade.solve(
        T_evap_vc=np.array([20.0]),
        T_cond_vc=np.array([80.0]),
        dT_lift_mvr=np.array([10.0]),
        Q_heat_vc=np.array([100.0]),
        mvr_source_split=0.25,
    )

    assert cascade.solved is False
    assert work == pytest.approx(107.0)
    assert cascade.penalty[-1] == pytest.approx(7.0)


def test_vc_mvr_cascade_negative_total_work_returns_penalty(monkeypatch):
    class _SolvedVcCycle:
        solved = True
        work = -20.0
        penalty = None
        T_cond_sat_liq = 80.0
        Ts = (0.0, 0.0, 0.0, 0.0, 400.0)

        def solve(self, **kwargs):
            return self.work

    class _SolvedMvrCycle:
        solved = True
        work = 5.0
        shaft_work = 5.0
        source_m_dot = 1.0
        process_m_dot_out = 0.0
        penalty = None

        def solve_from_source_heat(self, **kwargs):
            return self.work

        def solve_from_mass_flow(self, **kwargs):
            return self.work

        def process_heat_components(self):
            return {
                "desuperheat": 1.0,
                "latent": 2.0,
                "subcool": 3.0,
                "total": 6.0,
            }

        def draw_injection_for_upstream(self, amount):
            return 0.0

        def injection_shortfall(self):
            return 0.0

    monkeypatch.setattr(vcmvr_cascade_mod, "VapourCompressionCycle", _SolvedVcCycle)
    monkeypatch.setattr(
        vcmvr_cascade_mod,
        "MechanicalVapourRecompressionCycle",
        _SolvedMvrCycle,
    )

    cascade = VapourCompressionMvrCascade()
    work = cascade.solve(
        T_evap_vc=np.array([20.0]),
        T_cond_vc=np.array([80.0]),
        dT_lift_mvr=np.array([10.0]),
        Q_heat_vc=np.array([100.0]),
        mvr_source_split=0.25,
    )

    assert cascade.solved is False
    assert work == pytest.approx(15.0)


def test_vc_mvr_optimise_prepares_seeded_setup(monkeypatch):
    args = _base_args(
        n_cond=2,
        n_evap=1,
        n_mvr=2,
        initialise_simulated_cycle=True,
        refrigerant_ls=["R134A"],
    )
    init_res = SimpleNamespace(
        T_cond=np.array([120.0]),
        Q_cond=np.array([100.0]),
        T_evap=np.array([50.0]),
        Q_amb_hot=1.0,
        Q_amb_cold=2.0,
    )
    marker = SimpleNamespace(success=True)
    captured = {}
    monkeypatch.setattr(
        hp_vc_mvr,
        "preflight_coolprop_hpr_targeting",
        lambda **_kwargs: None,
    )

    monkeypatch.setattr(
        hp_vc_mvr,
        "optimise_cascade_carnot_heat_pump_placement",
        lambda _args: init_res,
    )
    monkeypatch.setattr(
        hp_vc_mvr,
        "validate_vapour_hp_refrigerant_ls",
        lambda n_vc, _args: ["R134A"] * n_vc,
    )

    def _fake_solve_hpr_placement(**kwargs):
        captured.update(kwargs)
        return marker

    monkeypatch.setattr(hp_vc_mvr, "solve_hpr_placement", _fake_solve_hpr_placement)

    result = hp_vc_mvr.optimise_vapour_compression_mvr_heat_pump_placement(args)

    assert result is marker
    assert captured["f_obj"] is hp_vc_mvr._compute_vc_mvr_system_obj
    assert captured["x0_ls"] is not None
    # Two warm starts since review row R1.1 (the second with the MVR stage
    # off), so each row has a bound per variable.
    assert len(captured["bnds"]) == captured["x0_ls"].shape[1]
    assert args.refrigerant_ls == ["R134A", "R134A"]


def test_a_vc_mvr_target_polishes_its_best_point(monkeypatch):
    # As a vapour compression cascade does: without the Nelder-Mead descent
    # the default 1x1 water VC+MVR target on basic_pinch found no design
    # that pays, and with it 195,101 against 207,500 $/y (review finding 18).
    seen = []
    monkeypatch.setattr(hp_vc_mvr, "initialise_hpr_seed", lambda *_a: None)
    monkeypatch.setattr(hp_vc_mvr, "preflight_coolprop_fluid_names", lambda *_a: None)
    monkeypatch.setattr(
        hp_vc_mvr, "preflight_coolprop_hpr_targeting", lambda **_k: None
    )
    monkeypatch.setattr(
        hp_vc_mvr,
        "solve_hpr_placement",
        lambda **kwargs: seen.append(kwargs.get("final_polish")),
    )

    hp_vc_mvr.optimise_vapour_compression_mvr_heat_pump_placement(
        _base_args(n_cond=1, n_evap=1, n_mvr=1, refrigerant_ls=["water"])
    )

    assert seen == [True]


def test_a_vc_mvr_target_also_starts_with_its_mvr_stage_off(monkeypatch):
    # The paying basic_pinch design runs the vapour compression stage at the
    # Carnot seed's levels and leaves the MVR stage almost idle; from the
    # one warm start, half the vapour to MVR, the heat pump guide's 50
    # evaluation call found no paying design (review finding 1). A second
    # start sends it none.
    seen = {}
    init_res = SimpleNamespace(
        T_cond=np.array([120.0]),
        Q_cond=np.array([100.0]),
        T_evap=np.array([50.0]),
        Q_evap=np.array([80.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )
    monkeypatch.setattr(hp_vc_mvr, "initialise_hpr_seed", lambda *_a: init_res)
    monkeypatch.setattr(hp_vc_mvr, "preflight_coolprop_fluid_names", lambda *_a: None)
    monkeypatch.setattr(
        hp_vc_mvr, "preflight_coolprop_hpr_targeting", lambda **_k: None
    )
    monkeypatch.setattr(
        hp_vc_mvr, "solve_hpr_placement", lambda **kwargs: seen.update(kwargs)
    )
    args = _base_args(n_cond=1, n_evap=1, n_mvr=1, refrigerant_ls=["water"])

    hp_vc_mvr.optimise_vapour_compression_mvr_heat_pump_placement(args)

    layout = hp_vc_mvr._vc_mvr_layout(args)
    starts = np.atleast_2d(seen["x0_ls"])
    assert [layout.unpack(start)["x_misc"][0] for start in starts] == [0.5, 0.0]


def test_vc_mvr_solve_takes_no_mvr_fluid_as_the_mvr_stages_run_on_water():
    assert (
        "mvr_fluid"
        not in inspect.signature(VapourCompressionMvrCascade.solve).parameters
    )


@pytest.mark.parametrize(
    ("mvr_fluid_ls", "expected"),
    [(["AMMONIA"], ["AMMONIA", "AMMONIA"]), ([], ["R134A", "R134A"])],
)
def test_vc_mvr_vc_stages_take_mvr_fluids_else_the_refrigerant_list(
    monkeypatch, mvr_fluid_ls, expected
):
    args = _base_args(
        n_cond=2,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        mvr_fluid_ls=mvr_fluid_ls,
    )
    init_res = SimpleNamespace(
        T_cond=np.array([120.0]),
        Q_cond=np.array([100.0]),
        T_evap=np.array([50.0]),
        Q_amb_hot=1.0,
        Q_amb_cold=2.0,
    )
    monkeypatch.setattr(
        hp_vc_mvr, "preflight_coolprop_hpr_targeting", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        hp_vc_mvr,
        "optimise_cascade_carnot_heat_pump_placement",
        lambda _args: init_res,
    )
    monkeypatch.setattr(hp_vc_mvr, "solve_hpr_placement", lambda **_kwargs: None)

    hp_vc_mvr.optimise_vapour_compression_mvr_heat_pump_placement(args)

    assert args.refrigerant_ls == expected


def test_vc_mvr_setup_and_small_helpers_cover_edge_cases():
    args = _base_args(n_cond=2, n_evap=1, n_mvr=2)

    x0, bnds = hp_vc_mvr._get_vc_mvr_opt_setup(init_res=None, args=args)

    assert x0 is None
    assert len(bnds) == hp_vc_mvr._vc_mvr_layout(args).size
    np.testing.assert_allclose(hp_vc_mvr._fit_stage_array([], 3), np.zeros(3))
    np.testing.assert_allclose(
        hp_vc_mvr._fit_stage_array([2.0], 3),
        np.array([2.0, 2.0, 2.0]),
    )
    assert hp_vc_mvr._normalise_fluid_list(" AMMONIA ") == ["AMMONIA"]
    assert hp_vc_mvr._normalise_fluid_list(["", "R134A", "  "]) == ["R134A"]
    assert hp_vc_mvr._normalise_fluid_list(["", "  "]) == []


def test_compute_vc_mvr_system_obj_rejects_refrigeration_without_parsing():
    args = _base_args(is_heat_pumping=False, n_mvr=1)

    out = hp_vc_mvr._compute_vc_mvr_system_obj(np.array([]), args)

    assert out.success is False
    assert "heat-pump-only" in out.failure_reason


def test_compute_vc_mvr_system_obj_validates_dict_state_and_returns_finite_failure(
    monkeypatch,
):
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    x = np.array([0.2] * hp_vc_mvr._vc_mvr_layout(args).size)
    parsed_state = hp_vc_mvr._parse_vc_mvr_state_variables(x, args)

    class _UnsolvedCascade:
        solved = False
        work = 12.0
        penalty = [3.0]

        def solve(self, **kwargs):
            return self.work

    monkeypatch.setattr(
        hp_vc_mvr,
        "_parse_vc_mvr_state_variables",
        lambda _x, _args: parsed_state.model_dump(mode="python"),
    )
    monkeypatch.setattr(hp_vc_mvr, "VapourCompressionMvrCascade", _UnsolvedCascade)

    out = hp_vc_mvr._compute_vc_mvr_system_obj(x, args)

    assert out.success is False
    assert out.w_hpr == pytest.approx(12.0)
    assert out.utility_tot == pytest.approx(15.0)
    assert "infeasible" in out.failure_reason


def test_vc_mvr_solved_state_and_unpack_validation_guards():
    args = _base_args(n_cond=1, n_evap=1, n_mvr=1)
    x = np.array([0.2] * hp_vc_mvr._vc_mvr_layout(args).size)
    state = hp_vc_mvr._parse_vc_mvr_state_variables(x, args)

    hp_bad_stage_counts = SimpleNamespace(
        mvr_cycles=[],
        vc_cycles=[SimpleNamespace(dT_subcool=1.0)],
        T_cond_mvr=np.array([100.0]),
        T_evap_mvr=np.array([90.0]),
    )
    with pytest.raises(ValueError, match="stage counts"):
        hp_vc_mvr._build_solved_vc_mvr_state(state, hp_bad_stage_counts, args)

    with pytest.raises(ValueError, match="temperature arrays"):
        hp_vc_mvr._unpack_vc_mvr_state(state.model_copy(update={"T_cond": None}), args)
    with pytest.raises(ValueError, match="condenser temperatures"):
        hp_vc_mvr._unpack_vc_mvr_state(
            state.model_copy(update={"T_cond": np.array([1.0])}),
            args,
        )
    with pytest.raises(ValueError, match="evaporator temperatures"):
        hp_vc_mvr._unpack_vc_mvr_state(
            state.model_copy(update={"T_evap": np.array([1.0])}),
            args,
        )
    with pytest.raises(ValueError, match="heat split fractions"):
        hp_vc_mvr._unpack_vc_mvr_state(
            state.model_copy(update={"x_heat_split": None}),
            args,
        )
    with pytest.raises(ValueError, match="subcooling"):
        hp_vc_mvr._unpack_vc_mvr_state(
            state.model_copy(update={"dT_subcool": np.array([1.0])}),
            args,
        )


def test_vc_mvr_x0_bounds_parse_round_trip():
    args = _base_args(
        n_cond=2,
        n_evap=2,
        n_mvr=2,
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    init_res = SimpleNamespace(
        # Below R134a's subcritical ceiling (Tcrit 101.06 C less 2 K), so the
        # seed survives the condensing-temperature cap unchanged.
        T_cond=np.array([95.0, 85.0]),
        Q_cond=np.array([120.0, 80.0]),
        T_evap=np.array([70.0, 50.0]),
        Q_evap=np.array([90.0, 60.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=20.0,
    )

    x0, bnds = hp_vc_mvr._get_vc_mvr_opt_setup(init_res=init_res, args=args)
    state = hp_vc_mvr._parse_vc_mvr_state_variables(x0, args)

    assert x0.shape == (16,)
    assert len(bnds) == x0.shape[0]
    unpacked = hp_vc_mvr._unpack_vc_mvr_state(state, args)
    np.testing.assert_allclose(unpacked["T_cond_vc"], init_res.T_cond)
    np.testing.assert_allclose(
        unpacked["T_evap_vc"], init_res.T_evap - args.dt_phase_change
    )
    np.testing.assert_allclose(
        decode_available_fractions(state.x_heat_split, state.Q_heat_available),
        np.minimum(init_res.Q_cond, state.Q_heat_available),
    )
    assert state.Q_heat_available.shape == init_res.Q_cond.shape
    np.testing.assert_allclose(state.T_cond[:2], unpacked["T_cond_mvr"])
    np.testing.assert_allclose(state.T_cond[2:], init_res.T_cond)
    np.testing.assert_allclose(state.T_evap[:2], unpacked["T_evap_mvr"])
    np.testing.assert_allclose(state.T_evap[2:], init_res.T_evap - args.dt_phase_change)
    assert state.dT_subcool.shape == (4,)
    np.testing.assert_allclose(state.dT_subcool[:2], unpacked["dT_subcool_mvr"])
    np.testing.assert_allclose(state.dT_subcool[2:], unpacked["dT_subcool_vc"])
    assert unpacked["T_evap_mvr"].shape == (2,)
    assert unpacked["T_cond_mvr"].shape == (2,)
    assert unpacked["mvr_source_split"] == pytest.approx(0.5)
    assert unpacked["mvr_process_split"].shape == (1,)
    np.testing.assert_allclose(
        unpacked["T_evap_mvr"][0],
        unpacked["T_cond_vc"][0] - args.dt_cascade_hx,
    )
    np.testing.assert_allclose(unpacked["T_evap_mvr"][1], unpacked["T_cond_mvr"][0])
    assert np.all(unpacked["dT_lift_mvr"] <= 20.0)


def test_vc_mvr_heat_duties_use_split_fractions():
    args = _base_args(n_cond=3, n_evap=3, n_mvr=1)
    x = np.ones(hp_vc_mvr._vc_mvr_layout(args).size) * 0.5
    state = hp_vc_mvr._parse_vc_mvr_state_variables(x, args)

    Q_heat_request = decode_available_fractions(
        state.x_heat_split, state.Q_heat_available
    )

    assert Q_heat_request.sum() < args.Q_heat_max + state.Q_amb_cold
    np.testing.assert_allclose(
        state.x_heat_split,
        np.array([0.5, 0.5, 0.5]),
    )


def test_vc_mvr_rejects_zero_mvr_count():
    args = _base_args(n_mvr=0)

    with pytest.raises(ValueError, match="at least one MVR"):
        hp_vc_mvr._vc_mvr_layout(args)


def test_compute_vc_mvr_system_obj_solved(monkeypatch):
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    x = np.array([0.2] * hp_vc_mvr._vc_mvr_layout(args).size)

    class _FakeCascadeSolved:
        solved = True
        work = 40.0
        work_arr = np.array([25.0, 15.0])
        Q_heat = 200.0
        Q_heat_arr = np.array([80.0, 120.0])
        Q_cool_arr = np.array([90.0, 0.0])
        penalty = [0.0]
        T_cond_mvr = np.array([100.0])
        T_evap_mvr = np.array([90.0])
        mvr_cycles = [
            SimpleNamespace(
                dT_subcool=1.0,
                Ps=[1.0e5, 1.5e5],
                Hs=[2.675e6, 2.75e6],  # saturated steam at 1 bar, compressed
                source_m_dot=0.05,
                work=15.0,
                eta_motor=1.0,
                process_heat=120.0,
            )
        ]
        vc_cycles = [
            SimpleNamespace(
                dT_subcool=2.0,
                refrigerant="R134A",
                T_evap_sat_vap=20.0,
                T_cond_sat_liq=90.0,
                Ps=[5.0e5, 30.0e5],
                work=25.0,
                suction_volume_flow=40.0,
                shaft_power=25.0,
                Q_heat=80.0,
                Q_cool=90.0,
            )
        ]

        def solve(self, **kwargs):
            self.kwargs = kwargs

        def build_stream_collection(self, **kwargs):
            return _sc(_stream("HP", 100.0, 90.0, 10.0, is_process_stream=False))

    monkeypatch.setattr(hp_vc_mvr, "VapourCompressionMvrCascade", _FakeCascadeSolved)
    seq = iter([_pt_with_hnet(5.0, 1.0), _pt_with_hnet(6.0, 2.0)])
    monkeypatch.setattr(
        target_cascade,
        "get_process_heat_cascade",
        lambda **kwargs: next(seq),
    )

    out = hp_vc_mvr._compute_vc_mvr_system_obj(x, args)

    assert out.success is True
    assert out.w_net == pytest.approx(40.0)
    np.testing.assert_allclose(out.w_hpr, np.array([15.0, 25.0]))
    np.testing.assert_allclose(out.T_evap[:1], np.array([90.0]))
    np.testing.assert_allclose(out.T_cond[:1], np.array([100.0]))
    assert out.cop_h == pytest.approx(5.0)
    np.testing.assert_allclose(out.Q_heat, np.array([120.0, 80.0]))


def test_compute_vc_mvr_system_obj_real_cascade_smoke():
    pytest.importorskip("CoolProp")
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
        initialise_simulated_cycle=False,
    )
    x = np.array([0.6, 0.1, 0.1, 0.1, 0.5, 0.0, 0.5, 0.5])

    out = hp_vc_mvr._compute_vc_mvr_system_obj(x, args, debug=True)

    assert out.success is True
    assert isinstance(out.model, VapourCompressionMvrCascade)
    assert out.w_net > 0.0
    assert out.Q_heat.sum() > 0.0
    assert out.Q_cool.sum() > 0.0
    assert out.hpr_streams is not None
    assert out.hpr_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        out.Q_heat.sum() + out.Q_cool.sum()
    )


def test_compute_vc_mvr_system_obj_debug_reraises(monkeypatch):
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    x = np.array([0.2] * hp_vc_mvr._vc_mvr_layout(args).size)

    class _BrokenCascade:
        def solve(self, **kwargs):
            raise RuntimeError("cascade exploded")

    monkeypatch.setattr(hp_vc_mvr, "VapourCompressionMvrCascade", _BrokenCascade)

    with pytest.raises(RuntimeError, match="cascade exploded"):
        hp_vc_mvr._compute_vc_mvr_system_obj(x, args)
    with pytest.raises(RuntimeError, match="cascade exploded"):
        hp_vc_mvr._compute_vc_mvr_system_obj(x, args, debug=True)


def test_vc_mvr_refrigeration_rejected_clearly():
    args = _base_args(
        is_heat_pumping=False,
        n_mvr=1,
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )

    with pytest.raises(ValueError, match="heat-pump-only"):
        hp_vc_mvr.optimise_vapour_compression_mvr_heat_pump_placement(args)


def test_vc_mvr_config_schema_and_dispatch(monkeypatch):
    config = Configuration(
        {
            "HPR_MVR_COUNT": 2,
            "HPR_MVR_FLUIDS": ["ammonia", "R134A"],
            "HPR_MVR_ETA_COMP": 0.65,
        }
    )
    config.update_values(HPR_TYPE=HeatPumpAndRefrigerationCycle.VapourCompMVR.value)
    args = construct_HPRTargetInputs(
        Q_hpr_target=10.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -5.0, -10.0]),
        H_cold=np.array([10.0, 5.0, 0.0]),
        config=config,
    )

    assert args.n_mvr == 2
    assert args.mvr_fluid_ls == ["AMMONIA", "R134A"]
    assert args.eta_mvr_comp == pytest.approx(0.65)

    _patch_output_model_validate(monkeypatch)
    monkeypatch.setattr(
        hp,
        "construct_HPRTargetInputs",
        lambda **kwargs: SimpleNamespace(
            hpr_type=HeatPumpAndRefrigerationCycle.VapourCompMVR.value
        ),
    )
    _patch_placement(
        monkeypatch,
        lambda args: HPRBackendResult(
            obj=0.1,
            utility_tot=1.0,
            w_net=0.5,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            artifacts=HPRThermoArtifacts(hpr_streams=_sc()),
        ),
    )

    out = hp._get_hpr_targets(
        Q_hpr_target=10.0,
        T_vals=np.array([120.0, 80.0]),
        H_hot=np.array([0.0, -10.0]),
        H_cold=np.array([10.0, 0.0]),
        config=config,
        is_heat_pumping=True,
    )

    assert out["success"] is True


def test_mvr_evaporates_below_the_vc_cascade_outlet_when_it_is_subcooled():
    # The MVR source takes the VC condenser heat from discharge down to
    # state 4. Saturated there, it evaporates dt_cascade_hx below saturation;
    # when the internal heat reaches into the subcooled liquid, state 4 is
    # colder and the MVR must evaporate dt_cascade_hx below it instead.
    def derive(T4_C):
        vc = SimpleNamespace(
            T_cond_sat_liq=80.0, Ts=(0.0, 0.0, 0.0, 0.0, T4_C + 273.15)
        )
        T_evap, T_cond = VapourCompressionMvrCascade._derive_mvr_temperatures(
            vc_cycle=vc, dT_lift_mvr=np.array([10.0, 5.0]), dt_cascade_hx=2.0
        )
        return T_evap, T_cond

    T_evap, T_cond = derive(80.0)
    np.testing.assert_allclose(T_evap, [78.0, 88.0])
    np.testing.assert_allclose(T_cond, [88.0, 93.0])

    T_evap, T_cond = derive(72.0)
    np.testing.assert_allclose(T_evap, [70.0, 80.0])
    np.testing.assert_allclose(T_cond, [80.0, 85.0])


def test_vc_mvr_cascade_duty_is_a_fraction_of_availability_without_penalty():
    pytest.importorskip("CoolProp")
    cascade = VapourCompressionMvrCascade()

    cascade.solve(
        T_evap_vc=np.array([20.0]),
        T_cond_vc=np.array([90.0]),
        dT_lift_mvr=np.array([15.0]),
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=300.0,
                x_split=np.array([0.75]),
                Q_available=np.array([400.0]),
            )
        ),
        mvr_source_split=0.25,
        eta_comp=0.75,
        eta_mvr_comp=0.75,
        refrigerant=["R134A"],
        dt_cascade_hx=5.0,
    )

    # 75% of the 400 kW the process can absorb: a valid design, no penalty.
    assert cascade.solved is True
    np.testing.assert_allclose(cascade.internal_heat + cascade.direct_vc_heat, [300.0])
    assert sum(cascade.penalty) == pytest.approx(0.0)


def test_vc_mvr_stages_take_their_fluids_by_temperature():
    # Review 2026-12-16 finding 18: given by position, the second stage ran
    # ammonia above its critical point (132 C), as a cascade's stages do not.
    args = _base_args(
        n_cond=2,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["water", "ammonia"],
        do_refrigerant_sort=True,
        T_cold=np.array([180.0, 130.0, 30.0]),
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    layout = hp_vc_mvr._vc_mvr_layout(args)
    x = np.full(layout.size, 0.5)
    x[layout.cond_slice] = 0.0

    state = hp_vc_mvr._parse_vc_mvr_state_variables(x, args)

    assert hp_vc_mvr._unpack_vc_mvr_state(state, args)["T_cond_vc"] == (
        pytest.approx([180.0, 180.0])
    )
    assert state.refrigerants == ("water", "water")


def test_vc_mvr_stages_run_the_fluids_their_temperatures_chose(monkeypatch):
    args = _base_args(
        n_cond=2,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["water", "ammonia"],
        do_refrigerant_sort=True,
        T_cold=np.array([180.0, 130.0, 30.0]),
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    layout = hp_vc_mvr._vc_mvr_layout(args)
    x = np.full(layout.size, 0.5)
    x[layout.cond_slice] = 0.0
    run = []

    class Recorded(VapourCompressionMvrCascade):
        def solve(self, **kwargs):
            run.append(list(kwargs["refrigerant"]))
            return super().solve(**kwargs)

    monkeypatch.setattr(hp_vc_mvr, "VapourCompressionMvrCascade", Recorded)

    hp_vc_mvr._compute_vc_mvr_system_obj(x, args)

    assert run == [["water", "water"]]


def test_vc_mvr_parse_starts_the_mvr_at_a_water_stages_condensing_level():
    # One fluid with the MVR steam: the link has no approach (user 2026-12-18).
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["water"],
        dt_cascade_hx=5.0,
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    x = np.full(hp_vc_mvr._vc_mvr_layout(args).size, 0.5)

    unpacked = hp_vc_mvr._unpack_vc_mvr_state(
        hp_vc_mvr._parse_vc_mvr_state_variables(x, args), args
    )

    assert unpacked["T_evap_mvr"] == pytest.approx(unpacked["T_cond_vc"][:1])


def test_vc_mvr_warm_start_holds_stages_to_the_fluids_their_levels_take():
    # Review finding 18: held to the positional ammonia, the second stage of
    # a 175 C Carnot seed was capped below ammonia's critical point.
    args = _base_args(
        n_cond=2,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["water", "ammonia"],
        do_refrigerant_sort=True,
        T_cold=np.array([180.0, 130.0, 30.0]),
        H_cold=np.array([200.0, 100.0, 0.0]),
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    init_res = SimpleNamespace(
        T_cond=np.array([175.0, 170.0]),
        Q_cond=np.array([60.0, 40.0]),
        T_evap=np.array([120.0]),
        Q_evap=np.array([80.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )

    x0, _ = hp_vc_mvr._get_vc_mvr_opt_setup(init_res=init_res, args=args)

    state = hp_vc_mvr._parse_vc_mvr_state_variables(x0, args)
    assert hp_vc_mvr._unpack_vc_mvr_state(state, args)["T_cond_vc"] == (
        pytest.approx([175.0, 170.0])
    )


def test_vc_mvr_stages_choose_only_among_the_named_mvr_fluids():
    # HPR_MVR_FLUIDS names the vapour compression stages' fluids: a stage
    # choosing by temperature takes none of the case's other refrigerants.
    args = _base_args(
        refrigerant_ls=["water", "ammonia"],
        refrigerant_candidates=["water", "ammonia"],
        mvr_fluid_ls=["R245fa", "R1234ze(E)"],
    )

    hp_vc_mvr.use_mvr_cascade_fluids(args)

    assert args.refrigerant_candidates == ["R245fa", "R1234ze(E)"]


def test_vc_mvr_parse_floors_evaporation_at_the_refrigerant_minimum():
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["water"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    args.T_hot = np.array([30.0, 10.0, -20.0])
    x = np.zeros(hp_vc_mvr._vc_mvr_layout(args).size)

    # x_evap = 0 decodes to the coldest source temperature, -20 degC.
    state = hp_vc_mvr._parse_vc_mvr_state_variables(x, args)

    assert state.T_evap[-1] == pytest.approx(0.01, abs=1e-5)


def test_warm_start_evaporator_stream_covers_carnot_evaporator_stream():
    # A Carnot evaporator at T_evap = -0.09 C spans [-0.10, -0.09] C; the
    # VC stage's vapour evaporator must start at the same lower edge.
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        dt_phase_change=0.01,
        T_hot=np.array([30.0, 10.0, -20.0]),
        refrigerant_ls=["ammonia"],
    )
    init_res = SimpleNamespace(
        T_cond=np.array([40.0]),
        Q_cond=np.array([100.0]),
        T_evap=np.array([-0.09]),
        Q_evap=np.array([80.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )

    x0, _ = hp_vc_mvr._get_vc_mvr_opt_setup(init_res=init_res, args=args)
    state = hp_vc_mvr._parse_vc_mvr_state_variables(x0, args)
    unpacked = hp_vc_mvr._unpack_vc_mvr_state(state, args)
    carnot = get_carnot_hpr_cycle_streams(
        init_res.T_cond, init_res.Q_cond, init_res.T_evap, init_res.Q_evap, args
    )
    carnot_bottom = min(float(s.supply_temperature) for s in carnot.get_cold_streams())

    assert carnot_bottom == pytest.approx(-0.10, abs=1e-9)
    assert unpacked["T_evap_vc"][-1] == pytest.approx(carnot_bottom, abs=1e-9)


def test_a_vc_mvr_machine_off_is_its_design_with_no_heat():
    # A shared design prices a period without its machine at the machine
    # off. At its lower bounds a VC+MVR cycle is infeasible, not off, and
    # the crude preheat train's shared VC+MVR target raised for want of a
    # price (notebook 10); off is the design with no process heat.
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
        initialise_simulated_cycle=False,
    )
    x = np.array([0.6, 0.1, 0.1, 0.1, 0.5, 0.0, 0.5, 0.5])

    def search(point):
        return evaluate_hpr_candidate(
            objective=hp_vc_mvr._compute_vc_mvr_system_obj,
            point=point,
            args=args,
            artifact_mode=HPREvaluationMode.SEARCH,
        )

    off = search(hp_vc_mvr._vc_mvr_idle_point(x, args))

    assert not search(np.zeros_like(x)).success
    assert off.success
    assert off.w_net == 0.0


@pytest.mark.parametrize("split", [0.0, 0.3, 0.7])
def test_serial_mvr_subcools_only_the_net_condensate(split):
    # Review finding 75 (G-HPC-10): with 10 K subcooling a two-stage serial
    # MVR credited 0.94 kW (split 0) more process heat than the water
    # balance allows: each stage subcooled its split of the stage inflow,
    # not the condensate left after its injection water is drawn.
    import CoolProp.CoolProp as CP

    from OpenPinch.analysis.heat_pumps.cycles.vapour_compression_mvr_cascade import (
        VapourCompressionMvrCascade,
    )

    sub = 10.0
    cascade = VapourCompressionMvrCascade()
    cascade.solve(
        T_evap_vc=np.array([40.0]),
        T_cond_vc=np.array([90.0]),
        dT_lift_mvr=np.array([15.0, 15.0]),
        Q_heat_vc=np.array([1000.0]),
        mvr_source_split=1.0,
        mvr_process_split=np.array([split]),
        dT_subcool_mvr=sub,
        eta_comp=0.7,
        eta_mvr_comp=0.7,
        eta_motor=1.0,
        eta_vc_motor=1.0,
        refrigerant=["Ammonia"],
        dt_cascade_hx=5.0,
        dtcont=0.0,
        dT_ihx_gas_side_vc=0.0,
    )
    first, second = cascade.mvr_cycles

    def saturated(T, quality):
        return CP.PropsSI("H", "T", T + 273.15, "Q", quality, "Water")

    def pressure(T):
        return CP.PropsSI("P", "T", T + 273.15, "Q", 1, "Water")

    # Independent water balance: vapour at T0 is compressed to T1 and T2,
    # with liquid injected to saturation after each compressor.
    T0, T1, T2 = first.T_evap, first.T_cond, second.T_cond
    hv0, hl0 = saturated(T0, 1), saturated(T0, 0)
    hv1, hl1 = saturated(T1, 1), saturated(T1, 0)
    hv2, hl2 = saturated(T2, 1), saturated(T2, 0)
    s0 = CP.PropsSI("S", "T", T0 + 273.15, "Q", 1, "Water")
    s1 = CP.PropsSI("S", "T", T1 + 273.15, "Q", 1, "Water")
    m = 1000.0 / (hv0 - hl0)
    h1 = hv0 + (CP.PropsSI("H", "P", pressure(T1), "S", s0, "Water") - hv0) / 0.7
    r1 = (h1 - hv1) / (hv1 - hl1)
    to_next = m * (1 + r1) * (1 - split)
    h2 = hv1 + (CP.PropsSI("H", "P", pressure(T2), "S", s1, "Water") - hv1) / 0.7
    r2 = (h2 - hv2) / (hv2 - hl2)
    net1 = m * (1 + r1) * split - m * r1
    net2 = to_next * (1 + r2) - to_next * r2
    hsub1 = CP.PropsSI("H", "T", T1 + 273.15 - sub, "P", pressure(T1), "Water")
    hsub2 = CP.PropsSI("H", "T", T2 + 273.15 - sub, "P", pressure(T2), "Water")
    saturated_feed = (
        m * (1 + r1) * split * (hv1 - hl1)
        + net1 * (hl1 - hsub1)
        + to_next * (1 + r2) * (hv2 - hl2)
        + net2 * (hl2 - hsub2)
    )
    # The condensate returns as the feed (G-HPC-6): what source heat and
    # shaft work leave undelivered raises the feed's enthalpy per kg, and
    # every duty scales with the larger feed that the same source heat makes.
    shaft = m * (h1 - hv0) + to_next * (h2 - hv1)
    rise = (1000.0 + shaft - saturated_feed) / m
    expected = saturated_feed * (hv0 - hl0) / (hv0 - hl0 - rise)

    # At split 0 stage 1 condenses nothing, so its injection water comes from
    # stage 2's condensate; the hand balance takes it at stage 1's saturation,
    # 0.004 kW (4e-6) apart. The fixed error was 0.94 kW (9e-4).
    tolerance = 1e-5 if split == 0.0 else 1e-6
    assert float(np.sum(cascade._mvr_stage_heat)) == pytest.approx(
        expected, rel=tolerance
    )
