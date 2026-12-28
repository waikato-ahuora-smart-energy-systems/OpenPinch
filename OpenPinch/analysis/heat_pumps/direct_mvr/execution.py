"""Direct process-gas MVR component solver."""

from __future__ import annotations

import numpy as np
from CoolProp.CoolProp import PropsSI

from ....domain.configuration import tol
from ....domain.stream import Stream
from ....domain.stream_collection import StreamCollection
from ....domain.stream_linearisation import (
    build_segmented_stream_from_profile,
    get_piecewise_data_points,
)
from ....domain.value import Value
from .models import (
    PHASE_LIQUID_STAGE_INLET,
    PHASE_TARGET_BELOW_SATURATION,
)
from .models import (
    DirectGasMVRFallbackDiagnostic as _DirectGasMVRFallbackDiagnostic,
)
from .models import (
    DirectGasMVROutputUnits as _DirectGasMVROutputUnits,
)
from .models import (
    DirectGasMVRPhaseError as _DirectGasMVRPhaseError,
)
from .models import (
    DirectGasMVRSettings as _DirectGasMVRSettings,
)
from .models import (
    DirectGasMVRStageError as _DirectGasMVRStageError,
)
from .models import (
    DirectGasMVRStageResult as _DirectGasMVRStageResult,
)
from .models import (
    DirectGasMVRStreamSolveResult as _DirectGasMVRStreamSolveResult,
)
from .thermodynamics import (
    actual_outlet_at_pressure as _actual_outlet_at_pressure,
)
from .thermodynamics import (
    build_cooling_temperature_enthalpy_curve as _build_cooling_th_curve,
)
from .thermodynamics import (
    critical_limit_temperature_c as _critical_limit_temperature_c,
)
from .thermodynamics import (
    find_pressure_for_actual_discharge as _find_pressure_for_actual_discharge,
)
from .thermodynamics import saturation_temperature_c as _saturation_temperature_c
from .thermodynamics import source_enthalpies as _source_enthalpies
from .thermodynamics import source_target_is_condensed as _source_target_is_condensed
from .thermodynamics import (
    state_property_at_temperature_pressure as _state_property_at_temperature_pressure,
)
from .thermodynamics import vapour_supply_pressure_kpa as _vapour_supply_pressure_kpa
from .units import convert_value as _convert_value
from .units import profile_to_output_units as _profile_to_output_units
from .units import source_output_units as _source_output_units
from .units import stage_mass_flow as _stage_mass_flow
from .units import stage_pressure_to_pascal as _stage_pressure_to_pa
from .units import to_degrees_celsius as _to_deg_c
from .units import to_kelvin as _to_kelvin
from .units import to_kilopascal as _to_kpa
from .units import to_kilowatt as _to_kw
from .units import to_kj_per_kg as _to_kj_per_kg
from .units import to_pascal as _to_pascal
from .units import to_watt as _to_watt
from .units import value_at_index as _value

__all__ = [
    "coerce_positive_mvr_stage_count",
    "solve_direct_gas_mvr_stream",
]

DEFAULT_MVR_STAGE_T_SAT_LIFT = 20.0
MAX_DIRECT_MVR_STAGE_T_LIFT = 200.0
MAX_DIRECT_MVR_STAGE_PRESSURE_RATIO = 20.0
DEFAULT_MVR_COMP_EFFICIENCY = 0.7
DEFAULT_MOTOR_EFFICIENCY = 0.95
DEFAULT_DIRECT_MVR_STAGES = 1
DEFAULT_TEMPERATURE_UNIT = "degC"
DEFAULT_PRESSURE_UNIT = "kPa"
DEFAULT_ENTHALPY_UNIT = "kJ/kg"
DEFAULT_HEAT_FLOW_UNIT = "kW"


def solve_direct_gas_mvr_stream(
    stream: Stream,
    *,
    settings: _DirectGasMVRSettings,
    idx: int = 0,
) -> _DirectGasMVRStreamSolveResult:
    """Solve direct gas MVR replacement streams for one source stream and period."""
    _validate_efficiencies(settings.eta_mvr_comp, settings.eta_motor)
    compression_target = _resolve_compression_target(settings)
    n_mvr = coerce_positive_mvr_stage_count(settings.n_stages)
    fluid = str(stream.fluid_name)
    t_supply = _value(stream.supply_temperature, idx, unit="degC")
    t_target = _value(stream.target_temperature, idx, unit="degC")
    p_supply = _value(stream.supply_pressure, idx, unit="kPa")
    heat_flow = _value(stream.heat_flow, idx, unit="kW")
    if any(
        value is not None and not np.isfinite(value)
        for value in (t_supply, t_target, p_supply, heat_flow)
    ):
        raise ValueError("MVR source state and duty must be finite.")
    if heat_flow is None or heat_flow <= tol:
        raise ValueError(f"MVR source stream {stream.name!r} requires positive duty.")
    if p_supply is None:
        raise ValueError(f"MVR source stream {stream.name!r} requires p_supply.")
    if t_supply is None or t_target is None or t_supply <= t_target:
        raise ValueError(
            f"MVR source stream {stream.name!r} must cool from supply to target."
        )

    if _is_vapour(stream):
        p_supply = _vapour_supply_pressure_kpa(fluid, t_supply, t_target, p_supply)

    try:
        h_supply, h_target = _source_enthalpies(
            stream,
            fluid,
            p_supply,
            t_supply,
            t_target,
            idx,
        )
        if not np.isfinite([h_supply, h_target]).all():
            raise ValueError("Non-finite source enthalpy")
    except ValueError as exc:
        raise _DirectGasMVRStageError(
            reason_code="coolprop.source_state_unavailable",
            source_stream=stream.name,
            period_index=idx,
            stage_index=1,
            fluid=fluid,
        ) from exc
    delta_h = h_supply - h_target
    if delta_h <= tol:
        raise ValueError(
            f"MVR source stream {stream.name!r} has no positive enthalpy drop."
        )

    m_dot = _to_watt(heat_flow) / delta_h
    if m_dot <= tol:
        raise ValueError(
            f"MVR source stream {stream.name!r} has non-positive mass flow."
        )

    replacement_streams = StreamCollection()
    stage_results: list[_DirectGasMVRStageResult] = []
    p_in = _to_pascal(p_supply)
    t_in = t_supply
    # A source that condenses has latent heat in its duty and mass flow; a vapour
    # target does not, so condensing it would add heat the source never declared.
    source_condenses = _source_target_is_condensed(fluid, p_in, h_target)
    output_units = _source_output_units(stream)

    eta_comp = settings.eta_mvr_comp
    eta_motor = settings.eta_motor
    liquid_injection = settings.liquid_injection
    for stage_idx in range(n_mvr):
        phase_check = {
            "fluid": fluid,
            "source_stream": stream.name,
            "period_index": idx,
            "stage_index": stage_idx + 1,
            "t_target": t_target,
        }
        try:
            _reject_stage_below_saturation(
                reason_code=PHASE_LIQUID_STAGE_INLET,
                pressure=p_in,
                **{**phase_check, "t_target": t_in},
            )
            stage = _solve_compression_stage(
                fluid=fluid,
                source_stream=stream.name,
                period_index=idx,
                stage_index=stage_idx + 1,
                m_dot=m_dot,
                p_in=p_in,
                t_in=t_in,
                t_target=t_target,
                compression_target=compression_target,
                eta_comp=eta_comp,
                eta_motor=eta_motor,
                liquid_injection=liquid_injection,
                dt_diff_max=settings.dt_diff_max,
                output_units=output_units,
                # A vapour's lift raises its condensing temperature; a gas has
                # none, so its lift raises its discharge (review finding 35).
                saturation_lift=_is_vapour(stream),
            )
            if not source_condenses:
                _reject_stage_below_saturation(
                    reason_code=PHASE_TARGET_BELOW_SATURATION,
                    pressure=_stage_pressure_to_pa(stage.p_out, stage.pressure_unit),
                    **phase_check,
                )
        except _DirectGasMVRStageError:
            raise
        except ValueError as exc:
            raise _DirectGasMVRStageError(
                reason_code="coolprop.required_state_unavailable",
                source_stream=stream.name,
                period_index=idx,
                stage_index=stage_idx + 1,
                fluid=fluid,
            ) from exc
        replacement_streams.add(_stage_to_stream(stream, stage, idx=idx))
        stage_results.append(stage)
        p_in = _stage_pressure_to_pa(stage.p_out, stage.pressure_unit)
        t_in = t_target
        m_dot = stage.hot_mass_flow

    return _DirectGasMVRStreamSolveResult(
        replacement_streams=replacement_streams,
        stage_results=stage_results,
    )


def _resolve_compression_target(
    settings: _DirectGasMVRSettings,
) -> tuple[str, float]:
    has_stage_t_lift = settings.mvr_stage_t_lift is not None
    has_pressure_ratio = settings.mvr_stage_pressure_ratio is not None
    if has_stage_t_lift and has_pressure_ratio:
        raise ValueError(
            "Specify either mvr_stage_t_lift or mvr_stage_pressure_ratio, not both."
        )
    if has_pressure_ratio:
        pressure_ratio = float(settings.mvr_stage_pressure_ratio)
        if not np.isfinite(pressure_ratio) or pressure_ratio <= 1.0:
            raise ValueError("mvr_stage_pressure_ratio must be greater than 1.0.")
        if pressure_ratio > MAX_DIRECT_MVR_STAGE_PRESSURE_RATIO:
            raise ValueError(
                "mvr_stage_pressure_ratio must not exceed "
                f"{MAX_DIRECT_MVR_STAGE_PRESSURE_RATIO:.0f}."
            )
        return "pressure_ratio", pressure_ratio

    stage_t_lift = (
        DEFAULT_MVR_STAGE_T_SAT_LIFT
        if settings.mvr_stage_t_lift is None
        else float(settings.mvr_stage_t_lift)
    )
    if not np.isfinite(stage_t_lift) or stage_t_lift <= 0.0:
        raise ValueError("mvr_stage_t_lift must be positive.")
    if stage_t_lift > MAX_DIRECT_MVR_STAGE_T_LIFT:
        raise ValueError(
            f"mvr_stage_t_lift must not exceed {MAX_DIRECT_MVR_STAGE_T_LIFT:.0f} degC."
        )
    return "stage_t_lift", stage_t_lift


def coerce_positive_mvr_stage_count(value, *, context: str = "Direct gas MVR") -> int:
    """Return a validated integer direct-MVR stage count."""
    message = f"{context} requires n_stages to be a positive integer."
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(message)
    stage_count = int(numeric_value)
    if stage_count < 1:
        raise ValueError(message)
    return stage_count


def _validate_efficiencies(eta_comp: float, eta_motor: float) -> None:
    if (
        not np.isfinite(eta_comp)
        or not np.isfinite(eta_motor)
        or not (0.0 < eta_comp <= 1.0)
        or not (0.0 < eta_motor <= 1.0)
    ):
        raise ValueError("eta_mvr_comp and eta_motor must be in the interval (0, 1].")


def _reject_stage_below_saturation(
    *,
    reason_code: str,
    fluid: str,
    source_stream: str,
    period_index: int,
    stage_index: int,
    t_target: float,
    pressure: float,
) -> None:
    t_saturation = _saturation_temperature_c(fluid, pressure)
    above_critical_pressure = t_saturation is None
    if above_critical_pressure:
        t_saturation = _critical_limit_temperature_c(fluid, pressure)
    # A state on the saturation line differs from it by rounding only.
    if t_saturation is not None and t_target < t_saturation - 1e-6:
        raise _DirectGasMVRPhaseError(
            reason_code=reason_code,
            source_stream=source_stream,
            period_index=period_index,
            stage_index=stage_index,
            fluid=fluid,
            t_target=t_target,
            t_saturation=t_saturation,
            pressure_kpa=_to_kpa(pressure),
            above_critical_pressure=above_critical_pressure,
        )


def _is_vapour(stream) -> bool:
    """Whether ``stream`` is a condensable vapour, not a gas."""
    phase = getattr(stream, "fluid_phase", None)
    return getattr(phase, "value", phase) == "vapour"


def _saturation_lift_target(fluid: str, p_in: float, lift: float) -> tuple[str, float]:
    """The pressure ratio that condenses a vapour ``lift`` above its inlet's
    saturation temperature. A vapour above its critical pressure or at or
    below its triple-point pressure, or one the lift takes past its critical
    temperature, has no condensing temperature to raise: it keeps a rise of
    its discharge temperature, as a gas does (raised by the review of
    #606)."""
    if not PropsSI("ptriple", fluid) < p_in < PropsSI("Pcrit", fluid):
        return "stage_t_lift", lift
    t_sat_in = PropsSI("T", "P", p_in, "Q", 1.0, fluid)
    if t_sat_in + lift >= PropsSI("Tcrit", fluid):
        return "stage_t_lift", lift
    return "pressure_ratio", PropsSI("P", "T", t_sat_in + lift, "Q", 1.0, fluid) / p_in


def _solve_compression_stage(
    *,
    fluid: str,
    source_stream: str,
    period_index: int = 0,
    stage_index: int,
    m_dot: float,
    p_in: float,
    t_in: float,
    t_target: float,
    compression_target: tuple[str, float],
    eta_comp: float,
    eta_motor: float,
    liquid_injection: bool,
    dt_diff_max: float,
    output_units: _DirectGasMVROutputUnits,
    saturation_lift: bool = False,
) -> _DirectGasMVRStageResult:
    _validate_efficiencies(eta_comp, eta_motor)

    t_in_k = _to_kelvin(t_in)
    h_in = _state_property_at_temperature_pressure(
        fluid=fluid,
        output="H",
        t_c=t_in,
        p_kpa=_to_kpa(p_in),
        saturated_quality=1.0,
    )
    s_in = _state_property_at_temperature_pressure(
        fluid=fluid,
        output="S",
        t_c=t_in,
        p_kpa=_to_kpa(p_in),
        saturated_quality=1.0,
    )

    target_type, target_value = compression_target
    if target_type == "stage_t_lift" and saturation_lift:
        target_type, target_value = _saturation_lift_target(fluid, p_in, target_value)
    if target_type == "pressure_ratio":
        p_out = p_in * target_value
        h_out, t_discharge_k = _actual_outlet_at_pressure(
            fluid,
            p_out,
            h_in,
            s_in,
            eta_comp,
        )
    else:
        target_discharge_k = t_in_k + target_value
        p_out, h_out, t_discharge_k = _find_pressure_for_actual_discharge(
            fluid=fluid,
            inlet_pressure=p_in,
            inlet_enthalpy=h_in,
            inlet_entropy=s_in,
            target_discharge_kelvin=target_discharge_k,
            compressor_efficiency=eta_comp,
        )
    work = _to_kw(m_dot * (h_out - h_in) / eta_motor)
    h_hot_supply = h_out
    t_hot_supply_k = t_discharge_k
    hot_m_dot = m_dot
    q_liquid_injection = 0.0
    liquid_injection_ratio = 0.0
    injection_applied = False
    fallback_diagnostics: list[_DirectGasMVRFallbackDiagnostic] = []
    try:
        h_stage_target = PropsSI("H", "T", _to_kelvin(t_target), "P", p_out, fluid)
    except ValueError:
        # A target on the outlet's saturation line has no single state:
        # condensing starts there, so it is the phase error a target just
        # below gives (review G-HPC-7), not an unavailable state.
        t_saturation = _saturation_temperature_c(fluid, p_out)
        if t_saturation is not None and abs(t_target - t_saturation) <= 1e-6:
            raise _DirectGasMVRPhaseError(
                reason_code=PHASE_TARGET_BELOW_SATURATION,
                source_stream=source_stream,
                period_index=period_index,
                stage_index=stage_index,
                fluid=fluid,
                t_target=t_target,
                t_saturation=t_saturation,
                pressure_kpa=_to_kpa(p_out),
                above_critical_pressure=False,
            ) from None
        raise
    if liquid_injection:
        try:
            h_sat_vap = PropsSI("H", "P", p_out, "Q", 1.0, fluid)
            t_sat_vap = PropsSI("T", "P", p_out, "Q", 1.0, fluid)
            if not np.isfinite([h_sat_vap, t_sat_vap]).all():
                raise ValueError("Non-finite optional saturation state")
        except ValueError:
            h_sat_vap = np.nan
            t_sat_vap = np.nan
            fallback_diagnostics.append(
                _DirectGasMVRFallbackDiagnostic(
                    code="dry_stage",
                    summary=(
                        "Liquid-injection saturation state unavailable; dry stage used."
                    ),
                    source_stream=source_stream,
                    period_index=period_index,
                    stage_index=stage_index,
                    fluid=fluid,
                )
            )
        if (
            np.isfinite(h_sat_vap)
            and np.isfinite(t_sat_vap)
            and _to_kelvin(t_target) < t_sat_vap < t_discharge_k
            and h_sat_vap < h_out
            and h_stage_target < h_sat_vap
        ):
            q_injection_evap = h_sat_vap - h_stage_target
            liquid_injection_ratio = (h_out - h_sat_vap) / q_injection_evap
            hot_m_dot = m_dot * (1.0 + liquid_injection_ratio)
            q_liquid_injection = _to_kw(
                m_dot * liquid_injection_ratio * q_injection_evap
            )
            h_hot_supply = h_sat_vap
            t_hot_supply_k = t_sat_vap
            injection_applied = True

    heat_flow = _to_kw(hot_m_dot * max(h_hot_supply - h_stage_target, 0.0))
    profile_fallback_codes: list[str] = []
    th_curve_si = _build_cooling_th_curve(
        fluid=fluid,
        outlet_pressure=p_out,
        hot_supply_enthalpy=h_hot_supply,
        target_enthalpy=h_stage_target,
        fallback_codes=profile_fallback_codes,
    )
    fallback_diagnostics.extend(
        _DirectGasMVRFallbackDiagnostic(
            code="reduced_profile",
            summary="Saturation breakpoints unavailable; reduced cooling profile used.",
            source_stream=source_stream,
            period_index=period_index,
            stage_index=stage_index,
            fluid=fluid,
        )
        for code in profile_fallback_codes
        if code == "reduced_profile"
    )
    linearised_profile_si = get_piecewise_data_points(
        curve=th_curve_si,
        is_hot_stream=True,
        dt_diff_max=dt_diff_max,
    )
    th_curve = _profile_to_output_units(th_curve_si, output_units)
    linearised_profile = _profile_to_output_units(linearised_profile_si, output_units)
    return _DirectGasMVRStageResult(
        source_stream=source_stream,
        stage_index=stage_index,
        p_in=_convert_value(_to_kpa(p_in), "kPa", output_units.pressure),
        p_out=_convert_value(_to_kpa(p_out), "kPa", output_units.pressure),
        t_in=_convert_value(t_in, "degC", output_units.temperature),
        t_discharge=_convert_value(
            _to_deg_c(t_discharge_k),
            "degC",
            output_units.temperature,
        ),
        t_hot_supply=_convert_value(
            _to_deg_c(t_hot_supply_k),
            "degC",
            output_units.temperature,
        ),
        t_target=_convert_value(t_target, "degC", output_units.temperature),
        heat_flow=_convert_value(heat_flow, "kW", output_units.heat_flow),
        work=_convert_value(work, "kW", output_units.heat_flow),
        h_hot_supply=_convert_value(
            _to_kj_per_kg(h_hot_supply),
            "kJ/kg",
            output_units.enthalpy,
        ),
        h_target=_convert_value(
            _to_kj_per_kg(h_stage_target),
            "kJ/kg",
            output_units.enthalpy,
        ),
        th_curve=th_curve,
        linearised_profile=linearised_profile,
        q_liquid_injection=_convert_value(
            q_liquid_injection,
            "kW",
            output_units.heat_flow,
        ),
        liquid_injection_applied=injection_applied,
        temperature_unit=output_units.temperature,
        pressure_unit=output_units.pressure,
        enthalpy_unit=output_units.enthalpy,
        heat_flow_unit=output_units.heat_flow,
        source_mass_flow=m_dot,
        hot_mass_flow=hot_m_dot,
        liquid_injection_ratio=liquid_injection_ratio,
        fallback_diagnostics=tuple(fallback_diagnostics),
    )


def _stage_to_stream(
    source: Stream,
    stage: _DirectGasMVRStageResult,
    *,
    idx: int,
) -> Stream:

    return build_segmented_stream_from_profile(
        name=f"{source.name}_direct_MVR_H{stage.stage_index}",
        profile=stage.linearised_profile,
        heat_scale=_stage_mass_flow(stage),
        heat_unit=stage.heat_flow_unit,
        is_hot_stream=True,
        supply_pressure=Value(stage.p_out, stage.pressure_unit),
        target_pressure=Value(stage.p_out, stage.pressure_unit),
        delta_t_contribution=_value(source.delta_t_contribution, idx) or 0.0,
        heat_transfer_coefficient=(
            _value(source.heat_transfer_coefficient, idx) or 1.0
        ),
        is_process_stream=True,
        fluid_name=source.fluid_name,
        fluid_phase=source.fluid_phase,
    )
