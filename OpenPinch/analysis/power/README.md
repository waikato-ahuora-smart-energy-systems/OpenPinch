# Power Cogeneration

## Overview
Targets shaft power from steam turbines driven by a zone's hot utilities. A multi-stage solver (`steam_turbine.py`) works from stage temperatures and heat flows, either above the pinch (extraction from a given inlet) or below it (condensing against a sink). `service.py` selects a compatible thermal target, clones it with the zone's `POWER_` settings, and writes the work and efficiency onto the clone. Steam properties come from the sibling `thermodynamics` package.

## Interface
- `run_power_cogeneration_service(zone, args, *, refresh_services, cogeneration_func)` (`service.py`): adds a power-enriched copy of the first compatible target to the zone.
- `get_power_cogeneration_above_pinch(target, args)` (`service.py`): sets `work_target`, `turbine_efficiency_target`, `turbine_converged`, `turbine_diagnostics`, `turbine_result`, `power_value_change` and `power_emissions_change` on a target from its hot utilities, or, when no usable utility stage is found, clears all seven (`None`, and `[]` for `turbine_diagnostics`) so a reused target keeps nothing from its earlier run, in which case the service still adds the clone [service.py:get_power_cogeneration_above_pinch] [service.py:_preprocess_utilities].
- `get_power_cogeneration_below_pinch(temperatures, heat_flows, *, config, T_sink)` (`service.py`): solves a below-pinch turbine; returns `(total_work, details)`.
- `MultiStageSteamTurbine` (`steam_turbine.py`): `solve(temperatures, heat_flows, *, mode, ...)` returns `(total_work, details)`; the `solved`, `result`, `stages` and `total_work` properties read the last result.
- Subdirectories: none.

## Invariants
- Default target order is Indirect Integration, Indirect Heat Pump, Indirect Refrigeration, Direct Heat Pump, Direct Refrigeration, Direct Integration; an explicit `base_target_type` is searched alone. [service.py:_COGENERATION_TARGET_ORDER]
- Pressures are in bar, temperatures in degC, heat flows in kW, and `min_eff`, `load_frac` and `mech_eff` are held to [0, 1], with a `UserWarning` naming the option (`POWER_MIN_EFF`, `POWER_LOAD_FRACTION`, `POWER_ETA_MECH`) when one was outside, such as a percentage. Only the Sun and Smith model reads `load_frac`. An unknown turbine model raises `ValueError` naming the known ones. [service.py:_prepare_turbine_parameters] [steam_turbine.py:MultiStageSteamTurbine.solve, _fraction, _normalise_model_name]
- A hot utility spanning under 1 K is a stage at its target temperature; a sensible one (a hot water loop) is a stage at its supply temperature, its hot end, plus twice its effective contribution, so the condensing steam can heat it. [service.py:_preprocess_utilities]
- A hot utility is skipped as a turbine stage when it is at or above the critical temperature, has no heat flow, lies outside water's saturation range, or its saturation pressure exceeds the inlet pressure. [service.py:_preprocess_utilities]
- Stage heat flows must be finite, one-dimensional and equal in length to the temperatures; stages with heat flow at or below `tol` are dropped and the rest are ordered hottest first. [steam_turbine.py:MultiStageSteamTurbine._normalise_stage_inputs]
- Above-pinch mode needs `T_in` and `P_in`; below-pinch mode needs `T_sink`; any other mode raises `ValueError`. [steam_turbine.py:MultiStageSteamTurbine.solve]
- Stage efficiency is bounded between `min_eff` and 1; the shaft work is the fluid work times `mech_eff`, while the reported overall efficiency excludes mechanical losses. [steam_turbine.py:_apply_efficiency_limits] [steam_turbine.py:MultiStageSteamTurbine._solve_above_pinch]
- A stage whose model predicts an efficiency below `min_eff` or above 1 (not exactly `min_eff`, the fixed isentropic model's own) adds a diagnostic naming the stage; above the pinch it also sets `converged` false. The service warns of every diagnostic. [steam_turbine.py:_limit_diagnostic]
- A turbine inlet of liquid water (below the critical pressure, at or below saturation; at or above it, below the critical temperature, a compressed liquid) is reported before any property lookup: the result has no work, `converged` false and a diagnostic naming the state. An inlet exactly at saturation is phase-ambiguous for the enthalpy lookup, so the check comes first. [steam_turbine.py:_liquid_inlet_message, MultiStageSteamTurbine._solve_above_pinch]
- Sun and Smith's wet back-pressure exit takes the condensing-turbine coefficients only when their prediction is a turbine's (above 0 and at most the isentropic work); otherwise the back-pressure prediction stands, since the condensing coefficients change sign at exhausts of a few bar. [steam_turbine.py:_work_SunModel]
- A target's `power_value_change` ($/y, positive when the turbine earns) is its shaft work at `POWER_ELE_PRICE`'s effective price (carbon at `COSTING_ELE_EMISSION_FACTOR`), less the extra boiler fuel, the work over `POWER_BOILER_EFFICIENCY`, at the effective price of its hottest stage's utility; `power_emissions_change` (t/y, negative when it saves CO2) is that fuel at the utility's accounted factor less the work at the electricity factor. Both run over `COSTING_ANNUAL_OP_TIME` in the target's period. [service.py:_power_economics]
- The extraction mass balance iterates at most 50 times and reports `converged`. [steam_turbine.py:_MASS_BALANCE_MAX_ITERATIONS]
- Each Varbanov model uses one size band and never switches on size; a wet back-pressure exit still switches type to condensing. A stage's fluid work outside the band adds one diagnostic per solve and does not change `converged`. [steam_turbine.py:_varbanov_band_diagnostics]
- A below-pinch sink temperature outside water's saturation range is clamped and a diagnostic is recorded. [steam_turbine.py:MultiStageSteamTurbine._solve_below_pinch]
- On a target's `turbine_result`, a stage's `source_index` is its position in the target's `hot_utilities`, not in the solver's filtered input. [service.py:_result_with_utility_indices]
- The solve result is validated against `TurbineSolveResult`; reading results before a solve raises `RuntimeError`. [steam_turbine.py:MultiStageSteamTurbine._require_solution]

## Side Effects
- A turbine solve that does not converge sets `turbine_converged` and `turbine_diagnostics` on the target and raises a `UserWarning`; the numeric targets are left as the last iteration. [service.py:get_power_cogeneration_above_pinch]
- `get_power_cogeneration_above_pinch` mutates the target it is given. [service.py:get_power_cogeneration_above_pinch]
- The service sets `zone._selected_cogeneration_target_type`, adds a target to the zone without invalidating dependents, and may call refresh services that re-run base targeting. [service.py:run_power_cogeneration_service]
- Every steam property lookup calls CoolProp through `thermodynamics.water`. [steam_turbine.py:MultiStageSteamTurbine._solve_above_pinch]

## Verification
- Run: `uv run --no-sync pytest tests/analysis/power` and `uv run --no-sync pytest tests/analysis/test_power_cogeneration_analysis.py`
