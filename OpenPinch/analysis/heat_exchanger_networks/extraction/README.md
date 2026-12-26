# HEN Extraction

## Overview
Converts a solved equation model (and the solver arrays it was built from) into identity-labelled domain objects: a `HeatExchangerNetwork` of `HeatExchanger` records with per-period states, and the synthesis result contract. The solved model is read only through `getattr`, so both period-native and single-period model attributes are accepted. It sits between `../models` / `../solver` and `../results`.

## Interface
- `extract_heat_exchanger_network` (`service.py`): builds the network (recovery, hot-utility and cold-utility exchangers, costs, summary metrics, solver axis metadata and source metadata); a `dt_cont_multiplier` argument is recorded as `dt_cont_multiplier` in the summary metrics and source metadata.
- `extract_network_synthesis_result` (`service.py`): wraps the network in a `HeatExchangerNetworkSynthesisResult` with objective values: `total_annual_cost`, and the solver's own figure as `model_objective_value`.
- Private helper modules, imported only within this package:
  - `metadata.py`: period ids, costs, summary metrics, scalar coercion, axis identities.
  - `recovery.py`: process-to-process exchangers.
  - `utility.py`: heaters and coolers.
  - `period_state.py`: per-period duty, temperatures, approaches and split fractions.
  - `segment_area.py`: segment-resolved area contributions.

## Invariants
- A network's `objective_value` is its `total_annual_cost` unless the caller gives one [service.py:extract_heat_exchanger_network].
- Exchanger ids are `recovery:<hot>-><cold>:S<stage>`, `hot-utility:<utility>-><cold>` and `cold-utility:<hot>-><utility>`; recovery stages are one-based [recovery.py:_recovery_exchangers, utility.py:_hot_utility_exchangers].
- A utility slice (`../solver/utility_slices.py`) is reported under its parent utility (`source_stream` of a heater, `sink_stream` of a cooler), its exchanger id keeping the slice name, so two slices on one stream stay distinct; `solver_axis_metadata["utility_parents"]` maps each slice to its parent [service.py:extract_heat_exchanger_network] [utility.py:_hot_utility_exchangers].
- A model with staged utilities (`z_hs_allowed`, `z_cs_allowed`) also gives `hot-utility:<utility>-><cold>:S<stage>` and `cold-utility:<hot>-><utility>:S<stage>`, with `stage` the one-based stage the stream has just left, as duty optimisation reads a utility exchanger's stage: a heater at boundary `k` has stage `k + 1` and a cooler stage `k`. The stream runs from the mid temperature (`T_c_mid`, `T_h_mid`) to the boundary temperature, and the area is `area_hs` or `area_cs` [utility.py:_staged_hot_utility_exchangers, _staged_cold_utility_exchangers] [period_state.py:_staged_hot_utility_period_state, _staged_cold_utility_period_state].
- Several stream-end heaters (or coolers) active on one stream in a period run in parallel: each keeps the stream's whole end span and takes `sink_split_fraction` (`source_split_fraction` for coolers) equal to its share of their total duty, since the stage-wise model holds their approaches and sizes their areas against that span [service.py:_end_utilities_in_parallel].
- Exchangers inactive in every period are dropped unless `include_inactive` is true (only `extract_heat_exchanger_network` exposes it); an exchanger is active when its duty and (if present) its binary exceed the tolerance; a recovery match's binary is read once and shared by its periods, whose duties are checked in period order until one is active [metadata.py:_is_active] [recovery.py:_recovery_exchangers].
- Solved values are read through `_optional_float`: a number (NumPy floats included) is converted and a `[value]` list unwrapped directly, then any object's `value` (a Pyomo variable or parameter) is read, then a scalar Pyomo component, `float()`, or the first element of an indexed value [metadata.py:_optional_float].
- Duties below minus `max(tolerance, 1e-4)` raise `ValueError`; smaller negatives are clipped to zero [metadata.py:_normalized_solver_duty].
- The source metadata records each stream's supply and target temperatures, total duty and film coefficient per period (`*_by_period`, [period][stream]; film coefficients for hot and cold streams and utilities), so verification sizes and balances each period on its own data; the scalar film coefficients are the first period's [service.py:extract_heat_exchanger_network, _period_matrix].
- A recovery branch's split fraction is the model's branch fraction where it has branch outlets; in an isothermal-mixing stage it is the branch's duty over the stream's stage duty: its heat capacity times its stage temperature change, or, for a segmented stream (whose heat capacity the model holds as 0), the duty of all its matches in that stage [period_state.py:_isothermal_split_fraction, _stage_recovery_duty].
- Period ids must be unique and match `N_periods` [metadata.py:_period_ids].
- At least one hot and one cold utility must exist on the solver axes [metadata.py:_utilities].
- With explicit branch outlets, `X`/`Y` fractions outside zero to one raise `ValueError` and are otherwise clamped; under isothermal mixing the fraction is the duty share of the stage duty, capped at 1, or `None` [period_state.py:_recovery_split_fraction].
- When segment area contributions exist, the aggregate `area` is set to `None` [recovery.py:_recovery_exchangers, utility.py:_hot_utility_exchangers].
- Recovery source inlet is read at stage boundary `k` of the hot stream and sink inlet at `k + 1` of the cold stream [period_state.py:_recovery_period_state].
- Over several periods a recovery match's approach temperatures are its streams' terminal differences (source inlet minus sink outlet, source outlet minus sink inlet), since the model's approach variables bind only in the period that sizes the area; a single-period network, an idle match or one without all four temperatures keeps the model's `theta` values [period_state.py:_at_terminal_approaches].
- Without explicit branch outlet temperatures, the isothermal-mixing convention applies: outlets equal the stage outlet (the mid temperature where the model has one, else the boundary), falling back to inlet and duty over `cp` when no boundary exists [period_state.py:_hot_recovery_outlet, _cold_recovery_outlet].
- Capital cost is the explicit model value; otherwise `TAC` minus utility cost when `TAC` is at least the utility cost and the component sum is absent or disagrees; otherwise the component sum [metadata.py:_capital_cost].
- Model codes `PDM`, `TDM`, `ESM` map to `HeatExchangerNetworkDesignMethod` values, on the network as on the result, so a network names its method as the ranking does; networks saved before 0.13.1 say `TDM` or `ESM` and still read [metadata.py:_result_method].
- Segment slicing of a segmented parent with positive duty needs stage boundary temperatures unless the model supplies segment area contributions, and raises otherwise [segment_area.py:_recovery_segment_contributions].

## Side Effects
- None. The solved model and solver arrays are read, not mutated [service.py:extract_heat_exchanger_network].

## Verification
- Run: `uv run --no-sync pytest tests/analysis/heat_exchanger_networks/test_pinch_design_method.py tests/analysis/heat_exchanger_networks/test_multi_utility.py tests/analysis/heat_exchanger_networks/test_staged_utilities.py`
- There is no extraction-specific test file; these tests exercise extraction through the synthesis methods.
