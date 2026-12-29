# Fixed-Structure Model Stages

## Overview
Private modules of `FixedStructureModel` (`../fixed_structure.py`), the duty NLP on a user-fixed network, split by stage as `../_stagewise` and `../_pinch_design` are. The model calls `prepare_fixed_structure`, `build_fixed_structure_equations`, `set_fixed_structure_objective` and `post_process_fixed_structure`; everything else here serves those four. The modules import one another in one direction only: `spec` and `common` are leaves, then `preprocessing`, `start`, `slices`, `areas`, `equations`, `objective` and `postprocess` [../../../../../tests/architecture/test_import_ratchets.py:test_no_new_module_level_import_cycle]. The behaviour is documented in `../README.md`; this file says where each part lives.

## Interface
- `FIXED_STRUCTURE_GOALS`, `HEATER`, `COOLER`, `RecoveryMatch`, `UtilityMatch`, `FixedStructureSpec`, `SolveTry`, `ExchangerPeriodResult`, `ExchangerResult` (`spec.py`): the goals, side labels, network specification and result types. `../fixed_structure.py` re-exports them.
- `_numeric`, `_sum`, `_name`, `_safe_name`, `_utility_name` (`common.py`): read a solved number, sum solver terms, and name a stream or utility.
- `prepare_fixed_structure`, `utility_chains`, `utility_free_components`, `stream_profile`, `utility_profile`, `stream_off`, `utility_off`, `utility_side_temperatures` (`preprocessing.py`): stream and utility profiles, the chains of utility exchangers at one position, the periods a match, heater or cooler cannot run in, and the index and reach checks.
- `initial_point` (`start.py`): the starting duties and temperatures of one period.
- `build_fixed_structure_equations`, `LEVEL_BAND` (`equations.py`): the period variables, stream balances, recovery and utility exchanger equations, utility caps, the limits of default utilities (`_default_utility_limits`: under every goal but "rating" and "retrofit", a stream with both a default and a given unit takes from the default no more than `../_base/default_utilities.py:limits_beside_given` says; a given unit counts there also when an earlier solve left it idle and it was taken out, `FixedStructureSpec.removed_utilities`; a stream with the default alone keeps it) and of chillers beside a cooler with a limit (`_chiller_limits`, under the same goals: only on a stream with a cooler free of limits too, since the structure is fixed and the chiller is else its only way out), and the area equations of each goal.
- `_interior_approaches`, `_slice_area`, `_design_slice_area`, `_linear_utility_interior` and the slice geometry (`slices.py`): the approach at segment boundaries inside a match and the duty-aligned slice areas on segmented streams.
- `cube_root_lmtd`, `_common_areas`, `_installed_areas`, `_retrofit_areas`, `_cap_installed` (`areas.py`): common areas over the periods, installed-area caps for rating and retrofit, and the means that size them.
- `set_fixed_structure_objective`, `operating_cost_expression`, `capital_cost_expression`, `retrofit_capital_expression`, `fixed_unit_cost` (`objective.py`): the objective of each goal.
- `post_process_fixed_structure` (`postprocess.py`): solved duties, temperatures, areas and costs per exchanger and period, with `_area_values` and `_rating_allowances` for the rating and retrofit goals, and `_enhanced_allowances` (each enhanced unit's factor) for the others.
- Subdirectories: none.

## Invariants
- No module here imports `../fixed_structure.py`, and none imports another at module level in a ring [../../../../../tests/architecture/test_import_ratchets.py:test_no_new_module_level_import_cycle].
- The Couenne and Ipopt models these modules build are the ones the single module built: the split moved code without changing it.

## Side Effects
- None of their own: each function writes the variables, equations, objective or results onto the model (`owner`) it is given, as `../README.md` describes.

## Verification
- Run: `uv run --no-sync pytest tests/analysis/heat_exchanger_networks/test_duty_optimisation.py tests/analysis/heat_exchanger_networks/test_slice_area_in_solve.py tests/application/test_area_decides.py`
