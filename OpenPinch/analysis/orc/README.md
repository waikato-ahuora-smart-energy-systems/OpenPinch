# Organic Rankine Cycle Targeting

## Overview
Targets an organic Rankine cycle (ORC) that takes the process surplus below the pinch, using the Direct Integration problem table of a zone. Two models are offered: a Carnot model, and a simulated subcritical cycle solved with CoolProp. Both pick parallel units by multistart minimisation of the annual cost change, using `optimisation` for the search. The result is a `DirectOrcTarget` with the ORC graphs and utilities re-targeted against the residual GCC.

## Interface
- `compute_direct_orc_target(zone, args)` (`service.py`): returns a `DirectOrcTarget`, or `None` when there is no surplus below the pinch; raises `OrcTargetingError` when the surplus is too cold for an ORC or no design saves enough, and for `simulated` when no configured fluid fits.
- `orc_target_inputs(config, args)` (`service.py`): collects `OrcTargetInputs` from a zone `Configuration`.
- `orc_residual_gcc`, `orc_graphs` (`service.py`): GCC with the evaporators as sinks, and the `GCC_ORC` and `NLP_ORC` tables.
- `OrcTargetInputs` (`inputs.py`): frozen, validated settings (kW, degC, K, $/MWh, $).
- `OrcHeatSource`, `orc_heat_source_from_gcc`, `share_at` (`profile.py`): GCC below the pinch and the capacity it offers an evaporator.
- `OrcDesign`, `carnot_orc_design`, `carnot_orc_work`, `orc_temperature_window` (`carnot.py`): design record and the Carnot decision-vector decoder.
- `OrcCycle`, `OrcCycleError`, `solve_orc_cycle`, `critical_temperature` (`cycle.py`): CoolProp cycle state solution.
- `simulated_orc_design`, `simulated_orc_window`, `evaluate_simulated_orc`, `optimise_simulated_orc` (`simulated.py`): simulated model.
- `OrcCosts`, `orc_costs`, `orc_machine_capital_costs` (`costing.py`): installed capital and annual cost change.
- `OrcSearchResult`, `OrcTargetingError`, `search_orc`, `optimise_carnot_orc`, `initial_points`, `orc_score`, `require_beneficial(best, inputs)` (`search.py`): search, the objective score and the beneficial-design check.
- `SharedOrcPeriod`, `SharedOrcResult`, `shared_carnot_orc`, `shared_simulated_orc`, `shared_orc_window`, `optimise_shared_carnot_orc`, `optimise_shared_simulated_orc` (`shared.py`): one ORC (Carnot or simulated) shared by every period of a multiperiod zone, used when `ORC_MULTIPERIOD_OPTIMIZATION_ENABLED` is on.
- Subdirectories: none.

## Invariants
- With `ORC_MULTIPERIOD_OPTIMIZATION_ENABLED` and more than one period, the Carnot ORC is one machine: each unit sits at one shifted evaporator temperature in the window from the hottest period's pinch to the warmest of the periods' coldest allowed temperatures, is sized to its duty fraction of the most heat any period offers it, and in each period takes the least of that size and what the period's cascade offers its whole evaporator after the hotter units (`max_sink_duty`), so nothing where any of it is above that period's pinch. Capital is the units at their peak power; power and cooling are weighted by the period weights over their sum; a period with no surplus keeps its share and idles. Each period's target reports its own operation with that capital and the year's cost, a period with no surplus the machine idle (no heat, no power), so every period keeps its row; only when no period has a surplus is there no target. [service.py:_idle] The simulated ORC with the option on is shared the same way: each unit's cycle (fluid, evaporating temperature in the window from the hottest period's top to the warmest bottom, superheat) is fixed, its evaporator profile checked with `max_sink_duty` in every period, and it runs at the cycle's own efficiency at part load; fluids are searched in turn, seeded from the shared Carnot design. [shared.py:shared_simulated_orc, optimise_shared_simulated_orc] [shared.py:shared_carnot_orc, shared_orc_window, _year_costs] [service.py:compute_direct_orc_target, _shared_periods]
- A simulated ORC refuses an unknown working fluid by name (`OrcTargetingError`) before any search, rather than report that no fluid can evaporate in the window. [simulated.py:optimise_simulated_orc, _is_known_fluid]
- When every cold utility starts at or above `ORC_T_COND`, so none could take the condenser's heat, the target raises a `UserWarning` naming `ORC_T_COND`; the target is still computed. [service.py:_warn_condenser_below_cold_utilities]
- Units: heat in kW, temperatures in degC, capital in $, costs in $/y; `capital_recovery_factor` is 1/y and is zero when `COSTING_ORC_CAPITAL_RECOVERY_ENABLED` is disabled. [inputs.py:OrcTargetInputs] [service.py:orc_target_inputs]
- With a carbon price the ORC's prices are effective ones: its net power is credited at `COSTING_ORC_ELE_PRICE` plus `COSTING_CARBON_PRICE` times `COSTING_ELE_EMISSION_FACTOR` (it displaces grid electricity), and its cooling costs `COSTING_ORC_COOLING_PRICE` plus the carbon price times `COSTING_ORC_COOLING_EMISSION_FACTOR`; at no carbon price both are the prices exactly [service.py:orc_target_inputs] [../economics.py:effective_price].
- A direct ORC target reports `orc_emissions_change` (t/y), the CO2 change against no ORC as its costs count it: its condenser's cooling less the process cooling it relieves at `COSTING_ORC_COOLING_EMISSION_FACTOR`, less its net power at `COSTING_ELE_EMISSION_FACTOR`, over `COSTING_ANNUAL_OP_TIME`; negative when it saves CO2 [service.py:_orc_emissions_change].
- `OrcTargetInputs` rejects fewer than one stage, `eta_ii` outside (0, 1], `load_fraction` outside [0, 1], no fluids, and negative `dt_cont`, `min_lift`, `dt_phase_change`, `annual_hours` or `max_superheat`. [inputs.py:OrcTargetInputs.__post_init__]
- `OrcHeatSource` temperatures must not rise, and heat is clamped at zero. [profile.py:OrcHeatSource.__post_init__]
- The pinch is the coldest zero of the GCC; a surplus is required or the source is `None`. [profile.py:orc_heat_source_from_gcc]
- Designs never take more than the cascaded heat available, so no extra hot utility is needed. [carnot.py:carnot_orc_design] [simulated.py:simulated_orc_design] [profile.py:OrcHeatSource.max_sink_duty]
- Carnot net power is `eta_ii * (1 - T_cond/T_evap) * Q_in` on absolute temperatures. [carnot.py:carnot_orc_work]
- The decision vector lies in [0, 1]: 2 variables per unit for Carnot, 3 for simulated; a wrong length raises `ValueError`. [carnot.py:carnot_orc_design] [simulated.py:simulated_orc_design]
- A simulated evaporator's preheat and superheat follow the fluid's enthalpy at the evaporating pressure through `PROFILE_POINTS - 1` interior points each, closer together towards saturation, so the cascade check holds the approach near the critical point. [cycle.py:_enthalpy_curve] [cycle.py:OrcCycle.evaporator_profile]
- Evaporation stays 5 K below the fluid's critical temperature, and the evaporating temperature must exceed the condensing one. [cycle.py:CRITICAL_MARGIN] [cycle.py:solve_orc_cycle]
- Designs are ranked on `ORC_OBJECTIVE` (`orc_score`): "auto" and "total_annualised_cost" on the total annualised cost change ($/y), "operating_cost" on the cooling cost change less the power's value (no capital), "payback" on installed capital over that annual saving (y, infinite when it saves under 1 $/y, so a unit too small to cost anything is never picked for its zero payback). A design over `ORC_CAPITAL_BUDGET` scores infinity and is never picked, and the search sees it as no ORC (0, or 1000 y under "payback") plus its relative excess over the budget, so it has a finite slope back within it; a point with no design, or a payback design that saves under 1 $/y, is seen as no ORC too. Each fluid of a simulated ORC (one period's or shared) is compared on the same score. [search.py:orc_score, _objective, _best] [simulated.py:optimise_simulated_orc] [shared.py:optimise_shared_simulated_orc]
- A design counts as beneficial only if it saves at least 1 $/y: on its total annualised cost change, or under "operating_cost" and "payback" on its power less its cooling; a best design over `ORC_CAPITAL_BUDGET` is no ORC either, with an `OrcTargetingError` naming the budget. [search.py:require_beneficial]
- The simulated search is seeded from the Carnot design when it exists. [service.py:compute_direct_orc_target] [simulated.py:_seed_from_carnot]
- `ORC_MODEL` must be `"carnot"` or `"simulated"`, otherwise `ValueError`, which is raised only after a surplus is found (with no surplus the result is `None`); `OrcTargetingError` and `OrcCycleError` also subclass `ValueError`. [service.py:compute_direct_orc_target]
- Utilities are re-targeted on the GCC less each evaporator's heat plus the condenser's reject as a source at `T_cond - dt_cont` (shifted), so a cold utility takes the reject and the cold utility falls by the net power only. [service.py:_residual_utility_summary] [service.py:_with_condenser]
- The residual GCC is lifted so it is non-negative before utilities are re-targeted. [service.py:_residual_utility_summary]
- The re-targeted utilities' `utility_cost` prices their carbon (`compute_utility_cost` at `COSTING_CARBON_PRICE`) and the target reports their `utility_emissions` (t/y over `COSTING_ANNUAL_OP_TIME`), as a direct integration target does; `orc_emissions_change` stays the ORC's own change. [service.py:_residual_utility_summary]

## Side Effects
- Runs the optimiser backend selected by `bb_minimiser`, which can be slow and is seeded by `OrcTargetInputs.seed`. [search.py:search_orc]
- Works on a deep copy of the base target's problem table; the base target is not changed. [service.py:compute_direct_orc_target]
- CoolProp states are cached per fluid and per thread, and critical temperatures are cached with `lru_cache`. [cycle.py:_state] [cycle.py:critical_temperature]
- CoolProp is imported lazily inside the cycle solver. [cycle.py:_sat]

## Verification
- Run: `uv run --no-sync pytest tests/analysis/orc`
