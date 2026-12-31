# Analysis

## Overview
Deterministic engineering calculations that sit between the domain model (`OpenPinch/domain`, `OpenPinch/contracts`) and the application layer. Nothing here imports `application` or `presentation`; `heat_pumps` imports `adapters.optional_dependencies` only. The package holds shared numerical, costing and heat-exchanger helpers in its own files, and the analyses themselves in the subdirectories below. The application layer calls the services in these packages.

## Interface
- `compute_capital_recovery_factor`, `compute_capital_cost`, `compute_annual_capital_cost`, `compute_annual_energy_cost` (`economics.py`): annualisation and cost correlations; `compute_capital_recovery_factor` returns a plain `float` (1/y) and the other three return `Value` objects with `$` or `$/y`.
- `simple_payback(capital, saving)` (`economics.py`): the years capital takes to come back from an annual saving, any penalty already off it; infinite where nothing is left. Every heat pump, network and retrofit payback uses it.
- `compute_LMTD_from_dts`, `compute_LMTD_from_ts` (`heat_transfer.py`): counterflow log-mean temperature difference.
- `log_mean_temperature_difference`, `chen_lmtd` (`heat_transfer.py`): the exact log mean of one exchanger's two end approaches, and Chen's (1987) approximation, which builds the same expression from numbers or solver terms. The heat exchanger network models, verification and reporting use these two, not copies of their own.
- `HX_Eff`, `HX_NTU`, `CalcAreaUE`, `MultiPassEff`, `MultiPassNTU`, `CrossflowUnmixedEff1`, `CrossflowUnmixedEff2`, `HX_NTU_Numerical`, `eNTU_slope_Numerical`, `Coth` (`heat_transfer.py`): effectiveness-NTU relations for the `HeatExchangerTypes` arrangements.
- `get_period_index`, `delta_vals`, `delta_with_zero_at_start`, `linear_interpolation`, `interp_with_plateaus`, `make_monotonic`, `g_ineq_penalty`, `optional_float`, `is_finite_number` (`numerics.py`): period resolution, differences, interpolation and penalty helpers.
- `Side`, `given_on_the_pinch_side`, `refined` (`settlement.py`): the utilities that serve one side of a target, with their levels, order, limits and costs; `Side.duties(temperatures, demand)` is the one fill that a target, its residual and a heat pump search all use. It serves the cheapest first and solves a programme only where a sloping utility makes another split cheaper.
- `net_heat(uses, raises)` (`settlement.py`): the heat still wanted below, and still on offer above, each temperature once the heat levels of a site have served each other.
- `over_their_ranges(temperatures, demand, uses, *, is_hot, settled=None, order=())` (`settlement.py`): the demand on a site's mains once a machine serves part of it, with what the machine leaves inside a main's own range spread evenly over that range, as the main serves it. `settled` and `order` say what each main gives within its limit with no machine: what is left of a limited main beyond its limit then lies where the main that stands in for it can serve it, over that one's own range where it returns nearer the pinch.
- `least_cost(demands, costs, limits)`, `least_site_cost(processes, hot, cold, fixed=())`, `Demand`, `Main` (`settlement.py`): the utility duties of least cost for one side of processes that exchange no heat and share the limits, and for the processes and mains of a site together, as linear programmes; None where the utilities cannot serve them. `fixed` holds duties that stand, such as those of a region's sites. A `default` main serves only what is booked on it, and a site buys no more given heat than its processes use.
- `machine_configuration(zone, on_process=True)`, `machine_multiplier(zone)`, `scaled_approaches(config, multiplier)` (`machine_approach.py`): the configuration a heat pump, refrigerator or ORC is built from, a copy with `HPR_DT_CONT`, `HPR_DT_ENV_CONT`, `ORC_DT_CONT` and `THERMAL_DT_CONT` times the dt_cont multiplier. The multiplier is that of the process zones at or below `zone` (without one made for the streams of a zone below the top one, `is_made_below_the_top`), or `zone`'s own where they differ or for a machine on the utility system. The one place that scales a machine's approach.
- `supported_workers(requested)` (`parallelism.py`): returns 1 on Emscripten, otherwise the requested worker count.
- Subdirectories:
  - [energy_transfer](./energy_transfer/README.md): energy transfer diagram and surplus/deficit table.
  - [exergy](./exergy/README.md): exergy curves and exergy transfer effectiveness on existing targets.
  - [graphs](./graphs/README.md): serialised graph data built from target tables.
  - [heat_exchanger_networks](./heat_exchanger_networks/README.md): heat exchanger network synthesis.
  - [heat_pumps](./heat_pumps/README.md): heat pump and refrigeration targeting.
  - [orc](./orc/README.md): organic Rankine cycle targeting.
  - [power](./power/README.md): steam turbine cogeneration targeting.
  - [targeting](./targeting/README.md): problem table, GCC, utility, area and Total Site targeting.
  - [thermodynamics](./thermodynamics/README.md): water and steam property wrappers.
  - [utility_placement](./utility_placement/README.md): utility placement optimisation.

## Invariants
- `get_period_index` resolves `period_id` or `period_idx` to one index, defaults to 0, and raises `ValueError` for a negative index, for a conflicting id and index pair whether or not period ids are registered (an id with none registered resolves to 0), and, when the collection has period ids, for an unknown id or index; a boolean or float index raises `TypeError` and a non-integer string raises `ValueError`. [numerics.py:get_period_index]
- Differences within `heat_resolution` of the column (1e-6, or a millionth of its largest entry where that is less) are set to exactly 0.0, so a case in watts keeps the steps of the case in kilowatts. [numerics.py:delta_vals]
- The capital recovery factor is `1/n` at a zero rate, and rejects a non-positive life or a rate at or below -1. [economics.py:compute_capital_recovery_factor]
- Annualised capital cost requires a discount rate of at least 0 and a service life of at least 1 year, and returns 0 for capital within `tol` of zero. [economics.py:compute_annual_capital_cost]
- Capital cost is zero for area within `tol` of zero, uses at least one unit, and clamps negative coefficients to zero. [economics.py:compute_capital_cost]
- `compute_annual_energy_cost` clamps negative power and operating hours to zero; a negative price is a credit, and its cost negative. [economics.py:compute_annual_energy_cost]
- `effective_price(price, emission_factor, carbon_price)` is a utility's cost per MWh with its carbon priced in: the price plus the carbon price ($/t CO2) times the emission factor (kg CO2/kWh, which is t/MWh); a zero factor or carbon price returns the price exactly. [economics.py:effective_price] `effective_electricity_price(costing)` is `COSTING_HPR_ELE_PRICE` so priced, at `COSTING_ELE_EMISSION_FACTOR`; heat pump targeting, network costing and the retrofit share it [economics.py:effective_electricity_price].
- The LMTD requires strictly positive end differences (rounded to 6 dp); `compute_LMTD_from_ts` also raises when the hot inlet is below the hot outlet or the cold outlet is below the cold inlet (equal temperatures pass). [heat_transfer.py:compute_LMTD_from_dts] [heat_transfer.py:compute_LMTD_from_ts]
- `CalcAreaUE` raises `ValueError` for infeasible heat flow direction or effectiveness above one, and returns infinity at unit effectiveness. [heat_transfer.py:CalcAreaUE]
- An unrecognised exchanger arrangement is treated as counter flow in `HX_Eff` and gives `-Passes` in `HX_NTU` (`-1` for a single pass) only when the multipass-converted effectiveness is in `(0, 1)` (otherwise `0`). [heat_transfer.py:HX_Eff] [heat_transfer.py:HX_NTU]
- `g_ineq_penalty` requires a `PenaltyForm` member. [numerics.py:g_ineq_penalty]
- `log_mean_temperature_difference` returns its `crossed` argument (0.0 unless given) when an end approach is not positive, and the arithmetic mean when the ends are equal within its `rel_tol` and `abs_tol` (`math.isclose`; 1e-9 unless given): the fixed-structure model takes 0 for a crossed unit, network verification `None` [heat_transfer.py:log_mean_temperature_difference].
- `optional_float` gives `None` for `None` or a value `float()` refuses; `is_finite_number` is whether it gives a finite number [numerics.py:optional_float] [numerics.py:is_finite_number].

## Side Effects
None. The package's own files do no IO and keep no caches or global state.

## Verification
- Run: `uv run --no-sync pytest tests/analysis/test_economics.py tests/analysis/test_heat_transfer.py tests/analysis/test_parallelism.py tests/analysis/test_interpolator.py`
