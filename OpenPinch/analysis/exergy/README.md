# Exergy Targeting

## Overview
Enriches an existing thermal target with exergy outputs: the exergetic grand composite curve, exergy surplus and deficit net load profiles, source and sink totals, and the exergy transfer effectiveness of all heat transfer in the target. Without a named base it stands on the zone's own heat target and has it solved when missing. `service.py` picks the base and builds the curves; `account.py` counts the exergy released and gained.

## Interface
- `run_exergy_targeting_service(zone, args, *, refresh_services, apply_func)` (`service.py`): enriches a clone of one target, the named one or the zone's own heat target, and adds it to the zone. `refresh_services` holds the Direct and Total Site services by target type.
- `apply_exergy_targeting(target, *, zone, dt_cont_multiplier=1.0)` (`service.py`): writes `GCC_X` and `NLP_X` graphs and scalar exergy fields onto a target of `zone`.
- `exergy_transfer(target, zone)` (`account.py`): the exergy gained and released (kW) by the zone's process streams, the target's utilities and its machine's streams.
- `zones_left_out(target, zone)` (`account.py`): the zones whose own streams put the account of a Total Site target out of balance.
- `compute_exergetic_temperature(T, T_ref_in_C, units_of_T)` (`service.py`): `T_amb * (ratio - 1 - ln(ratio))` for a temperature against a reference.
- `build_exergy_gcc_curve(...)` (`service.py`): converts a GCC-like curve into exergetic temperature and `X_GCC` columns.
- `build_exergy_nlp_curves(...)` (`service.py`): aggregates exergy surplus and deficit profiles and their totals from hot and cold branches.
- Subdirectories: none.

## Invariants
- With no `base_target_type` the base is `targeting.context.default_base_target_type(zone)`, solved when missing or stale; no other target on the zone is looked at. An explicit type may be Indirect or Direct Integration, a direct or indirect heat pump or refrigerator, or a direct ORC, and raises `RuntimeError` when it is missing or stale for the period. [service.py:_EXERGY_BASES] [service.py:run_exergy_targeting_service]
- One account serves every type of target: the process streams of the zone (which hold those of the zones below), the target's own utilities and the machine's own streams (`hpr_hot_streams` and `hpr_cold_streams`, or `orc_*`), each at its real temperatures through `utility_placement.thermodynamics.stream_entropy_change`. Hot and cold side carry the same heat where the target serves every stream counted, so the effectiveness lies between 0 and 1 and the exergy destroyed is the one utility placement reports for the same utilities. A machine's work, its internal losses and the outside air it draws on are not in it. [account.py:exergy_transfer]
- A Total Site target leaves out streams placed on a zone beside its sub-zones, and the account counts them. Where hot and cold heat then differ by more than 0.1 %, a `UserWarning` names the zones; the effectiveness can pass 1. [account.py:zones_left_out] [service.py:apply_exergy_targeting]
- The curves, `exergy_sources`, `exergy_sinks`, `exergy_req_min` and `exergy_des_min` are those of the net load: of a process, its GCC; of a site, what its processes give to the mains (sources) and take from them (sinks); after a heat pump or refrigerator, its `hpr_residual`; after an ORC, the surplus its evaporators leave, without the condenser's heat. [service.py:_resolve_target_exergy_spec]
- Exergy is computed on real temperatures: shifted curves are moved back interval by interval using the CP-weighted `dt_cont` of the streams of the zone the target belongs to (`zone`, which the service passes; not `target.parent_zone`, its parent), falling back to `THERMAL_DT_CONT` times the zone multiplier where none covers an interval. [service.py:_stream_interval_shifts] [service.py:apply_exergy_targeting]
- Total Site utility profiles, and what a machine on them leaves, are already on real temperatures and are not shifted. [service.py:_resolve_target_exergy_spec]
- Absolute temperature must be above 0 K and the unit must be `"C"` or `"K"`. [service.py:compute_exergetic_temperature]
- Intervals are split where they cross the environment temperature. [service.py:_insert_breaks]
- The exergy transfer effectiveness is gained over released exergy, and 0 when nothing is released. [service.py:apply_exergy_targeting]
- Values within `tol` of zero in the exergy curves (`T`, `X_GCC`, `X_SUR`, `X_DEF`) are set to 0.0; the scalar fields are not cleaned. [service.py:_round_small_noise]
- A target of an unsupported type, or without a problem table, GCC column or machine residual, is returned unenriched, and the service still adds that clone to the zone. [service.py:apply_exergy_targeting] [service.py:_resolve_target_exergy_spec]
- The environment temperature is read from `config.environment.temperature`, defaulting to 15 degC. [service.py:_resolve_target_exergy_spec]

## Side Effects
- `apply_exergy_targeting` mutates the target's `graphs` and its `exergy_sources`, `exergy_sinks`, `exergy_released`, `ETE`, `exergy_req_min` and `exergy_des_min` fields. [service.py:apply_exergy_targeting]
- A target of an explicit `base_target_type` is used as it was made; one the service finds itself must match the zone's settings. The service deep-copies the base target, applies the zone's `ENV_` settings to the copy, adds it to the zone without invalidating dependents, and sets `zone._selected_exergy_target_type`. Solving a missing base adds that target, and those of the subzones it needs. [service.py:run_exergy_targeting_service]

## Verification
- Run: `uv run --no-sync pytest tests/analysis/test_exergy_analysis.py tests/analysis/test_exergy_targeting.py`
