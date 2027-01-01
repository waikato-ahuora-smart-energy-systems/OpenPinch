# Application Problem Internals

## Overview
Private package holding the implementation behind `PinchProblem` (`OpenPinch/application/problem.py`),
so that file stays an orchestrator. Input loading and validation, result shaping, multi-period
summaries, targeting execution and the public accessors each live in a subdirectory. The only module
at this level, `arguments.py`, resolves public workflow arguments against options and configuration.

## Interface
- `ArgumentSpec`, `EffectiveArguments` (`arguments.py`): frozen mapping of a public argument to a configuration key and default; resolved values with provenance labels.
- `MISSING` (`arguments.py`): sentinel for an absent argument or default.
- `LOAD_TIME_OPTION_KEYS` (`arguments.py`): options consumed when the zone tree is built.
- `resolve_effective_arguments` (`arguments.py`): resolve values from `named`, `options`, `config` then `default`, tagged by source.
- `split_runtime_and_configuration_options` (`arguments.py`): separate execution context from flat configuration options.
- `temporary_zone_configuration` (`arguments.py`): context manager applying validated overrides to a zone tree. `stored_zone_settings(root)` and `restore_zone_settings(root, stored)` keep and give back each zone's configuration and utilities by address, for a design whose targets replace its tree inside that block.
- Subdirectories:
  - [accessors](./accessors/README.md): the `target`, `design`, `plot` and `components` accessors on `PinchProblem`.
  - [input](./input/README.md): source loading, validation and zone-tree construction.
  - [output](./output/README.md): result extraction and report shaping.
  - [periods](./periods/README.md): multi-period replay and aggregation.
  - [targeting](./targeting/README.md): method catalogue, execution, transactions and provenance.

## Invariants
- Precedence is named argument, then `options` (by public name, then option key), then configuration value, then default. [arguments.py:resolve_effective_arguments]
- Every name in a call's `options` is a configuration field or one of the run settings in `../../analysis/targeting/context.py:RUNTIME_OPTION_KEYS`; any other raises `ValueError` with the nearest name, whatever has run before. [arguments.py:split_runtime_and_configuration_options]
- Resolved values and provenance are read-only mappings. [arguments.py:EffectiveArguments]
- An option that selects a descriptive workflow method cannot be passed through `options`. [arguments.py:split_runtime_and_configuration_options]
- Load-time options cannot be overridden per call; use `update_options(...)` or a workspace scenario. `POWER_TURBINE_WORK_ENABLED` is one: it prices the steam of every target that a later call may stand on. [arguments.py:temporary_zone_configuration, LOAD_TIME_OPTION_KEYS]
- An override in `UTILITY_OPTION_KEYS`, or with `POWER_TURBINE_WORK_ENABLED` in `STEAM_PRICE_OPTION_KEYS`, that differs from the stored value has the utilities prepared again for that scope, from the input the top zone keeps (`Zone.utility_inputs`), so a call answers as a case that stores the option: prices, factors, chillers and default utilities alike, and a user's own price stays the input it is priced from. `POWER_MIN_EFF` does not when the scope names the isentropic model, whose efficiency it then is: the price keeps the case's turbine model. [arguments.py:temporary_zone_configuration, _utilities_for]
- Zone configurations and utilities are restored after the override scope, including on error. [arguments.py:temporary_zone_configuration]

## Side Effects
- `temporary_zone_configuration` replaces `zone.config`, and where it prepares the utilities again `zone.hot_utilities` and `zone.cold_utilities`, on every zone of the tree it is given for the duration of the block. `PinchProblem.master_zone` is a copy, so a step that reads the problem itself needs the prepared root. What a call reads of the zones or the configuration (a fit, a check, a warning, the record of a result) is read within the block, or takes the objects read there: after it they are the case's own. [arguments.py:temporary_zone_configuration]

## Verification
- Run: `uv run --no-sync pytest tests/application/test_effective_arguments_properties.py`
- For the whole package: `uv run --no-sync pytest tests/application`.
