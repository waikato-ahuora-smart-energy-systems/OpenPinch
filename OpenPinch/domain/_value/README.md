# Value Helpers

## Overview
Private helpers behind `OpenPinch.domain.value.Value`: unit-text normalisation with a bounded grammar check. Coercion and resolution are the public `domain/value_coercion.py` and `domain/value_resolution.py`, which other packages import.

## Interface
- `normalise_unit_text`, `check_unit_text`, `UnitTextError`, `MAX_UNIT_TEXT_LENGTH` (`units.py`): unit spelling normalisation and the grammar check.
- `clean_unit_text`, `format_units`, `serialise_units`, `unit_object`, `unit_from_normalised`, `quantity_is_dimensionless`, `same_dimensionality` (`units.py`): display and registry helpers.
- `validate_weights`, `normalise_weights` (`units.py`): period-weight validation, and normalisation to unit sum.

## Invariants
- Unit text is at most 64 characters, products and ratios of names and numbers, with one power of at most two digits per name or group and at most two levels of parentheses. [units.py:check_unit_text]
- Period weights are finite, non-negative and sum to a positive value, and their length must equal the period count. [units.py:validate_weights]
- Unit spellings: `$` becomes `USD`, `-` and `fraction` become dimensionless, per-year suffixes become `/year`. [units.py:normalise_unit_text]
- A unit text the registry divides by zero when it evaluates its numbers (`"1/0"`) raises `ValueError` naming it from `unit_object` and `unit_from_normalised`, as any other invalid unit does, so input validation reports it on its field. [units.py:unit_object]

## Side Effects
- `normalise_unit_text` and `format_units` are memoised with `functools.lru_cache` (256 entries each). [units.py:normalise_unit_text] [units.py:format_units]

## Verification
- Run: `uv run --no-sync pytest tests/domain/test_value.py tests/domain/test_value_resolution.py tests/domain/test_unit_text_grammar.py`
