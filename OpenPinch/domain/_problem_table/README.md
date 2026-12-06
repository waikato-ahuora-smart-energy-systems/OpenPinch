# Problem Table Helpers

## Overview
Private helpers behind `OpenPinch.domain.problem_table.ProblemTable`: the tolerance-aware equality functions and the interpolation constants. The temperature-interval engine and the update typing are the public `domain/problem_table_intervals.py` and `domain/problem_table_types.py`, which the analysis package imports.

## Interface
- `problem_tables_equal` (`equality.py`): equality of two ProblemTable-like objects by column labels, shape and cell values within an absolute tolerance; helper functions in the same file handle object-typed columns and scalars.
- `INTERPOLATION_KEYS`, `HEAT_CAPACITY_PAIRS` (`constants.py`): column labels that are interpolated, and the (CP, delta-H) column pairs refreshed after insertion.

## Invariants
- Table equality treats NaN equal to NaN, uses `rtol=0` and an absolute tolerance on numeric columns, and requires identical column label order; an object column with mixed cells falls back to `scalar_values_equal`, which keeps NumPy's default relative tolerance. [equality.py:numeric_arrays_equal] [equality.py:problem_tables_equal] [equality.py:scalar_values_equal]
- `ProblemTable.update` rejects the temperature column in `updates`. [../problem_table.py:ProblemTable._validate_updates]

## Side Effects
- Imports `pandas` (for `isna`) and `numpy`. [equality.py:scalar_values_equal]

## Verification
- Run: `uv run --no-sync pytest tests/domain/test_problem_table_kernels.py`
