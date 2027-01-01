# Filesystem input and output adapters

## Overview
Readers and writers that turn external problem sources (JSON, Excel workbooks, CSV files, base64 file payloads, packaged sample cases) into plain input mappings, and persist workspace bundles and exported files. Workbook and CSV readers share the table parsing in `tabular.py` and the name clean-up in `records.py`. The application layer calls `problem_sources.py`; nothing here runs analysis.

## Interface
- `ExternalProblemSource`, `PathLike` (`problem_sources.py`): frozen dataclass holding `input_data`, `source_kind`, `problem_filepath` and `project_name`; and the `str | Path` alias.
- `load_external_problem_source` (`problem_sources.py`): reads a `.json`, workbook (`.xlsx`, `.xlsb`, `.xlsm`; a legacy `.xls` raises `ValueError`), a directory holding `streams.csv` and `utilities.csv`, or a `(streams, utilities)` tuple of CSV paths.
- `load_problem_source_from_files` (`problem_sources.py`): reads `{name, role, content_base64}` files with roles `problem`, or `streams` and `utilities`.
- `load_packaged_sample_case` (`problem_sources.py`): parses a packaged sample case by name.
- `get_problem_from_excel`, `get_results_from_excel` (`workbook.py`): read the "Stream Data" and "Utility Data" sheets and the optional "Options" sheet (names in column A, values in column B; a missing sheet gives `{}`), or the "Summary" sheet in the legacy workbook layout (units on row 2, data from row 4); a Summary sheet not in that layout, such as the report `export_excel` writes, raises `ValueError` saying so.
- `get_problem_from_csv`, `get_results_from_csv` (`csv.py`): CSV equivalents; accept a path or file object.
- `validate_stream_data`, `validate_utility_data` (`records.py`): normalise stream names and zones, drop unnamed utility rows. A list may mix dicts and `StreamSchema` or `UtilitySchema` records (read as the fields they were given); `None` and empty rows are skipped, and any other row raises `ValueError` naming the list and the row.
- `get_column_names_and_units`, `table_with_its_rows`, `periods_in_headers`, `problem_frame_from_sheet`, `summary_frame_from_sheet`, `problem_records_from_frame`, `target_records_from_frame` (`tabular.py`): shared table-to-record conversion.
- Both tables take every field of a stream or utility record that is one value: pressures, enthalpies, `fluid_name`, `fluid_phase` and `active` too, and a utility's `maximum_heat_flow` and `emission_factor`. `TEXT_COLUMNS` are those without a unit. The workbook template has a column for each (the heat flow for a stream's CP). [tabular.py:_HEADER_ALIASES]
- `parse_json`, `read_json`, `write_json` (`json.py`): UTF-8 JSON primitives; `read_json` takes a file with or without a byte-order mark (review finding 57).
- `load_workspace_bundle`, `save_workspace_bundle` (`workspace_bundles.py`): read and write a `PinchWorkspaceBundle` as JSON.
- `export_files` (`file_exports.py`): run a writer on a temporary directory and return `{name, content_base64}` entries.
- Subdirectories: none.

## Invariants
- Table values with a non-empty unit become `{"value": float | None, "unit": str}`; a non-numeric or boolean cell raises `ValueError`. A boolean cell under a blank unit is passed on as it is, and input validation refuses it where a number is read (`contracts/common.py:Number`). [tabular.py:problem_records_from_frame]
- Columns absent from a stream or utility table stay absent, so the input contract applies its defaults. [csv.py:_parse_csv_with_units] [workbook.py:_parse_sheet_with_units]
- Columns are matched by header text through aliases; with no recognised header, the fixed column order is used and a `UserWarning` is issued. Two columns for one field and period raise `ValueError`. [tabular.py:_map_header_row] [tabular.py:problem_frame_from_sheet]
- A utility table may hold its names alone, or with their units, and gives no utilities, where one name is recognised; any other table needs a data row. [tabular.py:table_with_its_rows]
- A blank `fluid_name`, `fluid_phase` or `active` is left out of its record. A text in `active` loses its spaces, and `1.0` and `0.0` are 1 and 0. [tabular.py:problem_records_from_frame]
- A column whose brackets hold one of the `period_ids` is that field in that period; the columns of a field become one value with its `values` in the order of the ids. The ids are those of `PROBLEM_PERIOD_IDS` in a workbook; the CSV reader takes them from the headers (`periods_in_headers`: several columns of a field, each with a text that holds no unit word, else they are refused with that reason) and writes `PROBLEM_PERIOD_IDS`. A period without its column, another unit in one period or a value blank in some periods raises `ValueError`; a `maximum_heat_flow` blank in some names the others in its `period_ids`. [tabular.py:_column_periods] [tabular.py:_join_periods]
- Degrees signs in units are replaced with `deg`. [tabular.py:get_column_names_and_units]
- A numeric column's unit is the units row's or, where that is blank or `-`, the one in brackets in its header (`Duty (MW)`). A bracketed text is a unit only when words of the module's own list cover all of it (`_ANY_CASE`, `_AS_WRITTEN`; `kW/m2K`, `kW m-2 K-1`, `Btu/(h ft2 F)`, `MWth`, `$/(kWh_e)`, `kgCO2/kWh`), all after the slash being a denominator and only a length having a power above one; at a comma or a semicolon its pieces are read one by one, and raw header text is never given to Pint. Over a blank units row: a unit of the field is used, with a `UserWarning` for a piece beside it that is not read (`kW, thousands`); another known unit (`kJ/kg K`) and `Mw` are passed on for input validation to refuse, where every piece is read; any other text with a letter of any script in it (`MW design`, `МВт`, `F1`, `EUR/MWh`, `kW (m2 K)^-1`) leaves the field's default unit, or that of its `INPUT_UNIT_*` option, with a `UserWarning`. Over a given one: `ValueError` naming the column and both units only when the whole text is a unit of the field that differs; else the units row's unit is used, with a `UserWarning` where the text holds a unit word. The symbol of a column (`_SYMBOL`: `Ts`, `Q`, `m·cp`) is passed over in silence. The units row is read as Pint reads it and, where that fails, from the same list; a word there that Pint takes for an angle or a ratio (a lone `deg`, `rad`, `ppm`, `%`) raises `ValueError`. `_split_header` is the one parser of a header's name and brackets; a bracket that is not closed holds the rest of the header, and one closed twice is read as closed once. [tabular.py:_column_unit] [tabular.py:_spelled_unit] [contracts/units.py:drops_a_word]
- An ignored stream column with no zone column beside it says in its warning that all streams go into one zone. [tabular.py:_map_header_row]
- A CSV file whose header is split by semicolons or tabs raises `ValueError` naming the delimiter. [csv.py:_refuse_other_delimiter]
- Table layout defaults: names row 0, units row 1, data from row 2 for problem tables; units row 2, data from row 4 for summaries. [csv.py:get_problem_from_csv] [csv.py:get_results_from_csv]
- A problem table's units row that holds a number under a recognised column is a data row: the load raises `ValueError` ("the table has no units row") rather than drop the first stream or utility (review finding 54). [tabular.py:_refuse_data_as_units]
- `TEXT_COLUMNS` stay text in CSV input, so leading zeros survive, and whatever the units row holds under them is ignored, as in a workbook (review finding 59). [csv.py:_parse_csv_with_units]
- An `Options` sheet keeps each cell's own type (an integer beside a float stays an integer, a boolean stays a boolean), and a cell for a list or dict option (`PROBLEM_PERIOD_IDS`, `HENS_SOLVER_OPTIONS_PDM`, ...) is read as a Python or JSON literal; text that does not parse stays text (review finding 58). [workbook.py:_parse_options_sheet] [workbook.py:_container_cell]
- Stream names have dots replaced by dashes and numeric names prefixed (`S`, or `Z` for zones); two different names in one zone that normalise to the same name raise `ValueError`, as do two different zone names that do ("Unit 1.0" and "Unit 1-0"; review finding 56); exact duplicates are not rejected here; empty rows are dropped and a missing name becomes `S<n>`. Missing zones inherit the previous zone, defaulting to "Process Zone". [records.py:validate_stream_data]
- Summary `degree_of_integration` is multiplied by 100 and `pinch_temp` is split on `;` into cold and hot temperatures. [tabular.py:_summary_field_data] [tabular.py:_parse_temp_pinch]
- A bare `.json` file name that does not exist locally and matches a packaged sample case is read from the package. [problem_sources.py:_packaged_sample_case_name]
- `load_problem_source_from_files` accepts only role sets `["problem"]` or `["streams", "utilities"]`, and writes each file under its base name in a per-role folder. [problem_sources.py:load_problem_source_from_files]
- Layering: this package may import only `adapters`, `contracts`, `domain` and `resources`. [tests/architecture/test_dependency_rules.py:LAYER_ALLOWED_ROOTS]

## Side Effects
- Reads files given by path or file object, via pandas and `Path.read_text`. [csv.py:_parse_csv_with_units] [workbook.py:_parse_sheet_with_units] [json.py:read_json]
- Writes JSON when `output_json` is a string. [csv.py:get_problem_from_csv] [workbook.py:get_problem_from_excel]
- `save_workspace_bundle` creates parent directories and writes the file; `write_json` writes without creating directories. [workspace_bundles.py:save_workspace_bundle] [json.py:write_json]
- Emits `UserWarning` for renamed, unnamed or unrecognised columns, names and rows. [records.py:validate_stream_data] [tabular.py:_map_header_row]
- Writes uploaded and exported files to a `TemporaryDirectory` that is removed on exit. [problem_sources.py:load_problem_source_from_files] [file_exports.py:export_files]
- Reads packaged sample cases through `OpenPinch.resources`. [problem_sources.py:load_packaged_sample_case]
- Excel reading needs a pandas Excel engine installed. A missing engine raises `ImportError` naming the package and the `dashboard` and `notebook` extras, or asking for a `.xlsx` save for `.xls` content. [workbook.py:_open_workbook]

## Verification
- Run: `uv run --no-sync pytest tests/adapters`
