Input Formats and Validation
============================

Purpose
-------

Use this guide to choose the right input shape and understand where validation
fits before targeting begins.

Prerequisites
-------------

Start with :doc:`first-solve-python` if you have not run a packaged sample
case yet. Transport schemas are available from ``OpenPinch.contracts.input``
when an integration needs explicit model validation.

Sample Case
-----------

Use ``basic_pinch.json`` for first validation checks and
``crude_preheat_train_multiperiod.json`` when you need named operating
periods.

Runnable Workflow
-----------------

Wrapper-based validation:

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("basic_pinch.json")
   validation = problem.validation_report()
   input_data = problem.validate()

The constructor raises ``ValueError`` on invalid input, so ``validation_report``
on a problem only reports warnings. To check input that may be invalid, ask for
the report without building a problem. It takes every source the constructor
takes and does not raise for bad input:

.. code-block:: python

   report = PinchProblem.source_validation_report("basic_pinch.json")
   for issue in report.issues:
       print(issue.severity, issue.path, issue.message)

Schema-first validation:

.. code-block:: python

   from OpenPinch.contracts.input import TargetInput

   source_data = {
       "streams": [
           {
               "name": "Hot feed",
               "zone": "Process",
               "t_supply": 180.0,
               "t_target": 80.0,
               "heat_flow": 1000.0,
           },
       ],
       "utilities": [],
   }
   input_data = TargetInput.model_validate(source_data)

Expected Output
---------------

``validate`` returns typed input data and ``TargetInput.model_validate`` does so
before any ``Zone`` hierarchy is prepared. ``source_validation_report`` returns a
structured report whose ``valid`` is true only if the constructor accepts the
source, so input that passes the checks is also prepared once and discarded.
A source that cannot be read or prepared is one error issue with an empty path.
Input data can be structurally valid and still produce warnings about unusual
thermal assumptions.

Supported Source Shapes
-----------------------

``PinchProblem`` and ``PinchWorkspace`` accept:

- packaged sample-case names such as ``basic_pinch.json``
- JSON files
- Excel workbooks (``.xlsx``, ``.xlsb`` and ``.xlsm``); reading them needs
  ``openpinch[notebook]`` or ``openpinch[dashboard]``. A legacy ``.xls``
  workbook is rejected, so save it as ``.xlsx`` first
- CSV directories containing ``streams.csv`` and ``utilities.csv``
- ``(streams_csv, utilities_csv)`` tuples
- ``TargetInput`` instances
- plain mappings that already match the case-input structure

Workbook and CSV Tables
-----------------------

A ``Stream Data`` or ``Utility Data`` table (a worksheet or a CSV file) has a
header row, a units row and then one row per stream or utility. Columns are
matched by their header, so they can come in any order. Each field accepts its
own name and common spellings; case, spaces and underscores are ignored:

- ``zone`` (``Process Zone``, ``Subsystem``), ``name`` (``Stream``, or ``Utility`` in a
  utility table), and ``type`` (utilities only);
- ``t_supply`` (``TS``, ``Supply temperature``) and ``t_target`` (``TT``,
  ``Target temperature``);
- ``heat_flow`` (``ΔH``, ``Duty``), ``heat_capacity_flowrate`` (``CP``,
  streams only, used for the heat flow when it is not given), ``dt_cont``
  (``ΔTcont``), ``htc`` and
  ``price`` (utilities only). A utility's ``heat_flow`` is not read, and a warning
  says so: give ``maximum_heat_flow`` (``Maximum duty``) to limit it. A utility
  given no price is priced at
  ``COSTING_UTILITY_PRICE`` (100 $/MWh by default), with one warning that
  names it and that price. A case given no utilities at all gets a default
  hot utility ``HU`` and cold utility ``CU`` at that same price, and this
  does not warn: give the utilities and their prices whenever the costs
  matter. Its utility table then holds the column names alone;
- ``h_supply`` (``Supply enthalpy``) and ``h_target`` (``Target enthalpy``), which a
  condenser or a boiler at one temperature needs (see `Canonical Input Fields`_),
  ``p_supply`` (``Supply pressure``), ``p_target`` (``Target pressure``),
  ``fluid_name`` (``Fluid``, a CoolProp name such as ``Water``), ``fluid_phase``
  and ``active`` (``TRUE`` or ``FALSE``; a blank cell is ``TRUE``).

A column's unit comes from the units row or, where that is blank, from brackets
in its header: ``Duty (MW)``. When both are given they must agree. A text in
brackets counts as a unit only when all of it is made of known unit words, as in
``kW/m2K``, ``kW/m2 deg. C``, ``kW K-1`` and ``MMBtu/h``; a pressure is absolute,
in ``bar`` or ``bara``, ``psi`` or ``psia``, and no gauge pressure is read. At a comma or a
semicolon the pieces are read one by one (``Q, MW``). Anything else, as in
``MW design``, ``1000 kW`` or ``EUR/MWh``, is no unit: the units row's or the
default unit is taken, and a warning names the text and that unit. A symbol such
as ``Ts``, and over a given units row a text without a unit word, is ignored. An
angle or a ratio in a unit, as in ``kW*deg/K``, is an error in the units row and
in a JSON case.
CSV cells are split by commas; a file split by semicolons or tabs is an error. A
blank zone cell repeats the zone of the row above.

A case with several periods has a column for each, with the name of the period in
brackets after the field. Any field with a unit may have them, except a utility's
emission factor, which is one value for the year, and a field that is the same in every
period keeps one column. This is a ``streams.csv`` with two periods, in which C needs
1,500 kW and then 1,800:

.. code-block:: text

   Zone,Name,Supply temperature,Target temperature,Duty [normal],Duty [high]
   ,,degC,degC,kW,kW
   Plant,H,200,100,1000,1000
   Plant,C,50,150,1500,1800

A workbook lists the periods in its ``Options`` sheet, ``PROBLEM_PERIOD_IDS`` =
``['normal', 'high']``; a text in brackets that is not listed there is read as a unit.
CSV files have no options, so there the columns name the periods, in their order: two or
more columns of one field whose brackets hold no word of a unit. ``Case A`` and ``hot``
are such names; ``Case C`` and ``hour 1`` are not, nor is the single letter of a symbol
(``T``, ``Q``, ``H``, ``h``, ``U`` or ``k``), and they are an error there. A unit may
stand beside the period, ``Duty (MW) [high]``, and is the same in every period. Every
period needs its column, and a value in one period is given in all; only a utility's
``maximum_heat_flow`` may be blank in some, where there is then no limit. Whatever the
source, a case that names several periods while no stream, utility or load differs
between them loads with a warning.

A column with an unrecognised header is ignored with a warning, and two
columns for the same field and period are an error. A header row with no recognised name
falls back to the fixed order ``zone, name, t_supply, t_target, heat_flow,
dt_cont, htc`` for streams and ``name, type, t_supply, t_target, dt_cont,
price, htc, heat_flow`` for utilities, with a warning. Blank rows and rows of
blank cells are skipped.

Units for Bare Numbers
----------------------

A number given without a unit is read in OpenPinch's own unit. When a whole
case is in other units, name them once in ``options`` instead of on every
value:

.. code-block:: python

   case = {
       "streams": [
           {
               "zone": "Process",
               "name": "Hot feed",
               "t_supply": 356.0,
               "t_target": 176.0,
               "heat_flow": 1000.0,
           },
       ],
       "options": {
           "INPUT_UNIT_TEMPERATURE": "degF",
           "INPUT_UNIT_DELTA_T": "delta_degF",
           "INPUT_UNIT_PRICE": "$/GJ",
       },
   }
   in_fahrenheit = PinchProblem(case)
   print(in_fahrenheit.hot_streams[0].supply_temperature)  # 180 degC

.. list-table::
   :header-rows: 1

   * - Option
     - Default
     - Read for
   * - ``INPUT_UNIT_TEMPERATURE``
     - ``degC``
     - supply and target temperatures
   * - ``INPUT_UNIT_DELTA_T``
     - ``delta_degC``
     - ``dt_cont``
   * - ``INPUT_UNIT_HEAT_FLOW``
     - ``kW``
     - duties, also a heat pump's ``load_duty`` and ``period_loads`` in a call
   * - ``INPUT_UNIT_HTC``
     - ``kW/m^2/delta_degC``
     - film heat transfer coefficients
   * - ``INPUT_UNIT_PRICE``
     - ``$/MWh``
     - utility prices
   * - ``INPUT_UNIT_PRESSURE``, ``INPUT_UNIT_ENTHALPY``
     - ``kPa``, ``kJ/kg``
     - stream and utility states

A bare ``heat_capacity_flowrate`` is in the duty unit over the ``dt_cont`` unit:
``MW/delta_degC`` in a case with duties in MW.

A unit written on a value, or in a table's units row, always wins. These
options do not touch the values OpenPinch fills in or other options, which
keep the units :doc:`../api/configuration-options` gives: a stream or utility
with no ``dt_cont`` takes ``THERMAL_DT_CONT`` in K and one with no ``htc``
takes ``THERMAL_HTC`` (1.0 kW/m²K), whatever ``INPUT_UNIT_HTC`` says.

``REPORTING_DEBUG_ENABLED`` adds warnings on loading that are usually noise,
such as streams renamed because two share a name. Turn it on when a loaded
case does not look like your data.

Naming the Site and its Periods
-------------------------------

``project_name`` names the top zone. ``PROBLEM_TOP_ZONE_NAME`` overrides it and
``PROBLEM_TOP_ZONE_IDENTIFIER`` sets its type (``Site`` by default; a
``Community`` or ``Region`` holds several sites, a ``Process Zone`` is a single
process). In a case with several periods ``PROBLEM_PERIOD_IDS`` lists their
names in the order of every ``values`` list and ``PROBLEM_PERIOD_WEIGHTS`` the
share of the year of each. ``problem.with_periods()`` writes both for you. The
weights are those of every value: other ``weights`` beside one value are refused.

A stream's ``zone`` names its process, and ``/`` leads into it: ``A/Digester``
is the zone Digester of the process A. The site's own name may come first,
with or without a ``zone_tree``: in the site Site, ``Site/A`` is the process A.
Without a tree, write it on every label or on none. If only some labels have
it, it is read as a process with the site's name, with a warning.

Streams on the top zone itself (``"zone": "Site"``) are together one process
of that name, so they exchange heat with each other. See
:doc:`zonal-and-total-site-workflows` for streams on a zone further down.

Canonical Input Fields
----------------------

Structured process-stream, segment, and temperature-profile mappings reject
unknown fields. Process streams use ``name`` and
``heat_capacity_flowrate`` as their canonical field names. Retired spellings
such as ``stream_name``, ``heat_capacity_flow_rate``, and
``flow_heat_capacity`` are invalid inputs and are not migrated.

An ordinary stream gives either ``heat_flow`` or ``heat_capacity_flowrate``
(CP, ``kW/K`` by default). Without ``heat_flow``, the heat flow is
CP x abs(``t_supply`` - ``t_target``), so it is positive for hot and cold
streams alike. When both are given they must agree to within 0.01 percent,
or validation reports an error on ``heat_capacity_flowrate``.

A stream that changes phase at one temperature (``t_supply`` equal to
``t_target``) gives ``heat_flow`` and the ``h_supply`` and ``h_target`` that
say which way it runs: falling for a condenser (a hot stream), rising for a
boiler (a cold one). It is widened by ``THERMAL_DT_PHASE_CHANGE`` that way,
with the same duty. Without the enthalpies it is an error.

A ``Hot`` utility cools from ``t_supply`` to ``t_target`` and a ``Cold``
utility warms; one whose temperatures run the other way is an error. A
``Both`` utility runs either way.

Variable Heat-Capacity Streams
------------------------------

Structured Python and JSON inputs can describe one physical stream with an
ordered piecewise thermal profile. The prepared problem retains one parent
``Stream``; its internal child records are used for interval, area, and network
calculations.

Every ``Value`` exposed by a prepared parent or child segment is a read-only
view. Change domain state by assigning the stream property, calling
``set_value_attr_at_idx(...)``, or using ``update_segment(...)`` and
``update_segments(...)``. These APIs validate a mutable candidate and commit
the complete change transactionally.

Explicit segment input supplies each piece in physical traversal order. Every
segment target temperature must equal the next segment supply temperature.
OpenPinch preserves this order and rejects gaps, overlaps, reversals, and
non-positive segment duties or heat-transfer coefficients.

With several periods, a process stream may be off in one of them. Give every
segment a heat flow of 0 in that period, or every point of a profile the same
cumulative heat, and keep its temperatures. The stream then takes no part in
that period, as a stream written in one line with a heat flow of 0: it adds
nothing to the targets, and a network's units on it rest. One segment alone may
rest too, as the superheat of a vapour that arrives saturated in one period: a
design then takes the stream in at its first segment with heat, and out at its
last. A segment between two others that rests leaves a gap in temperature; the
design lets the one before it reach over the gap, which is on the safe side
and small where the gap is a phase change. A utility needs its shape in every
period. Leave out a stream without heat in any period: targets
take it, but a network over all periods needs a unit on every stream.

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem(
       {
           "streams": [
               {
                   "zone": "Site",
                   "name": "Variable CP feed",
                   "segments": [
                       {
                           "t_supply": 180.0,
                           "t_target": 140.0,
                           "heat_flow": 60.0,
                           "htc": 1.5,
                       },
                       {
                           "t_supply": 140.0,
                           "t_target": 80.0,
                           "heat_flow": 150.0,
                           "htc": 0.9,
                       },
                   ],
               }
           ],
           "utilities": [],
       },
       project_name="Site",
   )

A temperature--cumulative-heat profile is an alternative nested input. Its
points are authoritative: OpenPinch infers parent endpoints and duty, and
validates any duplicated parent values instead of rescaling the profile.
Cumulative heat must increase strictly. Temperature plateaus follow the
existing minimum sensible-temperature-span convention, while reversals are
rejected before linearisation.

.. code-block:: python

   stream_input = {
       "zone": "Site",
       "name": "Calculated profile",
       "profile": {
           "points": [
               {"temperature": 180.0, "cumulative_heat": 0.0},
               {"temperature": 140.0, "cumulative_heat": 60.0},
               {"temperature": 80.0, "cumulative_heat": 210.0},
           ],
           "linearisation_tolerance": 0.01,
       },
   }

Nested profiles are supported by Python objects, JSON, and workspace inputs.
Flat CSV and Excel stream rows remain unchanged and are never grouped by name
or adjacent temperatures.

Segmented Utilities and Prices
------------------------------

Structured utility inputs accept the same mutually exclusive ``segments`` or
``profile`` shapes. Explicit segments may each provide a different ``price``.
A segment price overrides the parent utility price; the parent price fills any
missing child price, and the existing utility default applies when neither is
provided. The prepared utility remains one parent stream, whose displayed
price is the duty-weighted effective value.

.. code-block:: python

   segmented_steam = {
       "name": "Segmented steam",
       "type": "Hot",
       "price": 40.0,
       "segments": [
           {
               "t_supply": 250.0,
               "t_target": 220.0,
               "heat_flow": 50.0,
               "price": 20.0,
           },
           {
               "t_supply": 220.0,
               "t_target": 180.0,
               "heat_flow": 100.0,
           },
       ],
   }

Here the first segment costs 20 per energy unit and the second inherits 40.
Temperature--heat ``profile`` input deliberately accepts one parent/default
price only; use explicit segments when interval prices differ.

How utility prices are charged
------------------------------

Only net heating and cooling are charged, as in Total Site targeting. A hot
utility costs its own price. Every heat a cold utility takes ends at
ambient, so it is charged at the price of the cheapest utility that
rejects to ambient: of the cold utilities that start between
``ENV_TEMPERATURE`` (15 degC by default) and 30 K above it, or 45 degC in
weather colder than 15 (cooling water and air, not steam or hot water mains),
the cheapest whose price is not a credit; with none, the warmest cold utility
that starts below ambient (cooling water colder than the ambient given); with
none either, the default ``CU``. A warning says so when that
assumed utility sets the price for another cold utility; a lone cold utility
below ambient keeps its own price, so the assumption changes no cost and is
not warned (set ``ENV_TEMPERATURE`` if it is refrigeration). Air at 1 $/MWh beside
cooling water at 5 sets the price at 1; heat the water takes costs 5. When that utility has a
``maximum_heat_flow`` below the cooling the processes need in a period
(each at its own heat recovery), heat beyond it leaves through the cheapest
utility without a limit that rejects to ambient (or, with none, the default
``CU``), whose price is then the price at the margin. They keep their own
price. A limit the processes do not reach changes no price. With a heat pump or
refrigerator the limit is held against the cooling the case needs with the
machine in place, its reject counted and the heat it takes left out: a heat pump
that brings the processes back under the limit is billed, and chosen, at the
price within it, as its residual case is.
Any other cold utility above ambient costs the price at the margin: raising
steam is not a cost in itself, and steam no
one uses is vented or condensed on cooling water. Steam that another
process uses saves its import, which the site utility balance of a total
site design accounts for. A negative price on steam raising is a credit
for exporting it, a neighbour being taken to buy it: the steam raised
beyond what the scope uses on that level earns it, in targets, process
designs and site designs alike. On a ``Both`` main with such a price, the
steam a scope draws from the main costs the credit's size (a negative
emission factor counted at its size), as the sale it gives up: the steam
it uses beyond what it raises pays the credit, and steam used up to what
it raises nets to nothing (the user, 2026-12-21). A cold utility alone at its level exports
all it raises; the site balance credits only the steam a level dumps, never
more than the processes raise there. A cold utility below ambient is
refrigeration, and in weather colder than 15 degC so is one that starts below
15 degC and is colder and dearer than the cooling water or air: it
costs its own price for the work, plus the ambient price on the heat it
takes and that work, the work per unit of heat being its price over
``COSTING_HPR_ELE_PRICE``. The prices are applied per period, and the input
``price`` is kept as given.

Every result's provenance names the utility taken to set the cooling price
and that price, period by period, in
``result.provenance.effective_settings["AMBIENT_SINK"]``. A warning says when
the choice rests on an assumption: no cold utility at or above
``ENV_TEMPERATURE`` (set it to your site's ambient) or a capped sink whose
excess leaves through the default ``CU``.

Interpretation
--------------

Choose the source shape by ownership:

- Use packaged sample cases for learning and regression examples.
- Use JSON for version-controlled studies.
- Use workbooks when the source of truth is spreadsheet-oriented.
- Use CSV bundles when streams and utilities originate from separate tabular
  exports.
- Use schema-first Python inputs when another system constructs cases in
  memory.

Configuration belongs in ``TargetInput.options`` and is materialized as a
runtime ``Configuration`` object on prepared zones. Use
``configuration_options()`` (``from OpenPinch.presentation.configuration import
configuration_options``) to discover
supported option keys.

Consuming HPR Performance Maps
------------------------------

HPR performance maps use a separate, versioned JSON contract rather than the
case-input schema. Version ``1.0`` fixes temperatures to ``degC`` and thermal
duties and electrical power to ``kW``. It includes only active points, so
``0 < load_fraction <= 1`` and ``electric_power > 0``; an optimization package
owns the off state.

For every point::

   q_sink = q_source + motor_efficiency * electric_power

``motor_efficiency`` is a map field set by the map request. A request that
leaves it out takes the target's (``HPR_ETA_MOTOR``, default 0.95, for a
CoolProp vapour compression target), so ``electric_power`` is the target's
electrical power, with the motor losses leaving the cycle. At 1.0
``electric_power`` is compressor shaft power.

The useful duty depends on the operating mode::

   heat_pump:    q_useful = q_sink,   COP = q_sink / electric_power
   refrigeration: q_useful = q_source, COP = q_source / electric_power

The useful duty must also equal ``load_fraction * reference_capacity``. The
``energy_balance_tolerance`` applies to duty and COP identities, while
``temperature_match_tolerance`` is reserved for matching map temperatures to
downstream thermal nodes. They are distinct quantities and consumers should not
combine them.

Read the committed schema or examples as detached plain mappings:

.. code-block:: python

   from OpenPinch.contracts.hpr_performance_map import HprPerformanceMap
   from OpenPinch.resources import (
       load_hpr_performance_map_contract_resource,
   )

   payload = load_hpr_performance_map_contract_resource(
       "heat-pump-1.0.json"
   )
   performance_map = HprPerformanceMap.model_validate(payload)
   plain_json_data = performance_map.model_dump(mode="json")

The catalog also contains ``refrigeration-1.0.json`` and
``schema-1.0.json``. These resources work from an installed wheel and do not
assume an unpacked source checkout. The contract validates data only: it does
not run CoolProp or TESPy, construct a Pyomo model, invoke HiGHS, or import
OpenUtility.

Next Steps
----------

- :doc:`../api/schemas-and-config` for typed schema and option details.
- :doc:`../api/service-layer` for the preparation boundary.
- :doc:`zonal-and-total-site-workflows` when your input has a zone tree.
