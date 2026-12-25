Notebook Series
===============

The packaged series teaches the public :class:`OpenPinch.PinchProblem` and
:class:`OpenPinch.PinchWorkspace` experience. Code cells use package-root
imports (the heat pump notebooks also import the HPR contract and reporting
modules), contain no stored outputs, and declare one honest execution profile.

Every notebook follows the same lifecycle: prepare the study, run one named
engineering method, then inspect the cached results. Observation cells read
results only and never launch analysis. Arguments on a method call apply to
that analysis; stored configuration is only the fallback when an argument is
omitted. Each notebook ends with what its figures mean, and the notebook
tests check those figures against the run. The sample data ships with
OpenPinch, so the notebooks run without path setup; read the named inputs and
assumptions before substituting plant data.

Getting the Notebooks
---------------------

Copy the series into a working directory with ``openpinch notebook -o
notebooks`` (see :doc:`../guides/cli`). List the packaged notebooks and sample
cases from Python:

.. code-block:: python

   from OpenPinch.resources import (
       list_notebooks,
       list_sample_cases,
       notebook_metadata,
       sample_case_metadata,
   )

   print(list_sample_cases())
   print(list_notebooks())

The sample cases are described in :doc:`sample-cases`.

Core and Intermediate
---------------------

1. ``01_first_solve_and_core_curves.ipynb`` -- first solve, cached results,
   reports, and core curves (``base``).
2. ``02_focused_direct_and_total_site.ipynb`` -- focused direct, inverse
   threshold-problem global ``dt_min``, indirect, and Total Site analysis, including
   the positive thermodynamic-limit boundary, frozen result fields, and
   non-mutation check (``base``).
3. ``03_multisegment_streams.ipynb`` -- piecewise stream input, and what a
   target loses when the segments are averaged (``base``).
4. ``04_workspace_cases_and_scenarios.ipynb`` -- cases, scenarios, batches,
   configuration fallback, and comparison (``base``).
5. ``05_workspace_persistence.ipynb`` -- load, validation, case data, and
   bundle persistence (``base``).
6. ``06_multiperiod_heat_integration.ipynb`` -- ordered period targeting,
   scalar and mapped equivalent global ``dt_min`` requests, and weighted summaries
   (``base``).
7. ``07_area_cost_and_exergy.ipynb`` -- area, cost and exergy targets, and the
   approach temperature that costs least (``base``).
8. ``08_carnot_heat_pump_and_refrigeration.ipynb`` -- one-stage Carnot
   heat-pump and refrigeration targets and what they do to the bill, plots, a natural-refrigerant screen at
   the heat pump's levels, and residual utility placement (``slow-hpr``).
9. ``09_vapour_compression.ipynb`` -- a water heat pump targeted with CoolProp
   and with TESPy (optional), target-owned performance maps and their
   plain-data export, and ammonia refrigeration (``slow-hpr``).
10. ``10_multiperiod_heat_pumps.ipynb`` -- three separate shared designs across
    ``turndown``, ``base``, and ``peak``: a Carnot and a water VC+MVR heat
    pump, and Carnot refrigeration on the sub-ambient dairy case, with the
    heat pump's work in each period (``slow-hpr``).
11. ``11_process_mvr_and_cascade.ipynb`` -- an evaporator train with and
    without process MVR, and one compressor, two MVR stages and three condensing levels
    compared on one load (``slow-hpr``).
12. ``12_cogeneration.ipynb`` -- default and named turbine models (``base``).
13. ``13_multiperiod_cogeneration.ipynb`` -- the turbine work of five models
    on the pulp mill, at full load and at turndown (``base``).
14. ``14_energy_transfer.ipynb`` -- site energy-transfer analysis and diagrams,
    and what wider approach temperatures cost the site (``base``).

HEN Design and Publication
--------------------------

15. ``15_hen_synthesis_and_selection.ipynb`` -- ranked HEN synthesis,
    selection, utilities, serialization, and grids (``solver``).
16. ``16_advanced_hen_methods.ipynb`` -- search depth followed live through a
    network record, pinch design (heuristic and MILP), thermal-derivative and
    evolution methods, and duty optimisation on a fixed network (``solver``).
17. ``17_multiperiod_hen_synthesis.ipynb`` -- one shared multiperiod HEN,
    designed on both periods, on their median and on one period alone, and
    with an area margin (``solver``).
18. ``18_results_plots_reports_exports.ipynb`` -- complete observation and
    explicit export/dashboard surfaces (``interactive``).
19. ``19_utility_placement_optimisation.ipynb`` -- entropy-based placement of
    four temperature-coupled isothermal hot/cold utility levels (no sensible
    levels) at Process and Site scope, replacement in a new case, and standard
    GCC and Total Site Profile plots (``base``).

Heat Pump Networks, Power, Sites and Retrofit
---------------------------------------------

20. ``20_heat_pump_network_design.ipynb`` -- a heat pump target written as
    streams, a network designed with and without the heat pump, the machine
    freed on the network against fixed, the network rated from its JSON, and
    a heat pump drawing on ambient air, each at one multiplier, one size and
    a bounded search (``solver``).
21. ``21_organic_rankine_cycles.ipynb`` -- ideal (Carnot) and simulated
    organic Rankine cycles on the surplus below the pinch, their curves, and
    separate against shared machines over two periods (``base``).
22. ``22_site_and_retrofit_network_design.ipynb`` -- one network for a site
    of several processes on its given and its placed utility levels, the
    retrofit of an existing network with relocation and tube inserts, heat
    pump targets on it, and the retrofit of a network a design returned
    (``solver``).
23. ``23_prices_objectives_and_carbon.ipynb`` -- one heat pump study ranked
    on least work, running cost, yearly cost and payback, then under a
    capital budget, three electricity prices and three carbon prices, and
    what power must be worth for a turbine or an ORC to pay (``slow-hpr``).
24. ``24_your_own_data.ipynb`` -- a case built from your own CSV tables and
    Excel workbook, with their units, the checks to make before trusting it,
    a steam main that both heats and takes heat, a capped utility and your
    own exchanger cost law (``base``).
25. ``25_heat_pumps_on_real_networks.ipynb`` -- a refrigerator freed on a
    dairy's network beside a forbidden match, one machine over two periods,
    a heat pump between a site's steam mains, and a heat pump added to an
    existing network at two electricity prices (``solver``).

Read the Notebooks Here
-----------------------

Each notebook is also a page of this site, with the tables and figures of a
run that was checked before a release. The copies ``openpinch notebook``
gives you have no outputs: run them to get your own.

.. toctree::
   :glob:
   :maxdepth: 1

   notebooks/*

Copy the Series
---------------

.. code-block:: bash

   openpinch notebook -o notebooks

Copy one notebook:

.. code-block:: bash

   openpinch notebook --name 01_first_solve_and_core_curves.ipynb -o notebooks/

Profiles
--------

Every notebook is executed by CI from a clean temporary directory. The
profile decides which CI lane runs it:

``base``
   Runs in the routine unit lane.

``slow-hpr``
   Heat pump notebooks with a longer numerical run; notebook 09 uses the
   ``tespy`` extra for one optional screen; executed in the dedicated ``notebooks-hpr`` lane.

``solver``
   Requires the HEN synthesis extras and an available solver; executed in the
   solver job on changes bound for ``main``.

``interactive``
   Includes explicit filesystem or dashboard side effects. It runs in the unit
   lane with the dashboard launch guarded while real plots and workbook
   exports execute.

The complete operation mapping and current profile policy are published in
:doc:`tutorial-coverage-map`.
