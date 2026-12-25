Capability Matrix
=================

.. list-table::
   :header-rows: 1
   :widths: 23 35 22 20

   * - Capability
     - Public surface
     - Typical result
     - Dependency
   * - Direct and Total Site heat integration
     - ``problem.target.direct_heat_integration()``,
       ``total_site_heat_integration()``, ``all_heat_integration()``
     - utility, recovery, Pinch, and site targets
     - base
   * - Multiperiod heat integration
     - ``problem.target.all_periods.*``
     - ordered period outputs and weighted summaries
     - base
   * - Inverse heat-recovery ``dt_min`` targeting
     - ``problem.target.heat_recovery_dt_min()`` and its
       ``all_periods`` mirror
     - non-mutating equivalent global ``dt_min`` with thermodynamic-limit evidence
     - base
   * - Variable heat-capacity streams
     - segmented mapping input through ``PinchProblem``
     - one physical stream with ordered thermal segments
     - base
   * - Heat Pump and refrigeration
     - named Carnot, vapour-compression, and MVR target methods;
       explicit target-owned performance-map generation
     - bounded targets, typed failure diagnostics, costs, graphs, and versioned
       plain maps
     - CoolProp default; optional TESPy through ``openpinch[tespy]``
   * - Refrigerant screening
     - ``problem.target.hpr_refrigerant_screen()`` on a Carnot target or
       explicit levels
     - non-mutating fluid sets per single-stage, parallel, cascade and VC+MVR
       layout, with each stage's verdict, saturation pressures, pressure ratio
       and suction volumetric heating capacity per fluid
     - CoolProp
   * - HPR load selection
     - ``problem.target.hpr_load_kinks()`` and its ``all_periods`` mirror
     - non-mutating list of net load profile vertices and the logical
       ``load_fraction`` values at steps and steepening kinks
     - base
   * - Multiperiod HPR design
     - independent ``problem.target.all_periods`` replay or scalar targeting
       with ``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``
     - independent period targets or one shared design with aligned period and
       weighted evidence
     - CoolProp and Carnot shared design; TESPy independent replay only
   * - Brayton
     - ``brayton_heat_pump()``, ``brayton_refrigeration()``
     - unavailable; rejected before preparation
     - no execution supported
   * - Utility placement
     - ``problem.target.utility_placement()`` and all-period mirror
     - optimized case with shared utility placement evidence
     - base
   * - Process MVR
     - ``problem.components.add_process_mvr()`` for direct process MVR;
       ``problem.target.mvr_heat_pump()`` for optimized VC+MVR
     - replacement streams, stage/work evidence, or bounded optimized target
     - base (CoolProp)
   * - Area/cost, exergy, and energy transfer
     - named ``problem.target`` enrichment methods
     - enriched target and graph families
     - base; figures need plotly (``openpinch[notebook]`` or
       ``openpinch[dashboard]``)
   * - Organic Rankine Cycle
     - ``problem.target.carnot_orc()``, ``organic_rankine_cycle()`` and
       their ``all_periods`` mirrors
     - ORC work target and GCC and net load graphs with the ORC
     - base (CoolProp)
   * - Residual utility
     - ``problem.residual_utility(...)``, ``with_utilities_from(...)`` and
       ``base_target=`` on the heat integration methods
     - utility left after an earlier target is applied
     - base
   * - Cogeneration
     - default and named turbine-model target methods
     - work and efficiency targets
     - base
   * - HEN synthesis
     - named ``problem.design`` methods and design-result view
     - ranked networks, selected network, utilities, and grid
     - HEN solver
   * - Heat pump network design
     - ``problem.with_heat_pump_streams(...)``,
       ``design.heat_exchanger_network(heat_pump=..., heat_pump_cost=...)``
     - networks ranked with and without the heat pump, the machine freed on
       its network
     - HEN solver
   * - Site network design
     - ``design.total_site_heat_exchanger_network(levels="given" | "placed")``
     - one network for a site, priced by the site utility balance
     - HEN solver
   * - Network retrofit
     - ``design.retrofit(...)``, ``design.retrofit_heat_pumps(...)``
     - the best design for each number of changes, with net annual benefit
       and payback
     - HEN solver
   * - Named scenarios and case batches
     - ``workspace.scenario()``, ``workspace.cases(...)``
     - ordered per-case results and comparisons
     - method-specific
   * - Reports, plots, and exports
     - cached observation plus explicit output methods
     - frames, mappings, reports, figures, files, dashboard
     - output-specific
   * - Packaged learning assets
     - ``OpenPinch.resources`` and ``openpinch notebook``
     - sample cases and twenty-three clean notebooks
     - base; optional profiles as declared

All workflow classes and accessors in this matrix are supported package
surfaces. Contributor analysis modules remain implementation owners rather than
alternative process-engineer entry points.

See :doc:`../examples/tutorial-coverage-map` for exact operation coverage.

Method contracts
----------------

This generated inventory is checked against the immutable internal catalog and
public accessors. Specialized methods keep their existing execution semantics.

.. csv-table::
   :file: ../_data/analysis-methods.csv
   :header-rows: 1

See :doc:`analysis-migration` for observation ownership and period chaining, and
:doc:`../developer/adding-analysis-methods` for the contributor contract.
