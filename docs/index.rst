OpenPinch Guide
===============

OpenPinch is a Python toolkit for Pinch Analysis, inverse heat-recovery
``dt_min``
targeting, Total Site heat integration, graph interpretation, Heat Pump and
refrigeration screening, exergy post-processing, cogeneration targeting, and
heat exchanger network synthesis.
It is built for engineers and researchers who need reproducible thermal
targeting workflows in scripts, notebooks, and applications.

OpenPinch exposes ``PinchProblem`` and ``PinchWorkspace`` as its package-root
process-engineer workflows. Named target and design methods execute analyses;
read, report, plot, and export methods consume prepared or cached state.

The published CLI is intentionally narrow: ``openpinch notebook`` copies the
packaged notebook series and ``openpinch schema`` writes the contract JSON
Schemas, while solving, validation, graph export, Excel export, and advanced
targeting all happen in Python.

Start Here
----------

I want to solve a case
   Start with :doc:`getting-started`, then use
   :doc:`guides/first-solve-python` for the main Python workflow or
   :doc:`examples/notebook-series` for packaged examples.

I need to understand the method
   Start with :doc:`overview/what-is-openpinch`, then read
   :doc:`fundamentals/pinch-analysis`,
   :doc:`fundamentals/direct-vs-indirect-integration`, and
   :doc:`fundamentals/graphs-and-interpretation`.

I know the required process heat recovery
   Use :doc:`guides/heat-recovery-dt-min` to calculate its
   equivalent global ``dt_min`` and understand the thermodynamic-limit checks.

I want a heat pump, a power cycle or a network
   Use :doc:`guides/heat-pump-workflows` to target a heat pump or
   refrigeration, :doc:`guides/organic-rankine-cycles` for power from surplus
   heat, :doc:`guides/heat-exchanger-network-synthesis` to design a network,
   :doc:`guides/heat-pumps-in-network-design` to design one around a heat
   pump, and :doc:`guides/site-network-design` or
   :doc:`guides/network-retrofit` for a site or an existing network.

I am building a reusable study
   Start with :doc:`api/package-root` and :doc:`developer/architecture`.
   The contributor reference in :doc:`api/index` documents implementation owners for
   contributors.

What OpenPinch Covers
---------------------

- direct process Pinch Analysis and indirect Total Site targeting
- inverse global ``dt_min`` targeting from a specified process heat recovery
- hierarchical zone modeling from unit operation through process zone and
  site to community and region scale
- Composite Curve, Grand Composite Curve, Total Site profile, and SUGCC graphs
- JSON, Excel, CSV-bundle, schema-first, and packaged sample-case inputs
- structured variable-heat-capacity streams with one physical parent identity
  and ordered piecewise thermal segments
- Heat Pump and refrigeration screening, including simulated-cycle backends
- direct gas/vapour MVR process-component studies
- exergy, cogeneration and Organic Rankine Cycle targeting on solved thermal
  targets
- area, unit-count and capital cost targets, and energy-transfer analysis
- balanced-composite thermodynamic utility placement optimisation
- heat exchanger network synthesis through the ``problem.design`` accessor

The documentation is organized as a manual first and an internal reference second:
overview pages help you choose a workflow, fundamentals explain the method,
guides provide runnable tasks, examples map packaged assets to decisions, and
API pages distinguish the supported workflow facade from contributor-owned
implementation modules.

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   getting-started
   overview/index
   fundamentals/index
   guides/index
   api/index
   examples/index
   release-notes
   developer/index
