Internal Service Layer
======================

These modules are contributor implementation owners. Process-engineer code
uses :class:`OpenPinch.PinchProblem` or :class:`OpenPinch.PinchWorkspace`.
The service layer is the boundary between validated input data and the
prepared/solved in-memory model. It is the right integration surface when you
want more control than :class:`~OpenPinch.application.problem.PinchProblem`
provides but do not want to invoke individual low-level algorithms directly.

Layering
--------

The service stack is designed in three steps:

1. validate or receive typed request data
2. prepare the inputs into a :class:`~OpenPinch.domain.zone.Zone` hierarchy
3. dispatch direct, inverse-recovery, indirect, HPR, exergy, cogeneration, or
   area/cost targeting

Use Cases
---------

Use the service layer when you need to:

- develop repository applications that need more control than
  :class:`OpenPinch.PinchProblem` and :class:`OpenPinch.PinchWorkspace`
- prepare a zone hierarchy once and run multiple advanced studies against it
- inspect the prepared model before solving
- mutate a live prepared model with process components before rerunning targets
- bypass file handling entirely and work with typed inputs
- apply exergy or cogeneration as post-processing on already solved targets

Main Service Surface
--------------------

``OpenPinch.application.targeting`` holds the service functions; its members
are documented in :doc:`api-analysis`.

Inverse Heat-Recovery ``dt_min`` Service
----------------------------------------

``OpenPinch.application.workflows.heat_recovery_dt_min`` orchestrates the non-mutating
inverse target. It resolves direct-targeting zones and canonical periods,
normalizes requested heat flow, delegates deterministic bisection to
``OpenPinch.analysis.targeting.heat_recovery_dt_min``, and converts the result
to configured output units. The analysis module evaluates only detached
process-stream copies through the existing vectorized cascade; it does not run
utility allocation, graph construction, constant-enthalpy presentation work,
or an optimizer.

Application code should normally call
``problem.target.heat_recovery_dt_min(...)`` or its
``all_periods`` mirror. The concrete specialist contract remains at
``OpenPinch.contracts.heat_recovery_dt_min`` and is intentionally absent from the
package root.

The application functions below own public validation, scope and period
resolution, all-period ordering, and output-unit conversion. The lower-level
``solve_heat_recovery_dt_min(...)`` and
``evaluate_process_heat_recovery(...)`` functions in
``OpenPinch.analysis.targeting.heat_recovery_dt_min`` operate in canonical kW
and ``delta_degC`` and are contributor implementation details. The solver uses
the greatest-feasible plateau boundary for both interior and
thermodynamic-limit requests, including positive threshold-problem results.
It preserves exact finite shifted temperatures for the inverse-only cascade,
uses strict scalar and period-index validation at contributor boundaries, and
re-verifies both sides of the final bisection bracket before returning.
Ordinary targeting continues to use its established cascade grid.

.. autofunction:: OpenPinch.application.workflows.heat_recovery_dt_min.calculate_heat_recovery_dt_min
   :no-index:

.. autofunction:: OpenPinch.application.workflows.heat_recovery_dt_min.calculate_all_period_heat_recovery_dt_min
   :no-index:

Process-engineer examples and the full behavioral contract are in
:doc:`../guides/heat-recovery-dt-min`.

HPR Load Kinks Service
----------------------

``OpenPinch.application.workflows.hpr_load_kinks`` runs direct heat integration on an
isolated copy of the problem, classifies the vertices of the sink or source net
load profile with ``OpenPinch.analysis.heat_pumps.common.load_kinks``, and
converts the result to configured output units. Application code should
normally call ``problem.target.hpr_load_kinks(...)`` or its ``all_periods``
mirror.

.. autofunction:: OpenPinch.application.workflows.hpr_load_kinks.calculate_hpr_load_kinks
   :no-index:

.. autofunction:: OpenPinch.application.workflows.hpr_load_kinks.calculate_all_period_hpr_load_kinks
   :no-index:

Preparation Entry Point
-----------------------

The preparation stage is the key boundary between external inputs and the
internal model. It validates configuration choices, builds the zone tree,
applies ``dt_cont`` multipliers, instantiates process and utility streams, and
produces the ``Zone`` object consumed by the solver stack.

Period-valued inputs remain period-aware after preparation, but period selection does
not happen inside ``prepare_problem(...)``. Instead, the selected period is
applied later through the targeting-service ``args`` dictionaries or the higher
level ``problem.target.*(..., period_id=...)`` wrappers.

.. autofunction:: OpenPinch.application._problem.input.construction.prepare_problem
   :no-index:

Heat Exchanger Network Synthesis Entry
--------------------------------------

Heat exchanger network synthesis is problem-rooted. User code should normally
enter through ``PinchProblem.design``:

.. code-block:: python

   problem.design.heat_exchanger_network()
   problem.design.heat_exchanger_network(width=2, depth=3)
   problem.design.heat_exchanger_network(design_basis="all")
   problem.design.heat_exchanger_network(period_id="peak")
   problem.design.network_evolution((existing_network,))
   problem.design.optimise_duties(network, objective="cost")

The internal service entry point owns method dispatch and final result caching.
It dispatches to the same direct services exposed by the design accessor.
Each named method selects one workflow without a method-name string.

.. automodule:: OpenPinch.analysis.heat_exchanger_networks.service
   :members:
   :no-index:

The HEN synthesis package is intentionally method-oriented:

- ``targeting`` contains method-specific orchestration.
- ``execution`` contains settings, task builders, executor contracts,
  and fallback policy.
- ``results`` contains result assembly and seed lookup.
- ``reporting`` contains ranking, verification, and export helpers.
- ``solver`` contains optional-dependency checks, array adapters,
  backend calls, piecewise helpers, and pinch-design decomposition.
- ``extraction`` contains network extraction from solved models.
- ``duty_optimisation.py`` contains the duty optimisation used by
  ``design.optimise_duties``.
- ``models`` contains the equation/unit model layer for pinch design and
  stagewise models.

Network Grid Diagrams
---------------------

The presentation owner constructs a grid diagram from the selected heat
exchanger network:

.. code-block:: python

   from OpenPinch.presentation.network_grid.service import build_grid_diagram

   design = problem.results.design
   period_id = design.network.period_ids[0]
   diagram = build_grid_diagram(design.network, period_id=period_id)

The standalone service remains available for batch rendering one or more
:class:`~OpenPinch.domain.heat_exchanger_network.HeatExchangerNetwork`
objects, for example when displaying several ranked candidates.

.. automodule:: OpenPinch.presentation.network_grid.service
   :members:
   :no-index:

Network Controllability
-----------------------

Solved heat exchanger networks can also be screened for steady-state
controllability. The service treats process-stream outlet temperatures as
controlled outputs and practical bypass or utility-flow adjustments as
manipulated variables, then scores the resulting duty-normalised interaction
matrix.

For multiperiod networks, pass ``period_id`` to both diagram and
controllability services. OpenPinch does not silently select period zero.

.. code-block:: python

   from OpenPinch.analysis.heat_exchanger_networks.controllability import (
       quantify_heat_exchanger_network_controllability,
   )

   design = problem.results.design
   period_id = design.network.period_ids[0]
   assessment = quantify_heat_exchanger_network_controllability(
       design.network,
       period_id=period_id,
   )
   assessment.score
   assessment.components.rank

The score is a check for missing handles, not a ranking of designs and not a
dynamic closed-loop simulation. Use it to find a network whose outlets cannot
all be held: ``matrix_rank`` below ``outlet_count``, a ``conditioning`` of 0,
or a diagnostic that names outlets without a spare actuator. A small difference
in score between two networks says nothing about which one is better to control.

``outlet_count`` is the number of process-stream outlets the score is taken
over. The streams of a heat pump or refrigerator recorded in the network
(``network.heat_pumps``) are not among them, since the machine sets their
outlets itself; its exchangers still count as handles on the process streams
they serve. A handle is spare only when every outlet can still be held without
it.

.. automodule:: OpenPinch.analysis.heat_exchanger_networks.controllability
   :members:
   :no-index:

Typical Preparation and Solve Pattern
-------------------------------------

.. code-block:: python

   from OpenPinch.contracts.input import TargetInput
   from OpenPinch.application.targeting import (
       data_preprocessing_service,
       direct_heat_integration_service,
       indirect_heat_integration_service,
   )

   source_data = {"streams": [...], "utilities": [...]}
   input_data = TargetInput.model_validate(source_data)
   zone = data_preprocessing_service(input_data, project_name="Example")

   direct_heat_integration_service(zone, {"period_id": "peak"})
   indirect_heat_integration_service(zone, {"period_id": "peak"})

Each targeting service mutates the prepared zone in place, records the
requested period metadata on the zone, and adds or refreshes the corresponding
target model.

The exergy and cogeneration services enrich one target for the requested
period: the one of ``base_target_type``, or else the zone's own heat target,
Total Site for a site, community or region of several zones and Direct for any
other zone, which they solve when it is missing.

Application Facade
------------------

The supported orchestration facade is documented in :doc:`pinchproblem` and
:doc:`pinchworkspace`.

Choosing Between Interfaces
---------------------------

- Use :class:`OpenPinch.PinchProblem` for supported application
  integration.
- Use ``problem.components.add_process_mvr(...)`` when the study needs direct
  gas/vapour MVR stream replacement before ordinary target reruns.
- Use concrete analysis owners for repository development or advanced research.

The service layer is also the best place to look when you are trying to
understand how the narrative workflow maps onto the actual analysis pipeline.
