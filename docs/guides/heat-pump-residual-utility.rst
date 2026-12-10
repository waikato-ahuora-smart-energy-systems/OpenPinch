Heat Pump Residual Utility and Placement
========================================

Purpose
-------

Allocate the existing utilities, or place new utility levels, on the load a heat pump target leaves, with the heat pump's duties and temperatures fixed.

Prerequisites
-------------

Read :doc:`heat-pump-workflows` first: this page uses its heat pump and refrigeration targets.

Sample case
-----------

Tutorial 08 allocates and places the residual utilities of a Carnot heat pump on ``basic_pinch``.

Residual utility allocation and placement
-----------------------------------------

Select a solved scalar HPR result, then allocate existing utilities or optimize
their temperatures against its remaining load profiles::

   utilities = problem.target.all_heat_integration(base_target=heat_pump)
   optimized = problem.target.utility_placement(base_target=heat_pump, isothermal=2)
   placement_summary = optimized.summary_frame()
   optimized_gcc = optimized.plot.grand_composite_curve()

``heat_pump`` is the solved ``DirectHeatPumpTarget`` returned by the Carnot call
above (or ``IndirectHeatPumpTarget`` for utility HPR). It retains its selected
load, cycle result, residual profiles and provenance. A zero-service call returns
``None`` and cannot be used as a basis.

The original process study and HPR result remain unchanged. ``utilities`` is a
``TargetOutput`` containing residual allocation; it does not report artificial
original-process recovery. For a single ``ResidualUtilityTarget``, use
``problem.target.direct_heat_integration(base_target=heat_pump)``.

``optimized`` is an independent, already solved ``PinchProblem``. Its summary,
plots, selected ``period_results`` and ``utility_placement_result`` are ready to
read without another targeting call. Candidate evaluation and final allocation
use the same frozen HPR profile, including physical boundary temperatures for
entropy calculations. Placement still requires at least two isothermal levels.

For an editable intermediate case, derive it explicitly::

   residual = problem.residual_utility(base_target=heat_pump)
   residual_results = residual.target.all_heat_integration()

Case derivation returns an unsolved problem. The former, unreleased
``problem.target.residual_utility`` spelling has moved to ``problem``.

Transfer the optimized utility definitions into a fresh original-process study::

   new_problem = problem.with_utilities_from(optimized)
   new_results = new_problem.target.all_heat_integration()

This copies utility definitions, not installed HPR equipment. ``new_problem``
starts unsolved, with the receiver's process streams, runtime components,
configuration and zone tree. The donor's residual and results are not copied.
Nominal segment shapes, costs, units, fluid metadata, active flags and capacity
limits are retained. Period sets must match; ordered values are aligned by ID.
Use ``project_name=`` to override the receiver's name. To keep the fixed HPR study,
continue analysing ``optimized`` or derive from an existing residual receiver.

Next steps
----------

- :doc:`utility-placement-optimisation` covers utility placement itself.
- :doc:`heat-pumps-in-network-design` designs a network around the heat pump.
