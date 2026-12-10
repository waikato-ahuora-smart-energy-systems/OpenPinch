Workflow Map
============

One Case
--------

Use :class:`OpenPinch.PinchProblem` when one prepared input should move through
validation, named analysis, cached interpretation, and optional publication.

``source -> PinchProblem -> target/design method -> cached result -> report/plot/export``

Named Cases
-----------

Use :class:`OpenPinch.PinchWorkspace` for a baseline, named unsolved scenarios,
ordered case batches, comparison, and bundle persistence.

``source -> workspace.case/scenario -> case target/design -> compare_cases``

Common Study Paths
------------------

Core heat integration
   ``problem.target.all_heat_integration() -> summary_frame -> core curves``

Focused Total Site
   ``direct_heat_integration -> total_site_heat_integration -> site profiles``

Specified process heat recovery
   ``heat_recovery_dt_min -> equivalent global dt_min -> optional HEN study``

Multiperiod
   ``problem.target.all_periods.<method> -> period_results -> weighted summary``

Heat Pump or refrigeration
   ``named HPR method -> summary -> HPR plots``

Process MVR
   ``components.add_process_mvr -> direct_heat_integration -> compare case``

HEN design
   ``problem.design.<named method> -> design.ranking -> design.network -> grid``

Heat pump network design
   ``heat pump target -> with_heat_pump_streams -> design.heat_exchanger_network(heat_pump=...) -> network.heat_pumps``

Site network design
   ``design.total_site_heat_exchanger_network(levels=...) -> site utility balance``

Network retrofit
   ``existing network (as built, or a design's) -> design.retrofit(...) -> result.frame()``

Observation operations never choose a path. An unsolved scenario remains
unsolved until its target or design method is called.

See :doc:`../examples/tutorial-coverage-map` for every supported operation.
