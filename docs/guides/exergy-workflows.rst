Exergy Workflows
================

Purpose
-------

Use exergy targeting when you need exergy metrics and exergetic graphs for a
thermal target.

Prerequisites
-------------

None for the zone's own heat target: a call that names no ``base_target``
stands on the Total Site target of a site, community or region and on the
Direct target of a process or a unit operation, solved when it is missing.
What was run before makes no difference. For another target, such as a heat
pump's, run it first and name it.

Sample Case
-----------

Use ``pulp_mill.json`` for site-style exergy interpretation after a Total Site
target.

Runnable Workflow
-----------------

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("pulp_mill.json")
   problem.target.all_heat_integration()
   base = problem.target.total_site_heat_integration()
   exergy_target = problem.target.exergy(base_target=base)
   summary = problem.summary_frame()

Expected Output
---------------

The selected thermal target is enriched with fields such as
``exergy_sources``, ``exergy_sinks``, ``ETE``, ``exergy_released``,
``exergy_req_min``, and ``exergy_des_min``.

``ETE`` is the exergy transfer effectiveness of the Balanced Composite Curves:
the exergy gained by the cold balanced composite over the exergy released by
the hot balanced composite (``exergy_released``). Both include the utilities
(and any heat-pump streams) and are taken relative to ``ENV_TEMPERATURE``.
Below ambient the roles swap: cooling a stream there raises its exergy, so the
hot curve gains and the cold curve releases. ETE is at most 100 percent; the
shortfall is the exergy destroyed in heat transfer. Across periods, ETE is
weighted by ``exergy_released``.

``exergy_des_min`` is the exergy of the below-pinch surplus rejected to cold
utility, read from the bottom of the exergetic grand composite curve. It is
not exergy destruction: an ORC or Heat Pump could still recover part of it.
Summaries label it "Min Exergy Rejected".

Interpretation
--------------

Read the exergy result after the thermal picture is clear:

1. confirm which target family was enriched
2. inspect ``exergy_sources`` and ``exergy_sinks``
3. inspect ``exergy_req_min`` and ``exergy_des_min``
4. inspect exergetic graph families

Graph accessors are available after enrichment:

.. code-block:: python

   gcc_x = problem.plot.exergetic_grand_composite_curve()
   nlp_x = problem.plot.exergetic_net_load_profiles()

Use ``zone=...``, ``include_subzones=True``, and ``period_id=...`` on
``problem.target.exergy`` when the exergy scope needs to match a specific
thermal solve. The plot accessors take ``zone_name=...`` instead.

Next Steps
----------

- :doc:`graphing-and-interpretation` for graph reading order.
- :doc:`../api/pinchproblem` for the wrapper surface.
- :doc:`../api/service-layer` for the post-processing boundary.
