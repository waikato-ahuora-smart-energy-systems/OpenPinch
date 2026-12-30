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
What was run before makes no difference. For another target, run it first and
name it as ``base_target``: a heat pump, a refrigerator (each on the process or
on the utility system) or an ORC.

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

``ETE`` is the exergy transfer effectiveness: the exergy gained by the streams
that gain over the exergy released by those that release it
(``exergy_released``), relative to ``ENV_TEMPERATURE``. Every target is counted
in one way, each stream at its real temperatures:

- the process streams of the zone and of all zones below it,
- the utilities the target itself reports, after its machine where it has one,
- the streams of its machine: a heat pump's or refrigerator's condensers and
  evaporators, an ORC's evaporators and condenser.

Below ambient the roles swap: cooling a stream there raises its exergy, so a hot
stream gains and a cold one releases. ETE lies between 0 and 1 where the target
serves every stream that is counted; the shortfall is the exergy destroyed in
heat transfer, and ``exergy_released * (1 - ETE)`` is the destruction that
utility placement reports for the same utilities. A Total Site target leaves out
streams placed on a zone that has sub-zones of its own, below the top one. Its
ETE is then wrong and can pass 1, and a warning names the zone: put such streams
in a sub-zone. A machine's work is not part of it, nor is what is destroyed
inside the machine. Outside air that a heat pump draws on is left out, since it
carries no exergy at ambient: ask for its exergy at the ``ENV_TEMPERATURE`` its
target was made with. Steam that one process raises and another uses leaves the
site's balance, so it is not counted. For ``pulp_mill`` as a site the
effectiveness is 0.634. Across periods, ETE is weighted by ``exergy_released``.

``exergy_sources`` and ``exergy_sinks`` belong to the net load, not to all heat
transfer: what is left over below the pinch and what is still needed above it.
On a process that is its grand composite curve, on a site what its processes
give to the utility mains and take from them, and after a machine what the
machine leaves of either. A site that gives its surplus to cooling water near
ambient temperature has next to no source: ask for a process (``zone=...``) to
see the exergy of the heat itself. The heat an ORC or a heat pump rejects to a cooler is
not part of the load it leaves. ``exergy_req_min`` and ``exergy_des_min`` are
read from the exergetic grand composite curve of the same load.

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

The exergetic net load profile is not laid out like the ordinary one, which
puts the surplus left of zero and the deficit right of it. Both exergy curves
run along the positive axis. The surplus is summed from the cold end and the
deficit from the hot end, so each starts at zero and ends at its total,
``exergy_sources`` or ``exergy_sinks``.

Use ``zone=...``, ``include_subzones=True``, and ``period_id=...`` on
``problem.target.exergy`` when the exergy scope needs to match a specific
thermal solve. The plot accessors take ``zone_name=...`` instead.

Next Steps
----------

- :doc:`graphing-and-interpretation` for graph reading order.
- :doc:`../api/pinchproblem` for the wrapper surface.
- :doc:`../api/service-layer` for the post-processing boundary.
