Energy Transfer
===============

Purpose
-------

Find where heat could cross the boundaries between the operations of a site:
each operation's grand composite cascade, on one temperature grid, stacked in
an energy transfer diagram with its heat surplus and deficit. A large
transfer is worth a project only where the physical connection between the
two operations is credible.

Prerequisites
-------------

A case with zones (a site of process zones, or a process of unit operations)
that targets as in :doc:`zonal-and-total-site-workflows`. Plotting the diagram
needs the ``notebook`` extra (Plotly).

Sample case
-----------

``pulp_mill.json``, a site of process zones; tutorial 14 runs this workflow.

Workflow
--------

Solve the site and its Total Site target, then analyse energy transfer on that
target, for the site and its subzones:

.. code-block:: python

   from OpenPinch import PinchProblem

   site = PinchProblem("pulp_mill.json", project_name="Site")
   site.target.all_heat_integration()
   base = site.target.total_site_heat_integration()
   transfer = site.target.energy_transfer(base_target=base, include_subzones=True)
   summary = site.summary_frame()
   diagram = site.plot.energy_transfer_diagram()

``energy_transfer`` builds the diagram's data for the zone (the root zone by
default): each operation's grand composite cascade on one temperature grid,
with its heat surplus and deficit table. Its base target is the zone's
indirect integration target, else its direct one, unless ``base_target``
names one. On a problem with several periods,
``site.target.all_periods.energy_transfer()`` repeats the analysis for each
period.

Expected output
---------------

``summary`` gains the energy transfer target's rows beside the heat
integration targets; ``diagram`` is a Plotly figure of the stacked cascades,
each operation's surplus to the left and deficit to the right of its
temperatures.

Interpretation
--------------

Read each transfer with its source and its sink: heat an operation rejects
above the temperature another needs is a candidate for transfer, directly or
through the utility system. To challenge a candidate, target the receiving
zone alone (``problem.target.direct_heat_integration(zone="Bleaching")``) and
compare it with the site result (``site.compare_to(...)``), as tutorial 14 does.

Next steps
----------

- :doc:`zonal-and-total-site-workflows` targets the zones and the site.
- :doc:`site-network-design` designs one network for the site.
