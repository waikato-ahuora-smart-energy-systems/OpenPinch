Multiperiod Network Design
==========================

Purpose
-------

Design one heat exchanger network that serves every operating period, choose what it is synthesised from (a median basis, one period, or all periods at once), and size it with an area margin.

Prerequisites
-------------

Install the synthesis extra (``pip install openpinch[synthesis]``) and read :doc:`heat-exchanger-network-synthesis` first: this page builds on its ranked synthesis and design view.

Sample case
-----------

Tutorial 17 builds a two-period case from the four-stream Yee and Grossmann case with ``problem.with_periods()`` and designs it on each basis and margin.

Multiple Operating Periods
--------------------------

On a case with several operating periods, ``heat_exchanger_network()``
designs one network that serves every period. ``design_basis`` (stored as
``HENS_DESIGN_BASIS``) sets what it is synthesised from:

- ``"median"`` (the default): a synthetic single-period case whose streams
  take their period-weighted medians, of supply and target temperature, heat
  flow, film coefficient and ``dt_cont``, over the operating periods (weight
  above zero, some stream running). With ``basis_clusters`` (stored as
  ``HENS_BASIS_CLUSTERS``) above 1, the operating periods are first grouped
  by weighted k-medoids on each stream's temperatures, heat flow and running
  flag, and the median is over the heaviest group; ``HENS_BASIS_CANDIDATES``
  ``"all"`` designs from every group's case and keeps the cheapest. A stream
  running in less than ``HENS_BASIS_ACTIVE_SHARE`` (0.5) of the group's
  weight is left out; utilities come from the group's medoid period. A
  stream with segments or a profile is taken whole from one period, the
  member period holding its weighted median heat flow (the medoid on a tie),
  so its segments stay continuous.
- ``"period"``: one period alone, the ``period_id`` given, for example the
  peak or the most frequent period. Passing ``period_id`` implies
  ``"period"``.
- ``"all"``: every period at once, with no fit. Synthesis targets every
  period first when the problem has no period results.
  A heater or cooler between two matches needs a utility that reaches its
  stream in every period; one that serves some of them is not considered.

A median or period design is then fitted to every period: each exchanger
gets one area, the largest any period needs, and a period needing less runs
with a bypass. A stream with no utility at its end first gets the cheapest
one that can serve it there in every period; one no period uses is removed.

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("Four-stream-Yee-and-Grossmann-1990-1.json").with_periods(
       {"peak": 1.0, "turndown": 0.8},
       weights={"peak": 0.7, "turndown": 0.3},
   )
   basis = problem.design.design_basis(basis_clusters=2)  # preview, no synthesis
   problem.design.heat_exchanger_network()  # the median basis
   problem.design.heat_exchanger_network(period_id="peak")
   problem.design.heat_exchanger_network(design_basis="all")

The step-by-step methods (``pinch_design``, ``thermal_derivative``,
``network_evolution``) and ``optimise_duties`` always work over every period
and refuse a ``period_id``. For one period alone, run them on
``problem.single_period_case("peak")``.

``overdesign_percentage`` (stored as ``HENS_OVERDESIGN_PERCENTAGE``) adds a
margin to every heat-recovery area; heaters and coolers are not scaled. The
network is then rated over every period at the larger areas: each period's
duties are re-optimised for the least utility cost, with a bypass where a
period needs less. ``"optimise"`` chooses the margin, between 0 and
``HENS_OVERDESIGN_MAX`` (50 %), for the least total annual cost, from about
15 rating solves. ``selected_network.overdesign`` reports the margin
(``percentage``), each period's recovery and utility before and after
(``periods``), the cost with and without the margin (``cost``,
``cost_without_margin``), every margin rated (``search``), for plotting
cost against margin, and every margin whose rating failed
(``failed_margins``). If no positive margin can be rated, ``"optimise"``
keeps 0 % and warns. ``design.optimise_duties(network, objective="rating")``
rates any network with installed areas the same way. A rating calibrates
each unit's capacity with Chen's LMTD at its design point, so off that point
it can credit a few per cent more duty than exact sizing allows; the rated
network is verified with that allowance, and
``summary_metrics["rating_area_allowance"]`` records the largest.

.. code-block:: python

   design = problem.design.heat_exchanger_network(overdesign_percentage="optimise")
   design.selected_network.overdesign.percentage

The result's provenance records the basis (``HENS_DESIGN_BASIS``, with
``basis_period_id`` for a period basis, or ``HENS_BASIS_CLUSTERS``,
``basis_period_ids`` and ``basis_medoid`` for a median one) and lists every
period.

Next steps
----------

- :doc:`network-duty-optimisation` rates a network over every period at its areas.
- :doc:`heat-pumps-in-network-design` designs with a heat pump shared by the periods.
