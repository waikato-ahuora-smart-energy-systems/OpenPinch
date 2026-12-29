Network Duty Optimisation and Rating
====================================

Purpose
-------

Keep a network's structure and allocate its duties (and stream splits) for the least utility, area or cost, or rate it at its installed areas (``objective="rating"``).

Prerequisites
-------------

Install the synthesis extra (``pip install openpinch[synthesis]``) and read :doc:`heat-exchanger-network-synthesis` first: this page builds on its ranked synthesis and design view.

Sample case
-----------

Tutorial 16 optimises duties on a hand-built network of the four-stream case three ways; tutorial 20 rates a heat pump network from its JSON.

Duty Allocation on a Fixed Network
----------------------------------

When the network structure is already decided, define it by hand and let
OpenPinch allocate the duties. List recovery matches as
``(hot_stream, cold_stream, stage)`` with one-based stages, heaters by cold
stream and coolers by hot stream. A ``HeatExchangerNetwork``, such as a
previous design's ``selected_network``, is accepted in place of the mapping.
The example uses the four-stream case of
:doc:`heat-exchanger-network-synthesis`.

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem(
       "Four-stream-Yee-and-Grossmann-1990-1.json",
       project_name="Four Stream",
   )
   structure = {
       "recovery": [
           ("Raw Milk", "Milk Concentrate", 1),
           ("HT Flash", "Milk Concentrate", 1),
           ("Raw Milk", "CIP Water", 2),
           ("HT Flash", "CIP Water", 2),
       ],
       "heaters": ["Milk Concentrate"],
       "coolers": ["Raw Milk", "HT Flash"],
   }

   min_utility = problem.design.optimise_duties(
       structure, objective="utility", min_approach_temperature=10.0
   )
   min_area = problem.design.optimise_duties(
       structure,
       objective="area",
       max_hot_utility=1.5 * min_utility.total_hot_utility,
   )
   min_cost = problem.design.optimise_duties(structure, objective="cost")

``optimise_duties`` keeps the matches and solves a non-isothermal stage-wise
model in which only duties and stream split fractions change.

Utility exchangers
   A heater or cooler entry is a stream name, ``(stream, utility)`` or
   ``(stream, utility, stage)``. Bare names use the ``hot_utility`` /
   ``cold_utility`` keys, which default to the problem's only hot and cold
   utility. A stream may have several utility exchangers, one per utility and
   position. Without a stage an exchanger sits at the stream end; with a stage
   it sits just after the stream leaves that stage, so ``("C2", "LPS", 2)``
   heats C2 between stages 2 and 1 and ``("H1", "CW", 1)`` cools H1 between
   stages 1 and 2. Exchangers at one position run in series: heaters from the
   coldest utility up, coolers from the warmest down. Each utility uses its own
   temperatures, heat-transfer coefficient and price.

Utility limits
   A utility's ``maximum_heat_flow`` holds over all its exchangers in every
   period, under every objective. A network that needs more of a utility than
   that stops with an error that names the utility, its limit and the heat it
   would carry.

Tube inserts
   An exchanger's ``enhancement_factor`` (1 for none) raises its heat transfer
   coefficient by that factor under every objective: a rating carries more
   duty on the installed area, the others need, report and price less area.

``"utility"``
   Minimise total utility duty. Each exchanger keeps at least
   ``min_approach_temperature`` at both ends. Per-exchanger values in
   ``exchanger_approach_temperatures`` (keyed by ``exchanger_id``) override it.
   With neither, the stream temperature contributions set each limit.
``"area"``
   Minimise the total heat-transfer area with utility capped by
   ``max_hot_utility`` and/or ``max_cold_utility`` (kW, in every period). At
   least one cap is required. Each exchanger has one area shared by all
   operating periods: the largest area any period needs (exact LMTD). A period
   that needs less runs with a bypass, so its duties are achievable with that
   common area. Approach limits work as for ``"utility"``.
``"cost"``
   Minimise total annual cost ($/y): capital from the ``COSTING_HX_*``
   settings on the common areas, annualised with the capital recovery factor
   (``COSTING_DISCOUNT_RATE``, ``COSTING_SERVICE_LIFE``), plus utility price
   times duty over ``COSTING_ANNUAL_OP_TIME``, weighted over periods. All HEN
   synthesis methods cost networks this way. For benchmark data quoted in
   $/kW/y and $/y, set 1000 h/y, a zero discount rate and a one-year life.
   Only a positive
   approach is required at both ends of every exchanger;
   ``min_approach_temperature`` defaults to the 0.1 K guard. The fit of a
   design to every period uses this objective, but keeps each exchanger at
   the case's minimum approach (its streams' temperature contributions);
   where that cannot be met it warns and fits at the 0.1 K guard.
``"rating"``
   Minimise utility cost with every exchanger's area (heaters and coolers
   included) fixed at the network's installed ``area`` (each needs one). Every period's duty must
   fit that area, widened by ``area_tolerance`` (a share); a period needing
   less runs with a bypass. A designed network is held to the approach it
   was designed to. A network that records no design rule (one written by
   hand, with no method, solved approach or dt_cont multiplier) is held only
   to the 0.1 K guard, so its installed areas decide, and is rated with the
   retrofit's ``area_tolerance`` of 0.02 unless one is given, as its areas
   come from elsewhere, rounded. A network that records the tolerance it
   was rated or retrofitted at (``summary_metrics["area_tolerance"]``, as
   a rated or retrofitted network does) is rated at it unless one is given.
   A unit with no design point to calibrate
   its cap is capped on the cube-root mean of its end approaches, within
   0.1 % of the exact LMTD at the guide's network's rated point where
   Chen's was up to 6 % under. Overdesign rates networks this way.
   A rating that finds no solution, after several tries, names each exchanger
   that lacks more than 1 % of its area, and what it lacks: "the network would
   run with 2.36 m2 more on E2 (5.50 m2 installed)". An error without such a
   list does not by itself show that an exchanger is too small, since the
   solver can miss a network that just runs at its own areas: give a small
   ``area_tolerance`` (0.01 is enough for most, and the error names one when
   it finds no exchanger short of more), or compare the installed areas
   with those ``objective="area"`` gives at the network's own hot or cold
   utility (``max_hot_utility`` or ``max_cold_utility``).
   The film coefficients are the case's own, so a stream that has fouled
   since the design (a lower ``htc``) lowers what the network recovers, also
   where the stream is given in segments. A segmented unit can need a little
   more than its installed area away from its design point (up to 0.5 % in the
   cases tried): it then reports the area it needs and a warning gives both.

Zero-duty exchangers
   Every listed exchanger carries its approach constraint even at zero duty,
   in every period it can run.
   When a solve leaves an exchanger at zero duty in every period, it is
   removed with that constraint and the problem is solved again, one
   exchanger at a time, until all remaining exchangers carry duty.
   ``selected_network.summary_metrics["removed_exchangers"]`` names them.

Exchangers that idle in a period
   A recovery exchanger whose hot supply is less than its approach above its
   cold supply in one period cannot run there at any duty. It idles in that
   period: no duty, no approach held, and each stream passes it unchanged.
   One that is too close in every period is an error.

   A heater or cooler rests in the same way in a period in which its utility
   is too close to its stream, as air is on a stream that comes in cooler
   than usual. The stream's other exchangers must do without it there.

   A network can also idle a recovery exchanger in a period for where it
   sits: a design on ``design_basis="all"`` leaves a match idle in a period
   in which the cold stream reaches it hotter than the hot stream. With the
   exchanger free to run there the problem has no solution, since its
   approach would be held at zero duty. When a solve fails and the network
   given idles recovery exchangers in some periods (an exchanger with duty in
   one period and none in another), the solve is tried once more with each
   held idle in those periods, on the whole network: an exchanger a first
   solve left at zero duty comes back. ``design.retrofit`` does the same
   for the existing network: when its rating fails it is rated again with
   those periods held, and they stay held in every design the search solves.
   ``selected_network.summary_metrics["idle_periods_held"]`` then counts the
   exchanger-periods held. A bare structure carries no duties, so nothing is
   held for it. An idle period's ``approach_temperatures`` are the
   difference the two streams pass at, reported as zero where the cold
   stream is the hotter there (an approach is never negative): the period's
   inlet and outlet temperatures show the crossing.

Segmented streams and utilities
   Streams with segments keep their piecewise temperature-heat profile: each
   segment has its own heat capacity, film coefficient and temperature
   contribution. The minimum approach is enforced at both ends of every
   exchanger and at every segment boundary inside it, and areas are summed
   over duty-aligned slices (``segment_area_contributions``). A segmented
   utility runs through its whole range in every exchanger, as one given in a
   line does: it leaves at the end of its profile, its flow scales with use,
   and each kWh costs the mean of its segments' prices, weighted by their
   duties. Without a given approach, each side's largest segment contribution
   sets the limit. Segment kinks are rounded over 0.05 K in the solver.

Every process stream needs at least one exchanger. A utility that cannot meet
its approach against its stream in any period is reported before solving. The
solver is ``HENS_SOLVER_EVM`` unless ``solver`` is passed. The network grid
draws each utility exchanger where it sits: at the stream end or on the
stage boundary it follows, with exchangers in series side by side.

Next steps
----------

- :doc:`network-retrofit` finds the changes that pay on an existing network.
- :doc:`multiperiod-network-design` rates a network over every period with an area margin.
