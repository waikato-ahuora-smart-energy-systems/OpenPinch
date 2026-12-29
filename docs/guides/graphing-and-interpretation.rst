Graphing and Interpretation
===========================

Purpose
-------

Use this guide after a case has been solved and you need to connect graph
shape to utility targets, target scope, and workflow decisions.

Prerequisites
-------------

Install ``openpinch[notebook]`` for Plotly figures or
``openpinch[dashboard]`` for the Streamlit review surface.

Sample Case
-----------

Use ``basic_pinch.json`` for process-level graphs and ``pulp_mill.json`` or
``zonal_site.json`` for Total Site profiles and SUGCC views.

Runnable Workflow
-----------------

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("basic_pinch.json")
   problem.target.all_heat_integration()

   summary = problem.summary_frame()
   gcc = problem.plot.grand_composite_curve()
   cc = problem.plot.composite_curve()
   catalog = problem.plot.catalog()

Expected Output
---------------

``summary_frame()`` gives the numerical context. ``problem.plot.*`` returns
Plotly figures or graph data for the solved target family. ``catalog()`` helps
confirm which graph families are available before exporting or displaying.

Every plot takes ``zone_name=`` and ``period_id=``, and its title says which
zone, target and period it shows. A zone is named as in a target call: by its
address (``"Site/Area 2/Boiler"``), its address under the root
(``"Area 2/Boiler"``), or a name that only one zone has. A name that several
zones share raises ``ValueError`` with their addresses. ``period_id="peak"``
also reads the last ``target.all_periods`` run, for the heat pump,
refrigeration and ORC plots too:

.. code-block:: python

   seasonal = PinchProblem("crude_preheat_train_multiperiod.json")
   seasonal.target.all_periods.direct_heat_integration()
   peak = seasonal.plot.grand_composite_curve(zone_name="Site", period_id="peak")

Interpretation
--------------

Use this order:

1. read the summary row and target scope
2. inspect the Grand Composite Curve for utility placement
3. inspect Composite Curves or shifted curves for overlap and pinch behavior
4. inspect Total Site profiles only after confirming the workflow is multizone
5. inspect exergetic graphs only after running exergy post-processing

A site heated by a utility that slopes, such as hot oil, may need its tail
below the site's pinch while steam raised there leaves the site. The site
utility grand composite curve then does not touch the axis at the pinch: it
stands off it by the heat that crosses.

Two Direct Integration options change the utility targets, not only a
curve. ``DIRECT_VERTICAL_GCC_ENABLED`` targets utilities on the grand
composite curve of vertical heat transfer between the composite curves, so
it can move duty between levels: on ``pulp_mill.json`` LPS heating falls
from 4,381 kW to 0 and HTHW raising from 32,269 kW to 0, and cooling water
takes all 58,414 kW of cooling. The total hot and cold utility targets do
not change. ``DIRECT_ASSISTED_HT_ENABLED`` splits the utility targets on the
assisted-integration curve, but the pocket heat it moves runs in a loop of
its own, so only the net utility is charged: on ``basic_pinch`` 750 kW of
hot and 1,000 kW of cold utility, as with the option off. That charge counts
kilowatts and not their temperatures, so where a main slopes (hot oil, hot
water, flue gas) the bill with this option can be lower than any plant reaches:
14.00 $/h on one process heated by steam and hot oil, where 21.00 is the least
possible. Compare the utility rows with the option on and off before reading
the curves. A heat pump, refrigerator or load kink reads the curve without
pockets, so the option does not change what it is offered.

``DIRECT_ASSISTED_HT_DT`` (10 K) is the smallest temperature span a pocket
needs before assisted integration cuts into it; narrower pockets stay whole.
A wider pocket is opened to the depth at which it is still that wide.

``DIRECT_UTILITY_ORDER`` decides which utility serves first where several
could. ``"price"`` (the default) uses the cheapest first, its carbon at
``COSTING_CARBON_PRICE`` included, and at one price the coldest hot utility and
the hottest cold one. ``"temperature"`` always goes by
temperature, whatever the prices. They differ when a hotter utility is the
cheaper one: on ``pulp_mill.json`` with HPS priced at $1/MWh, ordering by price
takes all 155,529 kW of heating from HPS, and ordering by temperature gives
the first 4,381 kW of it to LPS. Hot oil, hot water or flue gas cools as it
gives heat, so a cheap one used first can leave a dearer one no temperature
difference to work with; by price the duties are then those of least total
cost. Each utility keeps the supply and return temperatures it was given.
Cooling water that returns hotter than any heat on offer therefore takes
none, and a warning says what goes to a dearer cooler instead. A Total Site
target lets the steam its processes raise serve the site first and buys the
rest in this order (:doc:`zonal-and-total-site-workflows`).

``DIRECT_BALANCED_CC_ENABLED`` set to ``False`` skips the balanced composite
curves, which include the utilities, when only targets are wanted. Area and
cost targeting builds them regardless.

After exergy enrichment:

.. code-block:: python

   problem.target.exergy()
   gcc_x = problem.plot.exergetic_grand_composite_curve()
   nlp_x = problem.plot.exergetic_net_load_profiles()

For portable review artifacts:

.. code-block:: python

   paths = problem.plot.export(
       "graphs",
       plot=problem.plot.grand_composite_curve,
   )

Common mistakes are comparing a process-level row to a site-level graph,
reading graph shape before checking utility targets, or treating a graph
change as sufficient without confirming the metrics.

Next Steps
----------

- :doc:`../fundamentals/graphs-and-interpretation` for graph meaning.
- :doc:`exporting-results` for Excel, HTML, and dashboard outputs.
- :doc:`heat-pump-workflows` for HPR graph families.
