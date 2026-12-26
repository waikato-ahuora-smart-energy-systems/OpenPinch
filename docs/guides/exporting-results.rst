Exporting Results
=================

Purpose
-------

Use this guide when you need to move solved OpenPinch results into tables,
workbooks, HTML graphs, or an interactive dashboard.

Prerequisites
-------------

Run a solve first. Install ``openpinch[notebook]`` for Excel and graph exports
or ``openpinch[dashboard]`` for the Streamlit dashboard.

Sample Case
-----------

Use ``basic_pinch.json`` for first exports. Use ``pulp_mill.json`` when you
want Total Site and cogeneration outputs in the same workbook.

Runnable Workflow
-----------------

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("basic_pinch.json")
   problem.target.all_heat_integration()

   summary = problem.summary_frame()
   detailed = problem.summary_frame(detailed=True)
   workbook_path = problem.export_excel("results")
   graph_paths = problem.plot.export(
       "graphs",
       plot=problem.plot.grand_composite_curve,
   )

Expected Output
---------------

- ``summary_frame()`` returns a pandas table for scriptable inspection.
- ``export_excel(...)`` writes workbook artifacts for review or handoff.
- ``problem.plot.export(...)`` writes portable HTML graph files.
- ``show_dashboard()`` renders the Streamlit dashboard when the script runs
  under Streamlit: put the solve and ``problem.show_dashboard()`` in
  ``app.py`` and run ``streamlit run app.py`` (needs ``openpinch[dashboard]``).
  Called from plain Python or Jupyter it renders nothing and returns
  ``None``, after Streamlit prints a "missing ScriptRunContext" warning for
  each element it could not draw (about 110 lines for one zone).

What a Summary Holds
--------------------

``summary_frame()``, ``report()``, the workbook and the plots show the zone and
period of the last ``target`` call: the rows that call made, and the earlier
rows of that zone and period that still stand. An ORC, heat pump or
refrigeration target stands on the zone's process or site target. Each call
works that base out again, and the machine's row stays when the base comes out
the same, in its values and in its settings, prices among them:

.. code-block:: python

   problem = PinchProblem("crude_preheat_train.json")
   problem.target.carnot_orc()
   problem.target.heat_exchanger_area_and_cost()
   problem.summary_frame()  # the area target's row and the ORC's

When the base comes out different, for example because the call has another
electricity price, the rows on it go and a warning names them. A change of the
case itself (a stream, a utility or an option set with ``update_options``)
clears every result. Rows of other zones are not shown: use
``target.all_heat_integration()`` to have every zone in one summary.

Targets beside Designs
----------------------

``PinchProblem.compare`` puts labelled targets and designs in one table, one
row each and one unit per column:

.. code-block:: python

   target = PinchProblem("basic_pinch.json").target.heat_exchanger_area_and_cost()
   design = PinchProblem("basic_pinch.json").design.pinch_design()
   PinchProblem.compare({"target": target, "design": design})

Costs are in $/y. ``capital_cost`` is the annualised capital, 100,646 $/y for
this target; the installed cost, $1,066,247, is the target's own
``capital_cost``. Units, area, capital and total need the area target: a plain
heat integration target leaves them empty. To put a retrofit in the table,
rate its network first with
``design.optimise_duties(network, objective="rating")``; its capital is then
that of the whole network, not of the changes.

Units in Reports
----------------

The ``OUTPUT_UNIT_*`` options set the unit of each kind of figure in summary
frames, reports and workbooks. They change what is shown, never what is
solved:

.. code-block:: python

   problem.update_options(
       {
           "OUTPUT_UNIT_UTILITY_COST": "$/y",
           "OUTPUT_UNIT_CAPITAL_COST": "k$",
           "OUTPUT_UNIT_AREA": "ft^2",
       }
   )

A cost per year counts ``COSTING_ANNUAL_OP_TIME`` hours, so ``basic_pinch``'s
$32.5/h of utilities is $269,750/y. The others are ``OUTPUT_UNIT_WORK`` (power),
``OUTPUT_UNIT_ANNUAL_COST`` (annual and annualised costs),
``OUTPUT_UNIT_EXERGY``, ``OUTPUT_UNIT_PERCENT`` and ``OUTPUT_UNIT_HPR_COP``.
Values read from a target in Python, such as ``target.hot_utility_target``,
stay in OpenPinch's own units.

Interpretation
--------------

Choose the output by audience:

- Use summary frames for Python analysis and regression checks.
- Use Excel when the review audience expects spreadsheet artifacts.
- Use HTML graphs when visual interpretation needs to be shared outside
  Python.
- Use the dashboard when a solved case needs interactive inspection.

The CLI does not provide export commands. Use Python for solved outputs.

Next Steps
----------

- :doc:`graphing-and-interpretation` for graph reading order.
- :doc:`../api/pinchproblem` for the exact export methods.
- :doc:`../api/cli-and-resources` for the boundary between Python and CLI.
