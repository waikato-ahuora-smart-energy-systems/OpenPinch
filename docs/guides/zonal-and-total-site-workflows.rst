Zonal and Total Site Workflows
==============================

Purpose
-------

Use zonal workflows when a study needs more than one process boundary. Zones
let OpenPinch solve local direct targets and then aggregate solved subzones
into indirect utility-system views. An indirect result at Site scope is the
conventional Total Site target.

Prerequisites
-------------

You should understand the first-solve workflow and the difference between
direct and indirect integration. See :doc:`first-solve-python` and
:doc:`../fundamentals/direct-vs-indirect-integration`.

Sample Case
-----------

Use ``zonal_site.json`` for a compact multizone example or ``pulp_mill.json``
for a richer Total Site and cogeneration context.

Runnable Workflow
-----------------

.. code-block:: python

   from OpenPinch import PinchWorkspace

   workspace = PinchWorkspace(source="pulp_mill.json", project_name="Site")
   case = workspace.case("baseline")

   direct = case.target.direct_heat_integration()
   total_site = case.target.total_site_heat_integration()
   summary = case.summary_frame()

   print(
       summary[
           [
               "Scope",
               "Zone Type",
               "Integration Type",
               "Target Method",
               "Hot Utility Target",
               "Cold Utility Target",
           ]
       ]
   )

Expected Output
---------------

The summary contains target rows classified by canonical scope, Zone type,
integration route, and target method. Process / Heat Exchange rows describe
local recovery. Utility / Heat Exchange rows describe indirect recovery across
solved subzones.

Streams Beside Subzones
-----------------------

A stream may be placed on a zone that has zones of its own. It gets a zone below
that one, so that every row of the zone counts it:

- On a site, community or region such streams are together one process with the
  zone's name, and exchange heat with each other inside it.
- On a process each is a unit operation of its own (``O1``, ``O2``, ...), so the
  aggregate row keeps it apart from the others. The process's direct row lets
  all of them exchange heat, as before.
- On the top zone, whatever its type, they are one process together.

A zone made this way has ``"made_for_streams": true`` in the ``zone_tree`` of
``problem.to_problem_json()``, and a case copied, saved or derived from this one
keeps it. A name such as ``zone="S1"``, or ``zone_name="S1"`` of a plot, finds
the zone your case gives it, not one made this way. Where your case gives a name
twice, the call is refused and lists the addresses to choose from. A stream label
that fits several zones, such as ``S`` for ``R/S`` and ``R/T/S``, takes the zone
directly below the top zone.

The streams of a heat pump added with ``with_heat_pump_streams`` are read in the
same way. They go to the only process of a site, also where a site below the top
zone has streams of its own. Beside streams on the top zone the call asks for
``zone=``, since those are a process too.

In a retrofit, the streams of a site below the top zone are matched directly with
those of its process where the network covers that process alone. Where it covers
two or more processes, of this site or another, they count as one more, and heat
recovery loops link them. Place a stream on the process to match it directly.

To choose otherwise, place the streams in zones you name. In every row, hot less
cold utility equals the zone's cold duty less its hot duty.

Interpretation
--------------

Compare zonal results by scope before comparing numbers:

- Check Integration Type (Process or Utility) and Target Method.
- Check the Scope and Zone Type columns; ``summary_frame(detailed=True)``
  adds the full set of target fields.
- Compare hot and cold utility targets first.
- Use Grand Composite Curves, Total Site profiles, and SUGCC views to explain
  why the utility targets changed.

A process's own target uses the cheapest utility first. That is not always
cheapest for the site: one process may buy a cheap hot utility while another
cools away steam it could have raised for it. The Total Site target therefore
settles the site as one:

1. The steam and hot water its processes raise serve every use they are hot
   enough for.
2. What is still wanted is bought at the cheapest utility that is hot enough,
   and what is left over goes out at the cheapest that can take it, carbon
   included. A cheap hotter main is bought before a dearer colder one.
3. A ``maximum_heat_flow`` moves only the heat beyond it, to the next cheapest
   utility that can take it. Beyond the limit of cooling water that is another
   cooler, then the default ``CU``. A chiller does not take over from a cooler
   at its limit, and a warning names what each costs; with
   ``DIRECT_UTILITY_ORDER`` "temperature" it does. A heat exchanger network
   design keeps to this too: by price it gives the chiller only what no other
   cooler is cold enough for, and by temperature it may use the chiller.

Where a main slopes (hot oil, hot water, flue gas) the processes and the mains
are settled together, since what one process takes from such a main changes what
is left for the others. Oil bought to heat one process hot brings its cooler
tail with it, which steam raised elsewhere does not replace. The site may then
buy more heat than the least it needs, and send the rest out; its hot and cold
utility targets are what it buys and sends out. The bill is the least under
four rules, so it is not always the least that a site could reach:

- Each process takes such a main over its whole range, from supply to return. A
  heat exchanger network that passes hot water from one process on to another
  can cost less than its target: 4 % less on one site.
- A site buys no more given heat than its processes use in all, so cheap flue
  gas is not bought only to be cooled away. Where such a main is much cheaper
  than the steam beside it, more of it could cost less.
- What a process leaves to the default ``HU`` or ``CU`` stays there, since no
  given utility can serve it.
- With ``DIRECT_ASSISTED_HT_ENABLED``, a process whose pocket is cut keeps the
  duties of its own target, or those it takes by temperature, or a mix of the
  two, on each side. Other duties can cost less.

Its utility levels can differ from those in the process rows. A target buys no
steam to sell it: where an outlet such as district heating pays more than
steam costs, the site is still served first, and a warning gives its bill
beside the one with steam bought and the heat sold. A site design may still buy
steam and sell the heat where that pays, so it can cost less than its target.

A ``maximum_heat_flow`` is the limit of one site. In a Region, a Community or
a Site that holds other sites, each of those sites has the limit to itself:
one site's unused steam does not raise the limit of another, and the
``Subzone Aggregate`` row is the sum of the sites' results. The Region's Total
Site target lets the steam one site has left over serve the others and never
costs more than its sites together. It is the cheapest of a few balances and
not always the least cost there is, so a wider ``maximum_heat_flow``, or none,
can raise it. Where a main slopes it can do so by half, and in a small Region
the bill can double: a site that gives heat at 150 degC beside one heated by
hot oil cost 20.90 $/h with 800 kW of oil to be had and 33.78 with no limit,
where 15.61 is possible. Compare such a Region with its processes targeted as
one site. Processes that stand beside the sites share
one more limit between them. Its Direct Integration row treats the
Region as one process, with one limit.

On a case with several periods a target answers for one period, since a pinch
and a composite curve belong to one; a network design answers for the year.
Name the period with ``period_id=...``: a call that names none takes the first
and warns which period that is and its share of the year.
``target.all_periods`` solves each period, and the summary then gives the year's
row too. ``zonal_site_multiperiod.json`` has summer, shoulder and winter
periods:

.. code-block:: python

   workspace.load("zonal_site_multiperiod.json", case_name="seasonal")
   seasonal = workspace.case("seasonal")
   winter_site = seasonal.target.indirect_heat_integration(period_id="winter")
   seasonal.target.all_periods.indirect_heat_integration()
   year = seasonal.summary_frame(include_weighted_average=True)

A period whose target failed has no answer. The year's row then leaves it out and
says so in the ``Periods Left Out`` column and in the warnings of
``problem.report(include_weighted_average=True)``. A period solved alone
afterwards enters with the next ``target.all_periods`` call.

Next Steps
----------

- :doc:`../fundamentals/zones-streams-utilities-and-targets` for the model.
- :doc:`graphing-and-interpretation` for graph reading order.
- :doc:`../examples/notebook-series` for notebook 02 and
  :doc:`../examples/sample-cases` for the zonal sample cases.
