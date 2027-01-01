Heat Pumps in Network Design
============================

Purpose
-------

Write a heat pump or refrigeration target as streams of the case, design a network with and without it, free the machine on the network, and put a utility heat pump on a site.

Prerequisites
-------------

Read :doc:`heat-pump-workflows` first: this page uses its heat pump and refrigeration targets. Install the synthesis extra (``pip install openpinch[synthesis]``) for network design.

Sample case
-----------

Tutorial 20 designs ``basic_pinch`` at a dear steam price with and without a heat pump, frees the machine, rates the network from its JSON, and designs an air-source machine.

Workflow
--------

A heat pump as streams of the case
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A heat pump of a fixed size is a set of streams with fixed duties: each
condenser gives heat like a hot stream and each evaporator takes it like a
cold stream. ``with_heat_pump_streams`` writes a solved target that way::

   target = problem.target.carnot_heat_pump(load_fraction=1.0)
   with_pump = problem.with_heat_pump_streams(target)
   with_pump.target.direct_heat_integration()

``with_pump`` starts unsolved with the problem's own streams and utilities,
plus:

- one hot stream per condenser and one cold stream per evaporator of the
  target, with their segments when the cycle has them (a vapour compression
  condenser desuperheats, condenses and subcools);
- ``dt_cont`` equal to ``HPR_DT_CONT`` on each, the value that solve used (a
  ``minimum_approach_temperature`` given to the target is kept). The zone's
  dt_cont multiplier scales it, as it did for the target, so direct heat
  integration targeting of ``with_pump`` gives the heat pump target's hot
  utility and the process cooling less the evaporator duty;
- the air an evaporator draws on, when the process has too little heat
  below the pinch, as a hot stream at ambient temperature with
  ``HPR_DT_ENV_CONT``. The air a condenser rejects heat to is not added:
  the case's cold utility takes that heat;
- for a refrigeration target, the heat its condensers reject to air
  (``Q_amb_cold_condenser``) as a cold stream at ambient temperature, the
  machine's ``ambient_sink``: it meets the machine's condensers only. The heat
  they reject to cooling water needs no stream: the case's cold utilities take
  it;
- a mark on each added stream, ``heat_pump: {"machine": "HP", "role":
  "condenser"}`` (or ``"evaporator"``, ``"ambient_source"``,
  ``"ambient_sink"``), with the machine's ``duty`` (``"heat_pump"`` or
  ``"refrigeration"``), which travels with the stream record. ``machine=``
  sets the name. A heat pump's condenser meets no cold utility (its heat
  is the product); a refrigerator's may reject to cold utility, process
  cold streams or its air, as synthesis chooses.

The streams go in the process zone the target was solved on, or the only
process zone under it; on a site with several, name one with ``zone=``.

A network designed on ``with_pump`` keeps the heat pump's streams on the
process. The marks rule out, in every design step (pinch design, the
thermal derivative and network evolution steps with their moves, and the
stream-end utilities of a fit to every period):

- a match between a condenser stream and an evaporator stream, which would
  hand the machine's output back to its input;
- a cooler on a condenser stream and a heater on an evaporator stream,
  which would call the stream served while the process went without;
- any use of an ambient source stream other than heating an evaporator.

These are the masks ``HENS_FORBIDDEN_MATCHES`` fills, so the two combine.

A heat pump on the utility system as zones of a site
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A utility heat pump (``placement="utility"``) lifts heat from one utility
level of a site to a hotter one. ``with_heat_pump_streams`` takes its
target too, and adds it as two process zones beside the site's
processes::

   target = site.target.heat_pump_and_refrigeration("carnot", placement="utility")
   with_pump = site.with_heat_pump_streams(target)
   with_pump.target.total_site_heat_integration()
   with_pump.design.total_site_heat_exchanger_network()

The condensers are the hot streams of a zone ``"HP condenser"`` and the
evaporators the cold streams of ``"HP evaporator"`` (``machine`` gives the
first word), marked ``placement: "utility"``. They are two zones because
the streams of one zone recover heat from each other, and a condenser must
not heat its own evaporator. The condenser's zone raises the level the
site buys heat at and the evaporator's is heated from the level the site
has heat to spare at, so the site's utility balance counts them as
generation and use with no change to the design.

Total site targeting of the new case gives the hot and cold utility the
heat pump target left. The target's cold utility holds the heat it rejects
to ambient air, which is not written into the case either. On a site that imports
800 kW of steam at 180 degC and has 1000 kW to spare at 140 degC, a full
load heat pump leaves no import, and neither does the case.

A level is written as a narrow band of temperature, a steam main as 0.1 K,
and a target ends its streams inside those bands. A level serves a stream
whole or not at all, so a condenser inside the band of a level that takes
heat is moved up to the band's top and an evaporator inside the band of a
level that gives heat down to its bottom. The move is at most the band's
width. Where the site has a dt_cont multiplier the new zones inherit it, so
it scales the ``HPR_DT_CONT`` the streams are written with as it did for the
target, and they stand off the levels as the target put them.

Hot oil, hot water and other utilities that run over a range of temperatures
are different. A condenser part way along hot oil at 165 to 95 degC serves only
the colder part of it. The target takes what the machine leaves as spread evenly
over the oil's range. A process that runs close beside the oil, such as a dryer
from 80 to 150 degC, may not be able to use it all, and then needs a hotter and
dearer utility for the rest, so the target can cost too little. It warns where a
level of the machine ends inside such a range and the processes want more heat
beyond that level than the utilities it buys reach there. Where no other utility
reaches beyond the oil, or those that do are limited, the rest can fall to the
default utility.

A target can also cost too much on a site where several utilities have a
``maximum_heat_flow``. It warns where the machine takes over heat of a limited
utility while a dearer one, bought in its place, still serves.

The new case is checked before it is returned. It is refused when it would
not target as the heat pump did: when a level the heat pump delivers into
is a hot utility alone or one it draws on a cold utility alone (the level
has to be of type ``Both``), when a stream sits part way through a wide
level's temperatures, and when the evaporator draws on ambient air. On a site
with several periods a target that is not a shared design is refused;
the case is then checked in the period the target's own fields describe.
A target solved on one process zone and a ``zone=``
are refused by name. The direct match rules do not apply to these streams:
exchanging with utility levels is what they are for. Electricity and the
compressor are not in the case's costs.

``design.total_site_heat_exchanger_network(heat_pump=...)`` does all of
this in one call, as ``heat_exchanger_network(heat_pump=...)`` does for one
process, except that its heat pump heats and cools the site's utility
levels, never process streams. It designs the site without a heat pump
and, at each dt_cont multiplier and load, targets the utility heat pump on
the site scaled to that multiplier, adds its zones and designs the site
again at that multiplier alone. Every network is ranked by its site cost,
the machine's electricity and annualised compressor (``heat_pump_cost``,
$ per kW of condenser capacity) included, and the cheapest is selected.
``heat_pump`` takes a cycle name or a mapping as for one process; without
a ``load`` the machine is tried at 1.0, 0.75 and 0.5 of its full load,
since the load kinks are the processes' profile, not the site utilities'.
The machine stands ``HPR_DT_CONT`` off the levels, or the
``minimum_approach_temperature`` ``levels`` gives; like any stream's, its
contribution scales with the dt_cont multiplier, and the approach varies
only with it. Standing the machine close to the steam raises its COP but
needs large exchangers: on the two-level site a fully searched machine at
1 K (COP 5.90) needed 3,016 m2 and cost $328,295/y with the site, more
than the site without it ($323,527/y), where at 5 K (COP 5.08, 769 m2) it
cost $254,759/y, at 10 K $257,396/y and at 20 K $286,595/y. Give the
approach in ``levels`` to stand the machine further off.
On a site with several periods the target is a shared design
(``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``) and the zones write each stream
with its temperatures and duty per period, each period's stream moved
within its level band on its own. On the
two-level site above, over a base and a peak period, a 50-evaluation
target (COP 4.96) designs to $290,024/y with its machine,
against $313,668/y for the site without a heat pump, and is selected.

Designing a network with and without the heat pump
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``design.heat_exchanger_network(heat_pump=...)`` does the steps above for
every dt_cont multiplier of the search and ranks the results with the
designs that have no heat pump::

   design = problem.design.heat_exchanger_network(
       heat_pump="carnot",
       heat_pump_cost=200.0,  # $ per kW of condenser capacity
   )
   design.selected_network.heat_pumps   # () when the heat pump does not pay
   for outcome in design.top(10):
       network = outcome.network
       network.total_annual_cost, network.heat_pumps

``heat_pump`` is a cycle name, or a mapping with ``cycle`` and any of
``duty``, ``load``, ``levels``, ``cycle_options``, ``search`` and
``options`` as ``target.heat_pump_and_refrigeration`` takes them, and
``machine``, the name its streams and record carry, for a part load, a
given number of levels or a refrigerator
(``{"cycle": "carnot", "duty": "refrigeration"}``, on the process only)::

   heat_pump = {"cycle": "carnot", "load": {"fraction": 0.5},
                "levels": {"condensers": 1, "evaporators": 1}}

Without a ``load``, the one that the ``HPR_LOAD_*`` options ask for is designed:
a duty, a duty by period or a fraction below 1. Without any, every size worth
trying is.

At each multiplier the heat pump is targeted afresh, with every
contribution (``HPR_DT_CONT`` and ``HPR_DT_ENV_CONT`` included) at that
multiplier, because a
design at 0.75 sees every stream at 0.75 of its contribution and a heat
pump targeted at 1.0 would sit at the wrong levels there.

The target is the one the same call on ``problem.target`` finds: it bills
the heat and cooling left at each level's own price
(:doc:`heat-pump-workflows`), as the networks are ranked, on a process or a
site and in each period. Only the electricity is the design's own, where its
``options`` set ``COSTING_HPR_ELE_PRICE`` or ``COSTING_ELE_EMISSION_FACTOR``.
A heat pump that cannot
beat the steam it saves at the steam's own price is not designed at all.
To size it on other prices, set ``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE``
(or the cooling ratio) in the problem's options, in the call's
``options`` or in ``heat_pump``'s ``options``; a ratio set there is kept.

An ``HPR_*`` or ``COSTING_*`` setting of the heat pump can stand in any of
the same three places and does the same in each. Where a key stands in more
than one, ``heat_pump``'s ``options`` win over the call's ``options``, and
those over the problem's. A ``COSTING_*`` key in ``heat_pump``'s ``options``
prices the machine alone; in the call's ``options`` it prices the whole
network. The result's provenance names what the heat pump ran with under
``HEAT_PUMP_OPTIONS``.

Each network designed around the heat pump's streams carries a
``NetworkHeatPump`` in ``network.heat_pumps`` (duties, work, COP,
electricity cost, compressor capital) and its total annual cost is

.. code-block:: text

   utility cost + exchanger capital
     + work x COSTING_HPR_ELE_PRICE x COSTING_ANNUAL_OP_TIME
     + heat to outside air x cooling price x COSTING_ANNUAL_OP_TIME
     + annualised (machine capital)

The heat to outside air (``rejected_heat``) is what a refrigerator's
condensers reject to its ``ambient_sink``. It costs what the case pays to
reject heat to ambient, as in the target: under a cooler's
``maximum_heat_flow`` it takes the room the network's own coolers leave, and
what is beyond the limits costs what other cooling there does. Heat its
condensers give to cooling water is an exchanger's duty and is in the utility
cost already.

``utility_cost`` holds the network's utilities, the machine's electricity and
that heat, and ``capital_cost`` the network's own exchangers; the
condenser and the evaporator are exchangers of the network and are priced
there. The machine capital is the target's own wherever the target priced
its machine: a vapour compression or MVR target's installed capital, and
a Carnot target's internal capital (its motor and the areas inside the
machine) under ``HPR_OBJECTIVE`` ``"total_annualised_cost"`` or
``"payback"`` or with an ``HPR_CAPITAL_BUDGET``, all without the
condenser and evaporator. Only a target that prices no machine, Carnot
under ``"auto"`` or ``"operating_cost"``, takes ``heat_pump_cost`` x
condenser capacity. Left at 0, ``heat_pump_cost`` raises a warning that the
compressor is free, also where the target's own capital is used and the
warning does not apply.

A target counts the whole machine, its condensers and evaporators in it. So
do the budget and the payback of a network:
``NetworkHeatPump.installed_capital_cost`` ($) is the machine's own
``capital_cost`` and the installed cost of the exchangers on its streams
(``exchanger_capital_cost``), an exchanger that joins two of them counted
once. ``HPR_CAPITAL_BUDGET`` leaves out every network whose machine costs
more than that, with a warning that names the sum, and ``"payback"`` divides
that sum by the yearly saving. The exchangers stay in the network's
``capital_cost``, so the total annual cost pays for them once.

A load whose networks are all over the budget is designed once more at a
smaller one, scaled by the budget over what the machine costs there. A
retrofit tries such a size once more too, with its target held to a budget as
much lower. If the machine is still over, give a smaller ``load``, or more
``heat_pump_sizes`` in a retrofit.

``HPR_OBJECTIVE`` says what the networks are ranked on. Under ``"auto"`` and
``"total_annualised_cost"`` it is the total annual cost. Under
``"operating_cost"`` it is the operating cost a year ($/y), the electricity
and the heat rejected to air in it, for the networks with a heat pump and
without: the plant that costs least to run is selected. Under ``"payback"``
(years) and ``"least_work"`` (kW of work per kW of duty) the networks without
a heat pump have no value and rank after those that have. Under all three a
heat pump network that costs no less to run than the cheapest without one is
left out, with a warning. A network's ``summary_metrics`` hold the value as
``heat_pump_objective``, with its name and unit.

The network names the heat pump's condenser and evaporator streams, which
the problem does not hold: the design added them to a case of its own. The
machine carries them (``NetworkHeatPump.streams``, the stream input records
of that case, which the network's JSON keeps), so the problem can read the
network again::

   network = design.selected_network          # or its JSON
   problem.design.optimise_duties(network, objective="rating")
   problem.design.retrofit(network, max_modifications=2)

The machine keeps its work and its installed capital, and both are priced at
the settings of the call (electricity and carbon price, operating hours,
interest and service life), as the exchangers and the utilities are. Over
several periods it keeps its work in each (``work_by_period``), so a problem
with other period weights, or the same periods in another order, pays for the
electricity of its own year.

Both build the case again from the problem and the streams the network
carries, on a problem loaded under another project name too, and every
network they return keeps the machine and its annual cost. A retrofit's
designs include the existing machine's electricity in ``utility_cost``, as
a retrofit's own heat pump step does. A heat pump on a site's utility
system (``total_site_heat_exchanger_network``) carries no streams: a site
network is not rated or retrofitted. A network around a vapour compression
heat pump, whose condenser gives its heat in segments, is rated as any other.

On the basic pinch sample (steam at 30 $/MWh, cooling at 10 $/MWh,
electricity at 100 $/MWh) with the compressor at 200 $/kW, the best heat
pump network, designed at 0.4 of the load at multiplier 1.0, frees its
machine down to 0.02 of the load, where it draws 2.8 kW (2,337 $/y of
electricity), and costs 304,845 $/y against 299,602 $/y for the best design
without a heat pump, at multiplier 0.75, which is selected. With steam
at 200 $/MWh the design without it costs 930,071 $/y and the full-load heat
pump design is selected: at multiplier 0.75 the freed machine serves 0.68
of the load, draws 153.9 kW and the network costs 334,354 $/y. At half load
(``"load": {"fraction": 0.5}``) the best heat pump network costs 474,296
$/y, at multiplier 1.5, where freeing grows the machine to 0.81 of the
load, drawing 350 kW, and stops at its 15 passes: where a machine starts
decides where it ends, so leave the load out to have every size tried.

The size of a heat pump is not a variable of the design (unless the
heat pump is freed, below): each size is its own target and its own
networks. Without a ``load`` the design tries every
size worth trying, the load fractions at the kinks of the net load profile
where the lift a heat pump needs jumps or steepens
(``target.hpr_load_kinks().logical_load_fractions``) and the full load, at
every multiplier, and ranks them all. The kinks are those of the profile
at each multiplier, which scaling the contributions moves: the basic pinch
sample's profile steps at 0.4 of its load up to multiplier 1.5 and has no
step at 2.0, where only the full load is designed;
``network.heat_pumps[0].asked_load_fraction`` says which size a network was
designed at, and ``load_fraction`` the share of the load its machine
achieved, which a search can fall short of. With a ``load`` it designs that
size alone.
The run count is multipliers times sizes, plus the design without a heat
pump.

On the basic pinch sample the sizes are 0.4 and 1.0 of the load at
multiplier 1.0; the step moves to 0.42 at 0.75 and 0.37 at 1.5. With the
compressor at 200 $/kW the best network without a heat pump and the best
with one cost, over every multiplier:

.. list-table::
   :header-rows: 1

   * - Steam, $/MWh
     - No heat pump
     - With a heat pump
     - Its size, multiplier
     - Selected
   * - 10
     - 222,022
     - 225,341
     - full load, 1.5
     - no heat pump
   * - 30
     - 299,602
     - 304,845
     - 0.4, 1.0
     - no heat pump
   * - 40
     - 336,621
     - 342,863
     - full load, 1.5
     - no heat pump
   * - 100
     - 559,165
     - 334,070
     - full load, 0.75
     - full load
   * - 200
     - 930,071
     - 334,354
     - full load, 0.75
     - full load

Each size ranks at each multiplier where its target finds a heat pump, so
``design.top()`` shows the best network of every size. Up to 40 $/MWh no heat
pump pays: at 10 and 30 $/MWh freeing shrinks the best one to 6 and 13 kW.
From somewhere between 40 and 100 $/MWh the full load, which saves the most
steam, is the best heat pump and is selected. A full-load case whose design finds no network is designed once
more with the machine at 0.9999 of its size: a level condensing over
0.01 K can sit on the case's pinch and leave no pinch design side a
solution (on this sample at 30 $/MWh and multiplier 1.0).

A condenser or an evaporator is one piece of equipment, or a few on the
working fluid. ``HENS_HEAT_PUMP_STREAM_EXCHANGERS`` (2 by default) is the
most exchangers a network may put on one heat pump stream: a network over
it is left out of the ranking, and a warning says how many were. The cap is
applied to the designed networks, not inside the design models, so with a
low cap a size can lose every network; on the basic pinch sample the
heuristic's networks put one or two exchangers on each heat pump stream,
and a cap of 1 keeps those with one.

Coolers one after another on one utility on a refrigerator's condenser are one
exchanger, in the network and for the cap. A refrigerator that loses every
network, to the cap or because none could be designed, is targeted once more
with no heat to cooling water. That machine is smaller, a warning gives both
sizes, and it is ranked if its networks are within the cap.

Freeing the heat pump in network evolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``HENS_HEAT_PUMP_FREE`` on (the default), the machine's condensing
and evaporating temperatures and its size become free on the network
evolution adopts::

   design = problem.design.heat_exchanger_network(
       heat_pump={"cycle": "carnot", "load": {"fraction": 0.5},
                  "levels": {"condensers": 1, "evaporators": 1}},
       heat_pump_cost=200.0,
   )
   machine = design.top(10)[0].network.heat_pumps[0]
   machine.free.start, machine.free.point, machine.free.passes

The load of a target is where the network starts, not what it must keep: the
temperatures and duties of the machine change as the network is optimised,
also with ``HPR_ENFORCE_HEATING_DUTY``, which holds the target alone. The
result shows both, ``asked_load`` (kW), the load the target was asked for, and
``load``, what the machine serves in the network (a refrigerator's cooling),
on ``network.heat_pumps[0]``, in ``design.view()`` and as
``heat_pump_asked_load_kW`` and ``heat_pump_load_kW`` in ``design.ranking()``.
To keep the target's load, set ``HENS_HEAT_PUMP_FREE`` to ``False``.

The machine moves in passes. Each pass evaluates the actual cycle at the
point, takes the work per unit of condenser heat there and its slopes with
the two temperatures, solves the network with the machine's streams free
inside a range, and then solves that network again with the streams fixed
where it moved them, on the actual cycle (a vapour compression condenser
takes the cycle's own profile there, desuperheat and all). The step is
kept only when that network costs less, so the network returned is never
dearer than the one designed around the target's point; a dearer step
halves the range and a kept step doubles it back, up to its setting.
``HENS_HEAT_PUMP_TEMPERATURE_RANGE`` (10 K) and
``HENS_HEAT_PUMP_SIZE_RANGE`` (0.25 of the condenser duty, or of a
refrigerator's cooling, never above the full load) bound one pass, ``HENS_HEAT_PUMP_PASSES`` (15) the passes, and
``HENS_HEAT_PUMP_TOLERANCE_TEMPERATURE`` (0.1 K) and
``HENS_HEAT_PUMP_TOLERANCE_SIZE`` (0.001) say when the point stands. A
machine the network shrinks under a twentieth of its starting size does
not pay: the loop stops there and its record says it was dropped
(``free.dropped``); the design without it is ranked anyway. Set
``HENS_HEAT_PUMP_FREE`` to ``False`` to keep the target's streams; a machine
the loop cannot free keeps them quietly, with a warning only when the
option is set in the call.

The machine is recorded as it runs at the point it ends at. Its own capital
is what its target's cost law gives it there: a compressor by its suction
flow, a motor by its work, internal exchangers by their area, a machine
shared over periods each at the most any period asks. A Carnot machine under
the default objective, which its target does not price, keeps
``heat_pump_cost`` per kW of condenser. Its COP and ``load_fraction`` are
those of its useful side, the condensers of a heat pump and the evaporators
of a refrigerator, whose size is the one a pass bounds. A step to a machine
over ``HPR_CAPITAL_BUDGET`` with the exchangers on its streams, or under its
turndown in a period, is refused. A machine that starts over the budget is
brought down to it where a network fits around the smaller one, also at a
higher yearly cost, since the design leaves out one that is over. Until it is
within the budget the loop runs all its passes, and after a pass that fails or
costs more it holds the temperatures and changes the size alone.
The loop runs CoolProp's cycle, whichever model the target used
(``free.backend``), and a machine targeted on TESPy says so in a warning.

Each network keeps its own machine: ``NetworkHeatPump.free`` holds the
design point the loop started at (the target's) and the one it ended at,
each a ``HeatPumpDesignPoint`` in JSON form, the passes taken and whether
the point settled, and ``streams`` the machine's streams at the point it
ended at, so the network's JSON rates and retrofits as any heat pump
network does. Its ``reason`` says why a loop stopped at a point it could not
move on from; one that never moved gives a warning too.

On the basic pinch sample at half load, a Carnot target found with one
evaluation and no lift limit (``HPR_MAX_CARNOT_LIFT`` set to ``None``; at
the default 140 K such a target finds no heat pump) evaporates at -6 degC. Freed on the network evolution adopts,
the evaporator rises about 10 K a pass to 98 degC, the condenser settles at
202 degC and its duty falls from 375 to 176 kW: the network falls from
425,140 to 322,668 $/y in 13 passes, 6 s. Started at 0.45 to 0.7 of the load on the same network the
machine reaches the same point; on a network whose evaporator draws on
F2_1 instead of F4 it settles at 37 degC and 233 kW, 360,193 $/y.

The air an evaporator draws on is freed with the machine: it stays at
ambient temperature and carries whatever the cycle draws at the point.
On a case with 1000 kW of heating against 200 kW of waste heat, a
full-load Carnot machine drawing 374 kW of air at -6 degC settles at
10 degC evaporating and 92 degC condensing, drawing 475 kW, and its network
falls from 395,951 to 335,569 $/y in 26 passes.

A machine shared over several periods moves at its own point in each:
every period's temperatures and duty are free, one installed size covers
the largest duty, and each period it runs in draws at least its target's
``HPR_TURNDOWN_DUTY`` share of that size. ``free.start`` and
``free.point`` then hold ``{"periods": [...]}``, a point per period. On the
crude preheat train's machine (a one-evaluation target, again with no lift
limit) the evaporators rise from -6 to 33-39 degC,
the condensers move by -2, +4 and +10 K from turndown to peak, and the
installed size falls from 1,337 to 683 kW: the network falls from 629,447
to 455,916 $/y within 20 passes.

Measured on 2026-12-10 over full designs (depth 1, multipliers 1.0 and
1.5, the compressor at 200 $/kW), freeing paid where a heat pump paid: the
air-source case's best design fell from 360,435 to 335,564 $/y, settling
in 3 passes at no extra run time. On ``basic_pinch`` (Carnot and water
vapour compression) and the crude preheat train no heat pump pays at these
prices, and the loop shrank every machine toward nothing; the drop rule
stops those loops early. The passes of the machines that settled ranged
from 3 to 16.

The loop can end at a dearer machine from one starting size, temperature or
``dt_cont`` multiplier than from another, so compare a few of them.

The machine is freed on the topology evolution adopted; the search over
topologies keeps the target's streams. A VC+MVR machine or a parallel
vapour compression machine with more than one condenser or evaporator (a
Carnot machine or a vapour compression cascade of any levels is freed, see
`A machine with several levels`_), a machine shared over periods that is
off in one, a design without network evolution, one with an overdesign
margin or with utility levels held in evolution
(``HENS_EVOLUTION_LEVEL_HOLDS``), and a network with heaters or coolers
between stages or one whose heat pump streams may meet a segmented stream
keep the target's streams, with a warning when the call sets
``HENS_HEAT_PUMP_FREE`` in its options.

A heat pump on a site's utility system
(``total_site_heat_exchanger_network(heat_pump=...)``) is freed too. Its
levels stay at the site's levels and only their duties move; each pass is
checked by solving the moved site network's duties again, priced by the
site balance, and the site is evolved once, from the point the loop keeps.

A multiplier and size at which no heat pump target is found, or no network
is designed around its streams, is left out with a warning, and so is a
multiplier at which the process needs none of what the machine gives. ``record=`` is
not available with ``heat_pump=``.

On a problem with several periods the heat pump is solved as one machine
over all of them (``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``, which the
design turns on itself), and its streams carry a value in every period:
on the crude preheat train sample the one-evaluation target above gives
its condenser 184, 750 and 1337 kW
at turndown, base and peak, at 227, 236 and 248 degC. The network is
synthesised on the design basis and fitted to every period like any other,
and the fit adds no heater or cooler to a heat pump stream. The machine's
electricity is its work in each period weighted by the period weights, its
compressor is sized on its largest condenser duty, and
``NetworkHeatPump.condenser_duty`` and ``evaporator_duty`` are those
largest duties. Without a ``load`` the sizes tried are the load kinks of
every period, since the profile and its kinks differ between periods; a period
without heating (for a refrigerator, without cooling) gives none.
A period the machine is off in (an off season, or a load too small to run
for) gives its streams no heat flow there and adds no work, while keeping
its share of the year. A segmented (vapour compression) stream keeps its
segments in every period, each with that period's temperatures and duty,
and a stream carries no heat in a period the machine is off in.
The air an
evaporator draws on is written in every period at that period's air duty:
it is one stream at the ambient temperature, which is a single setting,
and where the target's own period draws no air it is built from the
configuration as the heat pump service builds it.

``with_heat_pump_streams`` takes a heat pump target solved on this problem
as it stands, a heat pump or a refrigeration target on the process: a
target from another problem, one solved before the inputs changed, and a
refrigeration target on the utility system are refused. On a problem with several
periods it takes the target of a heat pump on the process solved as a
shared design
(``options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}``), whose streams
it writes with a value per period; any other target there holds one
period's streams and is refused. Electricity and the compressor are not
in the new case: its targets price the exchangers, the utilities and the heat
a refrigerator rejects to outside air, and a network designed on it the
exchangers and the utilities only. ``heat_pump=`` on the original problem
gives a network with the machine's whole bill.

The three HPR shortcuts accept a current, local, unmodified scalar HPR result;
strings, whole result collections and other target kinds are unsupported.
Omitted zone and period selectors inherit the HPR result. Explicit conflicts,
``include_subzones=True``, shared HPR aggregates and scalar-handle broadcasting
through all-period or workspace batches fail clearly. Thermal overrides cannot
change a frozen basis; placement search controls remain available in ``options``.

This is sequential optimization with HPR duties and temperatures fixed. To
resize HPR, retarget on a process case. Residual cases support allocation and
placement; other analyses require original physical streams. Their input JSON
retains the residual basis, but ordinary JSON serialization does not persist a
solved result cache: reconstructing it creates an unsolved case. A derived target
belongs to its derived case, rather than becoming a local handle on the source.

A machine with several levels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Carnot machine of several condensers and evaporators, the default 3
condensers and 2 evaporators included, is freed as the machine of one of
each is: every level moves on its own. The machine is taken as a cascade
of Carnot cycles, in which a condenser and the evaporator it feeds within
the cascade are one saturation temperature, so each level's temperature
and each condenser level's duty are free in the network solve, and the
cycle sets what each evaporator level draws. The model of the work and
the draws is first order in every level's temperature and linear in each
condenser level's duty, taken from the cycle at the pass's point.

Two rules keep the machine one machine:

- Neighbouring levels, the condensers hottest first and then the
  evaporators, stay ``HPR_MIN_STAGE_LIFT`` (20 K) apart, or as far apart
  as they start if that is less: a stage may widen, but it closes no
  further than its slack to the minimum. Levels cannot cross.
- A level with no duty at the pass's point has no stream in the network,
  so the network cannot move it: it follows its nearest level on its side,
  by that level's move.

Every level moves within the pass's whole range
(``HENS_HEAT_PUMP_TEMPERATURE_RANGE``), as a machine of one level does.
A pass whose fixed-stream network is kept doubles the ranges back, never
past their settings; a dearer one halves them, so the loop narrows only
while it fails. A pass dearer than the best by less than
``HENS_HEAT_PUMP_COST_TOLERANCE`` of it (0.01) is within the scatter of
the check itself (two checks of nearly the same point differ by about 1 %
on the crude preheat train), so the loop goes on from it at the same
ranges, still returning the cheapest network it checked. A case whose
check scatters more or less can set its own share; 0 halves the ranges
on any dearer pass, as before.

On a heating profile with two kinks, 200 kW from 100 to 130 degC and
100 kW from 170 to 180 degC, a 2x1 machine with condensers at 160 and
150 degC lifts its upper condenser 40 K, to serve the upper kink in place
of steam, and its lower one 22 K: the gap between them widens from 10 to
28 K, which a machine whose levels moved together could not do.

A vapour compression cascade of several levels is freed the same way.
Each process level is one saturation temperature and moves on its own;
where one stage's condenser feeds the next stage's evaporator, the two
follow the levels, the condensing temperature the evaporating one plus the
link's approach (0 K between stages of one fluid, ``HPR_DT_CASCADE_HX``
between different fluids). Each stage keeps its fluid: a point where a
stage would run past what its fluid can (a pressure ratio, discharge or
suction pressure, or a wet discharge) is refused, and the pass counts as
dearer. A heat pump's warmer evaporators draw their share of what the
machine draws, in the split the network solved, the coldest the rest; a
refrigerator's lower condensers reject their share likewise. Levels a
target leaves idle above its hottest condenser with duty, or below its
coldest evaporator with duty, run stages that carry nothing, so they do
not count wherever they sit. The cascade's levels model is off its cycle
by up to 1.6 % with one level moved 10 K (a link between two fluids, one
near its critical point) and by at most 0.6 % at 5 K, so a cascade moves
half ``HENS_HEAT_PUMP_TEMPERATURE_RANGE`` a pass.

Each vapour compression condenser level's subcooling and each evaporator
level's superheat are free too. A level's subcooled liquid, or superheated
vapour, runs on past its target's outlet at the cycle's heat capacity
flowrate: a condenser's outlet no lower than its circuit's evaporating
temperature plus the least approach of a match its stream may make, an
evaporator's no higher than its circuit's condensing temperature less that
approach, and no nearer saturation than the target's superheat. Each pass
moves an outlet no further than the level's temperature range, and a
tail's heat counts towards the condenser's full load and capital budget.
A free solve with these tails that fails is solved again without them. A
machine shared over periods, a site machine, a refrigerator and a level
whose stream meets a utility keep their target's subcooling and superheat.

Next steps
----------

- :doc:`heat-exchanger-network-synthesis` explains the design search the heat pump joins.
- :doc:`network-retrofit` adds a heat pump step to an existing network.
- :doc:`site-network-design` designs a site, with a utility heat pump.
