Heat Exchanger Network Synthesis
================================

Related pages: :doc:`multiperiod-network-design`, :doc:`site-network-design`, :doc:`network-duty-optimisation`, :doc:`network-retrofit` and :doc:`heat-pumps-in-network-design`.


Install the HEN synthesis extra before running solver-backed methods. It
brings Pyomo, HiGHS and Ipopt, which pinch design and network evolution need:

.. code-block:: bash

   python -m pip install "openpinch[synthesis]"

The thermal derivative's default solver, Couenne, comes with the ``couenne``
extra through the IDAES solver download; without it that step runs on
MindtPy (HiGHS and Ipopt), with a warning. MindtPy's outer approximation is
exact only on convex models: on the non-convex thermal derivative it may stop
at a worse network than Couenne, or find none. Install Couenne with:

.. code-block:: bash

   python -m pip install "openpinch[synthesis,couenne]"
   idaes get-extensions

Ranked Synthesis
----------------

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem(
       "Four-stream-Yee-and-Grossmann-1990-1.json",
       project_name="Four Stream",
   )
   design = problem.design.heat_exchanger_network(
       dt_cont_multipliers=[1.0, 1.4, 1.8],
   )

   top = design.top(3)
   network = design.network(rank=1)
   grid = design.grid(rank=1)

The default call, ``problem.design.heat_exchanger_network()``, took 8 s on
``basic_pinch.json`` and 5 s on the four-stream case on an Apple M3 Max
(14 cores, macOS, Python 3.14) on 2026-12-13; with ``heat_pump="carnot"`` on
``basic_pinch.json`` it took 211 s on 2026-12-26, with the heat pump freed in
evolution (see :doc:`heat-pump-workflows`).

The design view also exposes ``selected_network``, total recovery, hot and cold
utility duty, and ``utility(name)``. Serialize the complete result with
``design.result.model_dump(mode="json")``.

The ranked networks are every network the run verified and costed, one per
topology (the cheapest): the networks each task ends with, and every network
an evolution search finds that improves on its best so far. They rank in
ascending total annual cost alone; a total site network ranks by the site's
total annual cost (its net utility use after the site utility balance).
Whether a network holds its utility levels at the targeted duties is
reported with it (``holds_utility_levels`` in the record) but does not move
it in the ranking, so the selected network is the cheapest one verified.

``design.ranking()`` lists them as a table. A row's ``utility_cost`` (with the
electricity of its heat pumps), ``capital_cost`` (the exchangers) and
``machine_capital_cost`` (all its heat pumps and refrigerators, annualised) add
up to its ``total_annual_cost``, and ``units`` counts the exchangers with duty
in at least one period. ``design.view(rank=, period_id=)`` gives one network
as plain data with the same rows and totals. On a site network
``total_hot_utility`` and ``total_cold_utility`` are its net import and dump,
and the heaters' and coolers' own duties are ``gross_hot_utility`` and
``gross_cold_utility``. The view also lists the network's machines
(``heat_pumps``) and splits its recovery into ``process_heat_recovery`` and
``machine_heat_recovery``, the part on the machines' own streams. Streams
written into a case with ``with_heat_pump_streams`` count as process streams,
since the network then holds no record of a machine.

The controllability score (see :doc:`/api/service-layer`) checks a network for
outlets that nothing can hold. It counts process outlets only and does not rank
designs.

Networks as They Are Found
--------------------------

Pass ``problem.design.network_record()`` as ``record=`` to see the networks
while synthesis runs. Each network enters the record as soon as it is verified and
costed in its final form: on a multiperiod median or period basis it is first
fitted to every period, and with an overdesign margin it is rated at the
margin. The record is thread-safe; another thread polls it:

.. code-block:: python

   import threading
   import time

   record = problem.design.network_record()

   def watch():
       version = 0
       while True:
           change = record.changed_since(version)
           if change is not None:
               version = change["version"]
               for entry in change["entries"]:
                   print(entry["key"], entry["method"], entry["total_annual_cost"])
               if change["status"] != "running":
                   return
           time.sleep(0.5)

   watcher = threading.Thread(target=watch)
   watcher.start()
   design = problem.design.heat_exchanger_network(record=record)
   watcher.join()

``record.version`` rises with every change. ``record.snapshot()`` returns the
whole record as new JSON-ready data: ``version``, ``status`` (``"pending"``,
``"running"``, ``"complete"`` or ``"failed"``), ``selected`` (the selected
entry's key once complete) and ``entries``, cheapest first, each with its
``key``, ``rank``, ``method``, ``task_id``, ``dt_cont_multiplier``,
``total_annual_cost``, ``unit_count``, ``version`` and ``network`` (the
network's JSON). ``record.changed_since(version)`` returns ``None`` when
nothing has changed, else the same header, only the entries added or replaced
since ``version``, and ``order``, every key in rank order. Entries are never
removed: a topology found again at a lower cost replaces its entry under the
same key, so a reader merges entries by key. Equal costs are ordered by task
id and then topology, so the contents and order do not depend on the order in
which worker processes finish.

On completion the result ranks exactly the record's networks and selects its
first. A record collects one call. With ``HENS_MAX_PARALLEL`` above 1, worker
processes send their networks to the calling process, which holds the record;
fitting and rating run there. Fitting and rating every improvement adds
solves, so a fitted or overdesigned design takes longer than one that fits
and rates the selected network alone did.

Exchanger Approach Temperatures
-------------------------------

Synthesis runs once per ``dt_cont_multipliers`` value
(``HENS_DT_CONT_MULTIPLIERS``; unset, the search width sets them: 0.75, 1.0
and 1.5 at the default width). A multiplier scales every
stream's, segment's and utility's ΔT contribution, as a zone ``dt_cont``
multiplier does in targeting, so 1.0 designs at the contributions the pinch
targets use, and a match between two streams needs the sum of their scaled
contributions. A stream whose ``dt_cont`` multiplier is locked keeps its own
contribution, as in targeting. A contribution of 0 stays 0: a match is held to the
sum of its two sides' scaled contributions, and to 0.1 K only when that sum
is smaller. Results, manifests and networks record the multiplier; to reuse
an older approach-temperature grid, use multiplier = dTmin / (2 x
``THERMAL_DT_CONT``), so 14 K at the 5 K default is 1.4.

The multipliers set the pinch design step: the energy targets the seed
networks meet and the minimum approach of their exchangers, which for each
match is ``max((dtcont_src + dtcont_snk) x m, 0.1 K)``: the sum of its two
sides' contributions times the multiplier ``m``. The thermal derivative
step that follows minimises hot utility (the utilities' cost where a side
has a choice of utility), letting each exchanger's approach close down to a
share of that pinch design approach:
``max((dtcont_src + dtcont_snk) x m x share, 0.1 K)``. Network evolution then
minimises total annual cost and chooses each approach from the cost
settings down to the same floor: with cheap area, exchangers close toward
it; with dear area, they open up and the network uses more utility than
the target. A thermal derivative network can therefore cost more than its
seed (9 % more on the four-stream example), so ``design.thermal_derivative()``
ranks its seeds alongside its own networks and returns the cheapest; evolve the
result with ``design.network_evolution()``.

Each evolution step tries, from each branch, removing its weakest matches,
adding its most promising ones and, in the branched search (more than one
add or remove branch, the default), taking out its smallest heater or
cooler. The evolution model prices every heater and cooler it allows as a
unit whatever its duty, so only that move drops one: on the four-stream
example it takes a 160 kW cooler off Raw Milk, 0.27 % cheaper (154,436
against 154,854). A unit taken out stays out in that branch's later steps.
Where the smallest one has to stay, the step takes the next smallest it has
not tried. Heaters and coolers between stages are not taken out.

On a case with a segmented stream, the stage-wise model evolution works
on cannot always keep a pinch design's splits on a segment, so an evolved
network can end dearer than the seed it started from. The seeds rank with
the evolved networks, so the cheaper pinch design network is the one
selected. An evolution whose starting network finds no solution is tried
again from that network's own heat positions, and then from an even spread;
one still lost gives a warning with the solver's reason, and its seed stays in
the ranking.

``HENS_MIN_EXCHANGER_APPROACH_SHARE`` is the share. It defaults to 0.25, so
a match of two 5 K streams, held to 10 K in pinch design at a multiplier of
1.0, may close to 2.5 K afterwards. At 0 every match may close to 0.1 K. At
0.5 the same match keeps 5 K or more:

.. code-block:: python

   design = problem.design.heat_exchanger_network(
       dt_cont_multipliers=[1.0],
       options={"HENS_MIN_EXCHANGER_APPROACH_SHARE": 0.5},
   )

The share must be below 1: at 1, evolution cannot start from a pinch design
network whose exchangers sit exactly at that approach.
``verify_network_feasibility`` checks each match against the approach the
network records for its pair, which is this share of the match's
contributions: an evolved network of two 5 K streams at 0.25 fails a match
below 2.5 K. A network that records no approach is checked against none.
A thermal derivative or evolution network
records the share it was designed with
(``source_metadata["min_exchanger_approach_share"]``, and in its
``summary_metrics`` so that its JSON keeps it), and a fit to every
period, a rating or an overdesign of it holds that share, whatever the
configuration says by then. A network also records the dt_cont multiplier
it was designed at (``summary_metrics["dt_cont_multiplier"]``), which its
JSON keeps as well, so a network designed at 1.5 is rated at 1.5 times its
streams' contributions from the object and from its JSON alike. A network
solved at one minimum approach on every exchanger (a duty optimisation or
a retrofit given ``min_approach_temperature``, or a fit that fell back to
the 0.1 K guard) records it as ``summary_metrics["approach_temperature"]``, and a
later rating, overdesign or retrofit that is given no approach holds that
one. A duty optimisation given no ``min_approach_temperature`` held every
pair's contributions at its dt_cont multiplier, and records that multiplier
with an approach share of 1, so a later solve holds the same contributions.
``exchanger_approach_temperatures`` are not recorded: give them again
to a later solve that should hold them.

Several Hot or Cold Utilities
-----------------------------

Synthesis uses every hot and cold utility in the problem. Each heater and
cooler is one (stream, utility) pair at the end of the stream, with its own
duty, approach temperatures at both ends, price and area, so a stream can be
finished by the cheapest utility that reaches its target. In
``dairy_chilling_multiperiod.json`` the chilling streams, which end at 2 to
5 C, are cooled by glycol, while cooling water takes heat only where it can.

- A utility whose inlet cannot meet its approach at a stream's target in some
  period is never matched with that stream.
- Several heaters or coolers at a stream's end stand one after the other:
  the stream meets the coolest heater first and the warmest cooler first,
  and each is sized over its own part of the end. A utility stands at the
  end only when it could finish the stream alone. With several hot or cold
  utilities, synthesis can also place a heater or cooler between two stages,
  so a utility that cannot reach the target still serves the stream before
  it, and a sliding utility such as hot water is cut into slices that run in
  series.
- The pinch design method solves each side of the pinch at its utility
  target. With ``HENS_UTILITY_PLACEMENT: "price"`` a side with a choice of
  utilities prefers the cheaper ones, in series on a stream where that is
  cheaper; with ``"temperature"`` each utility
  level carries the duty targeting gives it. Heuristic networks and the extra MILP networks keep those targets.
  A side on which no design can hold the levels at their targets is
  designed without them, choosing levels by price, and a ``UserWarning``
  names the task and the side: its networks may then hold some levels and
  not others (a heat pump's evaporator kept and its condenser replaced by
  steam, for example).
  The thermal derivative and network evolution steps that follow do not
  hold the levels: they trade utility for area by price, and the ranking
  is by cost alone, so a network that moved duty off a level is selected
  when it is cheaper.
  ``HENS_EVOLUTION_LEVEL_HOLDS: "fixed"`` (default ``"none"``) holds each
  level at its target in those steps too, for a single process. On the
  four-stream Yee and Grossmann case with a second level added on each side,
  the pinch design holds 450 kW of HP steam at a total annual cost of
  166,644; unheld, its evolved networks use 481 to 572 kW and one of them
  is selected, at 154,436; held, the evolved networks keep 450 kW and the
  best costs 159,442.
  The main MILP network then drops stages that carry a small share of its
  recovery, which can move that recovery to utility.
- The default ``HU`` and ``CU`` that input preparation adds as backups serve
  what the given utilities cannot: a design takes from them the duty its target
  leaves there, at their own price (:doc:`input-formats-and-validation` gives
  it), and one ``UserWarning`` for each names the duty the returned network
  takes, the price and the utilities given beside it. No design takes more than
  that, even where the default is the cheaper one, but for the cases below. A
  design that finds no network within that duty raises, although one that took
  a little more may exist. The defaults take no part where the given utilities
  reach every target. Work on a network that runs on a default (evolution, the
  thermal derivative, duty optimisation, a site step, the fit to every period)
  holds it stream by stream: each stream may take the heat no given utility
  reaches on it at the approach, or what the network already takes from the
  default there if that is more, and none otherwise. A network designed on one
  period may leave the default alone on a stream that a given utility serves in
  part. Its fit to every period is then made a second time with that utility on
  the stream, before the last match where it stops short of the end, and the
  second fit is kept if there is one. Three cases take more than the target
  leaves: a stream that no given utility can finish or serve between two
  stages, as one with segments, takes all its utility duty from the default;
  several streams that each need some may together need more than the whole
  process; and a network that no second fit can bring within its limits keeps
  the first. A rating and a retrofit keep the default units the network has and
  do not hold their duty. Beside a given utility whose ``maximum_heat_flow`` is
  below all the heat of the streams it could serve, the default has no limit
  either, and may take more than the capped utility has to leave it.
- A utility in segments runs through its whole range in every heater or
  cooler, as one given in a line does: it leaves at the end of its profile and
  each kWh costs the mean of its segments' prices, weighted by their duties.
  It stands only at the end of a stream: a design gives it no slices in series
  between the stages, as it does a sloping utility given in one line. The
  network with it can then cost up to twice as much, and the oil or water can
  be left unused beside a dearer steam. ``heat_exchanger_network`` warns when it
  takes duty from a dearer utility, the carbon in both prices, while one in
  segments that may serve the stream has more to give;
  compare such a design with the utility given in one line from its supply to
  its return.
- A stream that its only utility cannot finish, steam at 205 degC and a target
  of 200 at a 10 K approach, say, takes the utility before its last match and
  ends on a hotter stream. A pinch design tries that where it finds no network
  otherwise; it is not offered to a stream with segments.
- ``HENS_FORBIDDEN_MATCHES`` rules matches out, for layout, safety or
  operability reasons the stream data cannot show. Each entry is a pair of
  names, the hot side then the cold side, and either may be a process
  stream or a utility: ``["H1", "C2"]`` forbids that recovery match,
  ``["HPS", "C1"]`` heating C1 with HPS, ``["H1", "CW"]`` cooling H1 with
  CW. A name is the stream's or utility's name, or its full key
  (``"Plant.H1"``, ``"Hot Utility.HPS"``) where two zones share a name.
  Every step honours the list. A pinch side takes no heater below the pinch
  and no cooler above it, so it cannot make up for a recovery match it may
  not use: when the list leaves pinch design no network, the run warns and
  starts network evolution directly, at the ``HENS_STAGE_SELECTION`` stage
  counts. Forbidding the only utility that can finish a stream leaves no
  design at all, and the run fails with no successful task. A problem with
  only hot or only cold streams has one network, of heaters or coolers at
  the levels its utility targets give, so nothing can be traded: when that
  network needs a forbidden pair the run raises ``ValueError`` naming it,
  and the way round is to change what the targets may use (a utility's
  maximum heat flow, say). Retrofit proposes no new unit on a listed
  pair, and a unit already installed on one stays, with a warning that
  names it.

Named Advanced Methods
----------------------

.. code-block:: python

   wider = problem.design.heat_exchanger_network(width=2, depth=3)
   pinch_design = problem.design.pinch_design()
   thermal = problem.design.thermal_derivative(
       (pinch_design.selected_network,)
   )
   evolved = problem.design.network_evolution(
       (thermal.selected_network,)
   )

Called without seed networks, ``thermal_derivative()`` and
``network_evolution()`` start from the design already stored on the problem,
whichever method made it: its selected network first, then its other ranked
topologies, up to ``HENS_BEST_SOLUTIONS_TO_SAVE`` networks in all. So
``problem.design.pinch_design()`` followed by
``problem.design.network_evolution()`` evolves the pinch design networks:
only the selected one at the default ``HENS_BEST_SOLUTIONS_TO_SAVE`` of 1.

Both steps rank the networks they were given beside the ones they find, each
priced at the call's own costing, so neither returns a dearer network than it
started from. A network designed for another case (other loads, temperatures
or film coefficients, or one period of several) gives only its matches: it is
not ranked, and a warning names it and the difference. One difference is not
seen: a network read from JSON does not record its streams' film coefficients.
If they were lower than this case's, its exchangers are larger than they need
be, so it is ranked, at the cost of those areas.
The ranking's ``method`` column shows which step made the selected network. A
total site network keeps the site cost it was designed at, with a warning.

Successful synthesis stores the serializable result on
``problem.results.design`` (the ``TargetOutput.design`` field). The design view
provides the selected network, ranked candidates, manifest, diagnostics, and
task metadata without requiring process engineers to call contributor services.

Heuristic Pinch Design
----------------------

The pinch design step, in ``problem.design.pinch_design()`` and the main
synthesis workflow, designs networks with the classic Linnhoff pinch design
rules by default. On each side of the pinch it:

- matches the streams at the pinch that cannot use a utility on that side
  (hot streams above the pinch, cold streams below), with partners whose CP
  is at least their own and no more such streams than partners, splitting
  streams where either rule fails;
- ticks each pinch match off at the smaller of its two loads, also allowing
  the match one stage further out when a split's mixed branches would break
  the approach;
- matches the remaining loads away from the pinch, the stream nearest the
  pinch first, with partners whose temperatures keep both ends of the match at
  the minimum approach (a pair matches again further out only when no new
  partner can take the load);
- gives the loads left on the other streams to utilities, allowing every
  utility that can reach them.

It enumerates the alternatives at each decision (pinch matches, optional
splits and partners away from the pinch), streams of similar CP first, up to
``HENS_HEURISTIC_PDM_NETWORKS`` networks per dt_cont multiplier (default
50). At search depths 0 and 1, when the option is unset, a case of more than
30 process streams gets fewer: 50 times (30 / streams) squared, at least 10
(10 for a 64-stream case). Each proposal is then solved by the pinch design
side model with only its matches allowed, so its duties and temperatures are
consistent and it meets the utility targets; the sides are joined,
stage-reduced and verified like the pinch design networks. Proposals the
model cannot solve or verify are dropped. A heuristic task has a wall-clock
limit of 300 s: past it, each side stops at its first realised proposal and
the joining at its first network, and a warning says the task kept the
networks found so far. With several operating periods, each period is designed
on its own and a proposal is the union of one design per period, one shared
topology.

A side left with fewer complete proposals than the cap is searched again by
two fallbacks in turn, least intrusive first, and their new proposals follow
the first search's: the first also tries the next nearest must streams to the
pinch, not just the nearest; the second lets a stream that no partner can take
in series split a partner away from the pinch, matching it in parallel with
that partner's last match where the stage keeps its approach. A side the first
search fills is not searched again.

In the main synthesis workflow the cheapest heuristic networks seed network
evolution directly (from search depth 1): ``HENS_HEURISTIC_PDM_EVOLUTION_SEEDS``
per dt_cont multiplier, 3 at depths 1 and 2, set by the depth (see below).
The rest stay final candidates as they are. Heuristic networks never go to the
thermal derivative method.

From search depth 2, or with ``HENS_PDM_MILP`` set, the MILP pinch design
method runs as well: it solves each side for minimum utility cost and then the
fewest units. From depth 2 its main networks go to the thermal derivative
method, and its extra minimum-unit networks (and from depth 3 all its
networks) straight to evolution; below depth 2, with ``HENS_PDM_MILP``, all
its networks seed evolution directly. With ``HENS_HEURISTIC_PDM_NETWORKS`` at 0 the MILP runs on its own.
At any depth, the MILP also runs at each dt_cont multiplier where the
heuristic realises no network, and its networks take the heuristic's place.
The heuristic's side models are solved with HiGHS when it is installed,
whatever ``HENS_SOLVER_PDM`` names.

.. code-block:: python

   heuristic_only = problem.design.pinch_design()
   with_milp = problem.design.pinch_design(options={"HENS_SEARCH_DEPTH": 2})

Search Width, Depth and Convergence
-----------------------------------

Synthesis searches in two directions, set by ``width`` and ``depth`` on
``heat_exchanger_network()`` or by ``HENS_SEARCH_WIDTH`` and
``HENS_SEARCH_DEPTH``. The width picks the dt_cont multipliers:

.. list-table::
   :header-rows: 1

   * - Width
     - dt_cont multipliers
   * - 0
     - 1.0
   * - 1 (default)
     - 0.75, 1.0, 1.5
   * - 2
     - 0.5, 0.75, 1.0, 1.5, 2.0
   * - 3
     - 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0

The depth picks the stages run at each multiplier and their effort:

.. list-table::
   :header-rows: 1

   * - Depth
     - Stages
     - Heuristic networks
     - Heuristic networks evolved
     - Evolution breadth
   * - 0
     - heuristic pinch design only
     - 50
     - none
     - none
   * - 1 (default)
     - heuristic, then evolution
     - 50
     - 3
     - 2
   * - 2
     - heuristic and MILP; MILP through the thermal derivative method
     - 50
     - 3
     - 2
   * - 3
     - as 2; every MILP network also straight to evolution
     - 50
     - 20
     - 2
   * - 4
     - as 3
     - 50
     - 50
     - 3

The extra minimum-unit MILP networks are not part of the depth: set
``HENS_PDM_MIN_UNIT_NETWORKS`` and ``HENS_PDM_EXTRA_UNIT_NETWORKS`` (both 0 by
default) to add them at any depth that runs the MILP.

With more than one hot or cold utility, ``HENS_UTILITY_PLACEMENT`` sets how
synthesis shares duty between the levels. ``"temperature"`` holds each level
at the duty targeting gives it by temperature: the least valuable (lowest
exergy) level serves first whatever the prices, so a process uses the steam
others on its site can raise. ``"price"`` lets the pinch design choose the
levels by utility cost, as an isolated process would: a stream may still
take one utility after another, cooling water and then chilled water for
example, and price decides each duty. ``"auto"`` (the default) is
``"price"`` when the design covers one process zone, for example
``heat_exchanger_network(zone="Hospital[S]")`` or a problem of one process. A
process zone is one process however deep it lies in the zone tree and
whatever it is cut into; two unit operations directly under a site are two.
A design that covers more than one process holds each level at its target in
the case's own order (``DIRECT_UTILITY_ORDER``). A total site design starts from
a ``"price"`` and a ``"temperature"`` design of each process.

A utility whose temperature slides, such as hot water from 90 to 70 C, is
run through slices in series in either mode, so one utility flow heats (or
cools) several process streams in turn and reaches streams a single heater
on its whole range could not. ``HENS_UTILITY_SLICES: false`` turns the
slices off: each heater and cooler then runs its utility over the whole
range, and a level it cannot hold is chosen by price instead, with a
warning.

An option set explicitly overrides the level that would set it:
``HENS_DT_CONT_MULTIPLIERS`` (the ``dt_cont_multipliers`` argument) the width,
and ``HENS_HEURISTIC_PDM_NETWORKS``, ``HENS_HEURISTIC_PDM_EVOLUTION_SEEDS``,
``HENS_PDM_MILP``, ``HENS_EVM_N_AD_BRANCHES`` and ``HENS_EVM_N_RM_BRANCHES`` the
depth. A call's
``width`` and ``depth`` win over the call's ``options``, which win over the
stored options for that call only. A governed option stored on the problem
also wins over a stored level: a stored ``HENS_PDM_MILP: false`` keeps the
MILP off even with a stored depth of 2. A width or depth given in the call, as an
argument or in its ``options``, also sets the options it governs, over stored
ones, unless the same call sets them: ``heat_exchanger_network(width=2)`` on a problem that stores
``HENS_DT_CONT_MULTIPLIERS`` runs the width-2 multipliers. The levels that ran
are in ``design.result.manifest.search_width`` and ``search_depth``. The other
``HENS_*`` keys, such as ``HENS_STAGE_SELECTION`` (the ``stages`` argument)
and ``HENS_SOLVE_TOLERANCE``, are listed with
their defaults in :doc:`../api/configuration-options`. ``stages`` lists the
stage counts of the direct network evolution runs made when Couenne is
missing; ``HENS_PDM_STAGES`` sets the MILP pinch design stage counts above
and below the pinch.

A solve that stopped before converging, for example at the IPOPT iteration
limit, is logged as an ``[Unconverged]`` warning. Its network still seeds the
steps that follow, but it is left out of the final ranking, so a low objective
from an unconverged model cannot win on cost. Networks that fail
``verify_network_feasibility`` are left out in the same way. When no converged,
feasible network remains, the design method raises ``WorkflowContractError``;
if a solve stopped at a limit, the error names the solver options that raise
it.

Settings for long or stubborn runs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Change ``width`` and ``depth`` first. These options are for a run that is
still too slow, or that finds no network:

- ``HENS_EVM_BEAM_WIDTH`` (4) is how many topologies network evolution keeps
  from one step to the next when it explores more than one branch. More finds
  better networks on large cases and takes longer in proportion.
- ``HENS_TDM_PARENT_LIMIT`` caps how many MILP networks, cheapest first, the
  thermal derivative step refines. Unset, it refines them all, which is often
  the longest part of a depth 2 run.
- ``HENS_DERIVATIVE_THRESHOLDS`` (``[0.5]``) is the least heat a match must
  gain per unit of area in that step. Each value is a run of its own, so
  ``[0.3, 0.5]`` doubles its work.
- ``HENS_PDM_STAGE_PAIR_LIMIT`` adds up to that many MILP pinch designs with
  other stage counts above and below the pinch (none unless set, 12 at most).
  It is read only when the MILP runs at every multiplier: at depth 2 and
  above, or with ``HENS_PDM_MILP``. Try it there when pinch design finds too
  few networks. The MILP that steps in when the heuristic finds none does not
  read it.
- ``HENS_STAGE_PACKING`` (``"auto"``, which means none) keeps active stages
  together in the integer models of ``"pdm"``, ``"tdm"`` or ``"all"``. It
  removes equal solutions from the search.
- ``HENS_SOLVER_TDM`` (``"couenne"``) chooses the thermal derivative solver.
  ``HENS_SOLVER_OPTIONS_PDM`` and ``HENS_SOLVER_OPTIONS_TDM`` pass tolerances
  and limits to a step's solver, for example
  ``{"HENS_SOLVER_OPTIONS_TDM": {"time_limit": 600}}`` for Couenne; a name no
  supported solver has is refused.
- ``HENS_RUN_ID`` (``"default"``) labels the tasks, results and exports of a
  run, so several runs can be told apart afterwards.

Serialized Network Input
------------------------

The supported bridge carries the exact JSON-visible runtime dump through
``TargetInput.network``. Here ``network`` is the rank-1 network from Ranked
Synthesis:

.. code-block:: python

   import json

   from OpenPinch.contracts.input import TargetInput
   from OpenPinch.resources import read_sample_case

   case = json.loads(read_sample_case("Four-stream-Yee-and-Grossmann-1990-1.json"))
   network_payload = network.model_dump(mode="json")
   input_data = TargetInput.model_validate(
       {
           "streams": case["streams"],
           "utilities": case["utilities"],
           "network": network_payload,
       }
   )

   restored = TargetInput.model_validate_json(input_data.model_dump_json())
   assert restored.model_dump(mode="json")["network"] == network_payload

The nested value is a transport schema, not a synthesis seed. Private solver
and source metadata are absent from the dump and rejected if manually added.
Endpoint classifications use title-case ``StreamID`` values: ``Process`` and
``Utility``. ``Unassigned`` and legacy lowercase values are invalid.

Segmented Variable-Heat-Capacity Streams
----------------------------------------

A variable-heat-capacity process stream remains one physical parent on the hot
or cold solver axis. Its ordered internal segments define the local
temperature--duty relation, heat-transfer coefficients, and exchanger area;
segment count does not inflate physical stream, match, exchanger, or stage
counts.

HEN preparation retains ordered segment temperatures, cumulative duties, local
heat-capacity flowrates, heat-transfer coefficients, and deterministic segment
identities. Stage balances advance a cumulative parent heat coordinate through
the piecewise ``T(Q)`` profile. Pinch decomposition can split the active profile
while preserving the one physical parent identity.

Couenne and HiGHS use interval-disjunctive piecewise mappings. IPOPT uses
active-segment refinement and repeats the continuous solve until the selected
intervals stabilize. An unresolved active-segment solve is rejected with solver
guidance; OpenPinch does not silently substitute an average parent ``CP``.

Each selected parent-level exchanger can expose ordered
``segment_area_contributions``. A contribution records its period, hot and cold
segment identities, slice duty, local endpoint temperatures, local heat-transfer
coefficients, LMTD, and area. The multiperiod design area is the maximum
period-total slice area, not a sum of segment maxima taken from different
periods.

Area Objective and Reported Area
--------------------------------

The nonlinear topology and total-cost objective retains the smooth Chen area
surrogate. After solving, OpenPinch calculates reported exchanger area from
ordered duty-aligned slices with their local terminal temperatures and
heat-transfer coefficients. These segment-summed areas are used for result
verification, ranking, and derivative calculations. A future exact
logarithmic-LMTD formulation would be limited to the continuous NLP path and is
not the current contract.


Contributor verification separates ordinary, synthesis, and external-solver
profiles:

.. code-block:: bash

   pytest -m "not synthesis and not solver"
   pytest -m synthesis
   pytest -m solver

See notebooks 15 through 17 in :doc:`../examples/notebook-series`.
