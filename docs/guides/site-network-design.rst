Site Network Design
===================

Purpose
-------

Design one heat exchanger network for a site of several process zones, with heat recovered within each process and the site paying for its net utility use, on the case's utility levels or on levels placed for the site.

Prerequisites
-------------

Install the synthesis extra (``pip install openpinch[synthesis]``) and read :doc:`heat-exchanger-network-synthesis` first: this page builds on its ranked synthesis and design view. :doc:`zonal-and-total-site-workflows` explains the site and its utility levels.

Sample case
-----------

Tutorial 22 designs the packaged four-process ``zonal_site`` case on its given levels and on placed levels.

Workflow
--------

``design.heat_exchanger_network()`` on a site pools every process's streams
as one process, so any two streams may match, and it warns when the problem
has more than one process zone. For a site of several
process zones, ``design.total_site_heat_exchanger_network(width=, depth=,
options=)`` designs each process alone with the pinch design method twice,
with its utilities chosen by price and held at the duties targeting gives
each level. At each dt_cont multiplier it joins one network per process from
each run into a lowest-cost and a level-held site seed, and refines the
seeds with network evolution as one problem, with no thermal derivative
step. Heat is recovered only between streams of one process, the
evolution holds no process's level duties by default (see
``HENS_SITE_LEVEL_HOLDS`` below), and the site pays for its
net utility use after the site utility balance, so the selected network may
follow price where that is cheaper for the site. ``depth`` sets the evolution's breadth, and from 2
the MILP pinch design method joins the heuristic for the process networks.
On a multiperiod site each process is designed over every period at once
(design basis ``"all"``, whatever ``HENS_DESIGN_BASIS`` says), so each level
carries its targeted duty in every period; the evolution holds those duties
period by period, with one area per exchanger sized for the period that
needs most, and no fit to the periods follows. A process may be shut in a
period (every duty 0 kW): it buys nothing in it. Each seed's evolution starts
from a linear model that chooses its staged heaters and coolers; that model
is given 60 s (or the time limit in ``HENS_SOLVER_OPTIONS_EVM``), and one
stopped there starts the evolution from the best it found.

The process networks each seed was made from, joined whole with their own
heaters and coolers and costed by the site utility balance of what they use
and raise, are ranked with the evolved networks, and the cheapest is
selected: the evolution starts from them and only replaces one by a cheaper
network. Such a network's ``method`` is ``"site_pinch_design"``. When every
seed's evolution fails, they are returned alone, with a warning that the
site evolution failed and that nothing was refined across the site.
The same is returned, with its own warning, when no process recovers heat
within itself: the processes are then linked only through the utilities,
and there is nothing for the evolution to refine.

``HENS_FORBIDDEN_MATCHES`` holds for the whole site: each process is designed
with the pairs that are its own. Give a stream's full key
(``"Alpha.H1"``) where two processes share its name.

A site network carries the site utility balance. On each utility level, use
plus heat let down to lower levels plus heat dumped equals generation plus
heat let down from above plus imports, period by period. Imports enter hot
levels and mains (a hot and a cold utility of one name) at the import price,
within the hot utility's ``maximum_heat_flow`` when it has one; dumps leave
cold levels and mains, within the cold utility's ``maximum_heat_flow``, at the
dump price, which is the ambient price: heat
dumped ends at ambient (see "How utility prices are charged" in the input
guide). Heat over a cold level's limit leaves through the next level that can
take it, at that level's price. Where a cold level pays more than steam costs,
a design may buy steam to sell its heat there; a target does not (see
:doc:`zonal-and-total-site-workflows`). On a main the limit holds for what the site
buys and, separately, for what it sends out. So steam a process raises on a main offsets steam another process
uses there, and only the surplus is charged. The selected network's ``summary_metrics`` hold ``site_capital_cost``, ``site_operating_cost`` and
``site_total_annual_cost``, and its ``source_metadata["site_utility_balance"]``
holds each level's use, generation, imports, letdowns and dumps per period.
The design view's ``total_hot_utility`` and ``total_cold_utility`` are the
site's net import and dump (each period's, weighted by its share of the
year); ``gross_hot_utility`` and ``gross_cold_utility``, like
``summary_metrics["hot_utility_load"]`` and ``"cold_utility_load"``, are the
heaters' and coolers' duty, steam the site raises itself included.
Heat let down from a level to a colder one costs ``HENS_SITE_LETDOWN_PRICE``
($/MWh, annualised as utility prices are; default 0, so letdowns are free).
At a price of 0 many balances can cost the same, and the letdowns and
per-level dumps reported are then one of them. A small price, such as 0.1,
makes the balance with the least letdown the cheapest, at no material cost.
Network evolution of a site network holds no process's utility levels by
default (``HENS_SITE_LEVEL_HOLDS: "relaxed"``): each process takes the levels
the site utility balance makes cheapest, and its streams still match only
within it. ``"fixed"`` holds each level at the duty its pinch design
targeted, and ``"at_least"`` at or above it, so a process may take more of
a level, or raise more steam on one, when the site utility balance makes
that cheaper.
To design one process zone of a site alone, pass its name:
``design.heat_exchanger_network(zone="Food Plant[S]")``.

The site design uses the case's own utilities by default (``levels="given"``,
``HENS_SITE_LEVELS``). With ``levels="placed"`` it places the site's utility
levels by utility placement instead, once for each count in
``level_counts`` (``HENS_SITE_LEVEL_COUNTS``, default ``[2, 3, 4, 5]``), with
``placement`` passed on as the placement options. Each placed level serves
heating and cooling, as a steam main does. The case's sensible utilities (a
utility whose temperature changes by more than 1 K, such as hot water) stay
sensible while two isothermal levels remain, so on ``zonal_site``, with hot
water as its one sensible utility, count 2 places two isothermal levels and
count 4 three isothermal and one sensible. Each level is placed with the
contribution ``THERMAL_DT_CONT`` (5 K), times each process's ``dt_cont``
multiplier, and the networks are designed with it. The site is designed with each
count's levels, and the cheapest design over the counts is selected (its site total annual cost, from site utility
accounting). A count whose
placement is infeasible, or whose design fails, is recorded and skipped.
The result ranks every network of each designed count by site cost, each tagged
``summary_metrics["utility_level_count"]``, and
``result.provenance.effective_settings["HENS_SITE_LEVEL_SWEEP"]`` lists every
count with its status (``designed``, ``infeasible``, ``failed`` or ``not
run``), its split and its cost. ``HENS_SITE_LEVEL_EARLY_STOP: true`` ends the
sweep once two designed counts in a row cost more than the cheapest before
them.
Before the counts, the site is also designed with
the case's own levels, as ``levels="given"`` designs it, and that design is a
candidate too: the cheapest of the placed counts and the given levels is
selected. Its networks are tagged ``summary_metrics["site_levels"] ==
"given"``, its sweep row has ``"levels": "given"``, and it stays the problem's
design only when it is selected. So one ``levels="placed"`` call is enough to
compare the site on its own and on placed levels; tutorial 22 reads the best
network on its own levels from the ranking.

A placed level is a main: its hot and cold utility share one name
(``iso_1``, ``sensible_1``), so site utility accounting credits steam raised
on it against its use. The cheapest count's design is then refined by
level-temperature moves. A move shifts one placed level by
``HENS_SITE_LEVEL_STEP`` (default 5 K) up or down; it is refused if the
level would touch or pass another placed level or leave the range of the
site's stream temperatures. Each process's level duties are re-targeted at
the shifted level, and network evolution designs the site again from the
current best network's recovery matches and staged heaters and coolers,
with the call's width, depth and
options. The levels are priced again after a move, from the site's own
utilities, as placement prices them (see "Interpretation" in
:doc:`utility-placement-optimisation`). A round tries every placed level both ways and adopts the cheapest
move that lowers the site total annual cost; a move whose design fails is
recorded and skipped. Each set of level positions is designed once: a move
back to positions already designed, or whose design failed, is not designed
again. When no move improves, the step halves, and the moves
stop once it falls below ``HENS_SITE_LEVEL_STEP_MIN`` (default 1 K).
``HENS_SITE_LEVEL_STEP: 0`` moves no level. Every move tried, with its cost
and whether it was adopted, rejected, failed, refused (with the reason) or
skipped as already designed, is listed in
``result.provenance.effective_settings["HENS_SITE_LEVEL_MOVES"]``. The level
count stays fixed while levels move. Each move runs a site evolution, so the
moves can take several times as long as the sweep's design of one count.
``HENS_SITE_TIME_LIMIT`` (seconds, default none) bounds the whole call:
once it runs out, no further count or move is started, and every network
evolution the call started takes no further step and keeps the best network
it has found, with a warning that it stopped at the limit; the cheapest
design so far is returned. The case's given levels are designed first and
the first count always follows, so the placed levels always have a design to
be compared with; the given levels take their time from the counts, and with
a short limit fewer counts run. The same limit bounds a ``levels="given"`` design's
evolutions; the process designs before them are not interrupted. A
``levels="given"`` design warns when ``level_counts`` or ``placement`` is
set, as it ignores both.

The example designs the packaged ``zonal_site`` on two and three placed
levels, as tutorial 22 does: one branch each way in network evolution, and
no level moved, so the result does not depend on the computer's speed. A
time limit bounds the run too, but what it returns then does.

.. code-block:: python

    from OpenPinch import PinchProblem

    site = PinchProblem("zonal_site.json", project_name="Zonal Site")
    view = site.design.total_site_heat_exchanger_network(
        levels="placed",
        level_counts=[2, 3],
        placement={"evaluation_limit": 300},
        width=0,
        depth=1,
        options={
            "HENS_EVM_N_AD_BRANCHES": 1,
            "HENS_EVM_N_RM_BRANCHES": 1,
            "HENS_SITE_LEVEL_STEP": 0,
        },
    )

Next steps
----------

- :doc:`network-retrofit` retrofits one process of a site (``zone=``).
- :doc:`heat-pumps-in-network-design` adds a utility heat pump to a site design.
