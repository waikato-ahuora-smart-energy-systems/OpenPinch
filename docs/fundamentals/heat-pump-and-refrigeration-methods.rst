Heat Pump and Refrigeration Methods
===================================

OpenPinch separates engineering model choice into descriptive methods:

``carnot_heat_pump`` and ``carnot_refrigeration``
   Fast thermodynamic screening. Use utility-placement and cascade-topology
   booleans to express the physical arrangement. A Carnot cycle is a model
   of a real machine at ``HPR_ETA_II_CARNOT`` (0.5 of the Carnot COP by
   default), not a bound: real cycles can beat it, most often at small
   lifts.

``vapour_compression_heat_pump`` and ``vapour_compression_refrigeration``
   Refrigerant-specific simulated cycles with explicit refrigerant candidates.

``brayton_heat_pump`` and ``brayton_refrigeration``
   Brayton-cycle studies. These raise ``NotImplementedError`` until the
   Brayton solver is complete.

``mvr_heat_pump``
   Vapour-compression/MVR cascade targeting.

The method name selects the model; configuration does not. Named
``load_fraction``, ``load_duty``, or ``period_loads`` values avoid a separate
load-mode string. Only one load form may be supplied per call.

Placement and Topology
----------------------

Direct placement couples the HPR model to a process heat-integration target.
Utility placement couples it to the site utility system.
``is_utility_heat_pump`` (heat pump methods, including ``mvr_heat_pump``) or
``is_utility_refrigeration`` (refrigeration methods) selects utility
placement; the default ``False`` is direct placement.

Cascade topology, the default (``is_cascade_cycle=True``), connects successive
temperature lifts. Pass ``is_cascade_cycle=False`` for parallel, independent
lifts. The flag applies to the Carnot and vapour-compression methods. MVR is a separate named workflow rather than a hidden
cycle-string combination.

In a cascade each lower stage condenses into the evaporator of the stage above
it. With one condenser and several evaporators, only the top stage delivers
process heat; the lower stages lift heat to the stage above. In multi-stage
refrigeration each stage's condenser passes heat up to the evaporator of the
warmer stage, and the top stage rejects the remainder. A stage's subcooling heat
must fit in its own process duty, so a stage that only passes heat up does not
subcool.

Where two stages run different fluids, the lower stage condenses
``HPR_DT_CASCADE_HX`` (default 5 K) above the upper stage's evaporator, across
a cascade exchanger. Two stages of one fluid are in practice one circuit: they
are modelled as two circuits meeting at 0 K, with no cascade exchanger to buy.
The same holds where a water stage feeds the steam of an MVR stage above it.

A shared multiperiod vapour-compression design
(``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``) is one installed machine, designed
once and operated in each period. Each period is first solved alone; the
machine starts as each compressor at its peak suction volume flow, shaft
power and pressure ratio, and each exchanger at its peak area. Its sizes are
searched on the year's cost from there and from each period's own machine, and
the cheapest is installed. Each period
runs it at its cheapest operation within those sizes: a running compressor
moves at least ``HPR_TURNDOWN_DUTY`` of its installed volume flow and keeps at
least ``HPR_TURNDOWN_PRESSURE_RATIO`` of its design pressure ratio (both 0.25
by default), and a period with no such operation runs without the machine.
The year pays for the machine installed, and a machine the year pays more for
than it saves is no heat pump.

A shared Carnot machine is operated the same way, level by level, and sized
from two starts: each condenser and evaporator level at its peak duty with the
work at its peak, and the machine of the middle period, the one whose own sizes
are nearest, at the period weights, to every other running period's. From
each, one period's operation at a time is searched again on the whole year's
cost while the others are held. The machine is always what the operations need,
so a period that needs more than the others pays for it, and may instead turn
down, run within the others' sizes or, except under ``"payback"``, stay off.
The passes over the periods stop when one lowers the year by 0.01 % or less,
and the cheapest year found is kept, never dearer than the peak machine's.

Each stage's fluid comes from ``HPR_REFRIGERANTS``. With
``HPR_REFRIGERANT_SORT_ENABLED`` on (the default) the fluids are sorted by
critical temperature, hottest first, and the stages take them in that order
from the top, the last repeating (water, then ammonia for the default list). A
cascade or VC+MVR stage whose fluid cannot work between its evaporating and condensing
temperatures takes instead the listed fluid of lowest critical temperature that
can. A fluid can work a stage when it condenses below its critical point and
its saturation pressures meet the pressure ratio, discharge pressure and
suction pressure limits below; if none can, the stage keeps its fluid and is
penalised. A cascade whose upper stages carry no duty can so run its working
stage on the fluid that suits it: on ``basic_pinch`` the cheapest cascade runs
one stage, from 131.2 to 176.0 degC, on water, where its positional fluid,
ammonia, cannot condense. Every listed fluid is a candidate, also when the list is
longer than the stages. An evaporator is floored where the coldest listed
fluid can still evaporate, and the warm start is fitted to the fluids its
stages would run on at the Carnot levels. The fluids are chosen at stage
levels with ``HPR_DT_CASCADE_HX`` at every link; closing a link between
stages of one fluid only narrows those stages, so the fluids still work. A
VC+MVR machine's stages choose among ``HPR_MVR_FLUIDS`` when it is given. With
sorting off the list is one fluid per stage, in order, as given; each fluid set
of a refrigerant screen runs that way. Parallel cycles take their fluids in
order. A shared multiperiod cascade or VC+MVR machine keeps one fluid per stage
in every period: those its periods' own designs choose, and where they differ
the choice with the cheapest year.

A CoolProp stage may condense above its fluid's critical temperature. It then
runs transcritical: its high pressure is the critical isochore's pressure at
the condensing temperature, and its gas cooler glides down to that temperature
less the subcooling. Its pressure is still held to the discharge pressure
limit below. The warm start is always subcritical. TESPy targets stay
subcritical.

Each vapour-compression stage is held to practical limits. Condensate is
injected into the compressor discharge until the gas is at most
``HPR_MAX_DISCHARGE_SUPERHEAT`` (default 50 K) above its dew point; the
condenser rejects the same heat and the compressor does the same work. A
stage is penalised, by its condenser duty times the relative violation, when
its pressure ratio is above ``HPR_MAX_PRESSURE_RATIO`` (default 15), its
discharge pressure above ``HPR_MAX_DISCHARGE_PRESSURE`` (default 60 bar;
``HPR_MAX_DISCHARGE_PRESSURE_CO2``, 140 bar, for carbon dioxide), its suction
pressure below ``HPR_SCREEN_MIN_SUCTION_PRESSURE`` (default 0.5 bar), or its
lift below ``HPR_MIN_STAGE_LIFT`` (default 20 K), and whenever the compressor
discharges two-phase. MVR stages on process vapour are not held to these
limits; an MVR stage lifts at most 20 K and is penalised below
``HPR_MIN_MVR_STAGE_LIFT`` (default 5 K).

A vapour-compression design that still carries a feasibility penalty at the
end of the search is not a target, for heat pumps as for refrigeration. A heat
pump serves as much of its target as pays, unless ``HPR_ENFORCE_HEATING_DUTY``
is set: then heating it leaves unserved is penalised as a refrigerator's
unserved cooling is.

Objectives
----------

``HPR_OBJECTIVE`` sets what ranks the designs. Every value prices the same
utilities at the same effective prices (see :doc:`carbon-pricing-and-emissions`);
they differ in what is weighed against what, and in whether the load is
fixed.

.. list-table::
   :header-rows: 1
   :widths: 22 12 40 26

   * - Value
     - Unit
     - Ranks designs by
     - Load
   * - ``"auto"`` (default)
     - per cycle
     - Total annualised cost for vapour compression; operating cost for
       Carnot cycles, so results match earlier releases.
     - As configured
   * - ``"total_annualised_cost"``
     - $/y
     - Annualised capital plus the year's operating cost.
     - As configured
   * - ``"operating_cost"``
     - kW/kW
     - Compressor work and the utilities left, at what the case pays for them
       over the electricity price, over the targeted duty; no capital.
     - As configured
   * - ``"least_work"``
     - kW/kW
     - Compressor work over the targeted duty: one over the COP across the
       whole target.
     - Fixed
   * - ``"payback"``
     - y
     - The heat pump's installed capital over its annual saving against no
       heat pump.
     - Fixed

**In a network.** A network designed or retrofitted with a heat pump is chosen
on the same objective, counted for the whole plant: under
``"operating_cost"`` its operating cost a year ($/y), since a network's cost
over its heat pump's duty would favour the larger machine where the plant
costs more to run. See :doc:`../guides/heat-pumps-in-network-design`.

**What fixes the load.** ``"least_work"`` and ``"payback"`` fix the load
themselves; any objective does with ``HPR_ENFORCE_HEATING_DUTY``. Heating a
design leaves unserved is then penalised, as a refrigerator's unserved
cooling is, and a final design short of the target fails and says how much
it serves. A refrigerator must then serve all the cooling that neither air nor
cooling water can take; the warmer cooling that water can take may be left to
it. With the load free, a heat pump serves as much of its target as
pays.

**Payback.** The saving is the operating cost with no heat pump (the
case's utilities serving the process alone) less the design's. A design that
saves nothing is not a target. The penalty, in $/y, comes off the saving, for
one period as for the year of a shared machine, and a design with nothing left
is not a target either. Only the heat pump's own capital counts, not the hot
utility or refrigeration plant.

**Carnot capital.** A Carnot machine has no working fluid to size a
compressor on. Under ``"total_annualised_cost"`` or ``"payback"``, or with a
capital budget, its work is priced on the motor cost law alone (the R134a
family, at no suction volume) and its condensers and evaporators on area, as
vapour compression's are. Otherwise it carries no capital. On ``basic_pinch``
the default cascade under ``"total_annualised_cost"`` serves 300 kW where
under ``"operating_cost"`` it serves 497 kW.

**Capital budget.** ``HPR_CAPITAL_BUDGET`` caps a heat pump's installed
capital, in $, under any objective: capital over it is a feasibility penalty,
its relative excess counted as a duty violation of the same share of the
target, and a final design over it is not a target. A shared multi-period
vapour compression machine is installed within the budget, every size
scaled down alike where its peak machine is over it. The condensers and
evaporators count, in a target and in a network, where they are the exchangers
on the machine's streams.

**The summed year.** A shared multi-period design's year is never an average
of per-period ratios. A per-kW objective is the year's cost over the year's
targeted duty, each period's cost and duty at its weight; a $/y objective is
the weighted sum; a payback is the installed capital over the year's
weighted saving, less the penalty for load a period leaves unserved. A period
with no heat pump load targets nothing and only dilutes the loaded periods'
share. Under ``"operating_cost"`` and
``"least_work"`` each period runs the installed machine at its best
operation on that objective. Under ``"total_annualised_cost"``,
``"payback"`` or a budget a shared multi-period Carnot machine is priced as
a vapour compression one is: its motor at the peak work and each exchanger
at the largest area any period's own design needs. Its capital is sunk once
installed, so each period runs it only where its operating cost is below
leaving it off.

Per-period designs, where each period targets its own machine
(``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED`` off), report the same summed year
on their weighted row (``hpr_weighted_objective``): the row's total
annualised cost, its peak capital over the year's weighted saving, or the
year's work or cost over its targeted duty. ``HPR_CAPITAL_BUDGET`` holds per
machine, in each period on its own.

A target's details name the objective that ranked it and the unit of its
objective (``objective``, ``objective_unit``), as its results row does
(``hpr_objective_name``, ``hpr_objective_unit``). Heat pump and refrigeration
targets also report their emissions; see :doc:`carbon-pricing-and-emissions`.

Utilities and Ambient Air
-------------------------

Each candidate of a search is billed as its finished target is: the heating it
leaves is served from the pinch by the case's own hot utilities, the cooling by
its cold ones, each at its price with its carbon, and what the condensers reject
goes to the case's cooling water or air by duty. The search and the target share
one fill, so a design is ranked on the bill it causes, and the bill of no machine
is the plain target's.

A refrigerator's condensers reject to the case's cooling water the heat that is
hot enough for it, and to air the rest, so with both at hand it can condense
against either.

Ambient air supplies heat for free to a machine and takes its heat at the price
of the case's cooling (heat rejected to air ends at ambient, so it is charged as
cooling water is), unless
``HPR_AMBIENT_AIR_ENABLED`` is ``False``. Heat a heat
pump's condensers reject to air is heat the process could not use, so a
vapour-compression heat pump is penalised for it.

The annual cost credits a heat pump with the capital of the hot utility and
refrigeration plant it displaces only when
``COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED`` is set (off by default, as a
retrofit keeps its plant).

Bounded Search and Failure Evidence
-----------------------------------

HPR targeting accepts an explicit ``maximum_evaluations`` limit; Carnot,
parallel vapour compression and TESPy targets also take ``maximum_restarts``
and ``maximum_iterations``. These are work bounds, not promises that an
arbitrary topology will converge. Start with a one-condenser,
one-evaporator configuration and one MVR stage where applicable, prove that the
required service succeeds, and only then increase topology complexity or search
allowances.

A cascade vapour compression target (heat pump or refrigerator) and a vapour
compression with MVR target are searched from kink to kink. The best designs
sit where a level touches a corner of a process profile or a limit of the
machine, so the search starts there, works each unit's duty out from the
profile, moves levels from corner to corner while that pays, and refines the
best few designs between corners. It has no restarts and no random numbers:
the same case always gives the same design. ``maximum_restarts``
(``HPR_MAX_MULTISTART``), ``HPR_SEARCH_SEED`` and ``HPR_BB_MINIMISER`` given to
such a target raise ``ValueError``, set in the case's own options they raise a
warning, and ``maximum_iterations`` has no effect on it.

The other targets (Carnot, parallel vapour compression, TESPy) use restarts.
The first starts from the warm start; the others start from Latin hypercube
points across the search bounds, so they explore different designs.
``HPR_SEARCH_SEED`` shifts the restart seeds and those points, for independent
repetitions of a target.

A successful target has ``hpr_success`` set and exposes finite accounting in
``hpr_details``. ``hpr_details.effective_topology`` gives the stages the
design actually uses against the layout requested (a 3x2 cascade may use one
stage). ``hpr_details.alternatives`` lists up to three other designs, using
other stages or fluids, within 5% of the target's objective, each with its
topology and objective gap. Where no heat pump pays, or there is no load, the
target is the case without a machine and ``no_machine_reason`` says why. A bounded
search that finds no valid candidate raises ``HPRTargetingError`` with an ``HPRFailureSummary`` containing the configured
budget, evaluated-candidate count, category counts, and at most sixteen
representative failures. ``diagnostics.model_dump(mode="json")`` is the stable
plain-data inspection boundary.

Calls required by an engineering workflow should be allowed to fail loudly.
An optional dependency or exploratory method may instead handle
``ImportError``, ``NotImplementedError``, or ``HPRTargetingError`` separately.
Do not catch a broad ``Exception`` or relabel an unavailable TESPy or Brayton
calculation as a CoolProp success.

Thermodynamic Backend Selection
-------------------------------

The current ``vapour_compression_heat_pump`` and
``vapour_compression_refrigeration`` methods are the targeting tie-in point.
CoolProp is the default. Selecting TESPy explicitly makes each unique optimizer
candidate use a fresh design solve, and the accepted TESPy duties, power, COP,
and thermal profiles determine target ranking and the returned target. There is
no CoolProp fallback, retry, or fabricated successful value after a TESPy
candidate failure.

The initial TESPy target model is scalar and single-stage: one evaporator, one
condenser, and one refrigerant loop, with an optional internal heat exchanger
searched as in the CoolProp model. It excludes parallel or multi-port cycles,
integrated expanders, and shared-vector multiperiod optimization. Candidate-local convergence failures allow later
candidates to run; dependency, configuration, lifecycle, and cleanup failures
abort the call. Targeting is sequential and each call owns its evaluator and
exact bounded cache.

Working Fluids and Saturation Anchors
-------------------------------------

Both backends accept installed-property pure fluids, registered blends, and
explicit N-component molar mixtures; the explicit syntax is
``HEOS::component[fraction]&component[fraction]``. Fractions are molar,
normalized without changing component order, and preserved in target and map
provenance. OpenPinch does not impose a component-count allowlist.

Capability is checked at the actual states. Evaporation pressure uses the dew
point and condensation pressure uses the bubble point, which matters for
zeotropic blends. Preflight checks one evaporating and condensing probe pair for
each stage, so a fluid that passes it can still be unsupported at other states the optimizer tries; those candidates are rejected
during optimization. The external ``REFPROP`` backend is outside this contract.

Refrigerant Screening
---------------------

``problem.target.hpr_refrigerant_screen`` checks which working fluids suit the
levels a Carnot target places before a vapour-compression study. A Carnot
target supplies its distinct levels whose ports carry duty and its topology,
parallel or cascade, and whether it is a heat pump or refrigeration; explicit
``T_evap`` and ``T_cond`` can be given instead, with ``topology`` and, for
refrigeration, ``is_refrigeration=True``. The levels are saturation
temperatures, taken hottest first.

The screen lists every layout the levels allow. Each choice of ``n``
condensing and ``m`` evaporating levels, from one of each up to all of them,
is a layout of the targeting method that would use it:

- one condensing and one evaporating level: a single-stage cycle;
- parallel topology: ``max(n, m)`` parallel machines, machine ``i`` between
  the ``i``-th hottest evaporating and condensing levels (the shorter list
  repeats its last level);
- cascade topology: ``n + m - 1`` stages, each lifting from the next level down
  to its own. A stage above another condenser stage evaporates
  ``HPR_DT_CASCADE_HX`` below that stage's level, and a stage below another
  evaporator stage condenses ``HPR_DT_CASCADE_HX`` above it, as in cascade
  targeting;
- cascade heat pumps also give vapour compression plus MVR: the MVR serves one
  or more of the hottest chosen condensing levels and parallel vapour
  compression the rest. The MVR starts ``HPR_DT_CASCADE_HX`` below the hottest
  vapour compression level and lifts in equal stages of at most 20 K. An MVR is
  an open cycle, so its stages screen water only.

A single-stage or cascade layout with a stage lifting more than
``HPR_SCREEN_MAX_STAGE_LIFT`` (70 K by default) is also screened as a cascade
that splits that stage into the fewest equal lifts within the limit, allowing
``HPR_DT_CASCADE_HX`` between them. The inserted levels are condensing levels,
except where the stage joins the evaporating side of a refrigeration cascade;
the layout lists them as ``added_levels``. Parallel machines and the vapour
compression stages under an MVR are not split, since no targeting method runs a
cascade inside them.

A layout with a stage that has no lift is dropped. Each stage screens every
candidate fluid between its own evaporating and condensing temperatures and
reports the critical temperature, the evaporating (dew point) and condensing
(bubble point) saturation pressures, their ratio, and the suction volumetric
heating capacity: the evaporating latent heat times the saturated vapour
density, in kJ/m3. The verdict is the first of these that applies:

1. ``above critical``: the condensing level is within ``HPR_DT_CONT`` of the
   critical temperature. A CoolProp stage may still run transcritical when
   the search sets it there (see above); the screen keeps to fluids that
   condense below their critical point.
2. ``below triple point``: the evaporating level is below the fluid's minimum
   temperature in CoolProp.
3. ``over ratio limit``: the pressure ratio is above
   ``HPR_MAX_PRESSURE_RATIO``.
4. ``deep vacuum suction``: the evaporating pressure is below
   ``HPR_SCREEN_MIN_SUCTION_PRESSURE`` (0.5 bar by default).
5. ``near critical``: the condensing level is within
   ``HPR_SCREEN_CRITICAL_MARGIN`` (5 K by default) of the critical temperature.
   With the margin no wider than ``HPR_DT_CONT``, no fluid is near critical.
6. ``practical``: none of the above.

The first four are hard limits: a fluid is feasible on a stage only when it is
practical or near critical. Fluids above critical or below their triple point
have no pressures or capacity. Within each stage the feasible fluids come
first, ranked by suction volumetric heating capacity; a larger capacity means a
smaller compressor for the same duty.

The Carnot levels are targets, not fixed design points, so a fluid that fails
at a stage's levels is screened again with each level moved by up to
``HPR_SCREEN_LEVEL_TOLERANCE`` (5 K by default). Every limit eases as the
evaporating level rises and the condensing level falls, so the check is at the
evaporating level plus the tolerance and the condensing level less it, the
lift never below ``HPR_MIN_STAGE_LIFT``. A fluid that passes there keeps its
verdict at the given levels, reports where it passed as ``within_tolerance``,
and ranks after the fluids feasible at the given levels, by the same capacity.
A tolerance of 0 screens at the given levels only.

A fluid set takes one feasible fluid per vapour compression stage, hottest
stage first, and its critical temperature never rises down the stages: the
targets sort a refrigerant list that way, so a hotter stage never runs a fluid
with a lower critical temperature. The same fluid may repeat. Each layout
reports ``n_fluid_sets``, and ``fluid_sets()`` lists them; a layout whose MVR
stage is infeasible has none. Passing the screen as ``refrigerants`` to a vapour
compression target runs every fluid set of the layouts for that target's
method and reports the cheapest by total annualized cost.

The candidates default to the natural refrigerants (``refrigerants="natural"``):
water, ammonia, CO2, propane, n-butane, isobutane, n-pentane, isopentane and
neopentane. ``refrigerants="all"`` screens every pure and pseudo-pure fluid in
the installed CoolProp, so that list can differ between CoolProp versions. A
list of fluid names screens those. Mixtures are not screened.

The screen is a first filter, not a cycle simulation: it ignores compressor
discharge temperature, superheat and subcooling, and the detailed search may
move the levels away from the Carnot ones.

Winning Design and Part-Load Maps
---------------------------------

A successful compatible single-stage target retains a frozen
``HprTargetSimulationRecord``. It identifies the selected backend, model,
working fluid, nominal temperatures and useful duty, approach temperatures,
cycle assumptions, engine version, and the compressor-only power boundary. It
contains plain values, not a CoolProp or TESPy object.

``problem.target.hpr_performance_map(target=..., request=...)`` extracts its
basis only from that winning record. With TESPy, targeting candidates use fresh
design solves; map generation prepares the winning design and then uses
offdesign solves at the requested source temperature, sink temperature, and
positive load-fraction grid. Backend identity is target-owned, so changing
current problem configuration cannot silently switch the map engine.

Map generation is atomic: one invalid or non-converged requested point returns
no partial map. There is no automatic temperature grid, zero-load point, unit
commitment, capacity decision, or time coupling. Schema ``1.0`` represents a
fixed reference unit. A downstream optimizer may scale ``q_source``,
``q_sink``, and ``electric_power`` together and interpolate only between
adjacent points on each ordered part-load curve.

OpenUtility is such a downstream consumer. It reads the versioned plain mapping
and owns Pyomo, HiGHS, electricity balances, thermal balances, unit commitment,
and multiperiod dispatch. OpenPinch does not import OpenUtility, and OpenUtility
does not need to import OpenPinch to validate or optimize exported JSON.

Multiperiod Targeting Modes
---------------------------

``problem.target.all_periods.<method>(...)`` runs an independent target for
each period and returns ordered period results. It does not optimize one
installed design across those periods.

For one shared installed design, call the scalar Carnot, CoolProp
vapour-compression, or VC+MVR method with
``options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}``. The selected
``period_id`` is the reporting period while the optimizer evaluates the full
problem period set. A successful shared result exposes ``design_vector``,
``period_ids``, ``period_weights``, ``period_outputs``, and ``weighted_output``
through ``hpr_details``. Verify the exact period set, aligned weights, finite
design and objective values, and successful output for every period.

A shared Carnot objective is the year's cost over its targeted duty: each
period's objective, per kW of its targeted duty, times that duty, summed at
the period weights and divided by the weighted targeted duty. It is not an
average of the periods' per-kW objectives, which would count a low-duty
period's kilowatts more than a high-duty period's. Periods with no load
target nothing, so they change neither the cost nor the duty.

Use a fresh ``PinchProblem`` for each technology comparison. Shared-design
Carnot heat pumping, Carnot refrigeration, CoolProp heat pumping, CoolProp
refrigeration, and CoolProp VC+MVR are separate optimizations rather than one
joint technology-selection model. Shared-vector multiperiod TESPy targeting is
not supported.

Interpretation
--------------

Compare candidate results using utility reduction, recovered heat, COP, work,
temperature lift, and annualized cost. A thermodynamically feasible candidate
is not automatically the lowest-cost retrofit; interpret HPR targets alongside
the Grand Composite Curve and net-load profiles.

Simulated-cycle integration accounting ranks targets by annualized cost:
electricity, external heating, cooling water and default refrigeration, the
heat pump's installed capital, and, with
``COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED`` on (off by default), the
installed capital of the default utilities the design still needs. The costs cover the whole process at every
load fraction: a heat pump targets the coldest share of the heating, and the
heating outside it is priced as hot utility, so a target's costs compare
across load fractions and tend to the plain target's as the load falls. A
target's ``utility_cost`` ($/h) includes the machine's electricity at the HPR
electricity price, as a network's does. Heat-pump capital is priced
from the machine's components: compressors on suction volume flow, their
motors on shaft power and plate exchangers on area, after Ommen et al. (2015),
installed at 4.16 times the purchased cost and scaled by 3.418 to the Annex
68 cost of an industrial heat pump: 14.2 times Ommen's purchased cost in
all. Heat pumps
do not always pay, particularly at high lift. Multiperiod summaries weight
operating quantities and size shared equipment, and the default-utility
capacity, against the governing period rather than averaging away the peak
design requirement. See :doc:`../guides/heat-pump-workflows` for the cost
equation and its options.

See :doc:`../guides/heat-pump-workflows` and notebooks 08 through 11 in
:doc:`../examples/notebook-series`.
