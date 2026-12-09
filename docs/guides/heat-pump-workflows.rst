Heat Pump and Refrigeration Workflows
=====================================

One method targets every heat pump and refrigeration cycle OpenPinch
registers: ``target.heat_pump_and_refrigeration()``. The named methods below
(``carnot_heat_pump`` and the rest) are shorthands for it, with the same
results.

One Gateway for Every Cycle
---------------------------

.. code-block:: python

   from OpenPinch import PinchProblem
   from OpenPinch.contracts.hpr import HprLevels, HprLoad, HprSearchLimits

   problem = PinchProblem("basic_pinch.json", project_name="HPR Study")
   heat_pump = problem.target.heat_pump_and_refrigeration(
       "carnot",                 # or "vapour_compression", "mvr"
       duty="heat_pump",         # or "refrigeration"
       topology="cascade",       # or "parallel"; default: the cycle's own
       placement="process",      # or "utility" (indirect placement)
       load=HprLoad(fraction=0.25),
       levels=HprLevels(condensers=1, evaporators=1),
       cycle_options={"compressor_efficiency": 0.7},
       search=HprSearchLimits(restarts=1),
   )

- ``load`` takes exactly one of ``fraction``, ``duty`` (kW) or
  ``period_loads`` (kW by period).
- ``cycle_options`` are the cycle's own: efficiencies for Carnot cycles;
  refrigerants, compressor model and simulation backend for vapour
  compression; MVR fluids, stages and motor efficiency for an MVR cascade.
  Options another cycle owns are rejected.
- ``request=HprTargetRequest(...)`` passes the whole call as one model,
  which a client can validate as JSON before sending it.
- ``target.all_periods.heat_pump_and_refrigeration(...)`` runs it per period.

``target.hpr_cycles()`` lists every registered cycle: its duties (the MVR
cascade is heat pump only), topologies, availability (Brayton is registered
but unavailable), optional dependencies and the JSON Schema of its options,
so a client can build its cycle picker and option form from it. A new cycle
is a model, an options model in ``OpenPinch.contracts.hpr`` and one
``register_cycle`` call in ``OpenPinch/analysis/heat_pumps/cycles/registry.py``;
it then appears in the gateway and in ``hpr_cycles()`` with no other change.

Carnot Screening
----------------

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("basic_pinch.json", project_name="HPR Study")
   heat_pump = problem.target.carnot_heat_pump(
       is_utility_heat_pump=False,
       is_cascade_cycle=True,
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
   )
   refrigeration = problem.target.carnot_refrigeration(
       is_utility_refrigeration=True,
       load_fraction=0.25,
   )

``is_utility_heat_pump=True`` selects indirect utility placement. Cascade and
parallel topology are boolean engineering decisions. Named load values avoid a
separate load-mode string.

The Carnot methods cover Cascade Carnot cycles and parallel Carnot screening
without asking for a cycle-name string.

COP conventions
---------------

``hpr_cop`` follows the duty, for every cycle model: a heat pump reports its
heating COP, Q_cond/W, and refrigeration reports its cooling COP, Q_evap/W.

The Carnot models apply the second-law efficiency ``HPR_ETA_II_CARNOT``
(eta) to the cooling Carnot COP, with temperatures in kelvin::

   COP_cooling = eta * T_l / (T_h - T_l)
   COP_heating = 1 + eta * T_l / (T_h - T_l)

The heating COP follows from the energy balance, Q_cond = Q_evap + W. It is
higher than eta times the heating Carnot COP, eta * T_h / (T_h - T_l), by
1 - eta. Cascade Carnot cycles use the entropic mean temperatures of their
condenser and evaporator duties as T_h and T_l.

Load, economics and target-specific plots
-----------------------------------------

``load_fraction`` is a number from zero to one selecting a fraction of the
available net heating load (heat pump: its coldest share, next to the pinch)
or cooling load (refrigeration: its coldest share, at the cold end).
It is a service selection, not compressor part-load. A heat pump can supply less
than its selected ceiling if utilities are cheaper. Inspect
``heat_pump.hpr_load`` for available, selected and achieved service, cycle duties,
work and separate ambient exchanges (kW). Zero selected load returns no HPR target.
Use ``load_duty`` for an absolute duty or ``period_loads`` for per-period duties
instead of ``load_fraction``; these selectors are mutually exclusive.

To choose a load from the shape of the profile rather than a round number,
``problem.target.hpr_load_kinks()`` lists the logical load fractions: the steps
and steepening kinks of the sink profile, followed by 1.0
(``is_refrigeration=True`` uses the source profile from its cold end, where a
flattening kink ends a steep cold tail). Pass one as
``load_fraction``. See :doc:`../api/pinchproblem` for the rule.

Heat pumps have no penalty requiring them to consume all low-grade heat.
Refrigeration retains a feasibility term for unserved selected cooling.

HPR utilities are priced relative to the HPR electricity price
(``COSTING_HPR_ELE_PRICE``, default $100/MWh):

- External heating costs the price of the hot utility the zone's direct
  integration target draws (weighted by its duty in the target's period),
  over the electricity price; ``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE``
  overrides that ratio when set. A heat pump that cannot beat the steam it
  saves at the steam's own price is no target.
- Ambient air supplies heat for free and takes heat at the cooling water
  price: heat rejected to air ends at ambient, so it is charged as cooling
  water is. It supplies and takes heat inside each HPR cascade, as
  far as its temperature allows: ``ENV_TEMPERATURE`` (default 15 °C) with a
  ``dt_cont`` of ``HPR_DT_ENV_CONT`` (default 10 K), so a machine stands off
  air by that and ``HPR_DT_CONT`` together (11 K by default). Set
  ``HPR_AMBIENT_AIR_ENABLED`` to ``False`` when air is not available as a heat
  source or sink. No air is then placed, results report zero ambient duty and
  add no ``AIR`` streams, and cooling water still applies.
- Cooling water takes heat at ``COSTING_HPR_COOLING_WATER_TEMPERATURE``
  (default 25 °C) plus ``COSTING_HPR_COOLING_WATER_DT_MIN`` (default 5 K) and
  costs ``COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE`` (default 0.025).
- Cooling below cooling water uses a default refrigeration utility. It
  evaporates ``COSTING_HPR_REFRIGERATION_DT`` (default 5 K) below the
  minimum shifted temperature of the targeted zone's problem table, rejects
  heat at the cooling-water level and runs at
  ``COSTING_HPR_REFRIGERATION_ETA_II`` (default 0.4) of the Carnot COP. Its
  price is the larger of electricity divided by that COP and the cooling-water
  price ratio, and it falls back to the cooling-water ratio when the
  condensing temperature does not exceed the evaporating temperature.

Notebook 08 uses a cooling-water ratio of 0.1 to illustrate inexpensive
cooling without changing global defaults.

Every ``HPR_*`` and ``COSTING_HPR_*`` option is listed in
:doc:`../api/configuration-options`.

Simulated (vapour-compression) targets also include annualized capital, priced
from each machine's components. Purchased equipment cost follows
``PEC = PEC_ref (X / X_ref)^a`` with the data of Ommen et al. (2015, Int. J.
Refrig. 55, table 4):

- screw compressors on suction volume flow, by fluid family (R134a and other
  fluids, ammonia, hydrocarbons, CO2); a flow beyond the largest compressor
  (280 m³/h, CO2 25.6 m³/h) takes several in parallel, each with its own
  motor;
- water vapour (closed water stages and MVR) on turbo compressors, which
  Ommen does not cover: anchored on Zuhlsdorf et al. (2018, 13th IIR Gustav
  Lorentzen Conference), where two of 1231 and 468 m³/h cost EUR 50,000 with
  their motors, and scaled with the hydrocarbon exponent, one unit up to
  280,000 m³/h;
- compressor motors on shaft power (included with hydrocarbon and water
  compressors);
- plate heat exchangers on area.

Suction volume makes water dear below about 80 °C: at sub-atmospheric
suction a small water heat pump moves thousands of m³/h.

Installed capital is 4.16 times the purchased cost (Bejan et al. 1996), scaled
so that Ommen's 1 MW ammonia example costs the IEA HPT Annex 68 level for
1 MW (2025 USD). Exchanger areas are duty / (U x LMTD), with ``U`` from
``HPR_U_TWO_PHASE`` (default 2000 W/m²K), ``HPR_U_LIQUID`` (1000) and
``HPR_U_GAS`` (400) by the heat pump side's phase, a stage's sensible
sections counting as gas above its own condensing temperature and liquid
below it. The IHX uses its own end
temperatures and the cascade exchanger ``HPR_DT_CASCADE_HX``. The condensers
and evaporators are matched interval by interval against the closest part of
the sink below them and the source above them, with ``HPR_DT_CONT`` and the
process streams' ``THERMAL_DT_CONT`` added. Heat a machine rejects to, or
draws from, ambient air goes through an air cooler or heater sized against
``ENV_TEMPERATURE`` itself, with ``HPR_U_AIR`` (default 50 W/m²K) in series
with the heat pump side's ``U``. Wrong-side heat, which is
penalised, has no exchanger. Parallel cycles are costed as
separate machines; cascades and VC+MVR systems as one. Capital is annualized
with ``COSTING_DISCOUNT_RATE`` and ``COSTING_SERVICE_LIFE``; set
``COSTING_HPR_CAPITAL_RECOVERY_ENABLED`` to ``False`` to leave it out of the
objective.

The default utilities the design still needs can carry installed capital too.
It is left out unless ``COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED`` is set
to ``True`` (the default is ``False``). With it on,
``COSTING_HPR_HOT_UTILITY_CAPITAL_COST`` (default $750/kW of hot utility) and
``COSTING_HPR_REFRIGERATION_CAPITAL_COST`` (default $1500/kW of refrigeration)
are annualized the same way, and a heat pump that displaces utility capacity
is credited for it. Results report it as
``hpr_utility_annualized_capital_cost``, alongside
``hpr_annualized_capital_cost`` for the heat pump, and split it into
``hpr_hot_utility_annualized_capital_cost`` and
``hpr_refrigeration_annualized_capital_cost``. Across periods each utility is
sized for its own peak period, and the utility capital is the sum of those two
peaks.

Heat pumps do not always pay, especially for high lifts. When the best valid
design is no heat pump, targeting raises a typed "no beneficial heat pump"
error. Turning capital recovery off or raising the heat price makes a heat
pump more likely to pay.

Use the same process/utility basis and stage counts when comparing modes.
Select a solved target explicitly when inspecting several results::

   gcc_hp = problem.plot.grand_composite_curve_with_heat_pump(target=heat_pump)
   gcc_rf = problem.plot.grand_composite_curve_with_refrigeration(target=refrigeration)
   nlp_rf = problem.plot.net_load_profiles_with_refrigeration(target=refrigeration)

Plotting only reads results. Ambiguous selections require ``target=``; an HP plot
never selects a refrigeration result. Changed or foreign target handles fail.

Residual utility allocation and placement
-----------------------------------------

Select a solved scalar HPR result, then allocate existing utilities or optimize
their temperatures against its remaining load profiles::

   utilities = problem.target.all_heat_integration(base_target=heat_pump)
   optimized = problem.target.utility_placement(base_target=heat_pump, isothermal=2)
   placement_summary = optimized.summary_frame()
   optimized_gcc = optimized.plot.grand_composite_curve()

``heat_pump`` is the solved ``DirectHeatPumpTarget`` returned by the Carnot call
above (or ``IndirectHeatPumpTarget`` for utility HPR). It retains its selected
load, cycle result, residual profiles and provenance. A zero-service call returns
``None`` and cannot be used as a basis.

The original process study and HPR result remain unchanged. ``utilities`` is a
``TargetOutput`` containing residual allocation; it does not report artificial
original-process recovery. For a single ``ResidualUtilityTarget``, use
``problem.target.direct_heat_integration(base_target=heat_pump)``.

``optimized`` is an independent, already solved ``PinchProblem``. Its summary,
plots, selected ``period_results`` and ``utility_placement_result`` are ready to
read without another targeting call. Candidate evaluation and final allocation
use the same frozen HPR profile, including physical boundary temperatures for
entropy calculations. Placement still requires at least two isothermal levels.

For an editable intermediate case, derive it explicitly::

   residual = problem.residual_utility(base_target=heat_pump)
   residual_results = residual.target.all_heat_integration()

Case derivation returns an unsolved problem. The former, unreleased
``problem.target.residual_utility`` spelling has moved to ``problem``.

Transfer the optimized utility definitions into a fresh original-process study::

   new_problem = problem.with_utilities_from(optimized)
   new_results = new_problem.target.all_heat_integration()

This copies utility definitions, not installed HPR equipment. ``new_problem``
starts unsolved, with the receiver's process streams, runtime components,
configuration and zone tree. The donor's residual and results are not copied.
Nominal segment shapes, costs, units, fluid metadata, active flags and capacity
limits are retained. Period sets must match; ordered values are aligned by ID.
Use ``project_name=`` to override the receiver's name. To keep the fixed HPR study,
continue analysing ``optimized`` or derive from an existing residual receiver.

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
- ``dt_cont`` equal to ``HPR_DT_CONT`` on each, the approach the target
  assumed between the heat pump and the process (the value that solve used:
  a ``minimum_approach_temperature`` given to the target is kept), so
  direct heat integration
  targeting of ``with_pump`` gives the heat pump target's hot utility and
  the process cooling less the evaporator duty;
- the air an evaporator draws on, when the process has too little heat
  below the pinch, as a hot stream at ambient temperature with
  ``HPR_DT_ENV_CONT``. The air a condenser rejects heat to is not added:
  the case's cold utility takes that heat;
- for a refrigeration target, the heat its condensers reject to air
  (``Q_amb_cold_condenser``) as a cold stream at ambient temperature, the
  machine's ``ambient_sink``: it meets the machine's condensers only;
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
load heat pump leaves 0.08 kW of import, and so does the case.

A level is written as a narrow band of temperature, a steam main as 0.1 K,
and a target ends its streams inside those bands. A level serves a stream
whole or not at all, so a condenser inside the band of a level that takes
heat is moved up to the band's top and an evaporator inside the band of a
level that gives heat down to its bottom. The move is at most the band's
width. Where the site has a dt_cont multiplier the new zones inherit it, and
the streams are written with ``HPR_DT_CONT`` over the multiplier, so they
stand off the levels as the target put them.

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
1 K (COP 5.90) needed 2,804 m2 and cost $330,740/y with the site, more
than the site without it ($315,299/y), where at 5 K (COP 5.08, 572 m2) it
cost $259,717/y, at 10 K $262,354/y and at 20 K $289,897/y. Give the
approach in ``levels`` to stand the machine further off.
On a site with several periods the target is a shared design
(``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``) and the zones write each stream
with its temperatures and duty per period, each period's stream moved
within its level band on its own. On the
two-level site above, a 50-evaluation target (COP 2.65) designs to a site
cost of $76,000/y, but its machine costs $273,000/y, so the site without a
heat pump ($315,000/y) is selected.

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

At each multiplier the heat pump is targeted afresh, with every
contribution (``HPR_DT_CONT`` included) at that multiplier, because a
design at 0.75 sees every stream at 0.75 of its contribution and a heat
pump targeted at 1.0 would sit at the wrong levels there.

The target is priced as the networks are ranked: heat and cooling at the
utilities the direct integration target draws, weighted by their duties,
over ``COSTING_HPR_ELE_PRICE``, as a heat pump target draws its heat price.
A heat pump that cannot
beat the steam it saves at the steam's own price is not designed at all.
To size it on other prices, set ``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE``
(or the cooling ratio) in the problem's options or in ``heat_pump``'s
``options``; a ratio set there is kept.

Each network designed around the heat pump's streams carries a
``NetworkHeatPump`` in ``network.heat_pumps`` (duties, work, COP,
electricity cost, compressor capital) and its total annual cost is

.. code-block:: text

   utility cost + exchanger capital
     + work x COSTING_HPR_ELE_PRICE x COSTING_ANNUAL_OP_TIME
     + annualised (heat_pump_cost x condenser capacity)

``utility_cost`` holds the network's utilities and the machine's
electricity, and ``capital_cost`` the network's own exchangers; the
condenser and the evaporator are exchangers of the network and are priced
there. ``heat_pump_cost`` prices the compressor
and its motor for every cycle for now; left at 0 the design warns that the
compressor is free.

The network names the heat pump's condenser and evaporator streams, which
the problem does not hold: the design added them to a case of its own. The
machine carries them (``NetworkHeatPump.streams``, the stream input records
of that case, which the network's JSON keeps), so the problem can read the
network again::

   network = design.selected_network          # or its JSON
   problem.design.optimise_duties(network, objective="rating")
   problem.design.retrofit(network, max_modifications=2)

Both build the case again from the problem and the streams the network
carries, on a problem loaded under another project name too, and every
network they return keeps the machine and its annual cost. A retrofit's
designs include the existing machine's electricity in ``utility_cost``, as
a retrofit's own heat pump step does. A heat pump on a site's utility
system (``total_site_heat_exchanger_network``) carries no streams: a site
network is not rated or retrofitted. A network around a vapour compression
heat pump is read, but its rating fails as it does on the design's own
case: a segmented condenser's network is not yet a feasible point of its
own rating problem.

On the basic pinch sample (steam at 30 $/MWh, cooling at 10 $/MWh,
electricity at 100 $/MWh) with the compressor at 200 $/kW, the best heat
pump network, around 0.4 of the load at multiplier 1.0 where the machine
draws 44.1 kW (36,614 $/y of electricity), costs 343,219 $/y against
299,602 $/y for the best design without a heat pump, at multiplier 0.75,
which is selected. With steam at 200 $/MWh the design without it costs
930,071 $/y and the full-load heat pump design is selected: at multiplier
0.75 the machine draws 176.7 kW and the network costs 385,795 $/y. At half
load (``"load": {"fraction": 0.5}``) the best heat pump network costs
348,861 $/y, at multiplier 0.75 with the machine drawing 51.5 kW.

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
     - 222,146
     - 243,960
     - 0.42, 0.75
     - no heat pump
   * - 30
     - 299,602
     - 343,219
     - 0.4, 1.0
     - no heat pump
   * - 40
     - 336,621
     - 375,575
     - 0.37, 1.5
     - no heat pump
   * - 100
     - 559,165
     - 384,650
     - full load, 0.75
     - full load
   * - 200
     - 930,071
     - 385,795
     - full load, 0.75
     - full load

Each size ranks at each multiplier where its target finds a heat pump
(at 10 $/MWh none at 0.37 of the load, multiplier 1.5), so ``design.top()``
shows the best network of every size. Up to 40 $/MWh the part load is the
best heat pump and none pays; from somewhere between 40 and 100 $/MWh the
full load, which saves the most steam, is the best heat pump and is
selected. A full-load case whose design finds no network is designed once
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

The machine moves in passes. Each pass evaluates the actual cycle at the
point, takes the work per unit of condenser heat there and its slopes with
the two temperatures, solves the network with the machine's streams free
inside a range, and then solves that network again with the streams fixed
where it moved them, on the actual cycle (a vapour compression condenser
takes the cycle's own profile there, desuperheat and all). The step is
kept only when that network costs less, so the network returned is never
dearer than the one designed around the target's point; a dearer step
halves the range. ``HENS_HEAT_PUMP_TEMPERATURE_RANGE`` (10 K) and
``HENS_HEAT_PUMP_SIZE_RANGE`` (0.25 of the condenser duty, never above the
full load) bound one pass, ``HENS_HEAT_PUMP_PASSES`` (15) the passes, and
``HENS_HEAT_PUMP_TOLERANCE_TEMPERATURE`` (0.1 K) and
``HENS_HEAT_PUMP_TOLERANCE_SIZE`` (0.001) say when the point stands. A
machine the network shrinks under a twentieth of its starting size does
not pay: the loop stops there and its record says it was dropped
(``free.dropped``); the design without it is ranked anyway. Set
``HENS_HEAT_PUMP_FREE`` to ``False`` to keep the target's streams; a machine
the loop cannot free keeps them quietly, with a warning only when the
option is set in the call.

Each network keeps its own machine: ``NetworkHeatPump.free`` holds the
design point the loop started at (the target's) and the one it ended at,
each a ``HeatPumpDesignPoint`` in JSON form, the passes taken and whether
the point settled, and ``streams`` the machine's streams at the point it
ended at, so the network's JSON rates and retrofits as any heat pump
network does.

On the basic pinch sample at half load, a Carnot target found with one
evaluation evaporates at -6 degC. Freed on the network evolution adopts,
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
falls from 395,951 to 335,567 $/y in 17 passes.

A machine shared over several periods moves at its own point in each:
every period's temperatures and duty are free, one installed size covers
the largest duty, and each period it runs in draws at least its target's
``HPR_TURNDOWN_DUTY`` share of that size. ``free.start`` and
``free.point`` then hold ``{"periods": [...]}``, a point per period. On the
crude preheat train's machine the evaporators rise from -6 to 33-39 degC,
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

The machine is freed on the topology evolution adopted; the search over
topologies keeps the target's streams. A machine with more than one
condenser or evaporator, a machine shared over periods that is off in one, a refrigerator, a heat pump on a site's utility system, a design
without network evolution, one with an overdesign margin or with utility
levels held in evolution (``HENS_EVOLUTION_LEVEL_HOLDS``), and a network
with heaters or coolers between stages or one whose heat pump streams may
meet a segmented stream keep the target's streams, with a warning (none
for a utility heat pump).

A multiplier and size at which no heat pump target is found, or no network
is designed around its streams, is left out with a warning. ``record=`` is
not available with ``heat_pump=``.

On a problem with several periods the heat pump is solved as one machine
over all of them (``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``, which the
design turns on itself), and its streams carry a value in every period:
on the crude preheat train sample the condenser gives 184, 750 and 1337 kW
at turndown, base and peak, at 227, 236 and 248 degC. The network is
synthesised on the design basis and fitted to every period like any other,
and the fit adds no heater or cooler to a heat pump stream. The machine's
electricity is its work in each period weighted by the period weights, its
compressor is sized on its largest condenser duty, and
``NetworkHeatPump.condenser_duty`` and ``evaporator_duty`` are those
largest duties. Without a ``load`` the sizes tried are the load kinks of
every period, since the profile and its kinks differ between periods.
A period the machine is off in (an off season, or a load too small to run
for) gives its streams no heat flow there and adds no work, while keeping
its share of the year. A segmented (vapour compression) stream keeps its
segments in every period, each with that period's temperatures and duty,
and a segment absent in a period has no duty there. The air an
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
in the new case: its targets and any network designed on it price the
exchangers and the utilities only.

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

Simulated Models
----------------

.. code-block:: python

   # CoolProp is the default targeting backend.
   vc = problem.target.vapour_compression_heat_pump(
       refrigerants=["water"],
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       maximum_restarts=1,
       maximum_iterations=20,
       maximum_evaluations=50,
   )
   mvr_cascade = problem.target.mvr_heat_pump(
       mvr_stages=1,
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       maximum_restarts=1,
       maximum_iterations=3,
       maximum_evaluations=50,
       options={"HPR_REFRIGERANTS": ["water"]},
   )

The ``maximum_*`` arguments cap the optimizer budget so the example finishes
quickly. Other refrigerants can raise ``HPRTargetingError`` on this case when no
design beats the baseline; ammonia does on this case.

Without them the default search budget applies, which takes minutes. Wall
times of the default calls on ``basic_pinch.json``, measured on an Apple M3
Max (14 cores, macOS, Python 3.14) on 2026-12-08:

.. list-table::
   :header-rows: 1

   * - Call
     - Wall time
   * - ``target.carnot_heat_pump()`` (3 condenser and 2 evaporator levels)
     - 84 s
   * - ``target.carnot_heat_pump(condensers=1, evaporators=1)``
     - 12 s
   * - ``target.vapour_compression_heat_pump(refrigerants=["water"], condensers=1, evaporators=1)``
     - 27 s
   * - ``target.vapour_compression_heat_pump(refrigerants=["water"])``
     - 135 s
   * - ``design.heat_exchanger_network(heat_pump="carnot")``
     - 566 s

The design call was measured again on 2026-12-10 with the free heat pump on
(511 s before it); its selected network and its best heat pump network are
the same. A slower or busier machine takes longer: the 2026-12-01 review measured 382 s
for the water 1x1 target under load.

Refrigeration uses ``vapour_compression_refrigeration()``. Model-specific
callables expose only arguments that make sense for that model.

The named Brayton callables, ``brayton_heat_pump()`` and
``brayton_refrigeration()``, are under development. They raise
``NotImplementedError`` until the Brayton solver is complete, and no tutorial
uses them yet.

Set ``is_cascade_cycle=False`` for Parallel vapour compression cycles. Use the
separate ``mvr_heat_pump()`` method for Vapour compression with MVR cascade;
MVR is not hidden behind a cycle selector.
The MVR stages are open cycles on process or utility steam, so they always run
on water. ``mvr_fluids`` (``HPR_MVR_FLUIDS``) names the fluids of the vapour
compression stages below them and must not include water; when it is omitted,
those stages take ``HPR_REFRIGERANTS``.

Compressor efficiency models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default every vapour compression compressor has the constant isentropic
efficiency ``HPR_ETA_COMP`` (0.7), and every MVR compressor
``HPR_MVR_ETA_COMP``. ``HPR_COMPRESSOR_MODEL`` and
``HPR_MVR_COMPRESSOR_MODEL`` make the efficiency follow each compressor's
operating point instead:

- ``"constant"`` (default): ``HPR_ETA_COMP`` or ``HPR_MVR_ETA_COMP``.
- ``"pareto_front"``: the best published shaft-basis isentropic efficiency at
  the pressure ratio, fitted by HeatPumpLab to manufacturer selection software,
  rating tables and measured data for pressure ratios 1 to 20. It falls from
  0.87 at a ratio of 1 to 0.83 at 4, 0.69 at 15 and 0.58 at 20.
- ``"wang_cleland"``: Wang and Cleland's polynomial in pressure ratio,
  (0.65 + 0.015 PR - 0.0015 PR^2) / 0.96.
- ``"brendel"``: Brendel et al.'s correlation in pressure ratio and suction
  pressure.

The named models follow HeatPumpLab's compressor models and, as there, are
bounded to between 0.4 and 1.0. Set them as options, or per call::

   vc = problem.target.vapour_compression_heat_pump(
       refrigerants=["ammonia"],
       options={"HPR_COMPRESSOR_MODEL": "pareto_front"},
   )

From Python, ``compressor_model=`` (and ``mvr_compressor_model=`` on
``mvr_heat_pump()``) also takes a function, for example a fit of a
manufacturer's compressor map. It receives the compressor conditions and
returns the isentropic efficiency on the shaft basis::

   def selected_compressor(conditions):
       # Dew-point evaporating and condensing temperatures, degC
       to, tc = conditions.T_evap_dew, conditions.T_cond_dew
       return 0.78 - 0.002 * (tc - to)

   vc = problem.target.vapour_compression_heat_pump(
       refrigerants=["ammonia"],
       compressor_model=selected_compressor,
   )

The conditions carry ``refrigerant``, ``P_suction`` and ``P_discharge`` (kPa),
``pressure_ratio``, ``T_suction``, ``T_evap_dew`` and ``T_cond_dew`` (degC),
and ``rho_suction``, ``rho_evap_dew`` and ``rho_cond_dew`` (saturated vapour
densities, kg/m3). The dew points and vapour densities are the basis of
manufacturer maps in evaporating and condensing temperature and of transferring
a map to another refrigerant.

- A function is called once per compressor in every candidate the search
  evaluates, so keep it cheap.
- Raise ``ValueError`` to mark an operating point outside the compressor's
  envelope; the search treats that candidate as infeasible. A returned
  efficiency outside (0, 1] stops the search with ``CompressorModelError``.
- Functions apply per call, through ``compressor_model=`` or the call's
  ``options``; ``update_options`` and JSON input take only model names. Provenance records a function by its ``__name__``.
- ``target.all_periods`` with ``workers`` above 1 solves periods in threads,
  so the function may be called from several threads at once.

The CoolProp backend applies the models. TESPy targeting takes only
``"constant"``, and a performance map needs a target with a constant
efficiency, since the map's off-design cycles hold it constant. Direct process
MVR (``PROCESS_MVR_ETA_COMP``) keeps its constant efficiency. With a model, the
target simulation record reports the efficiency each compressor ran at, and
the work-weighted mean as the record's ``compressor_isentropic_efficiency``.

TESPy Targeting and a Target-Owned Map
--------------------------------------

Install the optional simulator only when this workflow needs it::

   python -m pip install "openpinch[tespy]"

Selecting ``simulation_backend="tespy"`` replaces the thermodynamic candidate
evaluation inside the current vapour-compression targeting method. It does not
run a second, hidden map calculation and it does not fall back to CoolProp.
CoolProp remains the result-identical default when the selector is omitted or
set explicitly to ``"coolprop"``.

The first TESPy targeting surface is one refrigerant loop with one evaporator
and one condenser. Disable features that require a different topology. This
example uses ``process_mvr.json``, where at this small budget the water heat
pump delivers 1.8 of the 5.0 kW selected, 1.5 kW of it drawn from ambient air:
a sample of the TESPy surface, not a design. On ``basic_pinch.json`` the same
call with water delivers 7.2 of 187.5 kW selected and raises
``HPRTargetingError`` for ammonia, R134a and the R32/R125 mixture (TESPy
0.12.1), so guard a TESPy call on a new case as notebook 09 does:

.. code-block:: python

   tespy_problem = PinchProblem("process_mvr.json", project_name="TESPy Study")
   tespy_target = tespy_problem.target.vapour_compression_heat_pump(
       simulation_backend="tespy",
       refrigerants=["water"],
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       initialize_from_carnot=False,
       allow_integrated_expander=False,
       maximum_restarts=1,
       maximum_iterations=20,
       maximum_evaluations=50,
   )

The selected backend, winning temperatures, duty, working-fluid identity, and
assumptions are retained in a detached target simulation record. Generate a map
only when the downstream study needs one:

.. code-block:: python

   from OpenPinch.contracts.hpr_performance_map import (
       HprPerformanceMapRequest,
   )

   winning = tespy_target.hpr_details.target_simulation_record
   source_at_design = (
       winning.nominal_evaporating_temperature
       + winning.source_approach_temperature
   )
   sink_at_design = (
       winning.nominal_condensing_temperature
       - winning.sink_approach_temperature
   )
   request = HprPerformanceMapRequest(
       map_id="selected-heat-pump",
       source_temperatures=[source_at_design],
       sink_temperatures=[sink_at_design],
       load_fractions=[0.50, 0.75, 1.00],
   )
   performance_map = tespy_problem.target.hpr_performance_map(
       target=tespy_target,
       request=request,
   )
   plain_json_data = performance_map.model_dump(mode="json")

The map backend comes from ``tespy_target`` rather than current configuration.
An explicit ``reference_capacity`` on the request overrides the winning useful
duty; otherwise that duty is the fixed reference capacity. Likewise a request
without ``motor_efficiency`` takes the target's (``HPR_ETA_MOTOR`` for a
CoolProp vapour compression target), so the map's ``electric_power`` at the
design point equals the target's electric work; a TESPy target maps shaft
power (1.0). The returned schema
contains active operating points only. OpenUtility or another MILP package can
consume ``plain_json_data`` without importing OpenPinch.

Notebook 09 is the comprehensive executable target-to-map example. It starts
with the omitted/default CoolProp selector, inspects the detached winning
record, derives the design source and sink coordinates, generates three
part-load points, and serializes the versioned result as plain JSON. A separate
optional call demonstrates explicit TESPy selection and molar-mixture syntax.
Its result distinguishes an unavailable dependency, an unavailable method, and
typed infeasibility; none of those outcomes triggers a CoolProp fallback. The
default CoolProp heat-pump and refrigeration examples are required and therefore
fail loudly on an unexpected service defect.

Working-fluid strings accept installed-property pure fluids, registered blends,
and explicit N-component molar mixtures. For example,
``HEOS::R32[0.3]&R125[0.3]&R143a[0.4]`` retains component order and normalized
molar composition. Support is determined at the required operating states, not
by an OpenPinch refrigerant allowlist; ``REFPROP`` specifications are rejected.

Multiperiod HPR
---------------

There are two different multiperiod workflows. The ``all_periods`` accessor
replays an independent target for every period. It does not select one installed
design:

.. code-block:: python

   periods = PinchProblem("crude_preheat_train_multiperiod.json")
   outputs = periods.target.all_periods.carnot_heat_pump(
       load_fraction=0.25,
       maximum_restarts=1,
       maximum_iterations=20,
       maximum_evaluations=50,
   )
   weighted = periods.summary_frame(include_weighted_average=True)

For one installed design optimized across every period, enable the shared-design
mode on a scalar target call. ``period_id`` identifies the reporting period; it
does not reduce the optimization to that period:

.. code-block:: python

   shared = PinchProblem("crude_preheat_train_multiperiod.json")
   target = shared.target.vapour_compression_heat_pump(
       period_id="base",
       refrigerants=["water"],
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       maximum_restarts=1,
       maximum_iterations=20,
       maximum_evaluations=50,
       options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
   )
   details = target.hpr_details
   assert set(details.period_ids) == {"turndown", "base", "peak"}
   assert all(output["success"] for output in details.period_outputs.values())

A vapour compression heat pump shared by the periods is one installed machine.
Each period is first solved alone; the machine installed is each compressor at
its peak suction volume flow, shaft power and pressure ratio, and each
exchanger at its peak area. Each period then runs that machine at its cheapest
operation within those sizes. A running compressor moves at least
``HPR_TURNDOWN_DUTY`` of its installed volume flow and keeps at least
``HPR_TURNDOWN_PRESSURE_RATIO`` of its design pressure ratio (both 0.25 by
default); a period with no such operation runs without the machine, on its
utilities. The machine's capital is charged once, in the year's figures
(``weighted_output``), and a machine no period can run is no heat pump. Carnot
cycles still share one design vector across the periods.

Create a fresh :class:`OpenPinch.PinchProblem` for each technology so their
committed targets and design vectors cannot contaminate one another. Notebook
10 applies that pattern separately to Carnot heat pumping, Carnot refrigeration,
CoolProp VC heat pumping, CoolProp VC refrigeration, and CoolProp VC+MVR. These
are five optimizations, not a joint technology-selection problem.

TESPy supports one selected scalar period and independent
``target.all_periods.vapour_compression_heat_pump(...)`` replay with
``workers=1``. Shared-vector multiperiod TESPy optimization and automatic map
generation across periods are not supported. Run independent processes if
separate calls must execute in parallel; external thermodynamic engines have no
thread-safety promise here.

Process MVR
-----------

.. code-block:: python

   process = PinchProblem("process_mvr.json", project_name="Site")
   component = process.components.add_process_mvr(
       "Evaporator vapour",
       liquid_injection=False,
       compressor_efficiency=0.72,
       motor_efficiency=0.96,
   )
   target = process.target.direct_heat_integration()
   inventory = process.components.inventory
   work = component.work_for_zone(process.master_zone)
   replacements = component.replacement_streams

Adding, activating, or deactivating a component invalidates target results.
Run the desired target method again before reading summaries or plots.

See notebooks 08 through 11 in :doc:`../examples/notebook-series`.

The corresponding packaged files are
``08_carnot_heat_pump_and_refrigeration.ipynb``,
``09_vapour_compression.ipynb``,
``10_multiperiod_heat_pumps.ipynb``, and
``11_process_mvr_and_cascade.ipynb``.
