Heat Pump and Refrigeration Workflows
=====================================

Related pages: :doc:`heat-pump-residual-utility`, :doc:`heat-pumps-in-network-design` and :doc:`organic-rankine-cycles`.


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
       cycle_options={"second_law_efficiency": 0.6},
       search=HprSearchLimits(restarts=1),  # evaluations=... for the others
   )

- ``load`` takes exactly one of ``fraction``, ``duty`` or ``period_loads`` (by
  period). A bare duty is in the case's ``INPUT_UNIT_HEAT_FLOW`` (kW by
  default); ``{"value": 0.4, "unit": "MW"}`` carries its own unit.
- ``cycle_options`` are the cycle's own: ``second_law_efficiency`` for Carnot
  cycles; refrigerants, compressor efficiency or model and simulation backend
  for vapour compression; MVR fluids, stages and motor efficiency for an MVR
  cascade. An option the cycle does not read is rejected.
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

A Carnot target is a model of a real machine at ``HPR_ETA_II_CARNOT`` (0.5
by default, or ``second_law_efficiency=`` in a call), not a bound on one: a
simulated vapour compression cycle can beat it, most often at small lifts,
where real cycles reach a larger share of the Carnot COP. Screen with it,
then size the machine on a vapour compression target; raise
``HPR_ETA_II_CARNOT`` for a more generous model.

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
instead of ``load_fraction``; these selectors are mutually exclusive. Typed in a
call, a duty is in the case's ``INPUT_UNIT_HEAT_FLOW`` or carries its unit. As
options they are ``HPR_LOAD_MODE`` (``"fraction"``, ``"duty"`` or
``"period_values"``) with ``HPR_LOAD_FRACTION``, ``HPR_LOAD_DUTY`` (kW) or
``HPR_LOAD_PERIOD_VALUES`` (kW for each period name). A duty above what the
profile offers is cut to it.

To choose a load from the shape of the profile rather than a round number,
``problem.target.hpr_load_kinks()`` lists the logical load fractions: the steps
and steepening kinks of the sink profile, followed by 1.0
(``is_refrigeration=True`` uses the source profile from its cold end, where a
flattening kink ends a steep cold tail). Pass one as
``load_fraction``. See :doc:`../api/pinchproblem` for the rule.

Heat pumps have no penalty requiring them to consume all low-grade heat.
Refrigeration retains a feasibility term for unserved selected cooling.

A machine is searched at the bill it causes. Every candidate is charged what
its finished target costs: electricity at ``COSTING_HPR_ELE_PRICE`` (default
$100/MWh), and the heating and cooling it leaves at the price of the case's own
utility that serves each level. So:

- Heat counts at the price of the steam it relieves. Beside a dear steam at
  $70/MWh and a cheap one at $20, a condenser that only reaches the cheap one
  saves $20. Where no heat pump beats the utilities it saves, the target is the
  case without one.
- Cooling is the case's own too. A refrigerator must serve what is too cold for
  cooling water and air; warmer heat it takes only where that pays.
- A refrigerator's condensers reject to the case's cooling water what is hot
  enough for it, and to air the rest. The water is the cheapest cooler near
  ambient, and takes heat from its ``dt_cont`` and ``HPR_DT_CONT`` above the
  temperature it returns at. A cold utility that starts below both 0 °C and
  ``ENV_TEMPERATURE`` is a brine, not water.
- The heat condensers reject to water or air is billed by its duty on the case's
  cooling water or air, whatever temperature that utility returns at. It is part
  of ``cold_utility_target``.
- A cooler with a ``maximum_heat_flow`` sets the price of cooling while the case,
  with its machine, needs no more than that. Beyond it the next cooler does (see
  :doc:`input-formats-and-validation`).
- A target's ``hpr_operating_cost`` is its ``utility_cost`` over the year, and
  its ``hpr_emissions`` its ``utility_emissions``.

``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE`` sets one price for all hot utility, and
``COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE`` (before carbon) and
``COSTING_HPR_COOLING_WATER_EMISSION_FACTOR`` those of cooling water and air, as
ratios to ``COSTING_HPR_ELE_PRICE``. When set they replace the case's prices in
the search, not in the target's ``utility_cost``.

A refrigerator asked for by its load is returned even where the case's own cold
utilities cost less: the cheapest one that serves the whole load, with a warning
that gives the bill with it and without it. The second call above does so on
``basic_pinch``: 36.41 $/h with it and 32.50 without.

Ambient air supplies heat to a machine for free and takes its heat at the price
of the case's cooling, as far as its temperature allows: ``ENV_TEMPERATURE``
(default 15 °C) with a ``dt_cont`` of ``HPR_DT_ENV_CONT`` (default 10 K), so a
machine stands off air by that and ``HPR_DT_CONT`` together (11 K by default). It
serves the machine only; the process beside it keeps to the case's utilities. Set
``HPR_AMBIENT_AIR_ENABLED`` to ``False`` when air is not available as a heat
source or sink. No air is then placed, results report zero ambient duty and add
no ``AIR`` streams; a refrigerator can still reject to the case's cooling water.

``HPR_DT_CONT``, ``HPR_DT_ENV_CONT`` and the ``ORC_DT_CONT`` of an organic
Rankine cycle are temperature contributions like a stream's ``dt_cont``, so the
zone's dt_cont multiplier scales them too: at a multiplier of 2 a machine stands
2 K off the shifted process at the default 1 K. A target, a design, a retrofit
and the case ``with_heat_pump_streams`` writes all follow this one rule. A target
on the process takes the multiplier of the processes it serves, or its own zone's
where they differ; one on the utility system takes its own zone's.

A target of a bare heating and cooling profile has no utilities of its own. Its
heat costs what electricity does, or the set ratio, and its cooling:

- cooling water takes heat at ``COSTING_HPR_COOLING_WATER_TEMPERATURE``
  (default 25 °C) plus ``COSTING_HPR_COOLING_WATER_DT_MIN`` (default 5 K), at the
  set ratio or for free;
- below it a default refrigeration utility evaporates
  ``COSTING_HPR_REFRIGERATION_DT`` (default 5 K) below the profile's lowest
  temperature, rejects heat at the cooling-water level and runs at
  ``COSTING_HPR_REFRIGERATION_ETA_II`` (default 0.4) of the Carnot COP. It costs
  electricity over that COP, and never less than cooling water.

Four fields of a target say where this heat goes, in kW:

- ``hpr_ambient_hot``: heat the machine takes from ambient air;
- ``hpr_ambient_cold``: heat it rejects to ambient air, zero when
  ``HPR_AMBIENT_AIR_ENABLED`` is ``False``;
- ``hpr_external_utility``: hot utility and refrigeration still bought, and
  cooling water where the model uses it in place of air, a refrigerator's
  condensers included (``hpr_details.Q_water_condenser``);
- ``hpr_utility_total``: the machine's work, the external utility and the heat
  rejected to air. It is the same whether that heat leaves by air or by water.

For a heat pump at a partial load the last two leave out the utility for the
heating outside the load asked for. ``hot_utility_target`` and
``cold_utility_target`` hold all of it.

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
temperatures and the cascade exchanger ``HPR_DT_CASCADE_HX``; stages of one
fluid are one circuit, with no cascade exchanger. The condensers
and evaporators are matched interval by interval against the closest part of
the sink below them and the source above them, with ``HPR_DT_CONT`` and the
process streams' ``THERMAL_DT_CONT`` added. Heat a machine rejects to, or
draws from, ambient air goes through an air cooler or heater sized against
``ENV_TEMPERATURE`` itself, with ``HPR_U_AIR`` (default 50 W/m²K) in series
with the heat pump side's ``U``. The part of a refrigerator's condenser that
rejects to cooling water is sized against that water. Wrong-side heat, which is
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

Heat pumps do not always pay, especially for high lifts. Where none does, and
where a zone or period has nothing to heat or cool, the target is the case
without a machine: its own utilities, no work and no capital. A warning gives
the reason, with the zone, the period and the load, and so do
``target.no_machine_reason``, the ``No Machine Reason`` column of the summary and
the workbook, and the warnings of ``problem.report()``::

    target = problem.target.carnot_heat_pump()
    if target.no_machine_reason:
        print(target.no_machine_reason)

Over several periods, a period whose search failed has no answer. The weighted
average then leaves it out and says so in the ``Periods Left Out`` column and in
the warnings of ``problem.report()``. A period solved alone afterwards enters with
the next ``problem.target.all_periods`` call.

With one machine shared by several periods, a call that names no period answers
for the first period with a load, and says so. A refrigerator that costs more
than the case's own cooling is returned with a warning, because its cooling was
asked for; ``HPRTargetingError`` says that none could take it. Turning capital
recovery off or raising the heat price makes a heat pump more likely to pay.

Use the same process/utility basis and stage counts when comparing modes.
Select a solved target explicitly when inspecting several results::

   gcc_hp = problem.plot.grand_composite_curve_with_heat_pump(target=heat_pump)
   gcc_rf = problem.plot.grand_composite_curve_with_refrigeration(target=refrigeration)
   nlp_rf = problem.plot.net_load_profiles_with_refrigeration(target=refrigeration)

Plotting only reads results. Ambiguous selections require ``target=``; an HP plot
never selects a refrigeration result. Changed or foreign target handles fail.

Simulated Models
----------------

.. code-block:: python

   # CoolProp is the default targeting backend.
   vc = problem.target.vapour_compression_heat_pump(
       refrigerants=["water"],
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       maximum_evaluations=50,
   )
   mvr_cascade = problem.target.mvr_heat_pump(
       mvr_stages=1,
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       maximum_evaluations=50,
       options={"HPR_REFRIGERANTS": ["water"]},
   )

``maximum_evaluations`` caps the search so the example finishes quickly.
These targets are searched from kink to kink of the process profiles, with no
restarts: ``maximum_restarts``, ``HPR_SEARCH_SEED`` and ``HPR_BB_MINIMISER``
raise ``ValueError`` on them (see
:doc:`../fundamentals/heat-pump-and-refrigeration-methods`), and a warning
when the case's own options set ``HPR_MAX_MULTISTART``, ``HPR_SEARCH_SEED`` or
``HPR_BB_MINIMISER``. Other
refrigerants can give the case without a machine when no design beats the
baseline; ammonia does on this case.

A call that gives no level counts may use up to 3 condensers and 2
evaporators, and fewer when they cost less. A search over many levels can stop
at a dearer machine than one over few, or find none, so a cascade is searched
at 3 and 2 and then with one evaporator and 3, 2 and 1 condensers, and the
cheapest machine is kept. Parallel cycles, VC+MVR machines and a machine shared
by several periods are searched with fewer only when 3 and 2 find none.
``condensers`` and ``evaporators``, or ``HPR_N_COND`` and ``HPR_N_EVAP`` in the
case's options, are used as given; giving both searches once and takes a third
to a half of the time. ``maximum_evaluations`` limits each search.

A call with no limit has the default search budget. Wall times of such calls
on ``basic_pinch.json``, measured on an Apple M3 Max (14 cores, macOS, Python
3.14), each in a fresh process with nothing else running, on 2026-12-26:

.. list-table::
   :header-rows: 1

   * - Call
     - Wall time
   * - ``target.carnot_heat_pump()``
     - 26 s
   * - ``target.carnot_heat_pump(condensers=1, evaporators=1)``
     - 2 s
   * - ``target.vapour_compression_heat_pump(refrigerants=["water"], condensers=1, evaporators=1)``
     - 4 s
   * - ``target.vapour_compression_heat_pump(refrigerants=["water"])``
     - 62 s
   * - ``design.heat_exchanger_network(heat_pump="carnot")``
     - 211 s

These were 84, 12, 27, 135 and 566 s on 2026-12-08 and 2026-12-10; the
searches have since become faster and, on the vapour compression target,
more thorough. A slower or busier machine takes longer: the 2026-12-01 review
measured 382 s for the water 1x1 target under load.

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

The target uses an MVR stage only where it makes the machine better on the
objective, so asking for one does not mean the design has one:
``hpr_details.effective_topology`` lists the stages in use. A water compressor
may lift up to a pressure ratio of ``HPR_MAX_PRESSURE_RATIO`` (15) in one
stage, and one large compressor often costs less than two smaller ones.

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

Settings of the cycle and its search
------------------------------------

Most settings are arguments of the call. These are options only, or worth
knowing when a result looks odd:

- ``HPR_DT_IHX`` (5 K) is the least approach at the hot end of the internal
  heat exchanger of a simulated vapour compression cycle. A larger value
  leaves less suction superheat and a smaller exchanger.
- ``HPR_MVR_COUNT`` (1) is the number of vapour recompression stages above a
  vapour compression cycle in a combined VC+MVR system, and
  ``HPR_MVR_ETA_MOTOR`` (0.95) the efficiency of their motors. A process MVR
  has its own, ``PROCESS_MVR_ETA_MOTOR`` (0.95), used unless the call gives
  ``motor_efficiency``.
- ``HPR_INTEGRATED_EXPANDER_ENABLED`` (off) lets a Carnot-model cycle earn
  work where heat falls from a hotter evaporator level to a colder condenser
  level, at ``HPR_HE_ETA_II_CARNOT`` (0.5) of the Carnot efficiency. Off, such
  a pair is plain heat recovery. Leave it off unless the plant would really
  install an expander.
- ``HPR_INITIALISE_SIMULATED_CYCLE`` (on) starts parallel and TESPy searches,
  and the operation of a machine shared by periods, from a Carnot-model
  placement. Turn it off only to test whether a result depends on its start.
- ``HPR_RHO_PENALTY`` (10) weighs a broken constraint against the duty in the
  search. The default already holds the duty to within about 0.01 kW, so
  there is seldom a reason to raise it; a high value makes the search harder.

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
and one condenser. Disable features that require a different topology. A
TESPy target is ranked against no heat pump, as a CoolProp one is, and few
fluids pay on the packaged cases. At a quarter load on ``basic_pinch.json``
water does; with ammonia, R134a, isobutane, propane and R245fa there is no
machine there, and with all six there is none on ``process_mvr.json`` (TESPy
0.12.1). Keep the default start: with ``initialize_from_carnot=False`` the
water target is not found either. So make a TESPy call as notebook 09 does, with
``screen_heat_pump``, which returns the target's summary (its status
``no machine`` and the reason where it has none), its failure record,
or the reason it cannot run (TESPy not installed):

.. code-block:: python

   from OpenPinch.presentation.reporting.hpr import screen_heat_pump

   tespy_problem = PinchProblem("basic_pinch.json", project_name="TESPy Study")
   tespy_screen = screen_heat_pump(
       tespy_problem.target.vapour_compression_heat_pump,
       "TESPy water heat pump",
       simulation_backend="tespy",
       refrigerants=["water"],
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
   )
   tespy_screen["status"]

The selected backend, winning temperatures, duty, working-fluid identity, and
assumptions are retained in a detached target simulation record. Generate a map
only when the downstream study needs one; here from the CoolProp water target
``vc`` of `Simulated Models`_:

.. code-block:: python

   from OpenPinch.contracts.hpr_performance_map import (
       HprPerformanceMapRequest,
   )

   winning = vc.hpr_details.target_simulation_record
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
   performance_map = problem.target.hpr_performance_map(
       target=vc,
       request=request,
   )
   plain_json_data = performance_map.model_dump(mode="json")

The map backend comes from the target (here ``vc``, CoolProp) rather than
current configuration: a map of a TESPy target is simulated with TESPy.
An explicit ``reference_capacity`` on the request overrides the winning useful
duty; otherwise that duty is the fixed reference capacity. Likewise a request
without ``motor_efficiency`` takes the target's (``HPR_ETA_MOTOR`` for a
CoolProp vapour compression target), so the map's ``electric_power`` at the
design point equals the target's electric work; a TESPy target maps shaft
power (1.0). A map is refused whole when one point cannot be simulated or
breaks a limit the target was held to: ``HprMapGenerationError`` names the
first such point and the limit, and its ``diagnostics`` attribute lists them
all. The returned schema
contains active operating points only. OpenUtility or another MILP package can
consume ``plain_json_data`` without importing OpenPinch.

Notebook 09 is the comprehensive executable target-to-map example. It starts
with the omitted/default CoolProp selector, inspects the detached winning
record, derives the design source and sink coordinates, generates three
part-load points, and serializes the versioned result as plain JSON. A separate
optional call targets the same water heat pump with TESPy.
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
mode on a scalar target call. ``period_id`` identifies the reporting period (the
first by default, without a warning); it does not reduce the optimization to
that period:

.. code-block:: python

   shared = PinchProblem("crude_preheat_train_multiperiod.json")
   target = shared.target.vapour_compression_heat_pump(
       period_id="base",
       refrigerants=["water"],
       load_fraction=0.25,
       condensers=1,
       evaporators=1,
       maximum_evaluations=50,
       options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
   )
   details = target.hpr_details
   assert set(details.period_ids) == {"turndown", "base", "peak"}
   assert all(output["success"] for output in details.period_outputs.values())

A vapour compression heat pump shared by the periods is one installed machine.
Each period is first solved alone, every stage running the listed fluid that
suits its temperatures. The machine keeps one fluid per stage: where the
periods choose differently, a machine is designed for each choice and the one
with the cheapest year is installed. The machine starts as each compressor at
its peak suction volume flow, shaft power and pressure ratio, and each
exchanger at its peak area. Its sizes are then searched on the year's cost,
from there and from each period's own machine, ``HPR_SIZE_SEARCH_EVALUATIONS``
trials each (24 by default; 0 installs the peak sizes), and the cheapest is
installed. Each trial operates every period, so this search takes most of the
target's time, and ``maximum_evaluations`` does not limit it: with one
condenser, one evaporator, three periods and 50 evaluations a target takes about
40 seconds, and 2 or 3 with 0. Each period runs that machine at its cheapest
operation within those sizes. A running compressor moves at least
``HPR_TURNDOWN_DUTY`` of its installed volume flow and keeps at least
``HPR_TURNDOWN_PRESSURE_RATIO`` of its design pressure ratio (both 0.25 by
default); a period with no such operation, or in which running costs more than
it saves, runs without the machine, on its utilities. Under payback the machine
runs in every period that can run it. The machine's capital is charged once, in the year's figures
(``weighted_output``), and a machine no period can run is no heat pump. A
shared Carnot machine is operated the same way, level by level, each period
running within its sizes or idling. It is sized from the peak of the periods'
own machines and from the middle period's own, each period's operation in turn
searched again on the year's cost with the sizes following it, at most
``HPR_SIZE_SEARCH_EVALUATIONS`` times from each. ``design_vector`` holds the
installed duties, then the work.

Create a fresh :class:`OpenPinch.PinchProblem` for each technology so their
committed targets and design vectors cannot contaminate one another. Notebook
10 applies that pattern separately to Carnot heat pumping, Carnot refrigeration,
and CoolProp VC+MVR. These
are three optimizations, not a joint technology-selection problem.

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

While the component is active its compressor's electricity, at
``COSTING_HPR_ELE_PRICE`` with the carbon price on its CO2, is in the
``utility_cost`` of every target of the zones it serves, and its CO2 in their
``utility_emissions``. The target above costs 8.24 $/h: 3.02 for its utilities
and 5.22 for 52.2 kW. ``process_component_work_target`` is that work;
``work_target`` is only what a turbine makes. A network designed, rated or
retrofitted on the problem holds the electricity in its utility cost and total,
and records it as ``process_component_work`` and
``process_component_electricity_cost``. The compressor's capital is not priced:
an area target or a network warns that its total leaves it out.

See notebooks 08 through 11 in :doc:`../examples/notebook-series`.

The corresponding packaged files are
``08_carnot_heat_pump_and_refrigeration.ipynb``,
``09_vapour_compression.ipynb``,
``10_multiperiod_heat_pumps.ipynb``, and
``11_process_mvr_and_cascade.ipynb``.
