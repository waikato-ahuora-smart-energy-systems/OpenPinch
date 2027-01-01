Cogeneration Workflows
======================

Purpose
-------

Use cogeneration targeting when a solved thermal target should be screened for
above Pinch turbine work opportunities. The public workflow runs the above
Pinch screening only.

Prerequisites
-------------

None. Cogeneration is an advanced post-processing workflow, to be read after
the utility structure is understood. A call that names no ``base_target``
stands on the zone's own heat target and solves it when it is missing: the
Total Site target of a site, community or region, the Direct target of a
process or a unit operation. The returned target's ``type`` says which.

Sample Case
-----------

Use ``pulp_mill.json`` for Total Site and turbine screening examples.

Runnable Workflow
-----------------

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("pulp_mill.json")
   problem.target.all_heat_integration()
   base = problem.target.total_site_heat_integration()
   cogeneration_target = problem.target.cogeneration(base_target=base)
   cogeneration_target.work_target
   cogeneration_target.turbine_efficiency_target

Expected Output
---------------

The cogeneration target adds turbine work and efficiency fields. Read them on
the returned target or in ``problem.results.targets``; ``summary_frame()`` has
no work or efficiency column. The cogeneration target does not replace the base
thermal answer.

A ``base_target`` is used as it was made: its duties, prices and operating
hours, also where its own call was given options. It stays usable after later
targets, until the case changes. Options of the cogeneration call are for the
turbine alone: ``POWER_`` options and the costs that value its work. A
``DIRECT_`` option that the base was not made with is refused; make the base
with it instead. ``exergy`` and ``energy_transfer`` take a base in the same way.

A heat pump or refrigerator that was targeted before is left out unless it is
named. To put the turbine on the steam that a site with a heat pump still
needs, name that target:

.. code-block:: python

   heat_pump = problem.target.carnot_heat_pump(load_fraction=0.5)
   problem.target.cogeneration(base_target=heat_pump)

Where no hot utility can drive a turbine, ``work_target`` is ``None`` and a
``UserWarning`` gives the reason, with the target and the period: no hot
utility has a heat flow (heat recovery meets the whole demand), or each one
needs steam hotter than water's critical point or than the inlet pressure
``POWER_TURB_P_IN`` can give.

Steam Prices on a Site with a Turbine
-------------------------------------

A cogeneration target says what a turbine earns on the steam that a target
buys. To let the turbine also change which steam is bought, switch it on for
the whole case:

.. code-block:: python

   problem = PinchProblem("pulp_mill.json")
   problem.update_options({"POWER_TURBINE_WORK_ENABLED": True})
   site = problem.target.total_site_heat_integration()

Each given steam main then costs its inlet steam less the worth of the power
made on the way to it, with the ``POWER_`` options and the default turbine
model. On this mill low pressure steam falls from 30 to 11.4 $/MWh, takes over
from hot water, and the bill falls from 7,892 to 6,943 $/h. The price leaves
out the turbine's no-load loss, so a small site looks better than its
cogeneration target shows: to 180 °C the turbine makes 0.02 kWh per kWh of heat
at 1 MW, 0.14 at 10 MW and 0.19 at 100 MW, and the price takes 0.20. Check a
small site with a cogeneration target. That target bills the inlet steam, as it
earns the power itself. It may name another turbine model; the price keeps the
default one. The switch is read when the case is loaded, so a single call
refuses it. The options that the price reads, such as ``POWER_ELE_PRICE`` and
``POWER_TURB_P_IN``, may be given to one call: its steam is priced at them, and
the case keeps its own price. Unset, ``POWER_ELE_PRICE`` is
``COSTING_HPR_ELE_PRICE``, so that one prices the steam too.

A main with a ``maximum_heat_flow`` in a period prices no level but its own in
that period: 100 kW of cheap high pressure steam does not make all the low
pressure steam cheap. A main with a limit of 0 is not there. Hot oil keeps its
price, also where it gives its heat within 1 K, since steam condenses only
below 374 °C.
:doc:`../fundamentals/cogeneration-methods` gives the formula.

Turbine Models
--------------

``cogeneration`` uses Medina-Flores et al. (2010). ``sun_smith_cogeneration``,
``varbanov_small_turbine_cogeneration``, ``varbanov_large_turbine_cogeneration``
and ``isentropic_cogeneration`` select the other models.
``isentropic_cogeneration`` needs its fixed isentropic efficiency, greater than
0 and at most 1, as ``isentropic_cogeneration(efficiency=0.75)``.

The two Varbanov methods each use one size band of the Varbanov et al. (2004)
coefficients: the small model for stage work at or below 2000 kW, and the large
model for stage work above 2000 kW. Neither switches band, so choose by the size
of the turbine. Both change from a back-pressure to a condensing turbine when the
exit would be wet.

If a stage's work is outside the band, the target still reports the number. One
message, naming the stages, is added to ``turbine_diagnostics``, raised as a
``UserWarning`` and listed in ``problem.report().warnings``. This alone does not
set ``turbine_converged`` to ``False``. The test uses the steam's work
before ``POWER_ETA_MECH`` is applied.

The two models can give very different work at the same duty, so for some duties
neither is in range: the small model predicts more than 2000 kW and the large
model 2000 kW or less. A train whose stages lie either side of 2000 kW also warns
under both. Treat such a target as an extrapolation.

Convergence
-----------

``turbine_converged`` on the target and on its result row is ``False`` when the
extraction mass balance did not settle within its iteration limit, and
``turbine_diagnostics`` holds the messages. The same messages are raised as a
``UserWarning`` and listed in ``problem.report().warnings``. The work target of
such a run is its last iteration, so treat it as unreliable: a small change in
duty or in the turbine model usually restores convergence. For the Varbanov
models this can happen in a narrow range of duty around the change to a
condensing turbine, where the condensing branch does less work. A weighted-average
row is flagged if any period did not converge.

Interpretation
--------------

Read cogeneration results in this order:

1. base thermal target and utility levels
2. work target
3. turbine efficiency target
4. stage details

Stage details are in ``turbine_result`` on the target and on its result row: a
``TurbineSolveResult`` whose ``stages`` holds one ``TurbineStageResult`` for each
extraction level, hottest first. A stage's ``source_index`` is its position in
the target's ``hot_utilities``. These are raw floats in fixed units, whatever
display units are configured: heat flow and work in kW, temperature in degC,
pressure in bar, specific enthalpy in kJ/kg and mass flow in kg/s. In a
multiperiod problem each period row has its own record. The weighted-average row
has none, because an average is not a solved operating point.

Key turbine assumptions are the option keys ``POWER_TURB_T_IN``,
``POWER_TURB_P_IN``, ``POWER_MIN_EFF``, ``POWER_LOAD_FRACTION``,
``POWER_ETA_MECH``, and ``POWER_HIGH_P_COND_FLASH_ENABLED``. They are read at
runtime from ``zone.config.power`` (for example ``zone.config.power.turb_t_in``).
The turbine model is selected by the target method name, not by an option.
``POWER_LOAD_FRACTION`` affects only the Sun and Smith model; the others ignore
it. The efficiencies and the load fraction are fractions: a value above 1 (75
for 75 %) is taken as 1 with a warning.

Next Steps
----------

- :doc:`../fundamentals/cogeneration-methods` for method framing.
- :doc:`../api/pinchproblem` for the internal parent accessor.
- :doc:`../api/service-layer` for lower-level orchestration.
