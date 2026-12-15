Organic Rankine Cycles
======================

Purpose
-------

Target the power an organic Rankine cycle (ORC) can make from the heat a
process rejects below its pinch, and whether it pays once its capital is
counted. Hot utility is unchanged: the ORC takes heat the process would
otherwise reject to cooling.

Prerequisites
-------------

A case that targets as in :doc:`first-solve-python`. The simulated cycle uses
CoolProp, a core dependency.

Sample case
-----------

``basic_pinch.json``, which has heat to reject below its pinch; tutorial 21
runs this workflow.

Workflow
--------

An ideal target first, then a simulated cycle:

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("basic_pinch.json")
   carnot = problem.target.carnot_orc(stages=1, condensing_temperature=30.0)
   simulated = problem.target.organic_rankine_cycle(
       stages=1,
       fluids=["Isopentane"],
       condensing_temperature=30.0,
       maximum_restarts=1,
       maximum_iterations=20,
   )
   gcc = problem.plot.grand_composite_curve_with_orc()
   loads = problem.plot.net_load_profiles_with_orc()

``carnot_orc`` sizes ``stages`` parallel ORC units on the grand composite
curve below the pinch, each condensing at ``condensing_temperature`` (degC),
with power at ``second_law_efficiency`` times the Carnot power between its
evaporating temperature and the condenser. It returns ``None`` when there is
no surplus below the pinch. ``organic_rankine_cycle`` simulates each unit
instead: a pump, an evaporator that preheats, evaporates and may superheat
(``maximum_superheat``), a turbine, an optional ``recuperator`` and a
condenser. Each of ``fluids`` (``ORC_FLUIDS`` by default) is searched in turn,
starting from the Carnot design, and the cheapest is kept; evaporation stays
5 K below the fluid's critical temperature. ``maximum_restarts`` and
``maximum_iterations`` bound the search.

By default each design minimises the total annual cost change: the
annualised ORC capital, less the value of the power, plus the change in
cooling. ``ORC_OBJECTIVE`` (in ``options``) chooses another ranking:
``"operating_cost"`` ranks on the power's value less the cooling, with no
capital, and ``"payback"`` on the installed capital over that annual saving,
in years; ``"auto"`` and ``"total_annualised_cost"`` keep the annual cost
change. An ORC is a target only if it saves at least 1 $/y on that basis: on
the annual cost change, or on its operation under ``"operating_cost"`` and
``"payback"``. ``ORC_CAPITAL_BUDGET`` ($) caps the installed capital under any
objective: a design over it is never picked, and with none within it there is
no ORC target. A shared multi-period ORC is ranked the same way on the
year's costs. The two plots draw the last ORC target on the grand composite
curve and on the net load profiles.

On a problem with several periods, ``problem.target.all_periods.carnot_orc()``
targets each period as a machine of its own. With
``ORC_MULTIPERIOD_OPTIMIZATION_ENABLED`` (in ``options``) one machine serves
every period: each unit evaporates at one temperature, is sized to its peak
duty, and runs at part load where a period offers less; each period's target
reports its operation of that machine, the installed capital, and the year's
cost.

Expected output
---------------

A target carries ``orc_net_power`` and ``orc_heat_in`` (kW),
``orc_thermal_efficiency``, ``orc_evaporating_temperatures`` and
``orc_condensing_temperature``, ``orc_capital_cost`` and
``orc_total_annualized_cost_change`` ($/y, negative when the ORC saves money).

Interpretation
--------------

Read the annual cost change, not the power alone: an ORC pays only when its
power, less its capital and the change in cooling, saves money. A second unit
helps only where the curve below the pinch has a second temperature worth
evaporating at. Per-period targets are each a machine sized to its period; a
plant installs one machine, so cost the shared target.

Next steps
----------

- :doc:`cogeneration-workflows` targets power from the utility system's steam
  instead.
- :doc:`heat-pump-workflows` targets the opposite move, lifting heat across
  the pinch with work.
