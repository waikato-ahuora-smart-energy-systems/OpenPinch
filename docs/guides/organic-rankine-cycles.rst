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
evaporating temperature and the condenser. ``organic_rankine_cycle`` simulates each unit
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
``"payback"``. Where none does, or there is no surplus below the pinch or only
one too cold for an ORC, the target is the case without an ORC: no
stages, no power and no cost, with a warning and the reason in
``no_machine_reason``. ``ORC_CAPITAL_BUDGET`` ($) caps the installed capital under any
objective: a design over it is never picked. A shared multi-period ORC is ranked the same way on the
year's costs. The two plots draw the last ORC target on the grand composite
curve and on the net load profiles.

On a problem with several periods, ``problem.target.all_periods.carnot_orc()``
targets each period as a machine of its own. With
``ORC_MULTIPERIOD_OPTIMIZATION_ENABLED`` (in ``options``) one machine serves
every period: each unit evaporates at one temperature, is sized to its peak
duty, and runs at part load where a period offers less; each period's target
reports its operation of that machine, the installed capital, and the year's
cost. In a period in which it makes no power, ``no_machine_reason`` gives the
period and its surplus heat.

Settings
~~~~~~~~

Each argument of the two calls has an option that sets it for every call on
the problem. The defaults are in brackets.

.. list-table::
   :header-rows: 1

   * - Argument
     - Option
     - What it sets
   * - ``stages``
     - ``ORC_N_STAGES`` (1)
     - parallel units, each evaporating at its own temperature
   * - ``load_fraction``
     - ``ORC_LOAD_FRACTION`` (1.0)
     - the largest share the ORC may take of the whole surplus below the
       pinch, hot enough for it or not, in both models
   * - ``condensing_temperature``
     - ``ORC_T_COND`` (30 degC)
     - where every unit condenses; keep it above the return of your cooling
       water plus both approaches
   * - ``minimum_lift``
     - ``ORC_MIN_LIFT`` (10 K)
     - the least difference between evaporating and condensing
   * - ``minimum_approach_temperature``
     - ``ORC_DT_CONT`` (1 K)
     - how far the working fluid stands off the heat it takes, beyond the
       process streams' own contribution; the zone's dt_cont multiplier
       scales it
   * - ``second_law_efficiency``
     - ``ORC_ETA_II_CARNOT`` (0.5)
     - share of the Carnot power, ``carnot_orc`` only
   * - ``turbine_efficiency``, ``pump_efficiency``
     - ``ORC_ETA_TURBINE`` (0.8), ``ORC_ETA_PUMP`` (0.7)
     - isentropic efficiencies, ``organic_rankine_cycle`` only
   * - ``maximum_superheat``
     - ``ORC_MAX_SUPERHEAT`` (20 K)
     - the most superheat the search may use, simulated cycle only
   * - ``recuperator``, ``recuperator_approach_temperature``
     - ``ORC_RECUPERATOR_ENABLED`` (off), ``ORC_DT_RECUPERATOR`` (10 K)
     - heat the liquid with the turbine's exhaust, simulated cycle only
   * - ``maximum_restarts``
     - ``ORC_MAX_MULTISTART`` (5)
     - searches from different starting points

Two settings are options only: ``ORC_BB_MINIMISER`` chooses the search method
(``dual_annealing``, ``cmaes``, ``bo`` or ``rbf_surrogate``), and four options
price the unit. A unit of :math:`P` MW costs :math:`C P^n F` installed, with
:math:`C` the ``COSTING_ORC_EQUIPMENT_COST`` ($2.3 million by default, for
1 MW), :math:`n` the ``COSTING_ORC_COST_EXP`` (0.75) and :math:`F` the
``COSTING_ORC_INSTALLATION_FACTOR`` (1.3). Put in a supplier's quote when you
have one, since the capital often decides whether an ORC pays. With
``COSTING_ORC_CAPITAL_RECOVERY_ENABLED`` set to ``False`` the annual cost
change leaves the capital out.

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

The change in cooling is the change of the case's whole utility bill, each
utility at its own price, and the search sizes the ORC on it. An ORC that takes
heat from steam you sell gives up that income, so it is often better colder and
smaller, below the steam main. ``COSTING_ORC_COOLING_PRICE``, where set, prices
all of the ORC's cooling alike instead.

The power is worth ``COSTING_HPR_ELE_PRICE``, what a heat pump pays for it. Set
``COSTING_ORC_ELE_PRICE`` where you sell it for less.

The heat the condensers reject is in the target's cold utility, cost and
emissions, on the utility that rejects heat to ambient, so the cooling falls by
the power only. It is not recovered into cold process streams, even where it is
hot enough for one. A warning says when that utility returns too warm for
``ORC_T_COND``: water from 20 to 30 degC with 5 K on both sides needs a
condenser at 40 degC, and one at 30 degC reports more power than such water
allows.

Next steps
----------

- :doc:`cogeneration-workflows` targets power from the utility system's steam
  instead.
- :doc:`heat-pump-workflows` targets the opposite move, lifting heat across
  the pinch with work.
