Cogeneration Methods
====================

OpenPinch includes turbine cogeneration analysis as a post-processing workflow
on top of the thermal targeting results.

Above Pinch Logic
-----------------

Above Pinch cogeneration interprets suitable hot utility demands as candidate
steam extraction levels in a multistage turbine train. By default it uses the
hot utilities of the zone's own heat target, and solves it when it is missing:
the Total Site target of a site, community or region of several zones, the
Direct target of a process or a unit operation. What was run before makes no
difference. Pass ``base_target=`` for another one, such as a heat pump's.
A utility outside water saturation, above the turbine inlet pressure, or with
no duty is not a turbine stage; a warning names each one with a duty that the
turbine leaves out. With no stage at all there is no work target, and the
warning says why.

A steam main is a hot utility that gives more than half of its duty within
1 K. The turbine exhausts at that main's own pressure. Give superheat and
subcooling as ``segments`` of the utility, not as one wide span. Any other hot
utility is taken for a hot water loop, and the steam that heats it condenses
above its hot end by twice its temperature contribution. A main of a few kelvin
without segments is read that way too, and a warning gives the stage
temperature that was used. The workflow estimates:

- turbine work target
- turbine efficiency target
- stage-level extraction details, as ``turbine_result``
- the turbine's value against no turbine, as ``power_value_change`` ($/y)
- its CO2 change against no turbine, as ``power_emissions_change`` (t/y)

The turbine's shaft work is worth ``POWER_ELE_PRICE``, or where that is unset
``COSTING_HPR_ELE_PRICE``, the price a heat pump pays, at its effective price,
with its carbon at ``COSTING_ELE_EMISSION_FACTOR``, as ORC power is. The
turbine's steam must carry the heat that becomes work as well. That heat costs
and emits what it does for a process: the effective price and the factor of the
steam the turbine feeds at its top, its hottest stage's utility. The price of a
hot utility is a price of heat delivered, so it already pays for the boiler and
its losses. That price holds even where the main is already at its
``maximum_heat_flow``, although the next kWh of heat then comes from a dearer
utility. So ``power_value_change`` is the power credit less the cost of that
heat, positive when the turbine earns, and ``power_emissions_change`` is the
heat's CO2 less the grid CO2 the power displaces, negative when it saves CO2.
Both are over ``COSTING_ANNUAL_OP_TIME``; across periods each is summed over the
year at the period weights.

This is a thermodynamic screening and targeting workflow, not a full plant
equipment design package.

The Price of Steam with a Turbine
---------------------------------

Steam that is let down through a valve makes no power, so on a site with a
turbine low pressure steam is worth less than high pressure steam. Set
``POWER_TURBINE_WORK_ENABLED`` to price it so. Of each kWh of heat that a
level takes, the turbine makes w kWh of work on the way from its inlet, and
the inlet steam carries both:

.. math::

   c = (1 + w) \, c_\text{inlet} - w \, c_\text{power}

With inlet steam at 40 $/MWh, power at 100 $/MWh and an isentropic turbine at
0.75 from 90 bar and 450 °C, w is 0.187 at 180 °C, so that steam costs
1.187 x 40 - 18.7 = 28.8 $/MWh.

- The inlet steam has the price of the hottest given steam main that the
  turbine can feed, and of several as hot the cheapest, carbon included.
- A main with a ``maximum_heat_flow`` in a period sets the price of its own
  level only, since it cannot feed all that the others may draw. One with a
  limit of 0 is not there.
- A level never costs more than the cheapest given main that is hot enough:
  steam can still pass a valve. That is its price where power is worth less
  than the inlet steam.
- Its CO2 is the same sum, with ``COSTING_ELE_EMISSION_FACTOR`` for the power.
- w is that of the default turbine model at the level's own pressure,
  ``POWER_ETA_MECH`` included, for one more kWh of heat. A level so has one
  price in a period, whatever its duty. The price uses this model also where a
  cogeneration call names another one.
- The no-load loss of the turbine, a fixed amount, is left out. A small site
  therefore looks better than its cogeneration target shows. From 90 bar and
  450 °C to 180 °C the default model makes 0.02 kWh of work per kWh of heat at
  1 MW, 0.14 at 10 MW and 0.19 at 100 MW, and the price takes 0.20. Run a
  cogeneration target to see the work at the case's duty.
- Steam that a process raises is worth the same price wherever it replaces
  bought steam. Steam sold to a neighbour keeps the price it is sold at.
- Hot water loops, hot oil and the default ``HU`` keep the price they are given.

The price holds everywhere: in targets, in heat pump searches and in network
designs. A cogeneration target earns the turbine's power itself, so it bills
its steam at the inlet's price and the power is counted once.

Below Pinch Logic
-----------------

Below Pinch cogeneration would interpret suitable thermal loads against an
environmental sink as a condensing turbine opportunity. It answers a different
question from the above Pinch extraction path, even though the same turbine
solver family is reused. The solver function exists, but the public
``problem.target.*cogeneration`` methods do not call it; they run the above
Pinch path only.

Important Configuration Ideas
-----------------------------

The main turbine inputs are the option keys below. They are read at runtime
from ``zone.config.power`` (for example ``zone.config.power.turb_t_in``):

- ``POWER_TURBINE_WORK_ENABLED``
- ``POWER_TURB_T_IN``
- ``POWER_TURB_P_IN``
- ``POWER_MIN_EFF``
- ``POWER_LOAD_FRACTION``
- ``POWER_ETA_MECH``
- ``POWER_HIGH_P_COND_FLASH_ENABLED``
- ``POWER_ELE_PRICE``

The turbine model is selected by the target method name, not by an option:

- ``cogeneration``, the default, uses Medina-Flores et al. (2010)
- ``sun_smith_cogeneration`` uses Sun and Smith (2015)
- ``varbanov_small_turbine_cogeneration`` and
  ``varbanov_large_turbine_cogeneration`` use the two size bands of Varbanov et
  al. (2004): stage work at or below 2000 kW, and above 2000 kW
- ``isentropic_cogeneration(efficiency=...)`` uses a fixed isentropic
  efficiency, greater than 0 and at most 1, in place of ``POWER_MIN_EFF``

Using a Varbanov method outside its band gives a warning; see
:doc:`../guides/cogeneration-workflows`.

This keeps the turbine workflow aligned with the rest of the package model:
configuration lives on the prepared zone, not in workbook-style side channels.

Interpretation Guidance
-----------------------

Use cogeneration outputs as supporting decision context after the thermal
targets are understood.

Recommended order:

1. understand the base thermal target
2. confirm the utility levels are meaningful for turbine screening
3. inspect cogeneration work and efficiency targets

Recommended Follow-On Pages
---------------------------

- :doc:`../guides/cogeneration-workflows`
- :doc:`../api/pinchproblem`
- :doc:`../api/index`
