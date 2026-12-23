Carbon Pricing and Emissions
============================

OpenPinch can put a price on the CO2 a design's utilities emit, and reports
those emissions beside every utility cost. The carbon price and the
emission factors default to 0 (the two cooling factors below default to
unset, and take the factor of the case's ambient cold utility), so results
do not change until you set them.

The Effective Price
-------------------

A utility's cost per kWh is its effective price:

.. math::

   p_\mathrm{eff} = p + c \, f

where :math:`p` is its price ($/MWh), :math:`c` is ``COSTING_CARBON_PRICE``
($/t CO2) and :math:`f` is its emission factor (kg CO2/kWh). A factor in
kg/kWh is t/MWh, so :math:`c f` is in $/MWh with no conversion. At a carbon
price of 0 the effective price is the price exactly, and every result, every
solver model included, is unchanged.

The carbon price applies to every utility cost OpenPinch computes: zone
utility targets, heat pump and refrigeration targets, heat exchanger network
synthesis and retrofit, site utility systems and ORC targets. The carbon
price and the default factor are set on the problem (its options,
``update_options`` or a workspace scenario), not per call: they shape the
prepared utilities, so a per-call ``options`` value raises ``ValueError``.

Emission Factors
----------------

Each factor sits beside the price it applies to.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Factor
     - Applies to
   * - A utility's ``emission_factor``
     - That utility, given with a unit as a price is (an "Emission factor"
       column on the workbook's utility sheet). Segmented and profiled
       utilities carry it on every segment. An export (a utility whose
       price is a credit, below 0, in every period) may give a negative
       factor: the CO2 its buyer no longer emits per kWh, so it earns a
       carbon credit wherever it earns its price, and its emissions are
       negative. A negative factor on any other utility is refused.
   * - ``COSTING_UTILITY_EMISSION_FACTOR``
     - The default utilities, and any utility that gives none.
   * - ``COSTING_ELE_EMISSION_FACTOR``
     - Every electricity price: a heat pump's work, a network heat pump's
       electricity, and the grid electricity an ORC's or a steam turbine's
       power displaces.
   * - ``COSTING_HPR_COOLING_WATER_EMISSION_FACTOR``
     - The cooling water a heat pump or refrigeration target rejects heat
       to, ambient air included, when set. Unset (the default), it is the
       factor of the case's cold utility that rejects heat to ambient.
   * - ``COSTING_HPR_REFRIGERATION_EMISSION_FACTOR``
     - The default refrigeration a refrigeration target leaves.
   * - ``COSTING_ORC_COOLING_EMISSION_FACTOR``
     - An ORC condenser's cooling, when set. Unset (the default), it is the
       factor of the case's cold utility that rejects heat to ambient.

Factors are scalars, the same in every period.

Heat Rejected to Ambient
------------------------

Only net heating and cooling are charged: every rejected heat ends at
ambient. The cold utility near ambient that rejects heat, and so sets the
cooling price, is the cheapest on its effective price. Any other cold
utility priced at the ambient price is accounted at that sink's emission
factor, since its heat leaves through the sink, and refrigeration at its own
factor plus the sink's on the heat and work it rejects.

Where It Is Priced
------------------

- **Zone targets** add each utility's carbon on its duty to the utility cost
  of direct, area, Total Site, residual and heat pump residual targets.
- **Heat pump and refrigeration targets** price their electricity, cooling
  water, default refrigeration and the hot utility they displace (each hot
  utility's effective price weighted by the duty it draws) at effective
  prices, as ratios to electricity's effective price. An explicit
  ``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE`` is taken as given, carbon
  included, and a heat pump design case draws its ratios at effective prices
  for the same reason.
- **Network synthesis** ranks and costs networks at effective utility
  prices, segment by segment, and prices heat pump electricity the same way.
  The steam letdown price (``HENS_SITE_LETDOWN_PRICE``) stays a price, as
  letdown emits nothing itself.
- **ORC targets** credit their net power at electricity's effective price
  and charge their cooling at its own, under every ``ORC_OBJECTIVE``.
- **Cogeneration targets** credit the turbine's power at
  ``POWER_ELE_PRICE``'s effective price and charge its extra boiler fuel
  (the work over ``POWER_BOILER_EFFICIENCY``) at the effective price of the
  hottest steam the turbine feeds.

Reported Emissions
------------------

Emissions are CO2 in t/y over ``COSTING_ANNUAL_OP_TIME``, reported whatever
the carbon price. Across periods each is a weighted mean, as the costs are.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Result
     - Emissions
   * - ``utility_emissions`` (every zone target)
     - Its utilities' duties at the factors they are accounted at; a subzone
       aggregate sums its children's. A heat pump or refrigeration target's
       also counts the machine's work at the electricity factor, as its
       ``utility_cost`` includes that electricity.
   * - ``hpr_emissions`` (heat pump and refrigeration targets)
     - The work at the electricity factor, the hot utility left at the
       displaced utility's factor, the cooling water and the default
       refrigeration at their own. A shared design's periods with no load
       count nothing from the machine, as for its operating cost.
   * - ``utility_emissions(rank=)`` (a designed network)
     - Each utility exchanger's duty at its utility's factor, each period at
       its share of the year, plus each heat pump's work at the electricity
       factor. A site network counts its site utility balance instead, as it
       is costed: what it imports into each level at that level's hot
       utility factor and what it dumps at its cold utility factor. Steam it
       raises and reuses, or lets down to a lower main, counts nothing.
   * - ``orc_emissions_change`` (ORC targets)
     - The change against no ORC: its condenser's cooling less the process
       cooling it relieves, less the grid CO2 its power displaces. Negative
       when it saves CO2.
   * - ``power_emissions_change`` (cogeneration targets)
     - The change against no turbine: its extra boiler fuel at the factor of
       the hottest steam it feeds, less the grid CO2 its power displaces.
       Negative when it saves CO2.
