"""Display text for the editable configuration fields.

Each field has a label, the unit its value is given in (``None`` when it has
none) and a one-sentence description, for option editors.
"""

from __future__ import annotations

from typing import NamedTuple


class FieldText(NamedTuple):
    label: str
    unit: str | None
    description: str


# fmt: off
CONFIGURATION_FIELD_TEXT: dict[str, FieldText] = {
    "PROBLEM_TOP_ZONE_NAME": FieldText(
        "Top zone name", None,
        "Name given to the top zone of the zone tree.",
    ),
    "PROBLEM_TOP_ZONE_IDENTIFIER": FieldText(
        "Top zone type", None,
        (
            "Zone type of the top zone: Region, Community, Site, Process Zone or "
            "Unit Operation. A Utility Zone is refused: pinch analysis does not "
            "apply to it."
        ),
    ),
    "PROBLEM_PERIOD_IDS": FieldText(
        "Operating period IDs", None,
        (
            "Identifiers of the operating periods, in order. Multiperiod values give "
            "one value per period."
        ),
    ),
    "PROBLEM_PERIOD_WEIGHTS": FieldText(
        "Operating period weights", None,
        (
            "Weight of each operating period in multiperiod totals and costs. A single "
            "value weights every period equally."
        ),
    ),
    "INPUT_UNIT_TEMPERATURE": FieldText(
        "Temperature input unit", None,
        "Unit assumed for input temperatures given without a unit.",
    ),
    "INPUT_UNIT_PRESSURE": FieldText(
        "Pressure input unit", None,
        "Unit assumed for input pressures given without a unit.",
    ),
    "INPUT_UNIT_ENTHALPY": FieldText(
        "Specific enthalpy input unit", None,
        "Unit assumed for input specific enthalpies given without a unit.",
    ),
    "INPUT_UNIT_HEAT_FLOW": FieldText(
        "Heat flow input unit", None,
        "Unit assumed for input heat flows given without a unit.",
    ),
    "INPUT_UNIT_DELTA_T": FieldText(
        "Temperature difference input unit", None,
        (
            "Unit assumed for input temperature differences, such as dt_cont, given "
            "without a unit."
        ),
    ),
    "INPUT_UNIT_HTC": FieldText(
        "Heat transfer coefficient input unit", None,
        "Unit assumed for input heat transfer coefficients given without a unit.",
    ),
    "INPUT_UNIT_PRICE": FieldText(
        "Utility price input unit", None,
        "Unit assumed for input utility prices given without a unit.",
    ),
    "OUTPUT_UNIT_HEAT_FLOW": FieldText(
        "Heat flow output unit", None,
        "Unit used to report heat flows.",
    ),
    "OUTPUT_UNIT_TEMPERATURE": FieldText(
        "Temperature output unit", None,
        "Unit used to report temperatures.",
    ),
    "OUTPUT_UNIT_PERCENT": FieldText(
        "Percentage output unit", None,
        "Unit used to report percentages and ratios.",
    ),
    "OUTPUT_UNIT_UTILITY_COST": FieldText(
        "Utility cost output unit", None,
        (
            "Unit used to report utility cost rates. A per-year unit counts a year "
            "as COSTING_ANNUAL_OP_TIME operating hours."
        ),
    ),
    "OUTPUT_UNIT_WORK": FieldText(
        "Work output unit", None,
        "Unit used to report work and power.",
    ),
    "OUTPUT_UNIT_AREA": FieldText(
        "Area output unit", None,
        "Unit used to report heat transfer area.",
    ),
    "OUTPUT_UNIT_CAPITAL_COST": FieldText(
        "Capital cost output unit", None,
        "Unit used to report installed capital costs.",
    ),
    "OUTPUT_UNIT_ANNUAL_COST": FieldText(
        "Annual cost output unit", None,
        (
            "Unit used to report annual and annualised costs. A year is "
            "COSTING_ANNUAL_OP_TIME operating hours."
        ),
    ),
    "OUTPUT_UNIT_EXERGY": FieldText(
        "Exergy output unit", None,
        "Unit used to report exergy flows.",
    ),
    "OUTPUT_UNIT_HPR_COP": FieldText(
        "COP output unit", None,
        "Unit used to report heat pump and refrigeration COPs.",
    ),
    "REPORTING_DECIMAL_PLACES": FieldText(
        "Decimal places", None,
        (
            "Number of decimal places for reported results. No current code reads this "
            "setting."
        ),
    ),
    "REPORTING_DEBUG_ENABLED": FieldText(
        "Debug reporting", None,
        (
            "Report extra validation warnings on loading, such as streams renamed "
            "because they share a name."
        ),
    ),
    "ENV_TEMPERATURE": FieldText(
        "Ambient temperature", "degC",
        (
            "Dead-state temperature for exergy, the ambient air level for heat pumps, "
            "and the sink for below-pinch turbines."
        ),
    ),
    "ENV_PRESSURE": FieldText(
        "Ambient pressure", "kPa",
        "Dead-state pressure. No current calculation reads this setting.",
    ),
    "THERMAL_DT_CONT": FieldText(
        "Minimum contribution temperature difference", "delta_degC",
        "The dt_cont of any stream or utility that does not give its own.",
    ),
    "THERMAL_DT_PHASE_CHANGE": FieldText(
        "Phase change temperature span", "delta_degC",
        (
            "Smallest temperature span of a stream. Narrower streams, such as phase "
            "changes, are widened to it with the same duty. A process stream at one "
            "temperature is widened the way its h_supply and h_target run."
        ),
    ),
    "THERMAL_HTC": FieldText(
        "Heat transfer coefficient", "kW/m^2/delta_degC",
        (
            "The heat transfer coefficient of any stream or utility that does not give "
            "its own."
        ),
    ),
    "DIRECT_BALANCED_CC_ENABLED": FieldText(
        "Balanced composite curves", None,
        (
            "Build the balanced composite curves in direct integration. They are always"
            " built when area or capital cost is targeted."
        ),
    ),
    "DIRECT_VERTICAL_GCC_ENABLED": FieldText(
        "Vertical heat transfer GCC", None,
        (
            "Target utilities on the grand composite curve of vertical heat "
            "transfer between the composite curves: it sets the utility targets, "
            "which levels supply and take heat, not only a curve."
        ),
    ),
    "DIRECT_ASSISTED_HT_ENABLED": FieldText(
        "Assisted heat transfer GCC", None,
        (
            "Build an assisted-integration grand composite curve by partly cutting "
            "pockets; it then splits the utility targets between levels. The "
            "pocket heat it moves runs in a loop of its own, so only the net "
            "utility is charged."
        ),
    ),
    "DIRECT_ASSISTED_HT_DT": FieldText(
        "Assisted heat transfer pocket span", "delta_degC",
        (
            "Pockets spanning at least this temperature range are partly cut for "
            "assisted heat transfer; narrower pockets are kept."
        ),
    ),
    "DIRECT_UTILITY_ORDER": FieldText(
        "Utility targeting order", None,
        (
            "The order utilities are targeted in: \"price\" uses the cheapest first, "
            "its carbon at COSTING_CARBON_PRICE included, and, at one price, the "
            "coldest hot and hottest cold utility first; a Total Site target lets "
            "raised steam serve the site before it buys in that order; "
            "\"temperature\" uses the coldest hot and hottest cold first whatever "
            "their price, as a case written by utility placement does."
        ),
    ),
    "COSTING_UTILITY_PRICE": FieldText(
        "Default utility price", "$/MWh",
        (
            "Price of the default utilities and of any utility that does not give its "
            "own price."
        ),
    ),
    "COSTING_CARBON_PRICE": FieldText(
        "Carbon price", "$/t",
        (
            "Price of a tonne of CO2. A utility's cost per kWh is its price plus "
            "the carbon price times its emission factor; 0 leaves costs as their "
            "prices."
        ),
    ),
    "COSTING_UTILITY_EMISSION_FACTOR": FieldText(
        "Default utility emission factor", "kg/kWh",
        (
            "CO2 emitted per kWh delivered, for the default utilities and any "
            "utility that does not give its own emission factor."
        ),
    ),
    "COSTING_ANNUAL_OP_TIME": FieldText(
        "Annual operating time", "h/y",
        "Operating hours per year, used to turn duties and prices into annual costs.",
    ),
    "COSTING_HX_UNIT_COST": FieldText(
        "Heat exchanger fixed cost", "$",
        "Fixed installed cost per heat exchanger in area-based capital costs.",
    ),
    "COSTING_HX_AREA_COEFF": FieldText(
        "Heat exchanger area cost coefficient", "$",
        (
            "Multiplies (area per exchanger in m^2) raised to the area exponent, per "
            "exchanger, in capital costs."
        ),
    ),
    "COSTING_HX_AREA_EXP": FieldText(
        "Heat exchanger area cost exponent", None,
        "Exponent on the area per exchanger in heat exchanger capital costs.",
    ),
    "COSTING_DISCOUNT_RATE": FieldText(
        "Discount rate", None,
        (
            "Annual discount rate as a fraction (0.07 is 7 %), used with the service "
            "life to annualise capital."
        ),
    ),
    "COSTING_SERVICE_LIFE": FieldText(
        "Service life", "year",
        "Equipment life in years, used with the discount rate to annualise capital.",
    ),
    "COSTING_HPR_ELE_PRICE": FieldText(
        "HPR electricity price", "$/MWh",
        (
            "Price of electricity: what a heat pump or refrigerator pays for it, and "
            "what the power of an ORC or a turbine is worth unless "
            "COSTING_ORC_ELE_PRICE or POWER_ELE_PRICE is set. HPR heating and cooling "
            "prices are set relative to it."
        ),
    ),
    "COSTING_ELE_EMISSION_FACTOR": FieldText(
        "Electricity emission factor", "kg/kWh",
        (
            "CO2 emitted per kWh of electricity, for every electricity price "
            "(heat pumps and ORC alike)."
        ),
    ),
    "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": FieldText(
        "HPR heating to electricity price ratio", None,
        (
            "Price of external heating in HPR costing, as a multiple of the HPR "
            "electricity price. Unset (the default), each hot utility costs its "
            "own price; set, all of them cost this."
        ),
    ),
    "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE": FieldText(
        "HPR cooling water to electricity price ratio", None,
        (
            "Price of cooling water in HPR costing, before carbon, as a multiple "
            "of the HPR electricity price. Unset (the default), each cold "
            "utility that rejects heat to ambient costs its own price; set, all "
            "of them cost this."
        ),
    ),
    "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": FieldText(
        "HPR cooling water emission factor", "kg/kWh",
        (
            "CO2 emitted per kWh of cooling water in HPR costing. Unset (the "
            "default), each cold utility that rejects heat to ambient has its "
            "own factor; set, all of them have this."
        ),
    ),
    "COSTING_HPR_COOLING_WATER_TEMPERATURE": FieldText(
        "HPR cooling water temperature", "degC",
        "Supply temperature of the default cooling water in HPR costing.",
    ),
    "COSTING_HPR_COOLING_WATER_DT_MIN": FieldText(
        "HPR cooling water approach", "delta_degC",
        (
            "Minimum approach to the cooling water; heat is rejected at its temperature"
            " plus this difference."
        ),
    ),
    "COSTING_HPR_REFRIGERATION_ETA_II": FieldText(
        "Default refrigeration Carnot efficiency", None,
        (
            "Fraction of the Carnot COP achieved by the default refrigeration utility "
            "in HPR costing."
        ),
    ),
    "COSTING_HPR_REFRIGERATION_DT": FieldText(
        "Default refrigeration evaporator approach", "delta_degC",
        (
            "The default refrigeration evaporates this far below the problem's lowest "
            "temperature."
        ),
    ),
    "COSTING_HPR_REFRIGERATION_EMISSION_FACTOR": FieldText(
        "Default refrigeration emission factor", "kg/kWh",
        "CO2 emitted per kWh of cooling the default refrigeration delivers.",
    ),
    "COSTING_HPR_CAPITAL_RECOVERY_ENABLED": FieldText(
        "Annualise HPR capital", None,
        "Include the annualised heat pump capital in the HPR total annual cost.",
    ),
    "COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED": FieldText(
        "Annualise default utility capital", None,
        (
            "Include the annualised capital of the default hot utility and "
            "refrigeration still needed in the HPR annual cost, so a heat pump is "
            "credited for the plant it displaces. Off by default: a retrofit "
            "keeps its existing plant."
        ),
    ),
    "COSTING_HPR_HOT_UTILITY_CAPITAL_COST": FieldText(
        "Default hot utility capital cost", "$/kW",
        "Installed capital per kW of default hot utility capacity in HPR costing.",
    ),
    "COSTING_HPR_REFRIGERATION_CAPITAL_COST": FieldText(
        "Default refrigeration capital cost", "$/kW",
        "Installed capital per kW of default refrigeration capacity in HPR costing.",
    ),
    "COSTING_ORC_ELE_PRICE": FieldText(
        "ORC electricity price", "$/MWh",
        (
            "Value of the net power an ORC generates. Unset (the default), it is "
            "COSTING_HPR_ELE_PRICE; set, 0 included, it overrides that."
        ),
    ),
    "COSTING_ORC_COOLING_PRICE": FieldText(
        "ORC cooling price", "$/MWh",
        (
            "Price of cooling in ORC costing, for both the process cooling saved and "
            "the condenser cooling added. Unset (the default), it is the price of "
            "the case's cold utility that rejects heat to ambient; set, it "
            "overrides that."
        ),
    ),
    "COSTING_ORC_COOLING_EMISSION_FACTOR": FieldText(
        "ORC cooling emission factor", "kg/kWh",
        (
            "CO2 emitted per kWh of cooling in ORC costing. Unset (the default), it "
            "is the factor of the case's cold utility that rejects heat to ambient; "
            "set, it overrides that."
        ),
    ),
    "COSTING_ORC_EQUIPMENT_COST": FieldText(
        "ORC equipment cost at 1 MW", "$",
        (
            "Equipment cost of a 1 MW ORC unit, scaled by each unit's net power with "
            "the cost exponent."
        ),
    ),
    "COSTING_ORC_INSTALLATION_FACTOR": FieldText(
        "ORC installation factor", None,
        "Multiplies the ORC equipment cost to give the installed capital cost.",
    ),
    "COSTING_ORC_COST_EXP": FieldText(
        "ORC power cost exponent", None,
        "Exponent on each unit's net power (in MW) in ORC capital costs.",
    ),
    "COSTING_ORC_CAPITAL_RECOVERY_ENABLED": FieldText(
        "Annualise ORC capital", None,
        "Include the annualised ORC capital in its annual cost change.",
    ),
    "HENS_SEARCH_WIDTH": FieldText(
        "HEN synthesis search width", None,
        (
            "dt_cont multipliers to synthesise at, from 0 to 3: 0 is 1.0; 1 is 0.75, "
            "1.0 and 1.5; 2 is 0.5, 0.75, 1.0, 1.5 and 2.0; 3 adds 0.6 and 1.25. "
            "HENS_DT_CONT_MULTIPLIERS overrides it."
        ),
    ),
    "HENS_SEARCH_DEPTH": FieldText(
        "HEN synthesis search depth", None,
        (
            "Synthesis stages and effort, from 0 to 4: 0 is the heuristic pinch "
            "design method alone; 1 adds network evolution; 2 adds the MILP pinch "
            "design method and the thermal derivative method; 3 and 4 make more "
            "pinch design networks and evolve more widely. The options it sets "
            "override it when set."
        ),
    ),
    "HENS_DESIGN_BASIS": FieldText(
        "HEN design basis", None,
        (
            "What a multiperiod HEN is synthesised from, before it is fitted to "
            "every period with one area per exchanger: median (a synthetic "
            "case of each stream's period-weighted median), period (the "
            "period_id passed to the design) or all (every period at once, "
            "with no fit)."
        ),
    ),
    "HENS_BASIS_CLUSTERS": FieldText(
        "Median basis clusters", None,
        (
            "Clusters of operating periods (weighted k-medoids) for the median "
            "design basis. 1 takes the median of every operating period; more "
            "take the median of the heaviest cluster."
        ),
    ),
    "HENS_BASIS_ACTIVE_SHARE": FieldText(
        "Median basis running share", None,
        (
            "A stream is in the median basis case when it runs in at least "
            "this share of its cluster's period weight."
        ),
    ),
    "HENS_OVERDESIGN_PERCENTAGE": FieldText(
        "Overdesign margin", "%",
        (
            "Margin on every heat-recovery exchanger's area, then rated over every "
            "period for the least utility cost: a percentage, or optimise to pick "
            "the margin with the least total annual cost. Unset adds none."
        ),
    ),
    "HENS_OVERDESIGN_MAX": FieldText(
        "Overdesign margin limit", "%",
        "The largest margin an optimised overdesign may choose.",
    ),
    "HENS_BASIS_CANDIDATES": FieldText(
        "Median basis candidates", None,
        (
            "dominant synthesises from the heaviest cluster's median case; all "
            "synthesises from every cluster's and keeps the network with the "
            "lowest total annual cost over all periods."
        ),
    ),
    "HENS_DT_CONT_MULTIPLIERS": FieldText(
        "HEN dt_cont multipliers", None,
        (
            "Multipliers on every stream and utility dT contribution to synthesise "
            "networks for, as a zone dt_cont multiplier scales them in targeting "
            "(a locked stream keeps its own); one set of design tasks per value. "
            "1.0 designs at the targeting contributions. Unset, the search width "
            "sets them."
        ),
    ),
    "HENS_DERIVATIVE_THRESHOLDS": FieldText(
        "Thermal derivative thresholds", None,
        (
            "Minimum dQ/dA each match must meet in thermal derivative method runs; one "
            "run per value."
        ),
    ),
    "HENS_MIN_EXCHANGER_APPROACH_SHARE": FieldText(
        "Minimum exchanger approach share", None,
        (
            "Smallest exchanger approach the thermal derivative and network evolution "
            "steps may choose, as a share of each match's pinch design approach "
            "(the sum of its two sides' dt_cont contributions times the dt_cont "
            "multiplier), from 0 up to but not including 1, with a floor of 0.1 K "
            "on the match. At the default a match of two 5 K streams, held to 10 K "
            "in pinch design at a multiplier of 1.0, may close to 2.5 K; at 0 every "
            "match may close to 0.1 K."
        ),
    ),
    "HENS_PDM_STAGE_PAIR_LIMIT": FieldText(
        "Pinch design stage pair candidates", None,
        (
            "Number of extra MILP pinch design candidates with set stage counts "
            "above and below the pinch, up to 12. None adds none. Used only when "
            "the MILP runs at every multiplier (depth 2 and above, or "
            "HENS_PDM_MILP)."
        ),
    ),
    "HENS_PDM_STAGES": FieldText(
        "Pinch design stage counts", None,
        (
            "Two stage counts for the MILP pinch design, above then below the "
            "pinch; they may be equal. None lets each side take the count its "
            "streams need. A count too small for a side fails that design. The "
            "heuristic pinch design sets its own stages."
        ),
    ),
    "HENS_UTILITY_PLACEMENT": FieldText(
        "Utility placement", None,
        (
            "How synthesis shares duty between utility levels when there is more "
            "than one hot or cold utility. \"temperature\" holds each level at the "
            "duty targeting gives it by temperature, the least valuable (lowest "
            "exergy) level first whatever the prices, so a process uses the steam "
            "others on its site can raise. \"price\" lets the pinch design choose "
            "the levels by utility cost, as an isolated process does, with "
            "utilities in series on a stream where that is cheaper. \"auto\" (the "
            "default) is \"price\" for a design covering one process zone; one "
            "covering more holds each level at its target in the case's own order "
            "(DIRECT_UTILITY_ORDER)."
        ),
    ),
    "HENS_UTILITY_SLICES": FieldText(
        "Utility slices in series", None,
        (
            "With more than one hot or cold utility, the pinch design holds each "
            "utility level at its target and runs a utility whose temperature "
            "slides (hot water, say) through slices in series, so one utility "
            "flow can heat or cool several process streams in turn. False keeps "
            "each heater and cooler on the utility's whole range."
        ),
    ),
    "HENS_FORBIDDEN_MATCHES": FieldText(
        "Forbidden matches", None,
        (
            "Matches a design may not use, as pairs of names: the hot side then "
            "the cold side. Either may be a process stream or a utility, so "
            "[\"H1\", \"C2\"] forbids that recovery match and [\"HPS\", \"C1\"] "
            "forbids heating C1 with HPS."
        ),
    ),
    "HENS_HEAT_PUMP_STREAM_EXCHANGERS": FieldText(
        "Exchangers per heat pump stream", None,
        (
            "The most exchangers one heat pump stream (a condenser or an "
            "evaporator) may have in a network designed with a heat pump. A "
            "network over it is left out of the ranking, and the design says "
            "how many were."
        ),
    ),
    "HENS_HEAT_PUMP_FREE": FieldText(
        "Free heat pump", None,
        (
            "Let network evolution move a designed heat pump's condensing and "
            "evaporating temperatures and its size. Each step is checked on "
            "the actual cycle and kept only when the network then costs less."
        ),
    ),
    "HENS_HEAT_PUMP_TEMPERATURE_RANGE": FieldText(
        "Free heat pump temperature range", "delta_degC",
        (
            "How far one step of the free heat pump may move each of its "
            "temperatures; a vapour compression cascade of more than one "
            "stage moves half as far. A step that costs more halves the "
            "range."
        ),
    ),
    "HENS_HEAT_PUMP_SIZE_RANGE": FieldText(
        "Free heat pump size range", None,
        (
            "How far one step of the free heat pump may change its condenser "
            "duty, as a fraction of it. A step that costs more halves the "
            "range."
        ),
    ),
    "HENS_HEAT_PUMP_PASSES": FieldText(
        "Free heat pump steps", None,
        "The most steps the free heat pump takes from one network.",
    ),
    "HENS_HEAT_PUMP_TOLERANCE_TEMPERATURE": FieldText(
        "Free heat pump temperature tolerance", "delta_degC",
        (
            "The free heat pump stops when a step moves each temperature less "
            "than this and the size less than its size tolerance."
        ),
    ),
    "HENS_HEAT_PUMP_TOLERANCE_SIZE": FieldText(
        "Free heat pump size tolerance", None,
        (
            "The free heat pump stops when a step changes its condenser duty "
            "by less than this fraction and each temperature by less than "
            "its temperature tolerance."
        ),
    ),
    "HENS_HEAT_PUMP_COST_TOLERANCE": FieldText(
        "Free heat pump cost tolerance", None,
        (
            "A step of the free heat pump that costs more than the best "
            "network by less than this fraction of it moves the point on at "
            "the same range; 0 halves the range on any dearer step."
        ),
    ),
    "HENS_SITE_LEVELS": FieldText(
        "Total site utility levels", None,
        (
            "Utility levels a total site network design uses: given uses the "
            "case's own utilities; placed places them by utility placement once "
            "per count in HENS_SITE_LEVEL_COUNTS, designs the site with each set "
            "and keeps the cheapest design."
        ),
    ),
    "HENS_SITE_LEVEL_COUNTS": FieldText(
        "Total site level counts", None,
        (
            "Numbers of utility levels a placed total site design sweeps, each at "
            "least 2. Each level serves heating and cooling, as a steam main does; "
            "the case's sensible utilities (hot water, say) stay sensible while "
            "two isothermal levels remain."
        ),
    ),
    "HENS_SITE_LEVEL_EARLY_STOP": FieldText(
        "Total site level early stop", None,
        (
            "End the level count sweep once two designed counts in a row cost "
            "more than the cheapest before them."
        ),
    ),
    "HENS_SITE_LEVEL_STEP": FieldText(
        "Total site level step", "delta_degC",
        (
            "First step (K) by which a placed total site design moves each "
            "placed level's temperature to lower the site total annual cost; it "
            "halves when no move improves, down to HENS_SITE_LEVEL_STEP_MIN. 0 "
            "moves no level."
        ),
    ),
    "HENS_SITE_LEVEL_STEP_MIN": FieldText(
        "Total site level minimum step", "delta_degC",
        "Smallest level-temperature step (K) a placed total site design tries.",
    ),
    "HENS_SITE_TIME_LIMIT": FieldText(
        "Total site time limit", "s",
        (
            "Wall-clock budget (s) for a total site design. Once it runs out, "
            "no further level count or level move is started, each network "
            "evolution keeps the best network it has found, and the best "
            "design so far is returned. The case's own levels are designed "
            "first, and at least one level count always is. None sets no limit."
        ),
    ),
    "HENS_SITE_LETDOWN_PRICE": FieldText(
        "Total site letdown price", "$/MWh",
        (
            "Price of heat the site utility balance of a total site network "
            "design lets down from a utility level to a colder one, as a "
            "utility price is given; 0 lets heat down for free."
        ),
    ),
    "HENS_SITE_LEVEL_HOLDS": FieldText(
        "Total site level holds", None,
        (
            "How network evolution of a total site network design holds each "
            "process's utility levels: relaxed holds none, so the site "
            "utility balance prices what each process takes; fixed holds "
            "each at its targeted duty; at_least holds each at or above it, "
            "so a process may take more of a level when the site utility "
            "balance makes that cheaper."
        ),
    ),
    "HENS_EVOLUTION_LEVEL_HOLDS": FieldText(
        "Level holds in evolution", None,
        (
            "Whether the thermal derivative and network evolution steps of a "
            "single process keep the utility levels its pinch design held "
            "(utility placement by temperature): none lets them trade utility "
            "for area by price; fixed holds each level at its targeted duty."
        ),
    ),
    "HENS_RETROFIT_LOOPS": FieldText(
        "Retrofit heat recovery loops", None,
        (
            "Let a retrofit of a network that spans several process zones "
            "propose a new heat recovery loop: an intermediate fluid that a "
            "hot stream of one process heats and that gives the same heat to "
            "a cold stream of another, the only link between processes it "
            "proposes. Off proposes new matches within each process only."
        ),
    ),
    "HENS_PDM_MIN_UNIT_NETWORKS": FieldText(
        "Pinch design minimum-unit networks", None,
        (
            "Extra MILP pinch design networks per dt_cont multiplier with the fewest "
            "units at the utility targets, each seeding network evolution when it "
            "runs. 0 adds none. Used only where the MILP runs."
        ),
    ),
    "HENS_PDM_EXTRA_UNIT_NETWORKS": FieldText(
        "Pinch design one-more-unit networks", None,
        (
            "Extra MILP pinch design networks per dt_cont multiplier with one unit "
            "more than the fewest, each seeding network evolution when it runs. 0 "
            "adds none. Used only where the MILP runs."
        ),
    ),
    "HENS_HEURISTIC_PDM_NETWORKS": FieldText(
        "Heuristic pinch design networks", None,
        (
            "Networks per dt_cont multiplier from the heuristic (Linnhoff rules) "
            "pinch design method; from depth 1 the cheapest seed network evolution "
            "(HENS_HEURISTIC_PDM_EVOLUTION_SEEDS). "
            "Where it realises none, the MILP pinch design method runs instead. 0 "
            "runs only the MILP; unset, the search depth sets it."
        ),
    ),
    "HENS_HEURISTIC_PDM_EVOLUTION_SEEDS": FieldText(
        "Heuristic networks evolved", None,
        (
            "Heuristic pinch design networks per dt_cont multiplier that seed "
            "network evolution, cheapest first; the rest stay final candidates. "
            "0 evolves none; unset, the search depth sets it."
        ),
    ),
    "HENS_PDM_MILP": FieldText(
        "MILP pinch design", None,
        (
            "Run the MILP pinch design method (fewest units at minimum utility "
            "cost) at every multiplier as well as the heuristic. From depth 2 its "
            "networks go through the thermal derivative method; below that they "
            "seed evolution directly. Unset, the search depth sets it (on from "
            "depth 2)."
        ),
    ),
    "HENS_TDM_PARENT_LIMIT": FieldText(
        "Thermal derivative parent limit", None,
        (
            "The most MILP pinch design networks the thermal derivative step"
            " refines, cheapest first. Below depth 3 the rest are not evolved"
            " either; from depth 3 every MILP network seeds evolution anyway."
            " Unset refines every one."
        ),
    ),
    "HENS_STAGE_PACKING": FieldText(
        "Stage packing", None,
        (
            "Methods whose integer models keep active stages contiguous: none, pdm, tdm"
            " or all. auto currently means none."
        ),
    ),
    "HENS_STAGE_SELECTION": FieldText(
        "HEN stage counts", None,
        (
            "Stage counts for the direct network evolution runs made when Couenne "
            "is missing. Other runs choose their stage counts; HENS_PDM_STAGES "
            "sets those of the MILP pinch design."
        ),
    ),
    "HENS_SOLVER_PDM": FieldText(
        "Pinch design solver", None,
        "Solver for the pinch design method models.",
    ),
    "HENS_SOLVER_TDM": FieldText(
        "Thermal derivative solver", None,
        "Solver for the thermal derivative method models.",
    ),
    "HENS_SOLVER_EVM": FieldText(
        "Network evolution solver", None,
        "Solver for the network evolution method models.",
    ),
    "HENS_SOLVER_OPTIONS_PDM": FieldText(
        "Pinch design solver options", None,
        "Options passed to the pinch design solver: known tolerances, iteration "
        "limits and numeric settings, each a number, a boolean or one word.",
    ),
    "HENS_SOLVER_OPTIONS_TDM": FieldText(
        "Thermal derivative solver options", None,
        "Options passed to the thermal derivative solver: known tolerances, iteration "
        "limits and numeric settings, each a number, a boolean or one word.",
    ),
    "HENS_SOLVER_OPTIONS_EVM": FieldText(
        "Network evolution solver options", None,
        "Options passed to the network evolution solver: known tolerances, iteration "
        "limits and numeric settings, each a number, a boolean or one word.",
    ),
    "HENS_SOLVE_TOLERANCE": FieldText(
        "HEN solve tolerance", None,
        "Numerical tolerance passed to the HEN synthesis models and duty optimisation.",
    ),
    "HENS_MAX_PARALLEL": FieldText(
        "HEN parallel workers", None,
        "Maximum number of network evolution candidates solved at once.",
    ),
    "HENS_EVM_N_AD_BRANCHES": FieldText(
        "Network evolution add branches", None,
        (
            "Match-adding candidates explored per network evolution step. None "
            "uses the search depth's: 2 up to depth 3, then 3."
        ),
    ),
    "HENS_EVM_N_RM_BRANCHES": FieldText(
        "Network evolution remove branches", None,
        (
            "Match-removing candidates explored per network evolution step. None "
            "uses the search depth's: 2 up to depth 3, then 3."
        ),
    ),
    "HENS_EVM_BEAM_WIDTH": FieldText(
        "Network evolution beam width", None,
        (
            "Number of best topologies kept between network evolution steps when more "
            "than one branch is explored."
        ),
    ),
    "HENS_LOG_LEVEL": FieldText(
        "HEN log level", None,
        (
            "Logging level name, such as INFO or WARNING. Recorded with the synthesis "
            "settings; no current code applies it."
        ),
    ),
    "HENS_OUTPUT_FOLDER": FieldText(
        "HEN output folder", None,
        (
            "Folder for synthesis output files. Recorded with the synthesis settings; "
            "exports take their own folder."
        ),
    ),
    "HENS_OUTPUT_FORMATS": FieldText(
        "HEN export formats", None,
        "Export formats (json, csv, xlsx) recorded in the synthesis manifest.",
    ),
    "HENS_RUN_ID": FieldText(
        "HEN run ID", None,
        (
            "Identifier recorded on synthesis tasks, results and exports. Letters, "
            "digits, underscores, hyphens and periods."
        ),
    ),
    "HENS_BEST_SOLUTIONS_TO_SAVE": FieldText(
        "HEN solutions to save", None,
        (
            "The most networks a standalone thermal derivative or network "
            "evolution run seeds from a stored design; also recorded in the "
            "synthesis manifest."
        ),
    ),
    "HPR_LOAD_MODE": FieldText(
        "HPR duty setting mode", None,
        (
            "How the HPR duty is set: fraction of the available duty, a fixed duty, or "
            "a duty per period (period_values)."
        ),
    ),
    "HPR_LOAD_FRACTION": FieldText(
        "HPR share of available duty", None,
        (
            "Fraction of the available heating (or cooling) duty the heat pump or "
            "refrigeration serves, in fraction mode."
        ),
    ),
    "HPR_LOAD_DUTY": FieldText(
        "HPR target duty", "kW",
        "Heat pump or refrigeration duty in duty mode, capped at the available duty.",
    ),
    "HPR_LOAD_PERIOD_VALUES": FieldText(
        "HPR duty per period", "kW",
        (
            "Duty for each period ID in period_values mode, capped at that period's "
            "available duty."
        ),
    ),
    "HPR_ENFORCE_HEATING_DUTY": FieldText(
        "Enforce the heat pump heating duty", None,
        (
            "Require a vapour compression heat pump to serve its whole targeted "
            "heating duty regardless of economics, as a refrigerator must serve "
            "its cooling: heating it leaves unserved is penalised, and a final "
            "design still short of it is not a target. It holds the target only: "
            "a network starts from that load and may change it."
        ),
    ),
    "HPR_OBJECTIVE": FieldText(
        "Heat pump objective", None,
        (
            "What ranks heat pump and refrigeration designs. "
            "\"total_annualised_cost\": operating cost plus annualised capital, "
            "in $/y. \"operating_cost\": the compressor work and the utilities "
            "left, priced in power at their price ratios, over the targeted "
            "duty, with no capital; capital and operating costs are still "
            "reported. \"least_work\": the compressor work over the targeted "
            "duty with the whole target served, as HPR_ENFORCE_HEATING_DUTY "
            "asks. \"payback\": simple payback in years, the heat pump's "
            "installed capital over its annual saving on the operating cost "
            "with no heat pump, with the whole target served; a design that "
            "saves nothing is not a target. Networks with a heat pump, "
            "designed or retrofitted, are chosen on it too: under "
            "\"operating_cost\" on the plant's operating cost a year ($/y). "
            "\"auto\" (the default) is each "
            "cycle family's own: total "
            "annualised cost for vapour compression, operating cost for Carnot "
            "and Brayton."
        ),
    ),
    "HPR_CAPITAL_BUDGET": FieldText(
        "Heat pump capital budget", "$",
        (
            "The most installed capital a heat pump may have, whatever "
            "HPR_OBJECTIVE ranks the designs: capital over it is penalised, "
            "and a final design over it is not a target. The heat pump's own "
            "capital counts, its condensers and evaporators in it: in a heat "
            "exchanger network, the exchangers on its streams. Empty for no "
            "limit."
        ),
    ),
    "HPR_U_TWO_PHASE": FieldText(
        "HPR two-phase heat transfer coefficient", "W/m2K",
        (
            "Overall heat transfer coefficient for heat pump exchanger sections "
            "where the working fluid condenses or evaporates, and for cascade "
            "exchangers, in capital costing."
        ),
    ),
    "HPR_U_LIQUID": FieldText(
        "HPR liquid heat transfer coefficient", "W/m2K",
        "Overall heat transfer coefficient for subcooling sections in capital costing.",
    ),
    "HPR_U_GAS": FieldText(
        "HPR gas heat transfer coefficient", "W/m2K",
        (
            "Overall heat transfer coefficient for desuperheating sections and "
            "internal heat exchangers in capital costing."
        ),
    ),
    "HPR_U_AIR": FieldText(
        "HPR air-side heat transfer coefficient", "W/m2K",
        (
            "Air-side heat transfer coefficient of the air coolers and heaters "
            "through which a heat pump rejects heat to, or draws heat from, "
            "ambient air, in capital costing. It acts in series with the "
            "working fluid side's coefficient."
        ),
    ),
    "HPR_TURNDOWN_DUTY": FieldText(
        "HPR turndown duty share", None,
        (
            "On a heat pump installed for several periods, a running compressor "
            "moves at least this share of its installed suction volume flow; "
            "below it the compressor is off."
        ),
    ),
    "HPR_TURNDOWN_PRESSURE_RATIO": FieldText(
        "HPR turndown pressure ratio share", None,
        (
            "On a heat pump installed for several periods, a running compressor "
            "keeps at least this share of its design pressure ratio (its "
            "highest in any period)."
        ),
    ),
    "HPR_SIZE_SEARCH_EVALUATIONS": FieldText(
        "HPR installed size search evaluations", None,
        (
            "On a heat pump installed for several periods, how far its sizes "
            "are searched after installing each at its peak; the machine kept "
            "is never dearer over the year than the peak one. For vapour "
            "compression it is how many resized machines are tried, each "
            "operated in every period, from the peak machine and from each "
            "period's own. For Carnot it is how many times a period's "
            "operation is searched again, the sizes following it, from the "
            "peak machine and from the middle period's own. 0 keeps the peak "
            "machine. It takes most of a shared target's time, and "
            "maximum_evaluations does not limit it."
        ),
    ),
    "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": FieldText(
        "Shared multiperiod HPR design", None,
        (
            "Optimise one heat pump or refrigeration design across all periods, "
            "weighted by period, instead of one period."
        ),
    ),
    "HPR_REFRIGERANTS": FieldText(
        "Vapour compression refrigerants", None,
        (
            "Refrigerants for the vapour compression stages: one per stage in "
            "order with sorting off; with it on, the fluids a cascade's stages "
            "choose from."
        ),
    ),
    "HPR_REFRIGERANT_SORT_ENABLED": FieldText(
        "Sort refrigerants by critical temperature", None,
        (
            "Assign refrigerants to stages from the highest critical temperature down "
            "instead of in the given order. A cascade stage whose fluid cannot work "
            "between its temperatures then takes the listed fluid of lowest critical "
            "temperature that can."
        ),
    ),
    "HPR_MVR_FLUIDS": FieldText(
        "MVR cascade fluids", None,
        (
            "Fluids of the vapour compression stages in vapour compression with "
            "MVR cycles, one per stage; empty uses HPR_REFRIGERANTS. Water is "
            "not allowed: the MVR stages always run on water."
        ),
    ),
    "HPR_MVR_COUNT": FieldText(
        "MVR stage count", None,
        "Number of MVR stages in vapour compression with MVR cycles.",
    ),
    "HPR_MVR_ETA_COMP": FieldText(
        "MVR compressor efficiency", None,
        "Isentropic efficiency of the MVR compressors in HPR cycles.",
    ),
    "HPR_MVR_COMPRESSOR_MODEL": FieldText(
        "MVR compressor model", None,
        (
            "Isentropic efficiency model of the MVR compressors: constant "
            "(HPR_MVR_ETA_COMP), pareto_front, wang_cleland or brendel, as for "
            "HPR_COMPRESSOR_MODEL."
        ),
    ),
    "HPR_MVR_ETA_MOTOR": FieldText(
        "MVR motor efficiency", None,
        "Motor efficiency of the MVR compressors in HPR cycles.",
    ),
    "HPR_N_COND": FieldText(
        "HPR condenser levels", None,
        (
            "Number of condensing temperature levels in the heat pump or refrigeration "
            "cycle. When neither the case nor the call gives it, a target may use "
            "fewer: a cascade is also searched with one evaporator and 3, 2 and 1 "
            "condensers, and the cheapest machine is kept."
        ),
    ),
    "HPR_N_EVAP": FieldText(
        "HPR evaporator levels", None,
        (
            "Number of evaporating temperature levels in the heat pump or refrigeration"
            " cycle. When neither the case nor the call gives it, a target may use "
            "one instead of 2, as for HPR_N_COND."
        ),
    ),
    "HPR_ETA_COMP": FieldText(
        "HPR compressor efficiency", None,
        (
            "Isentropic efficiency of the compressors in simulated vapour compression "
            "and Brayton cycles."
        ),
    ),
    "HPR_COMPRESSOR_MODEL": FieldText(
        "HPR compressor model", None,
        (
            "Isentropic efficiency model of the vapour compression compressors: "
            "constant (HPR_ETA_COMP), pareto_front (HeatPumpLab's best published "
            "efficiency against pressure ratio), wang_cleland (a polynomial in "
            "pressure ratio) or brendel (pressure ratio and suction pressure). The "
            "Python API also takes a function of the compressor conditions."
        ),
    ),
    "HPR_ETA_MOTOR": FieldText(
        "HPR motor efficiency", None,
        (
            "Motor efficiency of the vapour compression compressors. The electrical "
            "work is the shaft work divided by it; the losses leave the cycle."
        ),
    ),
    "HPR_ETA_EXP": FieldText(
        "HPR expander efficiency", None,
        "Isentropic efficiency of the expander in Brayton cycles.",
    ),
    "HPR_ETA_II_CARNOT": FieldText(
        "HPR Carnot efficiency", None,
        (
            "Second-law efficiency of Carnot-model heat pumps and refrigeration: "
            "the fraction of the cooling Carnot COP, T_l/(T_h - T_l), they achieve. "
            "The heating COP follows from the energy balance, "
            "1 + eta x T_l/(T_h - T_l)."
        ),
    ),
    "HPR_HE_ETA_II_CARNOT": FieldText(
        "Integrated heat engine Carnot efficiency", None,
        (
            "Fraction of the Carnot efficiency achieved by the integrated expander "
            "(heat engine), when it is enabled."
        ),
    ),
    "HPR_INTEGRATED_EXPANDER_ENABLED": FieldText(
        "Integrated expander", None,
        (
            "Let Carnot-model cycles generate work where heat flows from a hotter "
            "evaporator level to a colder condenser level. Heat only moves "
            "downhill, one condenser-evaporator pair at a time; with this off, "
            "such a pair is plain heat recovery with no work credit."
        ),
    ),
    "HPR_DT_CONT": FieldText(
        "HPR contribution temperature difference", "delta_degC",
        (
            "dt_cont of the heat pump or refrigeration working fluid, used to shift the"
            " process profiles it exchanges heat with. The zone's dt_cont multiplier"
            " scales it, as every stream's."
        ),
    ),
    "HPR_DT_IHX": FieldText(
        "HPR internal heat exchanger approach", "delta_degC",
        (
            "Minimum approach at the internal heat exchanger's hot end: the suction "
            "gas leaves it at least this far below the liquid entering it, in the "
            "CoolProp and TESPy vapour compression models."
        ),
    ),
    "HPR_MAX_PRESSURE_RATIO": FieldText(
        "HPR compressor pressure ratio limit", None,
        (
            "Largest ratio of condensing to evaporating pressure across one "
            "vapour-compression compressor; a stage above it is penalised by its "
            "condenser duty times the relative excess."
        ),
    ),
    "HPR_MAX_DISCHARGE_SUPERHEAT": FieldText(
        "HPR discharge superheat after liquid injection", "delta_degC",
        (
            "Condensate is injected into the compressor discharge until the gas "
            "is at most this far above its dew point. The condenser rejects the "
            "same heat and the compressor does the same work."
        ),
    ),
    "HPR_MAX_DISCHARGE_PRESSURE": FieldText(
        "HPR discharge pressure limit", "bar",
        (
            "Vapour compression stages discharging above this pressure are "
            "penalised by their condenser duty times the relative excess."
        ),
    ),
    "HPR_MAX_DISCHARGE_PRESSURE_CO2": FieldText(
        "HPR discharge pressure limit for CO2", "bar",
        "HPR_MAX_DISCHARGE_PRESSURE for carbon dioxide stages.",
    ),
    "HPR_MIN_STAGE_LIFT": FieldText(
        "HPR minimum stage lift", "delta_degC",
        (
            "Vapour compression stages that carry flow and lift less than this "
            "from evaporating to condensing are penalised, as are cascade "
            "Carnot stages, from one level to the next, that carry heat and "
            "lift less. The free heat pump in network design keeps every "
            "stage at this lift, or at its own if already less. MVR stages "
            "take HPR_MIN_MVR_STAGE_LIFT instead."
        ),
    ),
    "HPR_MIN_MVR_STAGE_LIFT": FieldText(
        "HPR minimum MVR stage lift", "delta_degC",
        (
            "MVR stages that do work and lift less than this from "
            "evaporating to condensing are penalised and not counted as "
            "used. An MVR stage lifts at most 20 K."
        ),
    ),
    "HPR_MAX_CARNOT_LIFT": FieldText(
        "HPR maximum Carnot lift", "delta_degC",
        (
            "The most a Carnot heat pump stage lifts from evaporating to "
            "condensing: a cascade stage from one level to the next, a "
            "parallel heat pump from its evaporator to its condenser. A stage "
            "that lifts more is penalised and a final design that still does "
            "is refused, as no machine has a Carnot COP at any lift. None sets "
            "no limit."
        ),
    ),
    "HPR_SCREEN_MIN_SUCTION_PRESSURE": FieldText(
        "Refrigerant screen suction pressure floor", "bar",
        (
            "Refrigerant screening flags a fluid whose evaporating saturation "
            "pressure is below this as deep vacuum suction, and targeting "
            "penalises a closed vapour-compression stage whose suction is below it."
        ),
    ),
    "HPR_SCREEN_CRITICAL_MARGIN": FieldText(
        "Refrigerant screen critical margin", "delta_degC",
        (
            "Refrigerant screening flags a fluid that condenses within this of its "
            "critical temperature as near critical."
        ),
    ),
    "HPR_SCREEN_MAX_STAGE_LIFT": FieldText(
        "Refrigerant screen stage lift limit", "delta_degC",
        (
            "Refrigerant screening also screens a cascade for a single-stage or "
            "cascade layout with a stage lifting more than this, splitting the "
            "stage into equal lifts within it. Must exceed HPR_DT_CASCADE_HX."
        ),
    ),
    "HPR_SCREEN_LEVEL_TOLERANCE": FieldText(
        "Refrigerant screen level tolerance", "delta_degC",
        (
            "Refrigerant screening also admits a fluid that fails at a stage's "
            "levels but passes with each level moved by at most this, the lift "
            "never below HPR_MIN_STAGE_LIFT; it is marked and ranked after the "
            "fluids that pass at the levels. 0 screens at the levels only."
        ),
    ),
    "HPR_DT_CASCADE_HX": FieldText(
        "HPR cascade heat exchanger approach", "delta_degC",
        (
            "Temperature difference between a lower cycle's condenser and the upper "
            "cycle's evaporator in cascades, where the two run different fluids. "
            "Stages of one fluid are one circuit and meet at 0 K."
        ),
    ),
    "HPR_AMBIENT_AIR_ENABLED": FieldText(
        "HPR ambient air", None,
        (
            "Whether ambient air may act as a free heat source or sink in HPR "
            "targeting. When off, no air is placed and no AIR streams are added."
        ),
    ),
    "HPR_DT_ENV_CONT": FieldText(
        "Ambient air contribution temperature difference", "delta_degC",
        "dt_cont of ambient air when it acts as a heat pump source or sink. The "
        "zone's dt_cont multiplier scales it.",
    ),
    "HPR_MAX_MULTISTART": FieldText(
        "HPR optimiser restarts", None,
        (
            "Number of HPR optimiser runs. The first starts from the warm start; "
            "the rest start from Latin hypercube points across the bounds. For "
            "Carnot, parallel and TESPy targets."
        ),
    ),
    "HPR_SEARCH_SEED": FieldText(
        "HPR search seed", None,
        (
            "Offset added to the restart seeds and used to draw the Latin "
            "hypercube restart points, so independent repetitions of a target "
            "can differ. For Carnot, parallel and TESPy targets."
        ),
    ),
    "HPR_ETA_PENALTY": FieldText(
        "HPR efficiency penalty weight", None,
        "Passed to the HPR targeting inputs, but no current HPR calculation reads it.",
    ),
    "HPR_RHO_PENALTY": FieldText(
        "HPR feasibility penalty weight", None,
        (
            "Weight of the penalty on constraint violations, relative to the targeted "
            "duty, in HPR optimisation."
        ),
    ),
    "HPR_BB_MINIMISER": FieldText(
        "HPR optimiser", None,
        (
            "Black-box optimiser for HPR targeting: dual_annealing, cmaes, bo or "
            "rbf_surrogate. For Carnot, parallel and TESPy targets."
        ),
    ),
    "HPR_INITIALISE_SIMULATED_CYCLE": FieldText(
        "Seed simulated cycles from Carnot", None,
        (
            "Start parallel and TESPy vapour compression searches, and the "
            "operation of a shared multiperiod machine, from a Carnot-model "
            "placement."
        ),
    ),
    "ORC_N_STAGES": FieldText(
        "ORC units", None,
        "Number of parallel ORC units, each evaporating at its own temperature.",
    ),
    "ORC_ETA_II_CARNOT": FieldText(
        "ORC Carnot efficiency", None,
        "Fraction of the Carnot efficiency achieved by the Carnot-model ORC.",
    ),
    "ORC_DT_CONT": FieldText(
        "ORC contribution temperature difference", "delta_degC",
        "dt_cont of the ORC working fluid against the process heat source. The "
        "zone's dt_cont multiplier scales it.",
    ),
    "ORC_T_COND": FieldText(
        "ORC condensing temperature", "degC",
        "Condensing temperature of the ORC.",
    ),
    "ORC_MIN_LIFT": FieldText(
        "ORC minimum lift", "delta_degC",
        "Smallest difference between the ORC evaporating and condensing temperatures.",
    ),
    "ORC_LOAD_FRACTION": FieldText(
        "ORC share of heat surplus", None,
        "Largest fraction the ORC may take of the whole heat surplus below the pinch,"
        " hot enough for it or not.",
    ),
    "ORC_MAX_MULTISTART": FieldText(
        "ORC optimiser restarts", None,
        "Number of ORC optimiser runs from different starting points.",
    ),
    "ORC_BB_MINIMISER": FieldText(
        "ORC optimiser", None,
        (
            "Black-box optimiser for ORC targeting: dual_annealing, cmaes, bo or "
            "rbf_surrogate."
        ),
    ),
    "ORC_FLUIDS": FieldText(
        "ORC working fluids", None,
        "Candidate working fluids for the simulated ORC.",
    ),
    "ORC_ETA_TURBINE": FieldText(
        "ORC turbine efficiency", None,
        "Isentropic efficiency of the simulated ORC turbine.",
    ),
    "ORC_ETA_PUMP": FieldText(
        "ORC pump efficiency", None,
        "Isentropic efficiency of the simulated ORC feed pump.",
    ),
    "ORC_MAX_SUPERHEAT": FieldText(
        "ORC maximum superheat", "delta_degC",
        "Largest superheat the simulated ORC search may use.",
    ),
    "ORC_RECUPERATOR_ENABLED": FieldText(
        "ORC recuperator", None,
        "Add a recuperator to the simulated ORC.",
    ),
    "ORC_DT_RECUPERATOR": FieldText(
        "ORC recuperator approach", "delta_degC",
        "Minimum approach temperature of the ORC recuperator, when it is enabled.",
    ),
    "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": FieldText(
        "Shared multiperiod ORC", None,
        (
            "Design one ORC (Carnot or simulated) for every period of a multiperiod "
            "problem: each unit at one evaporating temperature (and, simulated, one "
            "fluid and superheat), sized to its peak duty, its "
            "capital paid once and the year's power and cooling weighted by the "
            "period weights. Off, each period is a machine of its own."
        ),
    ),
    "ORC_OBJECTIVE": FieldText(
        "ORC objective", None,
        (
            "What ranks ORC designs. \"auto\" and \"total_annualised_cost\": the "
            "annual cost change, annualised capital less the power's value plus "
            "the cooling's cost, in $/y. \"operating_cost\": the power's value "
            "less the cooling, with no capital. \"payback\": installed capital "
            "over that annual saving, in years. An ORC is a target only if it "
            "saves at least 1 $/y on that basis."
        ),
    ),
    "ORC_CAPITAL_BUDGET": FieldText(
        "ORC capital budget", "$",
        (
            "The most installed capital an ORC may have, whatever ORC_OBJECTIVE "
            "ranks the designs: a design over it is never picked, and with none "
            "within it there is no ORC target. Empty for no limit."
        ),
    ),
    "PROCESS_MVR_ETA_COMP": FieldText(
        "Process MVR compressor efficiency", None,
        (
            "Isentropic efficiency of direct process MVR compressors, unless the call "
            "gives its own."
        ),
    ),
    "PROCESS_MVR_ETA_MOTOR": FieldText(
        "Process MVR motor efficiency", None,
        (
            "Motor efficiency of direct process MVR compressors, unless the call gives "
            "its own."
        ),
    ),
    "POWER_TURBINE_WORK_ENABLED": FieldText(
        "Turbine work", None,
        (
            "When on, the case has a steam turbine: each given steam main costs its "
            "inlet steam less the worth of the power made on the way to it, and no "
            "more than the cheapest given main that is hot enough. The power is that "
            "of one more kWh of heat in the default turbine model, also where a "
            "cogeneration call names another. The turbine's no-load loss is left out, "
            "so a small site looks better than its cogeneration target shows: to 180 "
            "degC the model makes 0.02, 0.14 and 0.19 kWh per kWh of heat at 1, 10 and "
            "100 MW, and the price takes 0.20. An inlet pressure above 220 bar is "
            "reset to 200 bar on loading."
        ),
    ),
    "POWER_TURB_T_IN": FieldText(
        "Turbine inlet temperature", "degC",
        "Steam temperature at the turbine inlet for above-pinch cogeneration.",
    ),
    "POWER_TURB_P_IN": FieldText(
        "Turbine inlet pressure", "bar",
        "Steam pressure at the turbine inlet for above-pinch cogeneration.",
    ),
    "POWER_MIN_EFF": FieldText(
        "Turbine minimum efficiency", None,
        (
            "Lowest isentropic efficiency a turbine stage is given when its model "
            "predicts less. A fraction above 0: a value above 1 (a percentage) is "
            "taken as 1 with a warning."
        ),
    ),
    "POWER_LOAD_FRACTION": FieldText(
        "Turbine load fraction", None,
        (
            "Operating flow as a fraction of turbine capacity. Only the Sun and "
            "Smith model reads it; the Medina-Flores, Varbanov and fixed-efficiency "
            "models ignore it. A fraction from 0 to 1: a larger value is taken as 1 "
            "with a warning."
        ),
    ),
    "POWER_ETA_MECH": FieldText(
        "Turbine mechanical efficiency", None,
        (
            "Mechanical efficiency applied to turbine work. A fraction: a value "
            "above 1 is taken as 1 with a warning."
        ),
    ),
    "POWER_HIGH_P_COND_FLASH_ENABLED": FieldText(
        "Flash high-pressure condensate", None,
        (
            "Let condensate from higher-pressure steam levels flash at lower levels, "
            "reducing the steam they need."
        ),
    ),
    "POWER_ELE_PRICE": FieldText(
        "Turbine power price", "$/MWh",
        (
            "Value of the shaft power a steam turbine generates, credited with its "
            "carbon at COSTING_ELE_EMISSION_FACTOR. Unset (the default), it is "
            "COSTING_HPR_ELE_PRICE; set, 0 included, it overrides that."
        ),
    ),
}
# fmt: on
