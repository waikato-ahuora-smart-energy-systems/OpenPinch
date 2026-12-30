Network Retrofit
================

Purpose
-------

Find the cost-effective modifications of an existing network: new matches, relocations, tube inserts, utility switches, a heat pump or a heat recovery loop, one step at a time, ranked by net annual benefit.

Prerequisites
-------------

Install the synthesis extra (``pip install openpinch[synthesis]``) and read :doc:`heat-exchanger-network-synthesis` first: this page builds on its ranked synthesis and design view. Describe the network as built, with each exchanger's installed area.

Sample case
-----------

Tutorial 22 retrofits the five-stream Ciric and Floudas network as built, with and without relocation and inserts, targets a heat pump on it, and retrofits a network a design returned.

Retrofit of an Existing Network
-------------------------------

``design.retrofit`` starts from an existing network and finds cost-effective
modifications that recover more heat. Give the network as for
``optimise_duties``, with every exchanger's installed area in m2: entries may
be mappings with ``area`` and an optional ``id`` (a plant tag), or a
``HeatExchangerNetwork`` whose exchangers carry ``area``. The example is
Example 1 of Hallberg and Scribner (2009), adapted from Ciric and Floudas
(1989), packaged as ``Five-stream-Ciric-and-Floudas-1989.json``; notebook 22
runs it.

.. code-block:: python

   from OpenPinch import PinchProblem

   problem = PinchProblem("Five-stream-Ciric-and-Floudas-1989.json")
   existing = {
       "recovery": [
           {"hot": "H3", "cold": "C2", "stage": 1, "area": 609.7, "id": "E1"},
           {"hot": "H3", "cold": "C1", "stage": 2, "area": 579.2, "id": "E2"},
           {"hot": "H1", "cold": "C1", "stage": 1, "area": 1008.5, "id": "E3"},
           {"hot": "H2", "cold": "C2", "stage": 2, "area": 117.96, "id": "E4"},
       ],
       "heaters": [{"stream": "C2", "area": 246.75, "id": "E7"}],
       "coolers": [
           {"stream": "H1", "area": 787.5, "id": "E5"},
           {"stream": "H2", "area": 104.6, "id": "E6"},
       ],
   }

   result = problem.design.retrofit(
       existing,
       max_modifications=3,
       area_addition_cost=8_650.0,
       split_cost=10_000.0,
   )
   for step, design in enumerate(result.frontier):
       print(
           step,
           design.modification_count,
           round(design.annual_savings),
           round(design.capital_cost),
           design.payback_years,
       )
   best = result.selected

The method follows network evolution, one structural change at a time,
with the network pinch approach of Smith's group deciding which changes to
solve:

1. The existing network is rated: every exchanger is held to its installed
   area and the duties minimise utility cost. This is the base case; its
   utility cost is the reference for savings. An existing network that
   records no design rule (one written by hand, as here) is retrofitted by
   area alone: every unit, in the base case and in each design, new units
   included, is held only to the 0.1 K guard unless
   ``min_approach_temperature`` is given. A heat pump step is the
   exception: its target and the machine's matches keep each stream's
   contribution plus ``HPR_DT_CONT``, as on a designed network, since the
   target does not price exchanger area and at the guard a longer search
   stood an evaporator 0.11 K under the air. A designed network keeps the
   approach it records.
   A plant that cannot run within a utility's ``maximum_heat_flow`` is shown
   as it runs, with a warning that names the utility, its limit and the heat
   it carries; each step then keeps to the limit or draws no more than the
   plant does.

2. Each step proposes, from every design kept so far, structural changes:
   new matches, joining a stage (which may split a stream) or in a new stage
   between two existing ones, and, with ``relocation_cost`` set, an existing
   recovery exchanger moved with its installed area to a match that shares
   one of its streams (its own pair at another position is a repiping). New
   matches are screened by the utility they could cut at first order: the
   heat they could recover where they would sit, but no more than their hot
   stream's cooling or their cold stream's heating, ties going to the larger
   heat potential. No step puts a unit on a pair ``HENS_FORBIDDEN_MATCHES``
   names: not a new match or a relocation, a new or switched heater or
   cooler, nor a heat pump's own match. A unit already installed on such a
   pair stays, and one warning names it; ``optimise_duties`` gives the same
   warning. A heat recovery loop may still carry heat between the two
   streams, since they do not share an exchanger.
3. The ``ceiling_candidates`` (default 12) screened changes are ranked by the
   utility cost their structure reaches with unlimited area (its network
   pinch), and the ``new_match_candidates`` (default 4) best are solved on
   the fixed-structure model with every existing exchanger free to grow: new
   exchangers are sized, added area is priced, and the objective is utility
   cost plus the annualised cost of the added area. An exchanger keeps added
   area of at least 1 % of its installed area (and 1 m2), each an area
   addition, and the structure is solved again with only those. Candidates
   are ranked by net annual benefit, savings less the annualised capital,
   and the best ``beam_width`` go on to the next step. That solve does not
   see an addition's fixed cost (``area_addition_cost``), so the best
   design of each step is solved again without each of its area additions
   in turn, and an addition whose removal raises the net annual benefit is
   dropped. Every solved design
   is checked as optimised duties are (approach temperatures, heat balances
   and areas, with installed areas widened by ``area_tolerance``) and
   dropped if it fails.

``result.frontier`` holds the best design found for each number of
structural changes, from the existing network (0) up to
``max_modifications``, so the trade-off between the size of the retrofit and
its benefit is visible; each design also lists the area additions it needs.
A design no better than one with fewer changes is marked ``dominated``.
``result.evaluated_designs`` counts the candidates tried and
``result.failed_solves`` those dropped at each step because their solve did
not converge or their solved network failed its checks. The search warns
when more than a quarter failed, as the frontier may then miss better
designs; a wider ``area_tolerance`` or other solver options may recover
them.
``result.selected`` is the design with the best net annual benefit; with a
heat pump and ``HPR_OBJECTIVE`` ``"operating_cost"``, the one that costs least
to run.

``strategy="stepwise"`` instead makes one modification per step, an area
addition on an exchanger whose duty its area limits being one, and solves
every screened change without a ceiling ranking. With Ipopt, whose duals
give each exchanger's area value (what one more m2 would save), it tries
added area only where that value is above zero, most valuable first; on the
validation cases this skips one to three solves and leaves the frontier
unchanged, as almost every exchanger at its area limit is worth enlarging.
It was the first version of the method and finds less on both validation
cases below.

Each design lists its ``modifications`` (``"new_match"``,
``"area_addition"``, ``"relocation"``, ``"enhancement"`` or ``"heat_pump"``,
the exchanger, the added area, fixed and area cost, any new splits, and for
a heat pump its ``heat_pump_cop``, ``heat_pump_capacity`` and
``heat_pump_refrigerant``), the rated network, hot and cold utility (kW), utility cost,
annual savings, capital cost ($), annualised capital and net annual benefit
($/y), and the simple payback in years.

Costs
   Added area, on an existing or a new exchanger, costs
   ``COSTING_HX_AREA_COEFF * area ** COSTING_HX_AREA_EXP``; existing area is
   sunk. A new exchanger adds ``new_unit_cost`` (default
   ``COSTING_HX_UNIT_COST``) and ``split_cost`` per stream it splits; more
   area on an existing exchanger adds ``area_addition_cost``. Capital is
   annualised with the capital recovery factor of ``COSTING_DISCOUNT_RATE``
   and ``COSTING_SERVICE_LIFE``.
   ``max_added_area_fraction`` (default ``None``, no cap) limits the area
   added to an existing exchanger to that fraction of its installed area,
   for example 0.2 where a shell can take at most 20 % more tubes.
Area tolerance
   Plant areas are rounded, so an existing network may fall just short of
   its own duties at its exact areas. (A unit with no design point is capped
   on the cube-root mean of its end approaches, close to the exact LMTD;
   Chen's approximation, used where a design point calibrates the cap, was
   up to 6 % under it on the guide's network.) ``area_tolerance`` widens
   every installed area by that fraction: 0.02 by default for a network
   written by hand, whose areas come rounded from elsewhere, and 0 for a
   network a design returned, whose areas are exact, so it is rated at its
   design point. The networks a retrofit returns record the tolerance
   (``summary_metrics["area_tolerance"]``), and a later rating or retrofit
   of them, or of their JSON, takes it unless one is given. It then widens
   every exchanger's whole area, added area and new matches included, so
   such a rating can come out slightly better than the design (0.6 % of the
   savings on this guide's first step). An existing unit's capital stays
   at its installed area;
   on a segmented stream its reported area can exceed that by up to the
   tolerance, the area its slices need. An existing network that still
   cannot meet its targets raises ``ValueError``.
Search size
   ``beam_width`` (default 3) designs are kept per step. From each, a step
   solves the ``ceiling_candidates`` ceilings and up to two NLPs for each of
   the ``new_match_candidates`` best, about
   ``beam_width * (ceiling_candidates + 2 * new_match_candidates)`` small
   NLPs (stepwise: ``beam_width * (existing exchangers +
   new_match_candidates)``). ``min_approach_temperature`` applies to every
   exchanger. With none given, each exchanger of a designed network keeps
   the sum of its two streams' temperature contributions, at the dt_cont
   multiplier the network records it was designed at (times its approach
   share for a thermal derivative or evolution network); a network that
   records no design rule, such as one written by hand, is held to the
   0.1 K guard alone, so its areas decide. The network a design
   returns, or its JSON, is therefore taken as it is: a pinch design at
   0.75 keeps 0.75 of each pair's contributions, and an evolved network a
   quarter of them by default, on its own exchangers and on new matches
   alike. Each network the retrofit returns records what it was solved at
   in its ``summary_metrics``: ``approach_temperature`` when
   ``min_approach_temperature`` was given, else the multiplier its
   contributions were scaled by (``dt_cont_multiplier``, with a
   ``min_exchanger_approach_share`` of 1). A rating, an overdesign or a
   second retrofit of that network, or of its JSON, holds the same.
Utility switching
   ``utility_switch_cost`` (default ``None``: no switches) is the fixed
   cost of serving an existing heater or cooler by another utility of its
   kind, for example a heater moved from high-pressure to cheaper
   low-pressure steam. The unit keeps its installed area; any area it
   then needs is an area addition of its own. Each unit is switched at
   most once, and switches get their own ``new_match_candidates`` full
   solves in the ranking. On a case whose heater on 250 degC steam at
   $40/MWh can use 150 degC steam at $20/MWh, a $5,000 switch saves
   $39,237/y where no other change pays.
Relocation
   ``relocation_cost`` (default ``None``: no relocations) is the fixed cost
   of moving an existing recovery exchanger, plus ``split_cost`` per stream
   the move splits; the moved exchanger keeps its installed area at no area
   cost. The default search ranks up to ``ceiling_relocations`` (default
   400) moves per design by their ceiling, where relocations and new
   matches each get ``new_match_candidates`` full solves. A simple score, the heat the new position could recover less the
   duty the exchanger gives up, barely tracks the ceiling: on Akpomiemie and
   Smith's case the paper's resequencing of exchanger 7 has the best ceiling
   of 395 moves but scores 127th. Ranking them all, the search finds that
   move and builds on it ($740,000/y net at two changes, against $712,000/y
   when only the 100 best-scored moves were ranked), at a cost: about 2,700
   solves instead of 889. ``HENS_MAX_PARALLEL`` (in ``options``) runs each
   step's solves, ceilings and sizing, on that many threads with the same
   result: with 8 the search took 37 s instead of 89 s serially. A large
   network offers far more moves: the 72-exchanger pulp mill offers 14,617
   from its existing network, so the cap, applied in score order, bounds
   the ranking; there three structural changes with relocation take 2,585
   solves and 164 s on 8 threads. The
   stepwise search tries the
   ``relocation_candidates`` (default 8) best-scored moves, and only those
   that gain more than they give up. On the Ciric and Floudas case
   relocation leaves the frontier unchanged, since most moves strand a
   stream whose utility exchanger is already at its area.
New utility exchangers
   A new heater or cooler never lowers utility cost by itself, but it can
   free the recovery units a move needs: a cooler on a hot stream that has
   none lets that stream's recovery exchangers give up duty. With
   ``new_utility_units=True`` each new match and relocation is also tried
   together with each new end heater (on a cold stream without one) or
   cooler (on a hot stream without one). The pair is one modification: one
   more ``new_unit_cost`` plus the utility exchanger's area, reported as
   ``utility_exchanger_id`` and ``utility_area``. A pair whose utility
   exchanger carries no duty is dropped. On the Ciric and Floudas case a
   cooler on H3 lets a new H1-C2 match in a new third stage save about
   $836k/y instead of $222k/y alone.
Heat transfer enhancement
   ``enhancement_factors`` maps an existing exchanger's id to the factor
   its heat transfer coefficient can be raised by, tube inserts for
   example, as limited by its geometry. An enhanced exchanger works as one
   with its area times the factor, area added to it in the same design
   included: the inserts are taken to run through the added shell too.
   Each costs ``enhancement_cost`` plus ``enhancement_area_cost`` per m2 of
   its installed area only, and adds no area. Price the inserts for the
   added area in ``enhancement_area_cost`` if they matter. Each enhanced
   exchanger of a returned network records its factor
   (``enhancement_factor`` on the exchanger, in its JSON too), so a rating
   or a second retrofit of the network rates it with its inserts. A factor
   below 1 describes a fouled exchanger: at 0.7, 30 m2 works as 21 m2 of
   clean area, and so does the area a retrofit adds to it.
   The stepwise search tries enhancing each exchanger at its area limit as
   a step; the default search, after sizing a structure, sizes it again
   with the exchangers it would enlarge enhanced where they have a factor,
   and keeps the better design. Inserts raise pressure drop:
   ``enhancement_pressure_drops`` gives each exchanger's insert as the
   stream it is on and the pressure drop it adds (kPa), and
   ``pressure_drop_allowances`` the extra pressure drop each stream can take;
   no design's inserts exceed a stream's allowance. Hydraulics are not
   modelled beyond these sums: take the figures from a rating of each
   exchanger.
Repiping
   ``repiping_cost`` ($ per stream, default 0) prices the piping a step
   changes, which the unit costs leave out (Nguyen et al., 2010; Bütün et
   al., 2018 price it the same way): both streams of a new match, the
   streams a relocated exchanger leaves and joins (a stream it stays on in
   the same stage keeps its piping), and the stream of a new heater or
   cooler. Each modification lists them in ``repiped_streams``. A relocated
   exchanger keeps its id, so it can also take added area, which makes a
   move to a match that needs a bigger unit a resized reassignment.
Heat pumps
   ``heat_pump_cycle`` (``"carnot"`` or ``"vapour_compression"``) adds the
   machine the as-piped target of ``design.retrofit_heat_pumps``
   describes, which places several condensers along the heaters'
   temperatures and several evaporators along the coolers'. Its
   condensers and evaporators join the case as streams of fixed duty and
   a second search starts from the existing network with the matches that
   serve them. The step is one ``heat_pump`` modification (the compressor
   at ``heat_pump_cost`` per kW of condenser capacity, 0 unless set, which
   a ``UserWarning`` points out for Carnot; a vapour compression machine at
   the HPR service's installed capital without its process and air
   exchangers) and one new match per exchanger; a vapour compression
   condenser is one stream with its desuperheating, condensing and
   subcooling segments, and the cascade has two condenser levels and one
   evaporator level unless the problem's options or the retrofit's
   ``options`` set ``HPR_N_COND`` or ``HPR_N_EVAP`` (on a low-temperature
   case two and one find a 372 kW machine netting $89,500/y, and the zone's
   default three and two one of 390 kW netting $91,500/y); the electricity
   is in the design's utility cost and the network records the machine in
   ``heat_pumps``, with the streams it added (``NetworkHeatPump.streams``),
   so the network or its JSON can be given back to ``design.retrofit`` or
   ``design.optimise_duties`` on the same problem. The machine is tried at each of ``heat_pump_sizes``,
   shares of the heaters' load (``HPR_LOAD_FRACTION`` of the target; by
   default 1.0, 0.75 and 0.5), one search per size, and the machine
   records its share in ``load_fraction``. Each step of the result holds
   the best design of the plain search and every size's, so the result is
   never worse than the search without a heat pump.

   ``HPR_OBJECTIVE`` says what best is. Under ``"auto"`` and
   ``"total_annualised_cost"`` it is the net annual benefit. Under
   ``"operating_cost"`` it is the utility cost a year, the heat pump's
   electricity in it, and ``result.selected`` is the design that costs least
   to run, whatever its capital. Under ``"payback"`` and ``"least_work"`` a
   step keeps the design best on that, and ``result.selected`` is still the
   one of them with the best net annual benefit, which can be one that pays
   back later or has no heat pump. ``dominated`` goes by net annual benefit
   under every objective, so under ``"operating_cost"`` the selected design can
   be marked: do not drop marked rows there. Under these three a step
   lists the plain search's design too, after the one it keeps, where that is
   another, and ``steps`` in ``result.frame()`` says which step each is of.

   The search once also offered a linked heat pump: one evaporator at the
   end of a hot stream linked by its COP to one condenser at the end of a
   cold stream, as Bütün et al. (2018) retrofit heat pumping with the
   network. It lifted through the whole range the cooler and the heater
   cover and was retired on 2026-11-24 in favour of the streams. On a
   process cooled from 54 degC and heated from 80 degC, with steam at
   $40/MWh and electricity at $100/MWh, a heat pump pays above a COP of
   2.5: the linked heat pump lifted from 20 to 130 degC at a COP of 2.33
   and was never selected, while the as-piped machine reaches 2.95
   with two condensers and one evaporator and takes 213 kW of the 240 kW
   of steam. On Ciric and Floudas, with electricity at $30/MWh
   and the compressor at $300/kW, the linked heat pump (H2 to C2, COP
   1.89) netted $1.23M/y, while the as-piped machine at the full load
   (17.5 MW, COP 2.13) takes all of the steam and nets $2.80M/y, ahead of
   its own smaller sizes (0.75 of the load: $2.20M/y; 0.5: $1.56M/y, still
   ahead of the search without a heat pump at $1.29M/y).

   Within one search a machine's size is fixed, so it is not traded
   against exchanger area; the sizes are tried instead. The target stands
   its levels close to the streams (``HPR_DT_CONT`` beyond their own
   contributions), so on the first case above the exchangers at the
   default area price cost about as much as the machine saves. The whole
   retrofit takes about 25 s on Ciric and Floudas. ``heat_pump_search``
   bounds each size's target search, by default at
   ``{"maximum_evaluations": 2000}``; ``{}`` asks for the full search,
   which on that case took about 14 times as long (65 s at one
   modification) for a machine netting 1.6 % less: the target does not
   price the exchangers its levels need. A level
   the target leaves without duty is not added.
   On a problem with several periods the target is one machine designed
   for the coolers and heaters of every period, each as it runs there,
   each period at its own load and weight. Its streams carry each
   period's duty, a match with a process stream is placed only where its
   approach holds in every period its level runs, the compressor is sized on the largest
   condenser duty of any period and the electricity is each period's work
   at its weight. On the case above over two equal periods, its heater
   needing 720 kW in the peak, with electricity at $50/MWh and the
   compressor at $100/kW, the condensers deliver 240 kW in the base and
   about 315 kW in the peak, the steam is all but gone in both, and the
   design nets about $32,000/y. A vapour compression machine's condensers keep their
   segments in every period: on the second case above, its heater needing
   1200 kW in the base and 1500 kW in the peak, the machine asked for the
   full load delivers 1013 and 1267 kW at a COP of 4.13 and nets $384,100/y
   (about 145 s for three sizes). Air the machine draws on is a stream in every
   period at that period's duty, matched to an evaporator where the
   ambient approach holds in a period both run; in a period the level sits
   too warm for the air the model idles the match. On a process heated
   with 800 kW in one period and 1000 kW in the other against 200 kW of
   waste heat, with steam at $60/MWh and electricity at $30/MWh, the
   machine takes about 330 and 440 kW from air and the steam is gone in
   both periods. Its first evaporator level runs at 25 degC on the waste
   heat alone in the low period and at 4 degC on the waste heat and the
   air in the high one, 11 K under the 15 degC air.
   The step is left out, with a ``UserWarning`` giving the reason, on a
   problem with process components or a site of several process zones
   (the machine's streams cannot be added to the case), and when the
   network cannot serve the machine's duties.
   With ``min_approach_temperature`` not given, each of the heat pump's
   matches stands off by its process stream's own ``dt_cont`` plus
   ``HPR_DT_CONT`` (air by ``HPR_DT_ENV_CONT`` plus ``HPR_DT_CONT``), each
   times the zone's multiplier and the one the network records.
Sites and heat recovery loops
   To retrofit one process of a site, pass its zone and that process's
   own network: ``design.retrofit(existing, zone="Food Plant[S]")``
   retrofits on the zone's own case, as ``heat_exchanger_network(zone=
   ...)`` designs it, and
   ``design.retrofit_heat_pumps(existing, zone="Food Plant[S]")`` compares
   that network with the zone's own targets. A designed site network is
   refused.
   When the existing network's streams span several process zones (a
   site's network given as a mapping), new matches and relocations join
   only streams of one process, and a ``UserWarning`` says the site utility
   balance is not modelled: utilities are priced unit by unit. Processes are
   linked only through a heat recovery loop, which ``HENS_RETROFIT_LOOPS``
   (default on) lets a step add: an intermediate fluid, hot water for
   example, at one temperature between a hot stream in one process and a
   cold stream in another. A loop cooler at the end of the hot stream heats
   it and a loop heater at the end of the cold stream takes the same heat
   back, in every period and with no loss. The hot stream leaves the loop
   cooler ``min_approach_temperature`` above the loop and the cold stream
   leaves the loop heater as far below (the loop circulates over 1 K).
   Where the two targets are at least twice the approach and 1 K apart, the
   loop runs midway between them and can carry all of the hot stream's end
   cooling to the cold stream. Where they are closer, or the cold stream is
   heated above the hot stream's target, the loop serves part of each: the
   hot stream above the loop and the cold stream below it, with their own
   cooler and heater finishing them. It then runs at the temperature where
   the heat it can collect and the heat it can deliver, read from the
   streams' supply temperatures and flowrates, are largest together: a
   stream cooled from 200 to 40 degC and one heated from 30 to 150 degC,
   each at 1 kW/K with a 10 K approach, get a loop at 115 degC that carries
   75 kW. Pairs are screened by
   the utility the loop could relieve: the hot stream's cooling, capped by
   the cold stream's heating. The two exchangers are priced like new
   exchangers, plus ``heat_recovery_loop_cost`` ($ per loop, for its pump
   and piping run; default 0) and repiping for both streams; the loop's
   heat is not counted as utility. Each loop is one modification of kind
   ``"heat_recovery_loop"`` with its ``loop_temperature`` (degC) and
   ``loop_duty`` (kW).

Heat pump targets
   ``design.retrofit_heat_pumps(existing, cycle=..., topology=...,
   options=...)`` asks the HPR service how much a heat pump could save
   before any search. ``existing`` is a network or the structure mapping
   ``design.retrofit`` takes; one that has not been solved is rated first
   as ``design.retrofit`` rates its base case, so both start from the same
   utilities: a hand-written network by its areas (the 0.1 K guard and a
   2 % area tolerance), a designed one by the rule it records. The heat
   pump's own levels stand off by each stream's contribution plus
   ``HPR_DT_CONT``, at the multiplier the network records. For one process of
   a site, pass ``zone=`` as for ``design.retrofit``: without it, a network
   that leaves process streams without an exchanger is refused. The *ideal*
   target serves the process's heating target from its cooling target, as a
   new design could; over several processes, it is the sum of what each
   still needs after its own heat recovery. The *as-piped*
   target serves only the existing heaters from only the existing coolers,
   at their solved temperatures and duties, so it needs no process-side
   repiping: each evaporator goes in series with a cooler, each condenser
   with a heater. Each target reports its levels, work and COP, and its hot
   utility, cold utility and operating cost before and after (utility
   prices and ``COSTING_HPR_ELE_PRICE``; no heat pump capital). Each side
   is priced at the utility the heat pump relieves: sized first at the
   duty-weighted blend of the heaters' (or coolers') prices, the as-piped
   heat pump is sized again at the price of the heaters (coolers) its
   levels reach, dearest first, until the two agree within 1 % (three
   passes at most). The HPR search sizes each heat pump at those prices, in place of
   ``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE`` and
   ``COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE``, so a target serves only
   the part of its load that is cheaper from the heat pump than from the
   hot utility. Their gap
   splits into ``network_gap``, what the existing network costs beyond the
   targets before any heat pump, and ``heat_pump_gap``, how much less the
   as-piped heat pump saves than the ideal one. The ideal target keeps
   every stream's contribution, so the network gap is negative for a
   network whose exchangers run closer than that. On the Ciric and Floudas
   case with Carnot cycles at the case's prices (heat at 0.41 of the
   electricity price), the network gap is $2.84M/y. The as-piped heat pump
   delivers 7.9 MW of the heaters' 17.5 MW at a COP of 2.99, condensing at
   up to 222 degC, and saves $0.86M/y; the ideal one delivers 7.4 MW of
   10.6 MW at a COP of 3.56 and saves $1.16M/y. Most
   of the heat pump's value is reachable on the existing pipework, and the
   network's own recovery is worth more. Each target runs the HPR search,
   about 75 s for the two on this case.

   A network of several periods gets one machine per target, shared by
   every period as the retrofit's heat pump step installs it. ``periods``
   holds each period's operation at that period's prices. The ``ideal`` and
   ``as_piped`` targets are the year: each period's cost and emissions at
   its weight, with the shared design's objective over the year.

Not covered: moving or repiping an existing heater or cooler, and new
utility exchangers placed between stages. Next to a paired new utility
exchanger, moving an existing one would mainly save the new unit's cost,
while its steam or cooling-water service usually makes it costlier to move
than a recovery exchanger. Area reduction is not a move: an exchanger may
always run below its area, and existing area is sunk.

The search is a greedy beam, so more candidates or ``new_utility_units`` do
not always end better. With the stepwise search on the Ciric and Floudas
case (report costs, four modifications), four new-match candidates reach
about $1.83M/y, eight end at $1.19M/y after a better first step, and all 24
with new utility exchangers reach $1.98M/y (495 solves). Compare a few
settings on a real case.

Each step's sizing is a non-convex solve, and a concave area law
(``COSTING_HX_AREA_EXP`` below 1) makes it more so: it can stop at a local
optimum well short of a design in its own candidate set. On the same case
at an exponent of 0.6, the default search's first step nets
$1,373,103/y, ahead of the first step it takes under the linear law, priced
at 0.6 ($1,295,721/y), but the linear law's later steps end ahead
($1,959,731/y against $1,894,017/y). Where one step matters, run the search under both laws and
price the other's designs.

Validation
~~~~~~~~~~

Three published cases check the method; the tests run all three.

Ciric and Floudas (1989), as Example 1 of Hallberg and Scribner (2009)
   The existing network rates at 17,501 kW of hot utility against the
   published 17,759 kW. Under the report's rules (10 K approach, at most 20 %
   more area on an existing exchanger, $17,300 per added shell, at most two
   new exchangers) the best design with two new exchangers adds H1-C2 and
   H2-C2 matches and 20 % more area on E1 and E3: $1.88M capital and 5,530 m2
   of network area, against the report's MILP at $1.73M and 5,088 m2 with
   different matches. The report's savings figures cannot be compared: its
   NPV, annualised savings and return on investment do not reconcile.
Hallberg and Scribner (2009), Example 2, crude unit
   Thirteen process streams, eight of them with several segments, and 18
   existing exchangers. Its existing network rates at 68,681 kW of hot and
   74,850 kW of cold utility against the published 67,964 and 75,051 kW,
   once every installed area is widened by 5 % (``area_tolerance=0.05``):
   some published areas, E6's most, are a little short of their published
   duties. The report gives no retrofitted utility for this example, so
   only the existing network is checked.
Akpomiemie and Smith (2018), simplified crude preheat train
   Stream data, the existing network and its duties are from the paper
   (Tables 3 and 4, Figs. 10 and 19). Every stream has h = 0.5 kW/m2K and
   installed areas are back-calculated from the published duties, so U*A
   matches the paper. With unlimited area at a 10 K approach the existing
   structure saves 13.9 % of hot utility and the paper's retrofitted
   structure reaches 10,960 kW (24.2 %, every cooler at zero), both as
   published. The search with its defaults reaches 11,023 kW, 0.6 % above
   it, in three structural changes (three new matches, with added area on
   four exchangers) in 156 solves, at $539k of capital (on Linux it takes
   another path and ends at 11,194 kW, 2.1 % above): the installed units
   have no design point, so their duties are capped on the cube-root mean
   of their end approaches, a little under the exact log mean that reached
   10,960 kW. The paper does it with
   two (moving one exchanger and adding one) and more area on several. The
   paper's $4,000 fixed cost per unit makes new exchangers cheap. The
   stepwise search, counting each enlarged exchanger as a step, reaches
   the published 10,960 kW after seven steps with every new-match position
   (552 solves),
   and saves 21.1 % after six with four candidates.

   Enhancement (Section 5.1, Tables 5, 6 and 8): with the paper's factors
   for E5 (U from 0.325 to 0.448) and E1 (0.517 to 0.669), inserts at $500
   plus $10/m2 and no other changes allowed, the stepwise search enhances E5
   and then E1, as the paper does, and reaches 13,536 kW against its
   13,661.52 kW (5.7 % saved from the rated base against 5.5 %). Given E2's
   factor too and the paper's pressure drops (E5's insert adds 21.94 kPa to
   C1, E1's 1.96 and E2's 31.91, with C1 at 668.51 of its 700 kPa), the
   search never enhances E2, as the paper concludes; without the allowance
   it adds E2 as a third step. Combining enhancement with structural
   changes (Section 5.3), with relocation at $10,000 and factors for every
   exchanger the paper enhances: the first change becomes the paper's
   relocation of E7 with five exchangers enhanced ($765k/y net against
   $628k/y for a new H2-C1 match without enhancement), and at two changes
   (relocating E7 and E4, against E2 and E7 without enhancement)
   enhancement cuts capital from $482k to $332k and added area from 1,406
   to 848 m2, raising the net benefit from $743k/y to $938k/y. The paper
   reports about 65 % more retrofit profit from the combination, under its
   own sizing and pressure drop limits.

The default (structure-first) and stepwise searches compared (report costs; Smith's
Table 5 costs at a 10 K approach):

.. list-table::
   :header-rows: 1

   * - Case
     - Stepwise, 4 steps
     - Structure, 3 structural changes
   * - Ciric and Floudas, report costs
     - $1.83M/y net, 62 solves
     - $1.98M/y net, 144 solves
   * - Ciric and Floudas, report rules
     - $0.82M/y net, 65 solves
     - $1.29M/y net, 140 solves
   * - Akpomiemie and Smith
     - 11,985 kW hot utility, 84 solves
     - 11,023 kW (0.6 % above the published target; 11,194 kW on Linux), 156 solves

Next steps
----------

- :doc:`heat-pumps-in-network-design` covers the heat pump step's machine and its streams.
- :doc:`network-duty-optimisation` rates a network without changing it.
