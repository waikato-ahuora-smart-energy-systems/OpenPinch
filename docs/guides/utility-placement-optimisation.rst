Utility Placement Optimisation
==============================

Purpose
-------

Utility placement optimisation selects the temperatures of multiple hot and
cold candidate utility levels while preserving the process heat targets. For
each candidate, the ordinary hierarchy-aware target workflow determines the
period-specific duties. The service minimizes physical entropy generation
calculated from the resulting balanced hot and cold composite curves and
reports the result in ``kW/K``.

The workflow is available through the Python API only; no CLI surface is
provided. Monetary utility-placement optimisation is deferred for now.
General cogeneration analyses elsewhere in OpenPinch are unchanged.

Prerequisites
-------------

Load a valid :class:`OpenPinch.PinchProblem` directly or select one from a
:class:`OpenPinch.PinchWorkspace`. When counts are supplied, ``isothermal``
must be at least 2 and creates that many levels on each utility side;
``sensible`` optionally adds sensible levels on each side.

Count-generated levels are temperature-coupled by kind and ordinal. For
example, ``hot_iso_1`` and ``cold_iso_1`` occupy the same interval with
opposite direction: the cold supply equals the hot target, and the cold target
equals the hot supply. The same rule applies to generated sensible pairs.
Their temperatures are shared, but ordinary targeting determines each side's
duty independently.
Generated isothermal and sensible pairs may interleave, and their physical
sequence is determined from optimized supply temperatures. Existing Hot and
Cold utilities inferred when counts are omitted retain independent temperature
coordinates.

The selected hierarchy node determines the target profile. With no ``zone``,
the optimizer uses the problem's master zone. A Process Zone or Unit Operation
uses its direct GCC, a Site uses its Total Site Profile, and a Community or
Region uses its indirect target, in which each site first uses its own steam
and the sites trade what is left. Supply a unique zone name, full
zone address, or owned ``Zone`` object to select another node. There is no
public target-type string to coordinate separately.

If both counts are omitted, OpenPinch infers templates from the existing utilities.
A missing target temperature, or one within 1 K of the supply, is isothermal
(steam is often given a 0.1 or 1 K span); a larger span, segmented utility, or
multi-point profile is sensible. ``Both`` utilities form paired hot and cold
templates. The templates keep the existing utilities' temperature order (hot
from the hottest, cold from the coldest), so each placed level keeps the name
of the utility at its rank; levels added to even up the sides come
last. Their supply temperatures are bounded by the process profile: at a Site,
Community or Region the residual profile shows only where the existing
utilities sat, so it would hold each level next to one of them. Supplying ``isothermal`` replaces the
existing templates with generated levels; ``sensible`` is optional with it, and
supplying ``sensible`` without ``isothermal`` is rejected. ``HU`` and ``CU`` are reserved
balancing fallbacks and are never inferred as placement options.

Utility placement uses ``cmaes`` as its default black-box optimizer. Select a
different supported backend per call with ``options={"method": ...}``; the
exact alternatives are ``dual_annealing``, ``bo``, and ``rbf_surrogate``.
Backend selection is independent of the HPR ``HPR_BB_MINIMISER`` setting.

Runnable Workflow
-----------------

Run Process-level placement against the ``Almond`` direct GCC with four
isothermal and zero sensible levels on each side. The small search budget in
``search_options`` keeps each call to about a second, as in notebook 19; the
defaults (500 iterations, 5000 evaluations) take about a minute per call
(``utility_placement(isothermal=2)`` on ``basic_pinch.json`` took 12 s on an
Apple M3 Max, macOS, Python 3.14, on 2026-12-08 and again on 2026-12-13).
On a Region, Community or outer Site that holds sites the default is 1000
evaluations, since each trial runs the target of every site: two sites of two
processes took 45 s there on 2026-12-29, and 1000 evaluations ended within
0.6 % of 5000 with two and with four levels. More zones take longer. Give
``evaluation_limit`` to search longer.
With one run and one candidate this example has a single task, so it always
runs serially. When a larger budget gives several tasks, worker processes are
used. Under the ``spawn`` and ``forkserver`` start methods (the defaults on
Windows and macOS), they are used only when the script's entry code is under
``if __name__ == "__main__":``; without the guard the search runs serially
with a warning.

.. code-block:: python

   from OpenPinch import PinchWorkspace

   workspace = PinchWorkspace(
       source="chocolate_factory.json", project_name="Site"
   )
   problem = workspace.use_case("baseline")
   search_options = {
       "iteration_limit": 5,
       "evaluation_limit": 10,
       "candidate_limit": 1,
       "run_count": 1,
   }

   process_case = problem.target.utility_placement(
       isothermal=4,
       sensible=0,
       zone="Almond",
       period_ids=("0",),
       options=search_options,
   )
   process_evidence = process_case.utility_placement_result

Notebook 19 uses this uncapped form. The optional ``maximum_duties`` API remains
available outside that tutorial and is keyed by the final globally unique
utility name. Omitted names are unbounded and zero disables only that named
level. A scalar applies to every selected period. Explicit units and period
identities are also accepted:

.. code-block:: python

   maximum_duties = {
       "hot_iso_1": {"value": 0.02, "unit": "MW"},
       "cold_iso_1": {
           "values": [10.0, 15.0],
           "period_ids": ["summer", "winter"],
           "unit": "kW",
       },
   }

A level placed for one of the case's own utilities (level counts left out)
keeps that utility's ``maximum_heat_flow`` unless ``maximum_duties`` names it.
Generated levels replace the case's utilities and carry no limit of theirs,
which a warning says.

Each hot and cold level has its own independent bound, including matching
generated pairs. Explicit identities are resolved against the problem's
canonical period order. If only a subset is selected, the returned case leaves
that utility unbounded in unselected periods. When named capacity cannot cover
the target, residual-only
``HU`` or ``CU`` supplies the shortfall and is retained in the returned case.
Its supply temperature is 50 K above the context-wide maximum process
temperature for ``HU`` or 50 K below the context-wide minimum for ``CU``. Where
large contributions, times the zone's ``dt_cont`` multiplier, take the levels
far beyond the process, it stands at least 25 K beyond the farthest place where
one is needed. This keeps fallback last in ordinary utility targeting. Heat
beyond the limit of a level goes to the next colder one (hotter for heating) and
at last to the fallback, by temperature: the rule that a chiller does not take
over from a limited cooler is for utilities that serve by price.

The optimizer changes temperatures and sensible spans only. For every
candidate and period, a direct-scope placement installs those utilities in a
detached case and runs the ordinary direct target method, and a zone that holds
sites runs its own indirect target. A Total Site of processes instead replays
cached child-zone profiles without touching the problem. After the
optimization, the real direct, Total Site, or indirect target method runs on
the returned case and must reproduce the optimizer duties, or placement raises.
That exact target determines named duties, how far the steam raised on a site
is used there, target totals, and fallback duty. A requested
candidate level may therefore have zero duty; there is no implicit minimum-duty
constraint. Retargeting replaces prior utility duties, including writing exact
zero for capped, unused, and zero-load levels.

On a site each set of levels is tried by the balance of the Total Site target.
Steam raised on a level serves every use it is hot enough for, on that level and
let down to colder ones, and a duty limit holds once for the whole site. With
levels at 185 and 110 degC, a process that raises 1,000 kW on the upper one,
400 kW used there and 1,500 kW needed on the lower one, the site buys 900 kW.

On a Region, Community or outer Site that holds sites, each set of levels is
tried on every site and on the zone above them, as the indirect target settles
them. The processes of a site meet through the levels only: with levels at 240
and 40 degC, heat leaving one process at 230 degC does not reach another that
needs 100. The levels may sit anywhere a process of any
site needs or gives heat, also where that site serves itself.

Every placed level carries the temperature contribution ``THERMAL_DT_CONT``
(5 K), times the ``dt_cont`` multiplier of the zone it serves, as other
utilities do; the contributions of the case's own utilities are not used. A
reboiler at 138 to 138.5 degC with a contribution of 5 K is met by a level from
148.5 degC up. The levels are reported, and stand in the returned case, at the
temperatures the search tried, so that case targeted again gives the same
duties and entropy generation. Set ``THERMAL_DT_CONT`` before placing the
levels to give them another approach.

The return value is an already solved detached :class:`OpenPinch.PinchProblem`.
The baseline remains unchanged. Inspect the cached result immediately:

.. code-block:: python

   process_summary = process_case.summary_frame()
   process_gcc = process_case.plot.grand_composite_curve(zone_name="Almond")
   periods = process_case.period_results

Final allocation runs once for each requested period and only at the selected
scope. It checks duties against the winning candidate and retains placement
evidence. Summary, plot and report access do not trigger another analysis.

``workspace.add(process_case, name="optimized_process_utilities")`` registers
an input copy, whose thermal results initially remain unsolved. Keep
``process_case`` for immediate observation; explicitly target the registered copy
when starting that separate workspace study.

Run Site-level placement separately. Because the master zone is a Site, no
``zone`` argument is required:

.. code-block:: python

   site_case = problem.target.utility_placement(
       isothermal=4,
       sensible=0,
       period_ids=("0",),
       options=search_options,
   )
   site_summary = site_case.summary_frame()
   site_tsp = site_case.plot.total_site_profiles()

The standard GCC and Total Site Profile figures include the utilities stored
on their corresponding returned cases. Use ``return_graph_data=True`` on either
plot method for a deterministic graph mapping. Retargeted named and fallback
duties match the optimizer evidence because placement checks the final target
against the optimizer duties.

For a Process target, ordinary utility targeting limits each sensible duty at
the tightest endpoint or interior GCC breakpoint. The cumulative hot and cold
utility profiles therefore remain on the feasible side of the residual Process
GCC over their complete temperature spans; a sensible Utility GCC must not
cross the Process GCC. This same check applies during every detached optimizer
replay and when the returned case is targeted again.

Generated temperature bounds cover the intervals where each residual profile
changes, rather than forcing every hot level above the hottest process
temperature or every cold level below the coldest. Deterministic starting
points distribute utility supplies and sensible spans across that support, so
even a deliberately small tutorial search can compare utilities near different
parts of the background profile. These starts improve coverage but do not turn
the bounded search into a proof of the global optimum.

Internally, all optimizer-facing coordinates are normalized to ``[0, 1]``.
Generated isothermal and sensible levels may interleave; targeting orders them
by their optimized supply temperatures. Temperature decoding retains stable
same-kind identities, and independent verification enforces the minimum gap
between physically adjacent supplies. By default that gap is
``0.01 delta_degC``, the same as the default isothermal temperature difference.
Returned utility temperatures remain ordinary physical values.

Use ``problem.target.all_periods.utility_placement(...)`` to select every
canonical period. A period in which nothing in the zone runs is left out, with a
warning, as it needs no utility. An ordered case batch uses the same arguments:

.. code-block:: python

   outcome = workspace.cases(["baseline"]).target.utility_placement(
       isothermal=2,
       period_ids=("0",),
   )
   successful = outcome.results
   failures = outcome.errors

Expected Output
---------------

Each returned object is a normal case with the best hot and cold candidate
utilities already present. Use ordinary case targeting, ``summary_frame()``,
``metrics()``, ``report()``, and plotting methods. Detailed optimizer evidence
remains available at ``process_case.utility_placement_result`` or
``site_case.utility_placement_result``. It contains
the selected periods, termination evidence, alternatives, diagnostics, entropy
generation, and exergy destruction, but normal use does not require traversing
that specialist structure.

The search runs three times by default (``run_count``), from different seeds,
splitting the evaluation limit between the runs. One run can stop at a local
optimum: on ``basic_pinch`` with three isothermal levels a single run did so
for three seeds in eight, at 0.823 kW/K against 0.737. The termination
``status`` is ``"evaluation_limit_reached"`` when the whole budget was spent,
``"runs_disagree"`` when the runs ended at different objectives (the message
says how far apart), and ``"complete"`` otherwise. Under ``"runs_disagree"``
the best placement may still be a local optimum; raise ``run_count`` or
``evaluation_limit`` and compare.
The termination's ``evaluations`` counts the search's evaluations and the
canonical replay of each candidate it found, which the limit does not cover,
so it can exceed ``evaluation_limit``.

Interpretation
--------------

OpenPinch adds the allocated candidate utilities to the real-temperature
process composites and forms balanced hot and cold composite curves. On every
common heat-load interval ``j``, sensible entropy generation is

.. math::

   \dot S_{gen} = \sum_j \left[
   \dot C_{P,c,j}\ln\!\left(\frac{T_{c,out,j}}{T_{c,in,j}}\right)
   + \dot C_{P,h,j}\ln\!\left(\frac{T_{h,out,j}}{T_{h,in,j}}\right)
   \right].

Temperatures in logarithms are absolute. An isothermal segment uses the signed
``Q/T`` limit. Lower non-negative entropy generation means less thermodynamic
irreversibility; moving a utility temperature closer to its matched process
temperature lowers the objective. Multiplying by ambient absolute temperature
gives exergy destruction.

For multiple selected periods, the objective is the raw weighted sum
``sum(w_p * S_gen,p)``. It is not divided by total weight, and a candidate must
be feasible in every selected period. Generated fallback utilities named
``HU`` and ``CU`` are not placement options. They are residual-only balancing
utilities at least 50 K beyond the process-temperature extremes; positive
fallback duty remains feasible. Each of ``result.best.period_results`` reports
four duties a side: ``residual_hot_duty``, the hot utility the process needs;
``allocated_hot_duty``, what all levels carry with ``HU`` among them;
``fallback_hot_duty``, what the placed levels leave to ``HU``; and
``hot_coverage_residual``, the difference between the first two (the cold side
likewise). A placement without duty limits warns when it leaves more than
0.1 % of a period's heating or cooling to ``HU`` or ``CU``. A level may sit
wherever any selected period reaches; a period it does not suit gives it no
duty. The fallback's separate dimensionless penalty in period ``p`` is

.. math::

   g_p = 1000 \left[\left(\frac{Q_{HU,p}}{Q_{heat,required,p}}\right)^2
       + \left(\frac{Q_{CU,p}}{Q_{cool,required,p}}\right)^2\right].

For ranking, OpenPinch maps the weighted physical entropy monotonically using
an entropy-valued reference derived from the process slices, then combines it
with ``sum(w_p * g_p)``. The optimizer backend, canonical replay, alternatives,
and selected best result all use this same scalar ranking. The reported
physical entropy remains the balanced-composite result in ``kW/K``; the
dimensionless penalty is exposed separately as ``fallback_penalty``.

Placement looks for the least entropy generation, not the least cost. In the
returned case each level costs, in each period, what the cheapest utility you
gave that can serve it costs, with its carbon at ``COSTING_CARBON_PRICE``:
steam is let down for free but never raised to a hotter level (0.1 K is not
counted, as a search stops that near to its best place). With steam at
250 degC for 40 $/MWh and at 150 degC for 20, a level at 187 degC costs 40 and
one at 140 degC 20. Cooling water serves any level warmer than its supply. A
utility with a ``maximum_heat_flow`` sets the price only of the level of its
own name, unless every utility that can serve the level has one; then the
dearest does. Where none can serve it, the level takes the price of the hottest
one (the coldest for cooling) and a warning says so. An emission factor is one
number for all periods, so where the cheapest utility changes with the period
the level has the highest of their factors.

With ``POWER_TURBINE_WORK_ENABLED`` the returned case takes its turbine steam
from its hottest steam level, so that level costs what the steam that enters
the turbine of your case does. That makes the bill dearer where a cheap colder
main lies beside a dear hot one.

A placed level carries ``THERMAL_DT_CONT``, not the contribution of the utility
that sets its price. Where the two differ the bill can be below or above that
of your own case: steam at 150 degC with a contribution of 20 K heats only to
125 degC, for a stream with 5 K, but a level placed at 145 degC at its price
heats to 135.

Temperatures and duties retain explicit units. Default canonical units are
``degC``, ``delta_degC``, ``kW``, and ``kW/K``. Invalid input is rejected before
optimization, including a level count below "at least 2", duplicate names,
infeasible bounds, or exhaustion without a feasible candidate.

Next Steps
----------

Run ``19_utility_placement_optimisation.ipynb`` for the executable
thermodynamic workflow, four isothermal and zero sensible levels per side,
named-case replacement, inspectable optimizer-versus-retarget duty comparison
tables, and standard GCC and Total Site Profile plots. Replace
the sample with reviewed site data and defensible bounds, then increase
``iteration_limit`` and ``evaluation_limit`` as appropriate before using the result for engineering decisions.

Placement after a fixed heat pump or refrigerator
-------------------------------------------------

Use ``problem.target.utility_placement(base_target=heat_pump, isothermal=2)``
to return a solved residual case. The explicit equivalent is to derive
``residual = problem.residual_utility(base_target=heat_pump)`` and call
``residual.target.utility_placement(isothermal=2)``. Both retain the frozen HPR
basis and allocate the winning utilities before returning.

``problem.with_utilities_from(optimized)`` copies those utility definitions to a
fresh receiver-based problem. It does not install the donor heat pump or carry
its residual into the receiver. See :doc:`heat-pump-workflows` for return types,
period rules and the complete sequence. Ordinary placement without a base target
continues to use the original process loads.
