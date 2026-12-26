# Kink Search

## Overview
The search for a CoolProp vapour compression cascade, a VC+MVR cascade or a
refrigerator. The cost of these machines has its kinks where a level meets a
corner of the process profiles and where a duty uses up the source or fills
the sink, and the best designs lie on or near them. The search starts on the
kinks, descends from one to the next, and refines between them. It has no
restarts and no random numbers, so a case always gives the same design.

## Interface
`__init__.py` re-exports nothing; import from the modules.
- `KinkSearch` (`search.py`): the search of one machine, called as `run_hpr_candidate_search` is. It takes the machine's layout, the decoder of its design vector, its streams at a vector and its stages (fluid, evaporating and condensing temperature, subcooling) at a decoded state; `feeds_mvr` marks parallel units that feed MVR stages. Its instances are `CASCADE_KINK_SEARCH` (`../targeting/cascade_vapour_compression.py`) and `VC_MVR_KINK_SEARCH` (`../targeting/vapour_compression_mvr.py`).
- `Design`, `Unit`, `CascadeMachine`, `RefrigeratorMachine`, `MvrMachine` (`designs.py`): a design in degC and kW, and its place in the design vector.
- `DutyLimits`, `HeatFlows` (`duty.py`): the duty at which a design's source runs out, its sink is full, its next evaporator starts, or a cooling load is just served.
- `KinkCosts` (`costs.py`): the cost of a design at its own duty kink, each design vector costed once.
- `DrySuction` (`drying.py`): the internal heat exchange that keeps each stage's discharge dry, set on a design vector.
- `profile_levels`, `machine_limit_levels` (`levels.py`): the levels worth trying, from the profiles and from the fluids' pressure limits.
- `CascadeStarts`, `RefrigeratorStarts`, `MvrStarts`: the starts. `CascadeMoves`, `RefrigeratorMoves`, `MvrMoves`: the designs next to one. `CascadeStructures`, `RefrigeratorStructures`, `MvrStructures`: one unit more or less.
- `Descent` (`descent.py`), `Refinement` (`refinement.py`), `Race` (`race.py`): the descent from kink to kink, the trust region and simplex that end it, and the race that drops the starts that fall behind.
- `EvaporatorTies` (`ties.py`): evaporators held at the level that just suffices for their duty.

## Invariants
- A duty is solved from the profiles, never searched for by itself. It is set one part in a million short of its kink, or past the kink that serves a refrigerator's load, since cooling left unserved is refused. Under a fixed heating load, where heating left unserved is refused too, designs are also costed with every unit taking all it can reach [costs.py:KinkCosts._at_kink, costs.py:KinkCosts.full].
- A refrigerator's load is its target, or what air and cooling water leave where that is less [../common/shared.py:refrigeration_load].
- A level lies exactly on its kink; it is not rounded [levels.py:profile_levels].
- A stage that would discharge wet is costed with at least the internal heat exchange that dries it, as far as the exchanger's approach allows; the search moves the exchange only above that [drying.py:DrySuction, costs.py:KinkCosts._vector].
- The machine with no duty is costed first, so a design that costs more than none ranks below it. Finding levels at which it runs takes at most a fifth of the evaluations [search.py:_cost_the_machine_off].
- A machine with MVR stages is raced twice: from its best starts, and from its best starts that leave the MVR stages idle. In one race, starts whose stages work can cost less for a cycle or two, take the places of the idle ones and end dearer. The second race takes one descent to its end; designs both races meet are costed once, and the cheapest of both is kept, so it makes no answer dearer [search.py:KinkSearch._search, mvr.py:idle_mvr_starts].
- With a small `maximum_evaluations` the starts are costed in an order that spreads over the kinks, until one runs and a third (one unit) or half (two units) of the evaluations are spent; the rest go to improving them. At the default budget every start is costed [starts.py:CascadeStarts._costed].
- A feasibility penalty counts a hundredfold in the search, so its best design lies inside its limits; candidates are ranked by their own objective [search.py:KinkSearch].
- `maximum_iterations` has no effect. `maximum_restarts`, `HPR_SEARCH_SEED` and `HPR_BB_MINIMISER` given in a call to one of these targets raise `ValueError` [../../../application/_problem/accessors/target.py:_refuse_restart_settings]; set in a case's own options they are not read, since they may be there for its Carnot targets.
- A shared multiperiod machine's own-period designs use this search; operating the installed machine, parallel vapour compression, Carnot (with its cycle's steps, C-12) and TESPy targets use `run_hpr_candidate_search` [../_multiperiod/setup.py:period_design_search].

## Side Effects
- None: evaluations go through `collect_hpr_candidates`, which holds the budget and the ranked candidates [../optimisation_adapter.py:collect_hpr_candidates].

## Verification
- Run: `uv run --no-sync pytest tests/analysis/heat_pumps -k kink_search`
