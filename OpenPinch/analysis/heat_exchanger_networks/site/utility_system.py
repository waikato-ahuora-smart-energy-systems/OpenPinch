"""The site utility balance, as rows and variables of a network's own model.

Each process draws heat from a level (its heaters, ``use``) and supplies it
(its coolers, ``generation``). In each period the site closes every level
``l``:

``use_l + sum_m F[l->m] + X_l = generation_l + sum_h F[h->l] + B_l``

with ``B_l`` bought at the level's import price (hot and both levels,
within its import capacity), ``X_l`` rejected at its dump price (cold and
both levels) and ``F[h->l]`` let down from a level ``h`` wholly above
``l`` in that period, at the letdown price. The block adds ``B``, ``X`` and
``F`` and these rows to the model that holds the heater and cooler duties,
and its cost replaces the heaters' and coolers' prices: the site pays only
for its net utility use. There is no separate accounting problem.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ....contracts.synthesis.site import (
    SiteUtilityLevels,
    UtilityLevelBalance,
    UtilitySystemBalance,
)


@dataclass(frozen=True)
class SiteBalancePeriod:
    """One period's balance in a model: its loads, variables and costs.

    ``use`` and ``generation`` are the model's expressions per level;
    ``imports`` and ``dumps`` map a level index to its variable, ``flows`` a
    ``(hotter, colder)`` pair to its letdown variable, ``unsold`` a paying
    level to the part of its dump that earns no credit. ``hot_cost`` is what
    the imports cost, ``cold_cost`` the dumps and letdowns.
    """

    period_idx: int
    use: tuple[Any, ...]
    generation: tuple[Any, ...]
    imports: dict[int, Any]
    dumps: dict[int, Any]
    flows: dict[tuple[int, int], Any]
    hot_cost: Any
    cold_cost: Any
    unsold: dict[int, Any] = field(default_factory=dict)


def letdowns(levels: SiteUtilityLevels, n: int) -> list[tuple[int, int]]:
    """Each pair ``(h, l)`` where level h lies wholly above level l in
    period ``n``, and l is not held there."""
    items = levels.levels
    return [
        (h, low)
        for h, upper in enumerate(items)
        for low, lower in enumerate(items)
        if h != low
        and upper.t_low[n] >= lower.t_high[n]
        and n not in lower.held_periods
    ]


def add_site_balance(
    m,
    levels: SiteUtilityLevels,
    n: int,
    use: Sequence[Any],
    generation: Sequence[Any],
) -> SiteBalancePeriod:
    """Add period ``n``'s balance rows to model ``m``.

    ``use`` and ``generation`` give each level's heater and cooler duty, in
    the order of ``levels.levels``, as expressions of ``m``.
    """

    items = levels.levels
    imports = {}
    dumps = {}
    unsold = {}
    for i, level in enumerate(items):
        if level.imports:
            capacity = level.import_capacity
            bound = None if capacity is None else capacity[n]
            imports[i] = m.Var(value=0.0, lb=0.0, ub=bound)
        if level.dumps:
            capacity = level.dump_capacity
            bound = None if capacity is None else capacity[n]
            dumps[i] = m.Var(value=0.0, lb=0.0, ub=bound)
            # A dump credit (a negative price) pays for steam the processes
            # raise; dumping bought or let-down steam earns none, and
            # crediting it would let the site buy steam to sell it.
            if level.dump_price[n] < 0.0:
                m.Equation(dumps[i] <= generation[i])
                most = _credit_limit(level, n)
                if most is not None:
                    unsold[i] = m.Var(value=0.0, lb=0.0)
                    m.Equation(dumps[i] - unsold[i] <= most)
    flows = {pair: m.Var(value=0.0, lb=0.0) for pair in letdowns(levels, n)}
    for i in range(len(items)):
        out = [flow for (h, _low), flow in flows.items() if h == i]
        into = [flow for (_h, low), flow in flows.items() if low == i]
        m.Equation(
            use[i] + sum(out) + (dumps[i] if i in dumps else 0.0)
            == generation[i] + sum(into) + (imports[i] if i in imports else 0.0)
        )
    hot_cost = sum(items[i].import_price[n] * var for i, var in imports.items())
    cold_cost = sum(items[i].dump_price[n] * var for i, var in dumps.items()) + sum(
        levels.letdown_price * flow for flow in flows.values()
    )
    if unsold:
        cold_cost -= sum(items[i].dump_price[n] * var for i, var in unsold.items())
    return SiteBalancePeriod(
        period_idx=n,
        use=tuple(use),
        generation=tuple(generation),
        imports=imports,
        dumps=dumps,
        flows=flows,
        hot_cost=hot_cost,
        cold_cost=cold_cost,
        unsold=unsold,
    )


def period_cost(levels: SiteUtilityLevels, block: SiteBalancePeriod) -> tuple:
    """The solved hot (import) and cold (dump and letdown) cost of a period."""
    n = block.period_idx
    items = levels.levels
    hot = sum(items[i].import_price[n] * _value(v) for i, v in block.imports.items())
    cold = sum(items[i].dump_price[n] * _value(v) for i, v in block.dumps.items())
    cold -= sum(items[i].dump_price[n] * _value(v) for i, v in block.unsold.items())
    cold += sum(levels.letdown_price * _value(f) for f in block.flows.values())
    return float(hot), float(cold)


def solved_balance(
    levels: SiteUtilityLevels, blocks: Sequence[SiteBalancePeriod]
) -> UtilitySystemBalance:
    """The balance a solved model reached, per level and period."""

    rows: list[UtilityLevelBalance] = []
    period_costs: list[float] = []
    hot: list[float] = []
    cold: list[float] = []
    for block in blocks:
        n = block.period_idx
        period_rows = []
        for i, level in enumerate(levels.levels):
            imported = _value(block.imports[i]) if i in block.imports else 0.0
            dump = _value(block.dumps[i]) if i in block.dumps else 0.0
            unsold = _value(block.unsold[i]) if i in block.unsold else 0.0
            letdown_in = sum(
                _value(f) for (_h, low), f in block.flows.items() if low == i
            )
            letdown_out = sum(
                _value(f) for (h, _low), f in block.flows.items() if h == i
            )
            cost = (
                (level.import_price[n] * imported if level.imports else 0.0)
                + (level.dump_price[n] * (dump - unsold) if level.dumps else 0.0)
                + levels.letdown_price * letdown_in
            )
            period_rows.append(
                UtilityLevelBalance(
                    level=level.name,
                    period_idx=n,
                    use=_value(block.use[i]),
                    generation=_value(block.generation[i]),
                    imported=imported,
                    letdown_in=letdown_in,
                    letdown_out=letdown_out,
                    dump=dump,
                    cost=float(cost),
                    unsold=unsold,
                )
            )
        rows += period_rows
        period_costs.append(sum(row.cost for row in period_rows))
        hot.append(sum(row.imported for row in period_rows))
        cold.append(sum(row.dump for row in period_rows))
    weights = [float(levels.period_weights[block.period_idx]) for block in blocks]
    unsold_credit = -sum(
        weight * levels.levels[i].dump_price[block.period_idx] * _value(heat)
        for weight, block in zip(weights, blocks, strict=True)
        for i, heat in block.unsold.items()
    )
    return UtilitySystemBalance(
        balances=tuple(rows),
        period_costs=tuple(period_costs),
        operating_cost=sum(w * c for w, c in zip(weights, period_costs, strict=True))
        / sum(weights),
        hot_utility=tuple(hot),
        cold_utility=tuple(cold),
        unsold_credit=unsold_credit / sum(weights),
    )


def balance_of_loads(
    levels: SiteUtilityLevels,
    use: Mapping[str, Sequence[float]],
    generation: Mapping[str, Sequence[float]],
) -> UtilitySystemBalance:
    """The cheapest site balance of fixed loads.

    ``use`` and ``generation`` give each level's heater and cooler duty per
    period (kW), by level name; a level left out has none. Each period is
    the linear programme ``add_site_balance`` writes into a site network's
    model, with every duty fixed, solved with SciPy: it needs no synthesis
    solver. Raises ``ValueError`` when a period's loads cannot be balanced
    (an import capacity too small for them).
    """

    from scipy.optimize import linprog

    items = levels.levels
    blocks = []
    for n in range(len(levels.period_weights)):
        used = [_load(use, level.name, n) for level in items]
        raised = [_load(generation, level.name, n) for level in items]
        # One column per import, dump and letdown, as add_site_balance has
        # variables: (kind, key, price, upper bound).
        columns = []
        for i, level in enumerate(items):
            if level.imports:
                capacity = level.import_capacity
                columns.append(
                    (
                        "import",
                        i,
                        level.import_price[n],
                        None if capacity is None else capacity[n],
                    )
                )
            if level.dumps:
                # A dump credit pays only for the steam a level exports: what
                # the processes raise on it beyond what they use there (net
                # per level, user 2026-12-08). Bounded by the raised steam
                # alone, a main bought steam to sell its own (Codex review
                # of #708).
                capacity = level.dump_capacity
                bound = None if capacity is None else capacity[n]
                if level.dump_price[n] < 0.0:
                    net = max(raised[i] - used[i], 0.0)
                    bound = net if bound is None else min(net, bound)
                    most = _credit_limit(level, n)
                    if most is not None and most < bound:
                        columns.append(("unsold", i, 0.0, bound - most))
                        bound = most
                columns.append(("dump", i, level.dump_price[n], bound))
        columns += [
            ("flow", pair, levels.letdown_price, None) for pair in letdowns(levels, n)
        ]
        # use + letdowns out + dump == generation + letdowns in + imports.
        rows = [[0.0] * len(columns) for _level in items]
        for c, (kind, key, _price, _bound) in enumerate(columns):
            if kind == "import":
                rows[key][c] = -1.0
            elif kind in ("dump", "unsold"):
                rows[key][c] = 1.0
            else:
                hotter, colder = key
                rows[hotter][c] = 1.0
                rows[colder][c] = -1.0
        solved = linprog(
            [price for _kind, _key, price, _bound in columns],
            A_eq=rows,
            b_eq=[raised[i] - used[i] for i in range(len(items))],
            bounds=[(0.0, bound) for _kind, _key, _price, bound in columns],
            method="highs",
        )
        if not solved.success:
            limits = [
                f"{level.name} {verb} at most {capacity[n]:.2f} kW"
                for level in items
                for verb, capacity in (
                    ("takes in", level.import_capacity),
                    ("gives out", level.dump_capacity),
                )
                if capacity is not None and capacity[n] is not None
            ]
            raise ValueError(
                "the site utility balance of these loads has no solution in "
                f"period {n} ({'; '.join(limits) or solved.message})."
            )
        values = {
            (kind, key): float(x)
            for (kind, key, _price, _bound), x in zip(columns, solved.x, strict=True)
        }
        blocks.append(
            SiteBalancePeriod(
                period_idx=n,
                use=tuple(used),
                generation=tuple(raised),
                imports={k: v for (kind, k), v in values.items() if kind == "import"},
                dumps={
                    k: v + values.get(("unsold", k), 0.0)
                    for (kind, k), v in values.items()
                    if kind == "dump"
                },
                unsold={k: v for (kind, k), v in values.items() if kind == "unsold"},
                flows={k: v for (kind, k), v in values.items() if kind == "flow"},
                hot_cost=0.0,
                cold_cost=0.0,
            )
        )
    return solved_balance(levels, blocks)


def _credit_limit(level, n: int) -> float | None:
    """How much of ``level``'s dump earns its credit in period ``n``."""
    return None if level.credit_capacity is None else level.credit_capacity[n]


def _load(loads: Mapping[str, Sequence[float]], level: str, n: int) -> float:
    duties = loads.get(level)
    return 0.0 if duties is None else float(duties[n])


def _value(expression: Any) -> float:
    """A solved variable's or expression's number (0 for a plain 0)."""
    if isinstance(expression, int | float):
        return float(expression)
    from pyomo.environ import value

    return float(value(expression, exception=False) or 0.0)


__all__ = [
    "SiteBalancePeriod",
    "add_site_balance",
    "balance_of_loads",
    "letdowns",
    "period_cost",
    "solved_balance",
]
