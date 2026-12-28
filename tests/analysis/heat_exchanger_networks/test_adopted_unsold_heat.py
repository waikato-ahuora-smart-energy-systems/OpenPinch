"""An evolution that adopts a candidate takes its unsold heat too.

A paying outlet's dump beyond its credit limit is a variable of its own
(``site/utility_system.py``). Left at the model's own, the adopted site
balance breaks the limit and is priced as if all of the dump were sold.
"""

from __future__ import annotations

from types import SimpleNamespace

import pyomo.environ as pyo
import pytest

from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.evolution import (
    _adopt_site_balance,
)
from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
    SiteBalancePeriod,
)


def _model(dump, unsold):
    m = pyo.ConcreteModel()
    m.dump, m.unsold = pyo.Var(initialize=dump), pyo.Var(initialize=unsold)
    block = SiteBalancePeriod(
        period_idx=0,
        use=(0.0,),
        generation=(dump,),
        imports={},
        dumps={0: m.dump},
        flows={},
        unsold={0: m.unsold},
        hot_cost=0.0,
        cold_cost=0.0,
    )
    return SimpleNamespace(_site_balance_blocks={0: block}, m=m)


def test_the_adopted_balance_has_the_candidates_unsold_heat():
    owner, candidate = _model(50.0, 0.0), _model(550.0, 500.0)

    _adopt_site_balance(owner, candidate)

    assert (owner.m.dump.value, owner.m.unsold.value) == pytest.approx((550.0, 500.0))
