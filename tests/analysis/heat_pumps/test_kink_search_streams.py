"""A design vector's streams, which a kink search solves the duty from."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.targeting import (
    cascade_vapour_compression as cascade,
)
from OpenPinch.analysis.heat_pumps.targeting import vapour_compression_mvr as vc_mvr
from OpenPinch.contracts.hpr import HPREvaluationMode

from .helpers import _base_args


def test_a_cascades_streams_carry_the_duties_its_objective_accounts_for():
    args = _base_args(n_cond=1, n_evap=1, refrigerant_ls=["R134A"])
    x = np.full(cascade._cascade_layout(args).size, 0.4)
    scored = cascade._compute_cascade_hp_system_obj(
        x, args, artifact_mode=HPREvaluationMode.SEARCH
    )

    view = cascade._cascade_streams(x, args).segment_numeric_view(0)

    heat = np.abs(view.heat_flow)
    assert heat[view.is_hot].sum() == pytest.approx(np.sum(scored.Q_heat))
    assert heat[~view.is_hot].sum() == pytest.approx(np.sum(scored.Q_cool))


def test_vapour_compression_with_mvr_gives_the_streams_its_objective_scores():
    args = _base_args(
        n_cond=1,
        n_evap=1,
        n_mvr=1,
        refrigerant_ls=["R134A"],
        eta_mvr_comp=0.7,
        eta_mvr_motor=0.95,
    )
    x = np.array([0.6, 0.1, 0.1, 0.1, 0.5, 0.0, 0.5, 0.5])
    scored = vc_mvr._compute_vc_mvr_system_obj(
        x, args, artifact_mode=HPREvaluationMode.SEARCH
    )

    view = vc_mvr._vc_mvr_streams(x, args).segment_numeric_view(0)

    heat = np.abs(view.heat_flow)
    assert heat[view.is_hot].sum() == pytest.approx(np.sum(scored.Q_heat))
    assert heat[~view.is_hot].sum() == pytest.approx(np.sum(scored.Q_cool))
