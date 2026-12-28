"""Search settings that keep solver tests to a quick, limited solve, and given
designs in place of a heat pump search."""

from OpenPinch.analysis.heat_pumps import optimisation_adapter
from OpenPinch.analysis.heat_pumps._multiperiod import (
    carnot,
    execution,
    operation,
    setup,
)
from OpenPinch.analysis.heat_pumps.targeting import (
    cascade_vapour_compression,
    vapour_compression_mvr,
)
from OpenPinch.optimisation.models import OptimisationCandidate

# Network evolution one add and one remove branch wide: each step keeps only
# its best candidate. Depth 1's two branches each way solve about seven times
# as many candidates, which only a test of the evolution search itself needs.
GREEDY_EVOLUTION = {"HENS_EVM_N_AD_BRANCHES": 1, "HENS_EVM_N_RM_BRANCHES": 1}


def give_heat_pump_design(monkeypatch, point) -> None:
    """Put the design at ``point``, between the bounds of its search, in the
    place of every heat pump search, of one period or several. Where a search
    stops at its budget differs between platforms."""

    def search(**_kwargs):
        return (OptimisationCandidate(0.0, point),)

    for module in (optimisation_adapter, carnot, execution, operation, setup):
        monkeypatch.setattr(module, "run_hpr_candidate_search", search)
    monkeypatch.setattr(cascade_vapour_compression, "CASCADE_KINK_SEARCH", search)
    monkeypatch.setattr(vapour_compression_mvr, "VC_MVR_KINK_SEARCH", search)


__all__ = ["GREEDY_EVOLUTION", "give_heat_pump_design"]
