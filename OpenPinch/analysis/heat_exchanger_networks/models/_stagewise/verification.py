"""StageWise solver-result verification."""

from __future__ import annotations

from . import site_utilities as _site


def verify(owner) -> tuple[bool, list[str]]:
    """Check the solved network, as evolution does with every model it solves.

    The solver accepts loosely converged points (relaxed constraint
    tolerances, relaxed match binaries), so a solved model can still miss a
    match's required approach or a stream's target. The site's balance is
    checked, then the solution is extracted and run through the feasibility
    checks applied to ranked networks (per-match required approach, exchanger
    and stream heat balances to target temperatures, areas). The solver's own
    cost, area and approach variables are not compared with the network's:
    the model only bounds them, so a good network may leave them loose.
    """

    failures = list(_site.balance_misses(owner))
    if not failures:
        failures.extend(
            f"network: {reason}" for reason in _check_network_feasibility(owner)
        )
    return len(failures) == 0, failures


def _check_network_feasibility(owner) -> tuple[str, ...]:
    """Return the reporting-layer feasibility failures for the solved model."""

    from ...extraction.service import extract_heat_exchanger_network
    from ...reporting.verification import verify_network_feasibility

    network = extract_heat_exchanger_network(
        owner,
        owner.solver_arrays,
        run_id="verification",
        method=getattr(owner, "framework", None),
        stage_count=getattr(owner, "S", None),
    )
    return verify_network_feasibility(network, warn_without_stream_data=False)


__all__ = ["verify"]
