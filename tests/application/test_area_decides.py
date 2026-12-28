"""A network that records no design rule is rated by its areas (review
finding 43, decided 2026-12-01: "Area decides, 0.1 K guard").

A hand-written network was rated, and retrofitted, holding its streams'
temperature contributions, which bound before its installed areas did
(the review's network: 555.96 kW of hot utility at a tight 10.0 K end, about
534 kW by area). It is now held only to a 0.1 K guard, so its areas decide.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
    DEFAULT_FEASIBILITY_APPROACH,
)
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    areas as fs_areas,
)
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    postprocess as fs_postprocess,
)

_STRUCTURE = {
    "recovery": [
        {"hot": "H3", "cold": "C2", "stage": 1, "area": 609.7},
        {"hot": "H3", "cold": "C1", "stage": 2, "area": 579.2},
        {"hot": "H1", "cold": "C1", "stage": 1, "area": 1008.5},
        {"hot": "H2", "cold": "C2", "stage": 2, "area": 117.96},
    ],
    "heaters": [{"stream": "C2", "area": 246.75}],
    "coolers": [{"stream": "H1", "area": 787.5}, {"stream": "H2", "area": 104.6}],
}


def test_a_network_with_no_recorded_rule_is_held_to_the_guard() -> None:
    problem = PinchProblem("Five-stream-Ciric-and-Floudas-1989.json")
    design = problem.design
    network = design._network_argument(_STRUCTURE)

    approach = design._design_approach(network, design._effective_hens(None))

    assert DEFAULT_FEASIBILITY_APPROACH == pytest.approx(0.1)
    assert approach == {"min_approach_temperature": pytest.approx(0.1)}


def test_a_rating_widens_the_installed_areas_by_its_area_tolerance() -> None:
    from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
        build_duty_optimisation_request,
        fixed_network_structure,
    )
    from tests.analysis.heat_exchanger_networks.test_duty_optimisation import (
        AXIS_MAPS,
        _four_stream_structure,
    )

    network = _four_stream_structure()
    network = network.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(update={"area": 10.0})
                for exchanger in network.exchangers
            )
        }
    )

    request = build_duty_optimisation_request(
        network, objective="rating", area_tolerance=0.02
    )
    spec = fixed_network_structure(request, AXIS_MAPS).spec

    assert request.area_tolerance == pytest.approx(0.02)
    assert spec.area_tolerance == pytest.approx(0.02)


def test_the_rating_cap_holds_the_widened_area(monkeypatch) -> None:
    from types import SimpleNamespace

    capacities = []

    def capture(owner, capacity, *args, **kwargs):
        capacities.append(capacity)
        return []

    monkeypatch.setattr(fs_areas, "_cap_installed", capture)
    owner = SimpleNamespace(
        spec=SimpleNamespace(
            recovery=(object(),),
            utilities=(),
            recovery_areas={0: 100.0},
            utility_areas={},
            recovery_design_points={},
            utility_design_points={},
            area_tolerance=0.02,
            enhanced_recovery={},
            enhanced_utilities={},
        ),
        N_periods=1,
        solve_try=SimpleNamespace(area_slack=1e-6),
        slice_areas={},
        q_r=[[50.0]],
        recovery_U=[[1.0]],
        theta_r=[[(10.0, 10.0)]],
    )

    fs_areas._installed_areas(owner)

    assert capacities == [pytest.approx(100.0 * (1 + 1e-6) * 1.02)]


def test_an_uncalibrated_cap_follows_the_exact_mean_where_chen_falls_short():
    import math
    from types import SimpleNamespace

    held = []
    owner = SimpleNamespace(
        N_periods=1, _at_least=lambda lhs, rhs: held.append(lhs) or len(held)
    )
    # End approaches 20 K and 1 K: the exact mean is 19 / ln 20 = 6.342 K,
    # Chen's 5.944 K (6.3 % short), so the guide's network was refused at
    # its own areas.
    fs_areas._cap_installed(owner, 1.0, {}, [1.0], [1.0], [(20.0, 1.0)])

    exact = 19.0 / math.log(20.0)
    assert held[0] == pytest.approx(exact, rel=0.015)


def test_a_ratings_allowance_includes_its_area_tolerance() -> None:
    from types import SimpleNamespace

    period = SimpleNamespace(
        active=True, duty=100.0, approach=(10.0, 10.0), required_area=10.0, slices=()
    )
    owner = SimpleNamespace(
        minimisation_goal="rating",
        spec=SimpleNamespace(area_tolerance=0.02),
        rating_terms={("recovery", 0): [(1.0, (10.0, 10.0), lambda a, b: 10.0)]},
        recovery_results=[SimpleNamespace(periods=[period])],
        utility_results=[],
    )

    allowances = fs_postprocess._rating_allowances(owner)

    # Sized exactly as capped, the unit may still use its 2 % widening.
    assert allowances[("recovery", 0)] == pytest.approx(1.02)


def test_a_hand_written_network_is_rated_with_the_retrofits_tolerance(
    monkeypatch,
) -> None:
    # Its areas come from elsewhere, rounded, as a retrofit's existing units'
    # do, so it is rated as the retrofit rates its base case: at 2 %.
    problem = PinchProblem("Five-stream-Ciric-and-Floudas-1989.json")
    design = problem.design
    seen = {}

    def capture(network, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(design, "_optimise_duties", capture)

    with pytest.raises(RuntimeError, match="captured"):
        design.optimise_duties(_STRUCTURE, objective="rating")

    assert seen["area_tolerance"] == pytest.approx(0.02)
    assert seen["min_approach_temperature"] == pytest.approx(0.1)


def test_a_network_recording_its_area_tolerance_is_rated_at_it(monkeypatch) -> None:
    # Review finding 27: a retrofit's networks record a design rule and the
    # widening their existing units were rated with; a rating keeps it.
    problem = PinchProblem("Five-stream-Ciric-and-Floudas-1989.json")
    design = problem.design
    network = design._network_argument(_STRUCTURE)
    network = network.model_copy(
        update={
            "summary_metrics": {"approach_temperature": 0.1, "area_tolerance": 0.02}
        }
    )
    seen = {}

    def capture(network, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(design, "_optimise_duties", capture)

    with pytest.raises(RuntimeError, match="captured"):
        design.optimise_duties(network, objective="rating")

    assert seen["area_tolerance"] == pytest.approx(0.02)
