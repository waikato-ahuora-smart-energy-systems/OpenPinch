"""A seed is ranked when it was designed for this case, and not otherwise.

The seed here is a whole network of the four-stream case, worked out by
hand: every stream reaches its target, at the temperatures and with the
areas its exchangers record. The search is a fake one that ends dearer, so
the step returns the seed exactly when it ranks it.
"""

from __future__ import annotations

import copy
import warnings

import pytest

import OpenPinch.analysis.heat_exchanger_networks.targeting.network_evolution_method as evm
import OpenPinch.analysis.heat_exchanger_networks.targeting.thermal_derivative_method as tdm
from OpenPinch import PinchProblem
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from tests.analysis.heat_exchanger_networks.test_full_sequence import (
    _small_payload,
    _small_problem,
)
from tests.analysis.heat_exchanger_networks.test_segmented_streams import (
    _segmented_problem,
)
from tests.analysis.heat_exchanger_networks.test_thermal_derivative_keeps_its_seed import (
    _evolved_at,
)

# Duty (kW), hot in and out, cold in and out (K) and area (m2) at film
# coefficients of 1 kW/m2/K (steam 5) of each exchanger.
_EXCHANGERS = {
    ("HT Flash", "CIP Water"): (1950.0, 590.0, 492.5, 350.0, 500.0, 34.14),
    ("HPS", "Milk Concentrate"): (3600.0, 680.0, 680.0, 410.0, 650.0, 39.55),
    ("Raw Milk", "CW"): (2800.0, 650.0, 370.0, 300.0, 320.0, 33.40),
    ("HT Flash", "CW"): (2450.0, 492.5, 370.0, 300.0, 320.0, 43.12),
}


def _seed(period_id: str = "0") -> HeatExchangerNetwork:
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.HT Flash", "Process A.CIP Water", 1)],
        heaters=["Process A.Milk Concentrate"],
        coolers=["Process A.Raw Milk", "Process A.HT Flash"],
        hot_utility="Hot Utility.HPS",
        cold_utility="Cold Utility.CW",
    )
    exchangers = []
    for exchanger in structure.exchangers:
        duty, *temperatures, area = _EXCHANGERS[
            exchanger.source_stream.split(".")[1], exchanger.sink_stream.split(".")[1]
        ]
        state = HeatExchangerPeriodState(
            period_id=period_id,
            period_idx=0,
            duty=duty,
            source_inlet_temperature=temperatures[0],
            source_outlet_temperature=temperatures[1],
            sink_inlet_temperature=temperatures[2],
            sink_outlet_temperature=temperatures[3],
        )
        exchangers.append(
            exchanger.model_copy(update={"period_states": (state,), "area": area})
        )
    return structure.model_copy(
        update={
            "exchangers": tuple(exchangers),
            "task_id": "the-seed",
            "total_annual_cost": 1.0,
        }
    )


def _step(monkeypatch, problem, seed, step="network_evolution"):
    """The step's view with the seed's reason not to be ranked, if any."""
    for module in (evm, tdm):
        monkeypatch.setattr(module, "LocalSynthesisExecutor", _evolved_at(1e9))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        view = getattr(problem.design, step)((seed,))
    reasons = [str(w.message) for w in caught if "seed network" in str(w.message)]
    return view, "; ".join(reasons)


@pytest.mark.parametrize("step", ["network_evolution", "thermal_derivative"])
def test_a_one_period_seed_is_ranked_under_the_cases_own_period_id(monkeypatch, step):
    # K9: refused over the id alone, for duties that do not close.
    view, reason = _step(monkeypatch, _small_problem(), _seed("winter"), step)

    assert reason == ""
    assert view.selected_network.total_annual_cost < 1e9
    assert view.selected_network.period_ids == ("0",)


def _changed_seed(cooler_changes: dict, *, area: float) -> HeatExchangerNetwork:
    """The seed with other states on its coolers, in order, and one area
    for all."""
    seed = _seed()
    changes = iter(cooler_changes.items())
    exchangers = []
    for exchanger in seed.exchangers:
        update = {"area": area}
        if exchanger.kind.value == "cold_utility":
            identifier, state = next(changes, (exchanger.exchanger_id, {}))
            (own,) = exchanger.period_states
            update |= {
                "exchanger_id": identifier,
                "period_states": (own.model_copy(update=state),),
            }
        exchangers.append(exchanger.model_copy(update=update))
    return seed.model_copy(update={"exchangers": tuple(exchangers)})


def _on_two_slices_of_the_water() -> HeatExchangerNetwork:
    return _changed_seed(
        {
            f"cold-utility:Process A.{stream}->Cold Utility.CW@{span}": state
            for stream, span, state in (
                ("Raw Milk", "26.85-36.85", {"sink_outlet_temperature": 310.0}),
                ("HT Flash", "36.85-46.85", {"sink_inlet_temperature": 310.0}),
            )
        },
        area=60.0,
    )


def _rated() -> HeatExchangerNetwork:
    # A rating's areas may fall short of exact sizing by its allowance.
    seed = _seed()
    exchangers = tuple(
        exchanger.model_copy(update={"area": exchanger.area * 0.999})
        for exchanger in seed.exchangers
    )
    return seed.model_copy(
        update={
            "exchangers": exchangers,
            "summary_metrics": {"rating_area_allowance": 1.002},
        }
    )


@pytest.mark.parametrize("seed", [_on_two_slices_of_the_water, _rated])
def test_a_seed_of_this_case_is_ranked(monkeypatch, seed):
    view, reason = _step(monkeypatch, _small_problem(), seed())

    assert reason == ""
    assert view.selected_network.total_annual_cost < 1e9


def test_a_seed_on_default_utilities_is_ranked_at_another_multiplier(monkeypatch):
    # The default heating and cooling move with the dt_cont multiplier: 660
    # and 360 K at 1, 665 and 355 K at the 1.5 this seed was designed at.
    payload = _small_payload()
    payload["utilities"] = []
    seed = _seed()
    exchangers = []
    for exchanger in seed.exchangers:
        (state,) = exchanger.period_states
        streams, temperatures = {}, {}
        if exchanger.kind.value == "hot_utility":
            streams = {"source_stream": "Hot Utility.HU"}
            temperatures = dict.fromkeys(
                ("source_inlet_temperature", "source_outlet_temperature"), 665.0
            )
        elif exchanger.kind.value == "cold_utility":
            streams = {"sink_stream": "Cold Utility.CU"}
            temperatures = dict.fromkeys(
                ("sink_inlet_temperature", "sink_outlet_temperature"), 355.0
            )
        states = (state.model_copy(update=temperatures),)
        exchangers.append(
            exchanger.model_copy(
                update={**streams, "period_states": states, "area": 1000.0}
            )
        )
    seed = seed.model_copy(update={"exchangers": tuple(exchangers)})
    problem = PinchProblem(source=payload, project_name="default")

    view, reason = _step(monkeypatch, problem, seed)

    assert reason == ""
    assert view.selected_network.total_annual_cost < 1e9


def test_a_seed_that_shortens_a_utilitys_name_is_left_out(monkeypatch):
    # "CW" is found among the case's streams by its last part, but no price
    # is: the step stopped with an error, not a warning.
    seed = _seed()
    exchangers = tuple(
        exchanger.model_copy(update={"sink_stream": "CW"})
        if exchanger.kind.value == "cold_utility"
        else exchanger
        for exchanger in seed.exchangers
    )
    seed = seed.model_copy(update={"exchangers": exchangers})

    view, reason = _step(monkeypatch, _small_problem(), seed)

    assert "'CW' is not a cold utility of this problem" in reason
    assert view.selected_network.total_annual_cost == 1e9


def test_a_seed_that_records_a_lower_film_coefficient_is_left_out(monkeypatch):
    # Its areas are larger than this case needs, so nothing fails on them.
    seed = _seed()
    seed.source_metadata["hot_utility_heat_transfer_coefficients_by_period"] = [[2.5]]
    seed.solver_axis_metadata["axis_maps"] = {"hot_utilities": {"Hot Utility.HPS": 0}}

    view, reason = _step(monkeypatch, _small_problem(), seed)

    assert "film coefficient of Hot Utility.HPS is 2.5, not 5 kW/m2/K" in reason
    assert view.selected_network.total_annual_cost == 1e9


def _segmented_seed(**first_slice) -> HeatExchangerNetwork:
    """A design of ``_segmented_problem``: its hot stream runs at 1 kW/K to
    150 degC and at 2 kW/K to 100, its cold one at 1 from 50 to 100 degC and
    at 2 to 150."""
    hot, cold = "Site.Hot parent", "Site.Cold parent"
    fields = (
        "hot_segment_identity",
        "hot_inlet_temperature",
        "hot_outlet_temperature",
        "hot_htc",
        "cold_segment_identity",
        "cold_inlet_temperature",
        "cold_outlet_temperature",
        "cold_htc",
        "area",
    )
    slices = [
        {**dict(zip(fields, row, strict=True)), "period": "0", "duty": 50.0}
        for row in (
            (f"{hot}.S1", 473.15, 423.15, 2.0, f"{cold}.S2", 398.15, 423.15, 2.0, 1.4),
            (f"{hot}.S2", 423.15, 398.15, 1.0, f"{cold}.S2", 373.15, 398.15, 2.0, 3.0),
            (f"{hot}.S2", 398.15, 373.15, 1.0, f"{cold}.S1", 323.15, 373.15, 1.0, 2.8),
        )
    ]
    slices[0] |= first_slice
    for piece in slices:
        overall = 1.0 / (1.0 / piece["hot_htc"] + 1.0 / piece["cold_htc"])
        piece |= {"overall_htc": overall, "lmtd": 50.0 / overall / piece["area"]}
    structure = HeatExchangerNetwork.from_structure(
        recovery=[(hot, cold, 1)],
        heaters=[],
        coolers=[],
        hot_utility="Hot Utility.HU",
        cold_utility="Cold Utility.CU",
    )
    (exchanger,) = structure.exchangers
    exchanger = type(exchanger).model_validate(
        {
            **exchanger.model_dump(),
            "area": sum(piece["area"] for piece in slices),
            "segment_area_contributions": slices,
            "period_states": [
                {
                    "period_id": "0",
                    "period_idx": 0,
                    "duty": 150.0,
                    "source_inlet_temperature": 473.15,
                    "source_outlet_temperature": 373.15,
                    "sink_inlet_temperature": 323.15,
                    "sink_outlet_temperature": 423.15,
                }
            ],
        }
    )
    return structure.model_copy(
        update={
            "exchangers": (exchanger,),
            "task_id": "the-seed",
            "total_annual_cost": 1.0,
        }
    )


@pytest.mark.parametrize(
    ("first_slice", "expected"),
    [
        ({}, ""),
        # Designed for a first segment down to 140 degC, not 150.
        ({"hot_outlet_temperature": 413.15}, "temperature of Site.Hot parent.S1"),
        ({"cold_htc": 1.0}, "film coefficient of Site.Cold parent.S2 is 1, not 2"),
    ],
)
def test_a_seed_of_a_segmented_stream_is_ranked_on_its_own_segments(
    monkeypatch, first_slice, expected
):
    seed = _segmented_seed(**first_slice)

    view, reason = _step(monkeypatch, _segmented_problem(), seed)

    assert expected in reason
    assert (view.selected_network.total_annual_cost < 1e9) == (reason == "")
    assert bool(reason) == bool(expected)


def _segmented_case(*hot: tuple[float, float, float]) -> PinchProblem:
    """``_segmented_problem`` with its hot stream's segments, each from and
    to (degC) at a duty (kW), changed to ``hot``."""
    payload = copy.deepcopy(_segmented_problem().problem_data)
    for stream in payload["streams"]:
        stream["zone"] = "Site"
    rows = payload["streams"][0]["segments"]
    for row, (start, end, duty) in zip(rows, hot, strict=True):
        row |= {"t_supply": start, "t_target": end, "heat_flow": duty}
    return PinchProblem(payload, project_name="Site")


@pytest.mark.parametrize(
    ("hot", "expected"),
    [
        (((200.0, 150.0, 50.0), (150.0, 100.0, 100.0)), ""),
        # Its slices lie on the longer segment, but carry other heat there.
        (((200.0, 150.0, 50.0), (150.0, 80.0, 100.0)), "Site.Hot parent.S2"),
        (((200.0, 150.0, 60.0), (150.0, 100.0, 90.0)), "Site.Hot parent.S1"),
    ],
)
@pytest.mark.parametrize("step", ["network_evolution", "thermal_derivative"])
def test_a_seed_carries_the_heat_of_the_cases_own_segments(
    monkeypatch, hot, expected, step
):
    # L1: at an unchanged duty the seed left the stream at the old target.
    view, reason = _step(monkeypatch, _segmented_case(*hot), _segmented_seed(), step)

    assert expected in reason
    assert (view.selected_network.total_annual_cost < 1e9) == (reason == "")
    assert bool(reason) == bool(expected)


def _with_two_periods() -> PinchProblem:
    return _small_problem().with_periods({"a": 1.0, "b": 1.0})


def _with(record: str, **changes: float):
    """The four-stream case with ``record``'s fields changed and its duty
    kept."""

    def problem() -> PinchProblem:
        payload = _small_payload()
        for entry in (*payload["streams"], *payload["utilities"]):
            if entry["name"] == record:
                for field, value in changes.items():
                    entry[field]["value"] = value
                entry.pop("heat_capacity_flowrate", None)
        return PinchProblem(source=payload, project_name="changed")

    return problem


@pytest.mark.parametrize("method", ["pinch_design_method", "thermal_derivative_method"])
@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        (_small_problem, ""),
        # One exchanger heats this stream, to the target of the seed's case.
        (_with("CIP Water", t_target=520.0), "Process A.CIP Water"),
        (_with("Raw Milk", htc=0.2), "Process A.Raw Milk"),
        (_with("CW", htc=0.1), "Cold Utility.CW"),
    ],
)
def test_a_pinch_design_or_derivative_is_checked_match_by_match(
    monkeypatch, problem, expected, method
):
    # L2: their matches were left unchecked, as if they recorded no outlets.
    seed = _seed().model_copy(update={"method": method})

    view, reason = _step(monkeypatch, problem(), seed)

    assert expected in reason
    assert (view.selected_network.total_annual_cost < 1e9) == (reason == "")
    assert bool(reason) == bool(expected)


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        (_with_two_periods, "designed for period '0', and this problem has 'a', 'b'"),
        (_with("Raw Milk", t_supply=600.0), "supply temperature of Process A.Raw Milk"),
        (
            _with("HPS", t_supply=670.0, t_target=670.0),
            "supply temperature of Hot Utility.HPS",
        ),
        (_with("CW", t_target=330.0), "target temperature of Cold Utility.CW"),
        (_with("HT Flash", t_target=360.0), "Process A.HT Flash"),
        (_with("CIP Water", t_target=480.0), "Process A.CIP Water"),
        (_with("Raw Milk", htc=0.2), "Process A.Raw Milk"),
        (_with("CIP Water", htc=0.2), "Process A.CIP Water"),
        (_with("HPS", htc=0.5), "Hot Utility.HPS"),
    ],
)
def test_a_seed_of_another_case_is_left_out_for_its_reason(
    monkeypatch, problem, expected
):
    # K9: the warning blamed the seed's duties, which are right.
    view, reason = _step(monkeypatch, problem(), _seed())

    assert expected in reason
    assert view.selected_network.total_annual_cost == 1e9
