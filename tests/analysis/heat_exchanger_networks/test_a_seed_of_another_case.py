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
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting._seed_data import (
    other_stream_data,
)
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


def _on_a_slice_and_the_whole_of_the_water() -> HeatExchangerNetwork:
    # As in a joined site network: each process cuts the water for itself.
    return _changed_seed(
        {
            "cold-utility:Process A.Raw Milk->Cold Utility.CW@26.85-36.85": {
                "sink_outlet_temperature": 310.0
            }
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


@pytest.mark.parametrize(
    "seed",
    [_on_two_slices_of_the_water, _on_a_slice_and_the_whole_of_the_water, _rated],
)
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
    first, *others = payload["streams"][0]["segments"]
    rows = (first, *others, *others)[: len(hot)]
    payload["streams"][0]["segments"] = [
        row | {"t_supply": start, "t_target": end, "heat_flow": duty}
        for row, (start, end, duty) in zip(rows, hot, strict=True)
    ]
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


@pytest.mark.parametrize(
    ("end", "expected"), [(100.0, ""), (90.0, "Site.Hot parent.S2.tail")]
)
def test_a_slice_past_the_streams_segments_lies_where_its_temperatures_do(
    monkeypatch, end, expected
):
    # A free heat pump's condensate, cooled on past its given outlet: on the
    # case that holds the solved machine it is a segment of its own.
    seed = _segmented_seed()
    (exchanger,) = seed.exchangers
    *pieces, last = exchanger.segment_area_contributions
    last = last.model_copy(update={"hot_segment_identity": "Site.Hot parent.S2.tail"})
    exchanger = exchanger.model_copy(
        update={"segment_area_contributions": (*pieces, last)}
    )
    problem = _segmented_case(
        (200.0, 150.0, 50.0), (150.0, 125.0, 50.0), (125.0, end, 50.0)
    )

    view, reason = _step(
        monkeypatch, problem, seed.model_copy(update={"exchangers": (exchanger,)})
    )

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


def _on_steam_with_two_segments(end: float = 670.0) -> PinchProblem:
    """The four-stream case on steam that gives 2,000 kW from 700 to 690 K
    and 4,000 kW from there to ``end``."""
    payload = _small_payload()
    rows = ((700.0, 690.0, 2000.0), (690.0, end, 4000.0))
    payload["utilities"][0] = {
        "name": "HPS",
        "type": "Hot",
        "segments": [
            {
                "t_supply": {"value": start, "unit": "K"},
                "t_target": {"value": stop, "unit": "K"},
                "heat_flow": {"value": duty, "unit": "kW"},
                "htc": {"value": 5.0, "unit": "kW/m^2/K"},
                "price": {"value": 80.0, "unit": "$/MWh"},
            }
            for start, stop, duty in rows
        ],
    }
    return PinchProblem(source=payload, project_name="steam")


def _seed_on_steam_with_two_segments() -> HeatExchangerNetwork:
    # Its heater ends 1,600 kW down the second segment, at 682 K.
    hot, cold = "Hot Utility.HPS", "Process A.Milk Concentrate.S1"
    slices = [
        {
            "period": "0",
            "hot_segment_identity": f"{hot}.{segment}",
            "cold_segment_identity": cold,
            "duty": duty,
            "hot_inlet_temperature": hot_in,
            "hot_outlet_temperature": hot_out,
            "cold_inlet_temperature": 650.0 - (heated + duty) / 15.0,
            "cold_outlet_temperature": 650.0 - heated / 15.0,
            "hot_htc": 5.0,
            "cold_htc": 1.0,
            "overall_htc": 1.0 / 1.2,
            "lmtd": 50.0,
            "area": duty * 1.2 / 50.0,
        }
        for segment, duty, hot_in, hot_out, heated in (
            ("S1", 2000.0, 700.0, 690.0, 0.0),
            ("S2", 1600.0, 690.0, 682.0, 2000.0),
        )
    ]
    seed = _seed()
    exchangers = []
    for exchanger in seed.exchangers:
        if exchanger.kind.value == "hot_utility":
            (state,) = exchanger.period_states
            ends = {"source_inlet_temperature": 700.0, "source_outlet_temperature": 682}
            fields = {
                **exchanger.model_dump(),
                "area": 3600.0 * 1.2 / 50.0,
                "segment_area_contributions": slices,
                "period_states": [{**state.model_dump(), **ends}],
            }
            exchanger = type(exchanger).model_validate(fields)
        exchangers.append(exchanger)
    return seed.model_copy(update={"exchangers": tuple(exchangers)})


@pytest.mark.parametrize(
    ("end", "expected"), [(670.0, ""), (640.0, "Hot Utility.HPS.S2")]
)
def test_a_heater_leaves_a_segmented_utility_where_its_duty_ends(end, expected):
    # A design of the case itself was left out, for not reaching 670 K.
    # Compared without a step, which would cut the steam to its target duty.
    problem = _on_steam_with_two_segments(end)
    arrays = problem_to_solver_arrays(problem, 10.0)
    seed = _seed_on_steam_with_two_segments()

    reason = other_stream_data(seed, arrays, problem.master_zone) or ""

    assert expected in reason
    assert bool(reason) == bool(expected)


@pytest.mark.parametrize(
    ("segment", "expected"),
    [(2, ""), (1, "film coefficient of Hot Utility.HPS.S2 is 5, not 0.5")],
)
def test_a_utility_segment_the_seed_does_not_reach_is_not_compared(segment, expected):
    # The utility's mean over all its segments told the seed apart in memory.
    payload = copy.deepcopy(_on_steam_with_two_segments().problem_data)
    segments = payload["utilities"][0]["segments"]
    segments.append(copy.deepcopy(segments[1]))
    segments[2]["t_supply"]["value"], segments[2]["t_target"]["value"] = 670.0, 660.0
    segments[segment]["htc"]["value"] = 0.5
    problem = PinchProblem(source=payload, project_name="steam")
    seed = _seed_on_steam_with_two_segments()
    seed.source_metadata["hot_utility_heat_transfer_coefficients_by_period"] = [[5.0]]
    seed.solver_axis_metadata["axis_maps"] = {"hot_utilities": {"Hot Utility.HPS": 0}}
    arrays = problem_to_solver_arrays(problem, 10.0)

    reason = other_stream_data(seed, arrays, problem.master_zone) or ""

    assert expected in reason
    assert bool(reason) == bool(expected)


def _sliced_on_plain_steam(
    cold: str = "Process A.Milk Concentrate.S1",
) -> HeatExchangerNetwork:
    # As a heater of a segmented stream is on steam without segments: its
    # slice bears the utility's own name.
    seed = _seed()
    exchangers = []
    for exchanger in seed.exchangers:
        if exchanger.kind.value == "hot_utility":
            piece = {
                "period": "0",
                "hot_segment_identity": "Hot Utility.HPS",
                "cold_segment_identity": cold,
                "duty": 3600.0,
                "hot_inlet_temperature": 680.0,
                "hot_outlet_temperature": 680.0,
                "cold_inlet_temperature": 410.0,
                "cold_outlet_temperature": 650.0,
                "hot_htc": 5.0,
                "cold_htc": 1.0,
                "overall_htc": 1.0 / 1.2,
                "lmtd": 3600.0 * 1.2 / exchanger.area,
                "area": exchanger.area,
            }
            exchanger = type(exchanger).model_validate(
                {**exchanger.model_dump(), "segment_area_contributions": [piece]}
            )
        exchangers.append(exchanger)
    return seed.model_copy(update={"exchangers": tuple(exchangers)})


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        (_small_problem, ""),
        (_with("HPS", htc=0.5), "film coefficient of Hot Utility.HPS is 5, not 0.5"),
    ],
)
def test_a_slice_on_a_plain_utility_has_the_utilitys_film_coefficient(
    monkeypatch, problem, expected
):
    view, reason = _step(monkeypatch, problem(), _sliced_on_plain_steam())

    assert expected in reason
    assert (view.selected_network.total_annual_cost < 1e9) == (reason == "")
    assert bool(reason) == bool(expected)


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        (_small_problem, ""),
        (_with("Milk Concentrate", t_target=660.0), "its heat on"),
        (_with("Milk Concentrate", htc=0.3), "film coefficient of"),
    ],
)
def test_a_slice_on_a_plain_stream_is_compared_by_the_streams_name(
    monkeypatch, problem, expected
):
    # M1: duty optimisation, retrofit and a fit to every period name it so.
    stream = "Process A.Milk Concentrate"

    view, reason = _step(monkeypatch, problem(), _sliced_on_plain_steam(stream))

    assert (f"{expected} {stream}" if expected else "") in reason
    assert (view.selected_network.total_annual_cost < 1e9) == (reason == "")
    assert bool(reason) == bool(expected)


@pytest.mark.parametrize(
    ("htc", "expected"),
    [(5.0, ""), (0.5, "film coefficient of Hot Utility.HU is 5, not 0.5")],
)
def test_a_slice_on_a_default_utility_has_its_film_coefficient(htc, expected):
    # Its temperatures move with the dt_cont multiplier, and are not compared.
    payload = _small_payload()
    payload["utilities"] = []
    payload["options"]["THERMAL_HTC"] = htc
    problem = PinchProblem(source=payload, project_name="default")
    names = {"Hot Utility.HPS": "Hot Utility.HU", "Cold Utility.CW": "Cold Utility.CU"}
    exchangers = []
    for exchanger in _sliced_on_plain_steam().exchangers:
        update = {
            field: names.get(getattr(exchanger, field), getattr(exchanger, field))
            for field in ("source_stream", "sink_stream")
        }
        update["segment_area_contributions"] = tuple(
            piece.model_copy(update={"hot_segment_identity": "Hot Utility.HU"})
            for piece in exchanger.segment_area_contributions
        )
        # Ample on the default cooling, nearer the streams than the water is.
        update["area"] = 1000.0
        exchangers.append(exchanger.model_copy(update=update))
    seed = _seed().model_copy(update={"exchangers": tuple(exchangers)})
    arrays = problem_to_solver_arrays(problem, 10.0)

    reason = other_stream_data(seed, arrays, problem.master_zone) or ""

    assert expected in reason
    assert bool(reason) == bool(expected)


def _seed_on_plain_steam_to_670() -> HeatExchangerNetwork:
    seed = _seed()
    ends = {"source_inlet_temperature": 700.0, "source_outlet_temperature": 670.0}
    exchangers = []
    for exchanger in seed.exchangers:
        if exchanger.kind.value == "hot_utility":
            (state,) = exchanger.period_states
            states = (state.model_copy(update=ends),)
            exchanger = exchanger.model_copy(update={"period_states": states})
        exchangers.append(exchanger)
    return seed.model_copy(update={"exchangers": tuple(exchangers)})


@pytest.mark.parametrize(
    ("problem", "seed", "expected"),
    [
        (
            _with("HPS", t_supply=700.0, t_target=682.0),
            _seed_on_steam_with_two_segments,
            "Hot Utility.HPS.S2 is not a segment of this problem",
        ),
        (
            _on_steam_with_two_segments,
            _seed_on_plain_steam_to_670,
            "its Hot Utility.HPS has no segments",
        ),
    ],
)
def test_a_utility_with_segments_is_not_the_one_without(problem, seed, expected):
    # Between the same ends, nothing else tells the two apart.
    case = problem()
    arrays = problem_to_solver_arrays(case, 10.0)

    assert expected in (other_stream_data(seed(), arrays, case.master_zone) or "")


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        (_small_problem, ""),
        (_with("CW", htc=0.5), "Cold Utility.CW area"),
        (_with("HPS", htc=0.5), "Process A.Milk Concentrate area"),
    ],
)
def test_a_unit_without_inserts_is_not_allowed_the_enhanced_ones_factor(
    monkeypatch, problem, expected
):
    # M2: a JSON network records only its largest allowance, here that of the
    # heater, whose inserts let it do with half the area. Every unit is rated
    # 2 % over its area, and on a mean a little over the exact one: by 0.08 %
    # on the cooler of the raw milk.
    shortfalls = {"Hot Utility.HPS": 2.04, "Process A.Raw Milk": 1.0205}
    seed = _seed()
    exchangers = tuple(
        exchanger.model_copy(
            update={
                "area": exchanger.area / shortfalls.get(exchanger.source_stream, 1.0),
                "enhancement_factor": (
                    2.0 if exchanger.kind.value == "hot_utility" else 1.0
                ),
            }
        )
        for exchanger in seed.exchangers
    )
    metrics = {"rating_area_allowance": 2.04, "area_tolerance": 0.02}
    seed = seed.model_copy(
        update={"exchangers": exchangers, "summary_metrics": metrics}
    )

    view, reason = _step(monkeypatch, problem(), seed)

    assert expected in reason
    assert (view.selected_network.total_annual_cost < 1e9) == (reason == "")
    assert bool(reason) == bool(expected)


def test_a_utility_the_seed_does_not_use_is_not_compared(monkeypatch):
    # M3: another film coefficient there changes nothing of the network.
    payload = _small_payload()
    unused = copy.deepcopy(payload["utilities"][0]) | {"name": "Hot oil"}
    unused["htc"]["value"] = 0.5
    payload["utilities"].append(unused)
    seed = _seed()
    seed.source_metadata["hot_utility_heat_transfer_coefficients_by_period"] = [
        [5.0, 1.0]
    ]
    seed.solver_axis_metadata["axis_maps"] = {
        "hot_utilities": {"Hot Utility.HPS": 0, "Hot Utility.Hot oil": 1}
    }

    view, reason = _step(
        monkeypatch, PinchProblem(source=payload, project_name="oil"), seed
    )

    assert reason == ""
    assert view.selected_network.total_annual_cost < 1e9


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
