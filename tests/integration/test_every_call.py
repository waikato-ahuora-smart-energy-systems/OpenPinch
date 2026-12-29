"""Every documented call, at every zone level, and what it answers.

Each target method of the catalogue runs on every packaged case and on one
small case written at each zone level, in one and in several periods, with
plain, segmented and phase-change streams. The heat, the power and the money
of its result must add up. TABLE names each cell that answers in another way:
a refusal in words, or a fault with the row of the 0.14.0 plan (review of 25
December 2026) that mends it. A cell that changes its answer fails here until
the table says so.

No search runs: a machine or a set of levels is one of a few given designs, so
a refusal below says that none of these pays, not that no machine would.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver.backend import (
    require_solver_backend,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.application._problem.targeting.catalog import catalog_method_names
from OpenPinch.contracts.hpr_performance_map import HprPerformanceMapRequest
from OpenPinch.resources import list_sample_cases
from tests.support.every_call import (
    ADDS_UP,
    NO_ROW,
    NONE,
    PLOTS,
    UNCHECKED,
    Place,
    answer,
    design_answer,
    give_the_searches_a_few_designs,
    plot_answer,
)
from tests.support.level_cases import level_case

PLACES = {
    "region": Place(lambda: level_case("Region")),
    "community": Place(lambda: level_case("Community")),
    "site": Place(lambda: level_case("Site")),
    "process": Place(lambda: level_case("Process Zone")),
    "a site's process": Place(lambda: level_case("Site"), zone="A"),
    "segmented": Place(lambda: level_case("Site", kind="segmented")),
    "phase change": Place(lambda: level_case("Site", kind="phase change")),
    "one period": Place(lambda: level_case("Site", periods=True), period="low"),
    "all periods": Place(lambda: level_case("Site", periods=True), period="all"),
    "a unit": Place(lambda: "basic_pinch.json", zone="Plant/O1"),
    "no heating": Place(lambda: "chocolate_factory.json", zone="Compressor"),
    **{name: Place(lambda name=name: name) for name in list_sample_cases()},
}

# Row S7.3 gives these calls an answer in words, and a report of their own.
_NOTHING_TO_HEAT = {
    NONE: ("no heating", "zonal_site.json", "zonal_site_multiperiod.json")
}
_NOTHING_TO_COOL = {
    NONE: ("site", "segmented", "one period", "a unit", "process_mvr.json"),
    # The report of the call before it, a heat pump's here, is given again.
    NO_ROW: ("all periods",),
}
_NOT_AVAILABLE = {"is not available": tuple(PLACES)}
_SMALL_CASES = (
    "Five-stream-Ciric-and-Floudas-1989.json",
    "Four-stream-Yee-and-Grossmann-1990-1.json",
    "basic_pinch.json",
    "crude_preheat_train.json",
    "crude_preheat_train_multiperiod.json",
)
_ZONAL_SITES = ("zonal_site.json", "zonal_site_multiperiod.json")
# What a machine's call says where none of the given designs pays or works.
_DEARER = "improves on the baseline"
_NO_MINIMUM = "failed to return any local minima"
_NO_OPTIMUM = "failed to return an optimal result"
_NO_ORC_GAIN = {
    "No beneficial ORC": (
        "region",
        "community",
        "no heating",
        "Four-stream-Yee-and-Grossmann-1990-1.json",
    )
}
_COLD_SURPLUS = ("chocolate_factory.json", "dairy_chilling_multiperiod.json")

# By target method, what it answers where it does not add up: a part of the
# error's words, and the places.
TABLE: dict[str, dict[str, tuple[str, ...]]] = {
    "direct_heat_integration": {},
    "indirect_heat_integration": {
        "has no subzones": ("a site's process", "a unit"),
    },
    "total_site_heat_integration": {
        "requires a Zone of type 'Site'": (
            "region",
            "community",
            "process",
            "a site's process",
            "a unit",
            "no heating",
        ),
    },
    "all_heat_integration": {},
    "heat_exchanger_area_and_cost": {},
    "heat_recovery_dt_min": {
        "requires a Site, Process Zone, or Unit Operation": ("region", "community"),
        "exceeds the thermodynamic limit 0 kW": ("a unit", "no heating"),
    },
    "hpr_load_kinks": {
        "require a Site, Process Zone, or Unit Operation": ("region", "community"),
        "has no heat pump sink duty": _NOTHING_TO_HEAT[NONE],
    },
    "heat_pump_and_refrigeration": {**_NOTHING_TO_HEAT, _NO_MINIMUM: ("a unit",)},
    "carnot_heat_pump": {
        **_NOTHING_TO_HEAT,
        _DEARER: ("site", "segmented", "one period", "all periods", "a unit"),
        _NO_OPTIMUM: ("chocolate_factory.json",),
    },
    "vapour_compression_heat_pump": {
        **_NOTHING_TO_HEAT,
        _NO_MINIMUM: (
            "region",
            "community",
            "process",
            "a site's process",
            "phase change",
            *_SMALL_CASES,
        ),
        _NO_OPTIMUM: ("chocolate_factory.json", "pulp_mill.json"),
    },
    "mvr_heat_pump": {
        **_NOTHING_TO_HEAT,
        _NO_MINIMUM: (
            "region",
            "community",
            "process",
            "a site's process",
            "phase change",
            "chocolate_factory.json",
            "pulp_mill.json",
            *_SMALL_CASES,
        ),
        _NO_OPTIMUM: ("one period", "all periods", "a unit", "process_mvr.json"),
    },
    "carnot_refrigeration": {
        **_NOTHING_TO_COOL,
        _DEARER: _ZONAL_SITES,
        _NO_OPTIMUM: ("chocolate_factory.json",),
    },
    "vapour_compression_refrigeration": {
        **_NOTHING_TO_COOL,
        _NO_MINIMUM: _ZONAL_SITES,
        # In basic_pinch and crude_preheat_train it rejects to cooling water.
        _NO_OPTIMUM: (
            "no heating",
            *_COLD_SURPLUS,
            "Five-stream-Ciric-and-Floudas-1989.json",
            "Four-stream-Yee-and-Grossmann-1990-1.json",
            "crude_preheat_train_multiperiod.json",
        ),
    },
    "carnot_orc": {
        **_NOTHING_TO_COOL,
        **_NO_ORC_GAIN,
        "is too cold for an ORC": _COLD_SURPLUS,
    },
    "organic_rankine_cycle": {
        **_NOTHING_TO_COOL,
        **_NO_ORC_GAIN,
        "No configured ORC working fluid can evaporate": _COLD_SURPLUS,
    },
    "brayton_heat_pump": _NOT_AVAILABLE,
    "brayton_refrigeration": _NOT_AVAILABLE,
    "cogeneration": {},
    "sun_smith_cogeneration": {},
    "varbanov_small_turbine_cogeneration": {},
    "varbanov_large_turbine_cogeneration": {},
    "isentropic_cogeneration": {},
    "cogeneration_models": {},
    "exergy": {},
    "energy_transfer": {},
    "utility_placement": {
        # Row S3.4: it searches first and fails afterwards.
        "Final utility allocation differs": ("region", "community"),
        # Row S7.5, both: it fails on a process that is the whole case, and
        # does not find a unit that every other call finds.
        "Utility allocation adapter failed": ("process",),
        "was not found in this PinchProblem": ("a unit",),
    },
}
# These give a temperature difference and a list of loads, no balance to check.
NO_BALANCE = ("heat_recovery_dt_min", "hpr_load_kinks")


def _agrees(method: str, place: str, found: str) -> bool:
    """Whether ``found`` is the answer the table gives, or the usual one."""
    for words, places in TABLE[method].items():
        if place in places:
            return words in found
    return found == (UNCHECKED if method in NO_BALANCE else ADDS_UP)


@pytest.mark.parametrize("name", PLACES)
def test_every_target_adds_up_or_says_why_not(name, monkeypatch) -> None:
    give_the_searches_a_few_designs(monkeypatch)
    place = PLACES[name]
    problem = place.problem()
    several = place.period == "all"
    surprises = {}
    for method in TABLE:
        if several and not hasattr(problem.target.all_periods, method):
            continue
        found = answer(place, problem, method)
        if not _agrees(method, name, found):
            surprises[method] = found
        if found == ADDS_UP:
            drawn = {plot: plot_answer(problem, plot) for plot in PLOTS.get(method, ())}
            surprises |= {plot: a for plot, a in drawn.items() if a != "draws"}
    assert surprises == {}


@pytest.mark.parametrize(
    ("name", "method", "figure"),
    [
        ("process", "isentropic_cogeneration", "work_target"),
        ("process", "isentropic_cogeneration", "power_value_change"),
        ("process", "heat_exchanger_area_and_cost", "total_cost"),
        ("process", "exergy", "exergy_des_min"),
        ("process", "carnot_orc", "orc_total_annualized_cost_change"),
        ("process", "carnot_heat_pump", "hpr_work"),
        ("all periods", "direct_heat_integration", "utility_cost"),
        ("all periods", "vapour_compression_heat_pump", "hpr_work"),
        ("all periods", "heat_exchanger_area_and_cost", "total_cost"),
    ],
)
def test_a_figure_that_is_wrong_does_not_add_up(
    name, method, figure, monkeypatch
) -> None:
    give_the_searches_a_few_designs(monkeypatch)
    place = PLACES[name]
    problem = place.problem()
    result = place.call(problem, method)
    one = result["low"].targets[-1] if name == "all periods" else result
    setattr(one, figure, 1.5 * getattr(one, figure))
    monkeypatch.setattr(Place, "call", lambda *_: result)

    assert answer(place, problem, method) not in (ADDS_UP, UNCHECKED)


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), float("-inf")])
def test_a_cost_that_is_not_finite_does_not_add_up(cost, monkeypatch) -> None:
    place = PLACES["process"]
    problem = place.problem()
    result = place.call(problem, "heat_exchanger_area_and_cost")
    result.total_cost = cost
    monkeypatch.setattr(Place, "call", lambda *_: result)

    assert answer(place, problem, "heat_exchanger_area_and_cost") != ADDS_UP


# These take a machine or its levels, and name no zone and no period.
WITHOUT_A_PLACE = ("hpr_cycles", "hpr_performance_map", "hpr_refrigerant_screen")


def test_the_calls_about_a_machine_answer(monkeypatch) -> None:
    """The three target calls that take a machine or its levels, not a place."""
    give_the_searches_a_few_designs(monkeypatch)
    place = PLACES["site"]
    problem = place.problem()
    machine = place.call(problem, "vapour_compression_heat_pump")
    request = HprPerformanceMapRequest(
        map_id="map",
        source_temperatures=[10.0],
        sink_temperatures=[60.0],
        load_fractions=[1.0],
    )

    cycles = problem.target.hpr_cycles()
    screen = problem.target.hpr_refrigerant_screen(
        T_evap=[0.0], T_cond=[60.0], topology="parallel", refrigerants=["Ammonia"]
    )
    machine_map = problem.target.hpr_performance_map(target=machine, request=request)

    assert "vapour_compression" in {cycle.id for cycle in cycles.cycles}
    stage = screen.layouts[0].stages[0]
    assert (stage.T_evap.value, stage.T_cond.value) == (0.0, 60.0)
    assert [row.fluid for row in stage.rows] == ["Ammonia"]
    point = machine_map.points[0]
    # 95 % of the motor's power reaches the refrigerant.
    assert point.q_sink == pytest.approx(
        point.q_source + 0.95 * point.electric_power, rel=1e-6
    )


# The rest of the public plot calls, which are no figure of their own.
EXPORTS = ("catalog", "data", "export", "export_gallery")


@pytest.mark.parametrize(
    "name", ["Four-stream-Yee-and-Grossmann-1990-1.json", "all periods"]
)
def test_every_export_gives_the_targets_figures(name, tmp_path) -> None:
    place = PLACES[name]
    problem = place.problem()
    heating = _heating(place.call(problem, "direct_heat_integration"))

    reloaded = PinchProblem(problem.to_problem_json())

    assert _heating(place.call(reloaded, "direct_heat_integration")) == heating
    for metrics in (problem.metrics(), problem.report().metrics):
        found = [m.value for m in metrics if m.metric == "Hot Utility Target"]
        assert found == pytest.approx(heating)
    assert len(problem.summary_frame()) == len(heating)
    assert problem.export_excel(tmp_path).stat().st_size > 0
    assert problem.plot.export(tmp_path / "plots")
    assert problem.plot.export_gallery(tmp_path / "gallery").is_file()
    assert len(problem.plot.catalog()) == sum(
        len(s["graphs"]) for s in problem.plot.data().values()
    )


def _heating(result) -> list[float]:
    """The heating (kW) of one target, or of each period's report."""
    if isinstance(result, dict):
        return [row.Qh.value for one in result.values() for row in one.targets]
    return [result.hot_utility_target]


# By design method, what it answers where it does not add up.
DESIGN_TABLE: dict[str, dict[str, tuple[str, ...]]] = {
    # No row yet: a case file that says "options": null.
    "design_basis": {"'NoneType' object is not iterable": ("process_mvr.json",)},
    "network_record": {},
    "pinch_design": {},
    "heat_exchanger_network": {},
    "total_site_heat_exchanger_network": {
        "needs more than one process zone": (
            "process",
            "segmented process",
            "phase change process",
            "Five-stream-Ciric-and-Floudas-1989.json",
            "Four-stream-Yee-and-Grossmann-1990-1.json",
            "process_mvr.json",
            "process, all periods",
        ),
        "design that site on its own": ("region",),
    },
    "retrofit_heat_pumps": {
        _NO_OPTIMUM: (
            "Five-stream-Ciric-and-Floudas-1989.json",
            "Four-stream-Yee-and-Grossmann-1990-1.json",
        ),
    },
}
# These describe a design and make none, so there is no balance to check.
NO_NETWORK = ("design_basis", "network_record")
# A pinch design of two processes together takes seconds, a network of several
# periods needs a solver and its heat pumps take minutes; the rest are instant.
_FROM_A_PINCH_DESIGN = ("pinch_design", "heat_exchanger_network", "retrofit_heat_pumps")
NOT_RUN = {
    "site": _FROM_A_PINCH_DESIGN,
    "region": _FROM_A_PINCH_DESIGN,
    "process, all periods": _FROM_A_PINCH_DESIGN[1:],
}
DESIGN_PLACES = {
    "process": PLACES["process"],
    "segmented process": Place(lambda: level_case("Process Zone", kind="segmented")),
    "phase change process": Place(
        lambda: level_case("Process Zone", kind="phase change")
    ),
    "Five-stream-Ciric-and-Floudas-1989.json": PLACES[
        "Five-stream-Ciric-and-Floudas-1989.json"
    ],
    "Four-stream-Yee-and-Grossmann-1990-1.json": PLACES[
        "Four-stream-Yee-and-Grossmann-1990-1.json"
    ],
    "process_mvr.json": PLACES["process_mvr.json"],
    "site": PLACES["site"],
    "region": PLACES["region"],
    "process, all periods": Place(lambda: level_case("Process Zone", periods=True)),
}


@pytest.mark.synthesis
@pytest.mark.skipif("not _available('highs')", reason="needs highspy")
@pytest.mark.parametrize("name", DESIGN_PLACES)
def test_every_design_adds_up_or_says_why_not(name, monkeypatch) -> None:
    give_the_searches_a_few_designs(monkeypatch)
    problem = DESIGN_PLACES[name].problem()
    surprises = {}
    for method, answers in DESIGN_TABLE.items():
        if method in NOT_RUN.get(name, ()):
            continue
        given = [_pinch_network(problem)] if method == "retrofit_heat_pumps" else []
        found = design_answer(problem, method, *given)
        words = [w for w, places in answers.items() if name in places]
        usual = UNCHECKED if method in NO_NETWORK else ADDS_UP
        if not (words[0] in found if words else found == usual):
            surprises[method] = found
    assert surprises == {}


@pytest.mark.synthesis
@pytest.mark.skipif("not _available('highs')", reason="needs highspy")
def test_a_network_without_one_of_its_recovery_units_does_not_add_up(
    monkeypatch,
) -> None:
    problem = PLACES["process"].problem()
    network = _pinch_network(problem)
    recovery = [e for e in network.exchangers if e.kind.value == "recovery"]
    rest = tuple(e for e in network.exchangers if e is not recovery[0])
    broken = SimpleNamespace(
        selected_network=network.model_copy(update={"exchangers": rest})
    )
    monkeypatch.setattr(type(problem.design), "pinch_design", lambda *_, **__: broken)

    found = design_answer(problem, "pinch_design")

    assert recovery[0].source_stream in found
    assert recovery[0].sink_stream in found


def _pinch_network(problem):
    """A network for the calls that start from one."""
    return problem.design.pinch_design(
        options={"HENS_DT_CONT_MULTIPLIERS": [1.0]}
    ).selected_network


# These solve an optimisation problem at every place.
WITH_A_SOLVER = (
    "thermal_derivative",
    "network_evolution",
    "optimise_duties",
    "retrofit",
)


@pytest.mark.solver
@pytest.mark.synthesis
@pytest.mark.skipif("not _available('highs')", reason="needs highspy")
@pytest.mark.skipif("not _available('ipopt-pyomo')", reason="needs the ipopt binary")
@pytest.mark.parametrize("method", WITH_A_SOLVER)
def test_every_design_with_a_solver_adds_up(method) -> None:
    problem = PLACES["process"].problem()

    assert design_answer(problem, method, _pinch_network(problem)) == ADDS_UP


def _available(backend: str) -> bool:
    try:
        require_solver_backend(backend)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def test_the_table_names_every_public_call() -> None:
    """A new public method needs a line above before it can pass."""
    figures = {plot for plots in PLOTS.values() for plot in plots}
    plots = {name for name in dir(PinchProblem().plot) if not name.startswith("_")}

    assert {*TABLE, *WITHOUT_A_PLACE} == set(catalog_method_names("target"))
    assert {*DESIGN_TABLE, *WITH_A_SOLVER} == set(catalog_method_names("design"))
    assert {*figures, *EXPORTS} == plots
