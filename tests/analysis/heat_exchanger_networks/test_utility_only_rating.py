"""A one-sided process's design can be rated and retrofitted.

Review finding 76 (E-HEN-16): a process with only hot (or only cold)
streams designs its utility-only network without a solver, but a rating or
a retrofit of that network built solver arrays, which need both sides, and
failed with "prepared PinchProblem must contain hot and cold streams". With
nothing to recover, its duties are its streams': a rating returns the
network as it stands, checked against its installed areas, and a retrofit
has the network alone as its base.
"""

from __future__ import annotations

from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
    _problem,
    _stream,
)


def _coolers_only():
    return _problem(
        [_stream("H1", 120.0, 40.0, 400.0), _stream("H2", 90.0, 30.0, 300.0)]
    )


def test_a_coolers_only_design_rates_to_itself():
    network = _coolers_only().design.heat_exchanger_network().selected_network

    rated = (
        _coolers_only()
        .design.optimise_duties(network, objective="rating")
        .selected_network
    )

    assert rated.total_annual_cost == network.total_annual_cost


def test_a_coolers_only_design_is_its_own_retrofit_base():
    network = _coolers_only().design.heat_exchanger_network().selected_network

    result = _coolers_only().design.retrofit(network, max_modifications=2)

    assert len(result.frontier) == 1
    assert result.frontier[0].network.utility_cost == network.utility_cost


def test_a_reloaded_design_with_too_little_area_fails_its_rating():
    # Review of #695: a network read from JSON keeps no stream data, so the
    # shortcut checked nothing against the problem, and a cooler cut to a
    # tenth of its area was rated as it stood.
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    network = _coolers_only().design.heat_exchanger_network().selected_network
    first, *rest = network.exchangers
    shrunk = network.model_copy(
        update={
            "exchangers": (
                first.model_copy(
                    update={"area": first.area / 10, "segment_area_contributions": ()}
                ),
                *rest,
            )
        }
    )
    reloaded = HeatExchangerNetwork.model_validate_json(shrunk.model_dump_json())

    with pytest.raises(WorkflowContractError, match="area"):
        _coolers_only().design.optimise_duties(reloaded, objective="rating")


def test_a_cap_a_one_sided_network_cannot_meet_fails():
    # Review of #695: the shortcut dropped the request, so a coolers-only
    # network carrying 700 kW came back for max_cold_utility=0.
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )

    network = _coolers_only().design.heat_exchanger_network().selected_network

    with pytest.raises(WorkflowContractError, match="cold_utility load"):
        _coolers_only().design.optimise_duties(
            network, objective="area", max_cold_utility=0.0
        )


def test_an_approach_a_one_sided_network_does_not_keep_fails():
    # Review of #695: a minimum approach asked of a one-sided network was
    # not checked.
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )

    network = _coolers_only().design.heat_exchanger_network().selected_network

    with pytest.raises(WorkflowContractError, match="approaches to"):
        _coolers_only().design.optimise_duties(network, min_approach_temperature=200.0)


def test_a_reloaded_design_with_too_little_area_is_refused_by_retrofit():
    # Review of #695: the retrofit's one-sided result checked the network
    # against its own (here absent) stream data, not the problem's.
    import pytest

    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    network = _coolers_only().design.heat_exchanger_network().selected_network
    first, *rest = network.exchangers
    shrunk = network.model_copy(
        update={
            "exchangers": (
                first.model_copy(
                    update={"area": first.area / 10, "segment_area_contributions": ()}
                ),
                *rest,
            )
        }
    )
    reloaded = HeatExchangerNetwork.model_validate_json(shrunk.model_dump_json())

    with pytest.raises(ValueError, match="area"):
        _coolers_only().design.retrofit(reloaded, max_modifications=1)


def _two_period_coolers():
    return _problem(
        [_stream("H1", 120.0, 40.0, [400.0, 200.0])],
        {"PROBLEM_PERIOD_IDS": ["base", "peak"]},
    )


def test_a_one_period_network_does_not_rate_a_two_period_problem():
    # Codex on #695: comparing period states with zip(strict=False) checked
    # only the periods both had, so a one-period design passed against a
    # problem of two and was returned with one period alone.
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )

    network = (
        _problem([_stream("H1", 120.0, 40.0, 400.0)])
        .design.heat_exchanger_network()
        .selected_network
    )

    with pytest.raises(WorkflowContractError, match="periods"):
        _two_period_coolers().design.optimise_duties(network, objective="rating")


def test_a_one_sided_retrofit_reports_the_weighted_utility_load():
    # Codex on #695: the result summed each exchanger's peak duty, 400 kW
    # for a cooler of 400 and 200 kW in two equal periods, where the
    # network and an ordinary retrofit report the weighted 300 kW.
    import pytest

    problem = _two_period_coolers()
    network = problem.design.heat_exchanger_network().selected_network

    base = _two_period_coolers().design.retrofit(network).frontier[0]

    assert base.cold_utility == pytest.approx(
        network.summary_metrics["cold_utility_load"], rel=1e-9
    )


def test_a_rating_takes_the_current_problems_temperatures():
    # Codex on #695: with the same duty and new temperatures (120 to 110 C
    # in place of 120 to 100 C, one hot-water cooler either way), the old
    # states passed and the rated cooler kept its 100 C outlet. The states
    # are now the problem's own.
    import pytest

    old = _problem([_stream("H1", 120.0, 100.0, 400.0)])
    new = _problem([_stream("H1", 120.0, 110.0, 400.0)])
    network = old.design.heat_exchanger_network().selected_network
    wanted = (
        _problem([_stream("H1", 120.0, 110.0, 400.0)])
        .design.heat_exchanger_network()
        .selected_network
    )

    rated = new.design.optimise_duties(network, objective="rating").selected_network

    outlets = [e.period_states[0].source_outlet_temperature for e in rated.exchangers]
    assert outlets == pytest.approx(
        [e.period_states[0].source_outlet_temperature for e in wanted.exchangers]
    )


def test_an_approach_inside_an_exchanger_is_checked(monkeypatch):
    # Codex on #695: on a segmented stream against a sliding utility the
    # closest approach can be inside the exchanger; only the ends were read.
    # Here the problem's cooler has 30 K at both ends and 8 K at an inner
    # slice boundary.
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks import utility_only
    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )
    from OpenPinch.domain.heat_exchanger_area import HeatExchangerAreaSlice

    problem = _problem([_stream("H1", 120.0, 100.0, 400.0)])
    network = problem.design.heat_exchanger_network().selected_network
    reference = utility_only.utility_only_network(
        _problem([_stream("H1", 120.0, 100.0, 400.0)])
    )
    (cooler,) = reference.exchangers

    def piece(hot_in, hot_out, cold_in, cold_out):
        return HeatExchangerAreaSlice(
            period="0",
            hot_segment_identity="H1",
            cold_segment_identity="HW",
            duty=200.0,
            hot_inlet_temperature=hot_in,
            hot_outlet_temperature=hot_out,
            cold_inlet_temperature=cold_in,
            cold_outlet_temperature=cold_out,
            hot_htc=1.0,
            cold_htc=1.0,
            overall_htc=0.5,
            lmtd=200.0 / (0.5 * cooler.area / 2),
            area=cooler.area / 2,
        )

    sliced = cooler.model_copy(
        update={
            "segment_area_contributions": (
                piece(393.15, 383.15, 353.15, 363.15),
                piece(383.15, 373.15, 343.15, 375.15),
            )
        }
    )
    monkeypatch.setattr(
        utility_only,
        "utility_only_network",
        lambda _problem, held: reference.model_copy(update={"exchangers": (sliced,)}),
    )

    with pytest.raises(WorkflowContractError, match="approaches to 8"):
        problem.design.optimise_duties(network, min_approach_temperature=15.0)


def test_a_requested_approach_is_recorded_on_the_checked_network():
    # Codex on #695: the solved path records a given minimum approach as
    # summary_metrics["approach_temperature"], which later ratings read; the
    # one-sided shortcut kept the network's old one.
    network = _coolers_only().design.heat_exchanger_network().selected_network

    checked = (
        _coolers_only()
        .design.optimise_duties(network, min_approach_temperature=5.0)
        .selected_network
    )

    assert checked.summary_metrics["approach_temperature"] == 5.0
