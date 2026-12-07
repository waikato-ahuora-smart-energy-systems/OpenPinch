"""Tests for OpenPinch-native heat exchanger network domain objects."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import OpenPinch.analysis.heat_exchanger_networks.controllability as controllability
import OpenPinch.presentation.network_grid.service as grid_diagram
from OpenPinch.domain.enums import (
    HeatExchangerKind,
    StreamID,
)
from OpenPinch.domain.enums import (
    HeatExchangerNetworkLabel as HeatExchangerNetworkLabel,
)
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState


def _recovery_exchanger(
    source: str = "H1",
    sink: str = "C1",
    *,
    stage: int = 1,
    duty: float = 100.0,
    period_states: tuple[HeatExchangerPeriodState, ...] | None = None,
) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"{source}-{sink}-{stage}",
        kind=HeatExchangerKind.RECOVERY,
        source_stream=source,
        sink_stream=sink,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=stage,
        period_states=period_states
        or (
            HeatExchangerPeriodState(
                period_id="base",
                period_idx=0,
                duty=duty,
                approach_temperatures=(12.0, 8.0),
                source_inlet_temperature=180.0,
                source_outlet_temperature=120.0,
                sink_inlet_temperature=60.0,
                sink_outlet_temperature=110.0,
            ),
        ),
        area=25.0,
        capital_cost=5000.0,
        solver_metadata={"array": "Q_r", "i": 0, "j": 0, "k": stage - 1},
    )


def _hot_utility_exchanger() -> HeatExchanger:
    return HeatExchanger(
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream="Steam",
        sink_stream="C1",
        source_stream_role=StreamID.Utility,
        sink_stream_role=StreamID.Process,
        period_states=(
            HeatExchangerPeriodState(period_id="base", period_idx=0, duty=30.0),
        ),
        area=8.0,
    )


def _cold_utility_exchanger() -> HeatExchanger:
    return HeatExchanger(
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream="H1",
        sink_stream="CoolingWater",
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Utility,
        period_states=(
            HeatExchangerPeriodState(period_id="base", period_idx=0, duty=20.0),
        ),
        area=5.0,
    )


def test_heat_exchanger_serialization_round_trip_excludes_solver_metadata():
    exchanger = _recovery_exchanger()

    round_tripped = HeatExchanger.model_validate_json(exchanger.model_dump_json())

    assert exchanger.state().source_mid_temperature == pytest.approx(150.0)
    assert exchanger.state().sink_mid_temperature == pytest.approx(85.0)
    assert round_tripped == exchanger.model_copy(
        update={"solver_metadata": {}, "source_metadata": {}}
    )
    assert "solver_metadata" not in exchanger.model_dump()
    assert "source_metadata" not in exchanger.model_dump()


def test_heat_exchanger_python_dump_is_json_safe() -> None:
    payload = json.loads(json.dumps(_recovery_exchanger().model_dump()))

    assert payload["source_stream_role"] == "Process"
    assert payload["sink_stream_role"] == "Process"


def test_heat_exchanger_rejects_retired_scalar_operating_fields():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        HeatExchanger(
            kind=HeatExchangerKind.HOT_UTILITY,
            source_stream="Steam",
            sink_stream="C1",
            source_stream_role=StreamID.Utility,
            sink_stream_role=StreamID.Process,
            period_states=(
                HeatExchangerPeriodState(
                    period_id="base",
                    period_idx=0,
                    duty=10.0,
                ),
            ),
            duty=10.0,
        )


def test_heat_exchanger_does_not_infer_mid_temperature_from_one_endpoint():
    exchanger = HeatExchanger(
        exchanger_id="partial-midpoints",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream="C1",
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=1,
        period_states=(
            HeatExchangerPeriodState(
                period_id="base",
                period_idx=0,
                duty=100.0,
                source_inlet_temperature=180.0,
                sink_outlet_temperature=110.0,
            ),
        ),
    )

    assert exchanger.state().source_mid_temperature is None
    assert exchanger.state().sink_mid_temperature is None

    exchanger.period_states[0].source_outlet_temperature = 120.0

    assert exchanger.state().source_mid_temperature == pytest.approx(150.0)


def test_heat_exchanger_direction_semantics_are_enforced():
    with pytest.raises(ValidationError, match="recovery exchangers"):
        HeatExchanger(
            kind=HeatExchangerKind.RECOVERY,
            source_stream="Steam",
            sink_stream="C1",
            source_stream_role=StreamID.Utility,
            sink_stream_role=StreamID.Process,
            stage=1,
            period_states=(
                HeatExchangerPeriodState(period_id="base", period_idx=0, duty=10.0),
            ),
        )

    for role in (StreamID.Unassigned, "process"):
        with pytest.raises(ValidationError):
            HeatExchanger(
                kind=HeatExchangerKind.RECOVERY,
                source_stream="H1",
                sink_stream="C1",
                source_stream_role=role,
                sink_stream_role=StreamID.Process,
                stage=1,
                period_states=(
                    HeatExchangerPeriodState(period_id="base", period_idx=0, duty=10.0),
                ),
            )

    with pytest.raises(ValidationError, match="recovery exchangers must include"):
        HeatExchanger(
            kind=HeatExchangerKind.RECOVERY,
            source_stream="H1",
            sink_stream="C1",
            source_stream_role=StreamID.Process,
            sink_stream_role=StreamID.Process,
            period_states=(
                HeatExchangerPeriodState(period_id="base", period_idx=0, duty=10.0),
            ),
        )


@pytest.mark.parametrize(
    ("kind", "source_role", "sink_role"),
    [
        (HeatExchangerKind.RECOVERY, StreamID.Process, StreamID.Process),
        (HeatExchangerKind.HOT_UTILITY, StreamID.Utility, StreamID.Process),
        (HeatExchangerKind.COLD_UTILITY, StreamID.Process, StreamID.Utility),
    ],
)
def test_runtime_endpoint_roles_use_canonical_stream_ids(
    kind: HeatExchangerKind,
    source_role: StreamID,
    sink_role: StreamID,
) -> None:
    exchanger = HeatExchanger(
        kind=kind,
        source_stream="source",
        sink_stream="sink",
        source_stream_role=source_role,
        sink_stream_role=sink_role,
        stage=1 if kind is HeatExchangerKind.RECOVERY else None,
        period_states=(
            HeatExchangerPeriodState(period_id="base", period_idx=0, duty=10.0),
        ),
    )

    assert exchanger.model_dump(mode="json")["source_stream_role"] == source_role.value
    assert exchanger.model_dump(mode="json")["sink_stream_role"] == sink_role.value


def test_heat_exchanger_validators_reject_invalid_edge_values():
    assert HeatExchanger._validate_identity(None) is None
    assert HeatExchangerPeriodState._validate_finite_temperature(None) is None

    with pytest.raises(ValidationError, match="non-empty strings"):
        _recovery_exchanger(source=" ")
    with pytest.raises(ValidationError, match="positive integer"):
        _recovery_exchanger(stage=0)
    with pytest.raises(ValidationError, match="finite and non-negative"):
        HeatExchangerPeriodState(period_id="base", period_idx=0, duty=-1.0)
    with pytest.raises(ValidationError, match="temperatures must be finite"):
        HeatExchangerPeriodState(
            period_id="base",
            period_idx=0,
            duty=10.0,
            source_inlet_temperature=float("inf"),
        )
    with pytest.raises(ValidationError, match="approach temperatures"):
        HeatExchangerPeriodState(
            period_id="base",
            period_idx=0,
            duty=10.0,
            approach_temperatures=(-1.0,),
        )
    with pytest.raises(ValidationError, match="split fractions"):
        HeatExchangerPeriodState(
            period_id="base",
            period_idx=0,
            duty=10.0,
            source_split_fraction=1.1,
        )
    with pytest.raises(ValidationError, match="must be distinct"):
        _recovery_exchanger(source="H1", sink="H1")


def test_heat_exchanger_network_validators_reject_invalid_metadata():
    with pytest.raises(ValidationError, match="non-empty strings"):
        HeatExchangerNetwork(run_id=" ")
    with pytest.raises(ValidationError, match="positive integer"):
        HeatExchangerNetwork(stage_count=0)
    with pytest.raises(ValidationError, match="must be finite"):
        HeatExchangerNetwork(objective_value=float("inf"))
    with pytest.raises(ValidationError, match="summary metric names"):
        HeatExchangerNetwork(summary_metrics={"": 1.0})
    with pytest.raises(ValidationError, match="summary metric values"):
        HeatExchangerNetwork(summary_metrics={"cost": float("inf")})


@pytest.mark.parametrize(
    "field", ["objective_value", "total_annual_cost", "utility_cost"]
)
@pytest.mark.parametrize("value", [-1e-5, -91200.4])
def test_a_network_cost_may_be_negative(field, value):
    """A site network's net utility cost, and so its objective and total
    annual cost, is negative where steam credits exceed purchases, and
    within solver noise of zero where they balance."""
    network = HeatExchangerNetwork(**{field: value})

    assert getattr(network, field) == value


def test_a_network_capital_cost_stays_non_negative():
    with pytest.raises(ValidationError, match="finite and non-negative"):
        HeatExchangerNetwork(capital_cost=-1.0)
    with pytest.raises(ValidationError, match="finite"):
        HeatExchangerNetwork(utility_cost=float("nan"))


def test_network_services_accept_domain_network(monkeypatch):
    network = HeatExchangerNetwork(exchangers=(_recovery_exchanger(),))
    calls = {}

    def fake_build_grid_diagram(target_network, **kwargs):
        calls["grid_network"] = target_network
        calls["grid_kwargs"] = kwargs
        return {"grid": "ok"}

    def fake_quantify(target_network, **kwargs):
        calls["controllability_network"] = target_network
        calls["controllability_kwargs"] = kwargs
        return {"rank": 1}

    monkeypatch.setattr(grid_diagram, "build_grid_diagram", fake_build_grid_diagram)
    monkeypatch.setattr(
        controllability,
        "quantify_heat_exchanger_network_controllability",
        fake_quantify,
    )

    assert grid_diagram.build_grid_diagram(
        network,
        period_id=network.resolve_period_id(),
    ) == {"grid": "ok"}
    assert controllability.quantify_heat_exchanger_network_controllability(
        network,
        period_id=network.resolve_period_id(),
        mode="steady",
    ) == {"rank": 1}
    assert calls["grid_network"] is network
    assert calls["grid_kwargs"] == {
        "period_id": "base",
    }
    assert calls["controllability_network"] is network
    assert calls["controllability_kwargs"] == {
        "mode": "steady",
        "period_id": "base",
    }


def test_heat_exchanger_network_labelled_access_and_totals():
    network = HeatExchangerNetwork(
        exchangers=(
            _recovery_exchanger(),
            _hot_utility_exchanger(),
            _cold_utility_exchanger(),
        ),
        run_id="run-1",
        task_id="task-1",
        stage_count=2,
        objective_value=12345.0,
        solver_axis_metadata={
            "hot_process_streams": {"H1": 2},
            "cold_process_streams": {"C1": 1},
        },
    )

    assert (
        network.exchanger_between(
            source_stream="H1",
            sink_stream="C1",
            stage=1,
        )
        == network.exchangers[0]
    )
    assert network.labelled_value(
        HeatExchangerNetworkLabel.RECOVERY_DUTY,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
    ) == pytest.approx(100.0)
    assert network.labelled_value(
        HeatExchangerNetworkLabel.HOT_RECOVERY_OUTLET_TEMPERATURE,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
    ) == pytest.approx(120.0)
    assert network.labelled_value(
        HeatExchangerNetworkLabel.MATCH_ACTIVE,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
    )
    assert network.total_duty(kind=HeatExchangerKind.RECOVERY) == pytest.approx(100.0)
    assert network.total_duty(stream="H1") == pytest.approx(120.0)
    assert network.total(
        HeatExchangerNetworkLabel.HOT_UTILITY_DUTY, stream="C1"
    ) == pytest.approx(30.0)
    assert network.total(HeatExchangerNetworkLabel.RECOVERY_AREA) == pytest.approx(25.0)
    assert network.total_area(kind="cold_utility") == pytest.approx(5.0)
    assert network.labelled_value(
        HeatExchangerNetworkLabel.RECOVERY_AREA,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
    ) == pytest.approx(25.0)
    assert network.labelled_value(
        HeatExchangerNetworkLabel.COLD_RECOVERY_OUTLET_TEMPERATURE,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
    ) == pytest.approx(110.0)
    assert network.labelled_value(
        HeatExchangerNetworkLabel.MATCH_ALLOWED,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
    )
    assert (
        network.labelled_value(
            HeatExchangerNetworkLabel.RECOVERY_DUTY,
            source_stream="missing",
            sink_stream="C1",
        )
        is None
    )
    assert len(network.exchangers_involving_stream("C1")) == 2
    assert len(network.exchangers_involving_stream("missing")) == 0
    assert network.exchanger_between(source_stream="missing", sink_stream="C1") is None
    assert "solver_axis_metadata" not in network.model_dump()


def test_multiperiod_queries_require_explicit_period_identity():
    exchanger = _recovery_exchanger(
        period_states=(
            HeatExchangerPeriodState(
                period_id="base",
                period_idx=0,
                duty=0.0,
                active=False,
                source_inlet_temperature=180.0,
                source_outlet_temperature=180.0,
                sink_inlet_temperature=60.0,
                sink_outlet_temperature=60.0,
            ),
            HeatExchangerPeriodState(
                period_id="peak",
                period_idx=1,
                duty=125.0,
                active=True,
                approach_temperatures=(15.0, 10.0),
                source_split_fraction=0.5,
                sink_split_fraction=0.4,
                source_inlet_temperature=190.0,
                source_outlet_temperature=130.0,
                sink_inlet_temperature=70.0,
                sink_outlet_temperature=120.0,
            ),
        )
    )
    network = HeatExchangerNetwork(exchangers=(exchanger,))

    assert (
        HeatExchanger.model_validate_json(exchanger.model_dump_json()).model_dump()
        == exchanger.model_dump()
    )
    assert exchanger.state("peak").duty == pytest.approx(125.0)
    assert exchanger.state("peak").source_split_fraction == pytest.approx(0.5)
    assert exchanger.state("peak").sink_split_fraction == pytest.approx(0.4)
    assert network.total_duty(period_id="base") == pytest.approx(0.0)
    assert network.total_duty(period_id="peak") == pytest.approx(125.0)
    assert network.labelled_value(
        HeatExchangerNetworkLabel.MATCH_ACTIVE,
        source_stream="H1",
        sink_stream="C1",
        stage=1,
        period_id="peak",
    )
    with pytest.raises(ValueError, match="period_id is required"):
        exchanger.state()
    with pytest.raises(ValueError, match="period_id is required"):
        network.total_duty()
    # Area has no period: it totals without one (review finding 76).
    assert network.total_area(active_only=False) == network.total_area(
        period_id="peak", active_only=False
    )
    assert network.total("recovery_area") == network.total(
        "recovery_area", period_id="peak"
    )
    with pytest.raises(ValueError, match="period_id is required"):
        grid_diagram.build_grid_diagram(network)
    with pytest.raises(ValueError, match="period_id is required"):
        controllability.quantify_heat_exchanger_network_controllability(network)


def test_period_states_reject_out_of_order_or_duplicate_identities():
    with pytest.raises(ValidationError, match="ordered by contiguous period_idx"):
        _recovery_exchanger(
            period_states=(
                HeatExchangerPeriodState(period_id="peak", period_idx=1, duty=1.0),
            )
        )

    with pytest.raises(ValidationError, match="same ordered period_ids"):
        HeatExchangerNetwork(
            exchangers=(
                _recovery_exchanger("H1", "C1"),
                _recovery_exchanger(
                    "H2",
                    "C2",
                    period_states=(
                        HeatExchangerPeriodState(
                            period_id="peak", period_idx=0, duty=2.0
                        ),
                    ),
                ),
            )
        )
    with pytest.raises(ValidationError, match="unique period_id"):
        _recovery_exchanger(
            period_states=(
                HeatExchangerPeriodState(period_id="base", period_idx=0, duty=1.0),
                HeatExchangerPeriodState(period_id="base", period_idx=1, duty=2.0),
            )
        )


def test_heat_exchanger_network_rejects_ambiguous_or_incompatible_labels():
    duplicate_network = HeatExchangerNetwork(
        exchangers=(
            _recovery_exchanger("H1", "C1", stage=1, duty=100.0),
            _recovery_exchanger("H1", "C1", stage=1, duty=80.0),
        )
    )
    with pytest.raises(ValueError, match="multiple exchangers"):
        duplicate_network.exchanger_between(source_stream="H1", sink_stream="C1")

    network = HeatExchangerNetwork(exchangers=(_hot_utility_exchanger(),))
    with pytest.raises(ValueError, match="label cannot be used"):
        network.total(
            HeatExchangerNetworkLabel.RECOVERY_DUTY, kind=HeatExchangerKind.HOT_UTILITY
        )
    with pytest.raises(ValueError, match="only valid for recovery"):
        network.labelled_value(
            HeatExchangerNetworkLabel.HOT_RECOVERY_OUTLET_TEMPERATURE,
            source_stream="Steam",
            sink_stream="C1",
            kind=HeatExchangerKind.HOT_UTILITY,
        )
    with pytest.raises(ValueError, match="not a numeric total label"):
        network.total(HeatExchangerNetworkLabel.MATCH_ACTIVE)


def test_heat_exchanger_network_totals_honour_active_stream_stage_and_none_values():
    inactive = _recovery_exchanger("H2", "C2", stage=2, duty=80.0)
    inactive.period_states[0].active = False
    no_area = _recovery_exchanger("H3", "C3", stage=3, duty=10.0)
    no_area.area = None
    network = HeatExchangerNetwork(
        exchangers=(_recovery_exchanger("H1", "C1"), inactive, no_area)
    )

    assert network.total_duty(active_only=True) == pytest.approx(110.0)
    assert network.total_duty(active_only=False) == pytest.approx(190.0)
    assert network.total_duty(stage=2, active_only=False) == pytest.approx(80.0)
    assert network.total_duty(stream="H2", active_only=True) == pytest.approx(0.0)
    assert network.total_area(active_only=False) == pytest.approx(50.0)


def test_network_serialization_round_trip_preserves_public_result_fields():
    network = HeatExchangerNetwork(
        exchangers=(_recovery_exchanger(),),
        run_id="run-1",
        task_id="task-1",
        summary_metrics={"recovery_units": 1, "verified": True},
        solver_axis_metadata={"hot_process_streams": {"H1": 0}},
    )

    round_tripped = HeatExchangerNetwork.model_validate_json(network.model_dump_json())

    assert round_tripped.model_dump() == network.model_dump()
    assert round_tripped.summary_metrics == {"recovery_units": 1, "verified": True}


def test_labelled_access_is_stable_when_solver_axes_and_rows_reorder():
    first = HeatExchangerNetwork(
        exchangers=(
            _recovery_exchanger("H1", "C1", stage=1, duty=100.0),
            _recovery_exchanger("H2", "C2", stage=2, duty=80.0),
        ),
        solver_axis_metadata={
            "hot_process_streams": {"H1": 0, "H2": 1},
            "cold_process_streams": {"C1": 0, "C2": 1},
            "stages": {"1": 0, "2": 1},
        },
    )
    reordered = HeatExchangerNetwork(
        exchangers=(
            _recovery_exchanger("H2", "C2", stage=2, duty=80.0),
            _recovery_exchanger("H1", "C1", stage=1, duty=100.0),
        ),
        solver_axis_metadata={
            "hot_process_streams": {"H2": 0, "H1": 1},
            "cold_process_streams": {"C2": 0, "C1": 1},
            "stages": {"2": 0, "1": 1},
        },
    )

    for network in (first, reordered):
        assert network.labelled_value(
            HeatExchangerNetworkLabel.RECOVERY_DUTY,
            source_stream="H1",
            sink_stream="C1",
            stage=1,
        ) == pytest.approx(100.0)
        assert network.total_duty(stream="H2") == pytest.approx(80.0)
