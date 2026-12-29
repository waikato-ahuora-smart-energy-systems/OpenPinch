"""A machine that ends inside the range of a site's main.

Hot oil, hot water or a steam main written with a wide band runs over a range of
temperatures. A condenser part way along it serves the colder part, and what it
leaves is that main's to serve, at that main's price.
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from tests.support.search import give_heat_pump_design


def _stream(name, supply, target, heat, zone) -> dict:
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


_STEAM = _utility("Steam", "Hot", 200.0, 199.9, 60.0)
_OIL = _utility("Oil", "Hot", 130.0, 120.0, 40.0)
_HOT_WATER = _utility("Hot water", "Both", 60.0, 45.0, 0.5)
_COOLING_WATER = _utility("Cooling water", "Cold", 20.0, 30.0, 5.0)
_MAINS = (_STEAM, _OIL, _HOT_WATER, _COOLING_WATER)


def _site_machine(
    monkeypatch,
    point,
    *,
    load=1.0,
    start=80.0,
    to=100.0,
    cooled=50.0,
    others=(),
    streams=None,
    mains=_MAINS,
    **options,
):
    """The Carnot heat pump at ``point`` on a site that wants 1,000 kW from ``start``
    to ``to`` (degC) from hot oil at 40 $/MWh, between 130 and 120 degC, and has
    steam at 60 beside it, or has other ``mains``. Its waste heat is ``cooled``
    from 70 degC, and it can have ``others`` of its streams, or its own
    ``streams`` alone."""
    give_heat_pump_design(monkeypatch, point)
    problem = PinchProblem(
        {
            "streams": streams
            or [
                _stream("Waste heat", 70.0, cooled, 1500.0, "P"),
                _stream("Load", start, to, 1000.0, "Q"),
                *others,
            ],
            "utilities": list(mains),
            "options": {
                "COSTING_HPR_ELE_PRICE": 60.0,
                "HPR_OBJECTIVE": "total_annualised_cost",
            }
            | options,
        },
        project_name="Works",
    )
    target = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_fraction=load, condensers=1, evaporators=1
    )
    return problem, target


def test_a_main_serves_what_a_condenser_leaves_in_its_range(monkeypatch):
    # At 135.6 degC, 11 K of them approaches, the condenser gives 480 kW to the
    # oil up to 124.6. The steam served 20 of the 520 kW left.
    _, target = _site_machine(monkeypatch, (0.08, 0.2, 0.5))

    delivered = sum(float(s.heat_flow) for s in target.hpr_hot_streams)
    bought = {u.name: float(u.heat_flow) for u in target.hot_utilities}
    assert delivered == pytest.approx(480.0)
    assert (bought["Oil"], bought["Steam"]) == pytest.approx((520.0, 0.0), abs=1e-3)


# A level of the machine at 130.4 degC, 16 K of approaches, serves a load up to
# 114.4 and leaves 560 kW of the oil, 314 of it hotter than the level. A load from
# 110 to 118 wants 450 kW above that.
_PART_WAY = (0.12, 0.2, 1.0)
_CLOSE = {"start": 110.0, "to": 118.0}


def test_a_machine_part_way_along_a_main_is_warned_of(monkeypatch):
    # What it leaves is taken as spread over the oil's range. The process that runs
    # close beside the oil needs the dearer steam for some of it.
    with pytest.warns(UserWarning, match="part way along Oil.*may need Steam"):
        _site_machine(monkeypatch, _PART_WAY, **_CLOSE)


def test_a_shared_machine_part_way_along_a_main_is_warned_of(monkeypatch):
    with pytest.warns(UserWarning, match="part way along Oil.*may need Steam"):
        _site_machine(
            monkeypatch,
            _PART_WAY,
            **_CLOSE,
            PROBLEM_PERIOD_IDS=["day", "night"],
            HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True,
        )


# The evaporator at 50 degC takes the hot water's heat down to 56.
@pytest.mark.parametrize(
    ("point", "message"),
    [
        pytest.param(
            _PART_WAY, "along Oil, which runs over 10 K.*need Steam for", id="condenser"
        ),
        pytest.param(
            (0.12, 0.8, 0.5),
            "along Hot water, which runs over 15 K.*need Cooling water for",
            id="evaporator",
        ),
    ],
)
def test_the_warning_names_the_main_in_any_order_of_the_case(
    monkeypatch, point, message
):
    with pytest.warns(UserWarning, match=message):
        _site_machine(monkeypatch, point, mains=_MAINS[::-1], **_CLOSE)


@pytest.mark.parametrize(
    "steam",
    [
        pytest.param((), id="no other main"),
        pytest.param((_STEAM | {"maximum_heat_flow": 100.0},), id="a limited main"),
    ],
)
def test_the_default_utility_may_be_needed_where_no_main_can_give_it_all(
    monkeypatch, steam
):
    # At its 200 $/MWh, so this is the worst of the cases.
    with pytest.warns(UserWarning, match="along Oil.*the default hot utility for"):
        _site_machine(monkeypatch, _PART_WAY, mains=(*steam, *_MAINS[1:]), **_CLOSE)


def test_the_oil_that_loses_its_coldest_user_is_warned_of(monkeypatch):
    # Without a machine the oil gives the washer its colder half and the dryer 700
    # kW, for the limited steam. The condenser at 136 degC serves the washer, and
    # no process is left for that half: the dryer needs 800 kW of the dear steam,
    # and the target has 300.
    low_steam = _utility("Low steam", "Hot", 120.0, 119.9, 20.0)
    with pytest.warns(UserWarning, match="part way along Oil.*may need Steam"):
        _site_machine(
            monkeypatch,
            (0.4, 0.2, 1.0),
            load=0.8,
            streams=[
                _stream("Waste heat", 95.0, 75.0, 2500.0, "P"),
                _stream("Washer", 60.0, 80.0, 900.0, "Q"),
                _stream("Dryer", 125.0, 155.0, 800.0, "Q"),
            ],
            mains=(
                _STEAM,
                _utility("Oil", "Hot", 160.0, 90.0, 40.0),
                low_steam | {"maximum_heat_flow": 0.0},
                _COOLING_WATER,
            ),
            COSTING_HPR_ELE_PRICE=30.0,
            HPR_OBJECTIVE="operating_cost",
        )


def test_the_oil_that_loses_every_user_is_warned_of(monkeypatch):
    # The condenser at 121.5 degC takes the washer's 600 kW off the oil, and with
    # it the last of the oil. The dryer wants 300 kW from 120 degC, which only the
    # dear steam can give: the target has 171 of it, as beside the oil.
    low_steam = _utility("Low steam", "Hot", 110.0, 109.9, 20.0)
    medium_steam = _utility("Medium steam", "Hot", 130.0, 129.9, 30.0)
    with pytest.warns(UserWarning, match="part way along Oil.*may need Steam"):
        _, target = _site_machine(
            monkeypatch,
            (0.05, 0.2, 1.0),
            load=0.5,
            streams=[
                _stream("Waste heat", 95.0, 80.0, 1500.0, "P"),
                _stream("Washer", 60.0, 80.0, 900.0, "Q"),
                _stream("Dryer", 120.0, 150.0, 300.0, "Q"),
            ],
            mains=(
                _STEAM,
                medium_steam | {"maximum_heat_flow": 300.0},
                _utility("Oil", "Hot", 160.0, 90.0, 40.0),
                low_steam | {"maximum_heat_flow": 600.0},
                _COOLING_WATER,
            ),
            COSTING_HPR_ELE_PRICE=30.0,
            HPR_AMBIENT_AIR_ENABLED=False,
            HPR_DT_CONT=2.0,
            HPR_OBJECTIVE="operating_cost",
        )
    bought = {u.name: float(u.heat_flow) for u in target.hot_utilities}
    assert bought["Oil"] == pytest.approx(0.0, abs=1e-6)


_LIMITED_MAINS = {
    "streams": [
        _stream("Waste heat", 95.0, 75.0, 2000.0, "P"),
        _stream("Washer", 60.0, 80.0, 1000.0, "Q"),
        _stream("Dryer", 120.0, 150.0, 1000.0, "R"),
    ],
    "mains": [
        _STEAM,
        _utility("Medium steam", "Hot", 165.0, 164.9, 45.0)
        | {"maximum_heat_flow": 100.0},
        _utility("Oil", "Hot", 180.0, 100.0, 40.0),
        _utility("Low steam", "Hot", 120.0, 100.0, 20.0) | {"maximum_heat_flow": 300.0},
        _COOLING_WATER,
    ],
    "HPR_DT_CONT": 2.0,
    "HPR_AMBIENT_AIR_ENABLED": False,
    "COSTING_HPR_ELE_PRICE": 30.0,
    "HPR_OBJECTIVE": "operating_cost",
}


def test_low_steam_left_unused_while_a_dearer_main_stands_in_for_it_is_warned_of(
    monkeypatch,
):
    # The limits have the site settled another way than by the heat it wants of each
    # main, so the machine works against what is bought. It takes the place of all
    # 300 kW of the low steam at 20 $/MWh and leaves oil at 40: 89.12 $/h, where the
    # least is 85.77 with the low steam and less oil.
    with pytest.warns(
        UserWarning, match="relieves Low steam.*leaves Steam, Oil.*may cost more"
    ):
        _site_machine(monkeypatch, (0.1, 0.3, 1.0), load=0.3, **_LIMITED_MAINS)


def test_a_shared_machine_that_leaves_low_steam_unused_is_warned_of(monkeypatch):
    with pytest.warns(
        UserWarning, match="relieves Low steam.*leaves Steam, Oil.*may cost more"
    ):
        _site_machine(
            monkeypatch,
            (0.1, 0.3, 1.0),
            load=0.3,
            **_LIMITED_MAINS,
            PROBLEM_PERIOD_IDS=["day", "night"],
            HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True,
        )


def test_the_default_utility_is_not_named_beside_a_chiller_without_a_limit(
    monkeypatch,
):
    # The target's own chillers are held at the duty that they have.
    brine = _utility("Brine", "Cold", -5.0, 0.0, 60.0)
    with pytest.warns(UserWarning, match="along Hot water.*may need Brine for"):
        _site_machine(monkeypatch, (0.12, 0.8, 0.5), mains=(*_MAINS[:3], brine))


# Each was warned of. The load ends at 100 degC and the condenser serves up to
# 114.4. The waste heat ends at 67, and the evaporator takes the hot water's heat
# from 66 up.
@pytest.mark.parametrize(
    "point",
    [
        pytest.param(_PART_WAY, id="condenser"),
        pytest.param((0.12, 0.8, 0.5), id="evaporator"),
    ],
)
def test_no_warning_where_the_machine_reaches_all_that_a_process_wants(
    monkeypatch, point
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _site_machine(monkeypatch, point, cooled=67.0)

    assert not [w for w in caught if "part way along" in str(w.message)]


def test_no_warning_where_the_rest_of_the_main_is_hot_enough(monkeypatch):
    # The load to 118 degC wants 95 kW above the level, and what is left of the oil
    # gives 314 there. It was warned of: 88 % of the warnings were such.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _site_machine(monkeypatch, _PART_WAY, to=118.0)

    assert not [w for w in caught if "part way along" in str(w.message)]


_KILN = _stream("Kiln", 170.0, 185.0, 500.0, "Q")


@pytest.mark.parametrize(
    ("point", "others", "steam"),
    [
        pytest.param((0.42, 0.2, 0.5), (_KILN,), _STEAM, id="bought"),
        pytest.param(
            _PART_WAY,
            (_KILN, _stream("Reactor", 260.0, 240.0, 500.0, "R")),
            _STEAM | {"type": "Both"},
            id="raised",
        ),
    ],
)
def test_no_warning_of_the_heat_that_a_hotter_main_serves_anyway(
    monkeypatch, point, others, steam
):
    # The kiln is too hot for the oil, and takes the steam with a machine or not.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _site_machine(monkeypatch, point, others=others, mains=(steam, *_MAINS[1:]))

    assert not [w for w in caught if "part way along" in str(w.message)]


@pytest.mark.parametrize(
    ("point", "others", "mains"),
    [
        pytest.param((0.4, 0.2, 0.5), (_KILN,), _MAINS[1:], id="hot"),
        pytest.param(
            (0.12, 0.8, 0.5),
            (_stream("Freezer", 5.0, 0.0, 300.0, "R"),),
            _MAINS,
            id="cold",
        ),
    ],
)
def test_no_warning_of_the_heat_that_a_default_utility_serves_anyway(
    monkeypatch, point, others, mains
):
    # The kiln is too hot for the oil, and the freezer too cold for the water.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _site_machine(monkeypatch, point, cooled=67.0, others=others, mains=mains)

    assert not [w for w in caught if "part way along" in str(w.message)]


def test_a_machine_that_ends_where_steam_condenses_is_not_warned_of(monkeypatch):
    # The steam runs over 25 K with its condensate, and condenses within 0.1 K at
    # the top. A level at 130.95 degC ends there, and so does the load, at 115.
    steam = {name: _OIL[name] for name in ("type", "price", "dt_cont", "htc")} | {
        "name": "Low steam",
        "segments": [
            {"t_supply": 125.0, "t_target": 124.9, "heat_flow": 88.0},
            {"t_supply": 124.9, "t_target": 100.0, "heat_flow": 12.0},
        ],
    }
    mains = (_STEAM, steam, _HOT_WATER, _COOLING_WATER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _site_machine(monkeypatch, (0.0804, 0.2, 0.5), to=115.0, mains=mains)

    assert not [w for w in caught if "part way along" in str(w.message)]


def test_the_search_counts_what_the_main_serves_beside_the_condenser(monkeypatch):
    # The search billed the 20 kW at the steam's 60 $/MWh, and the target at the
    # oil's 40.
    problem, target = _site_machine(monkeypatch, (0.08, 0.2, 0.5))

    hours = problem.master_zone.config.costing.annual_op_time
    counted = float(target.hpr_operating_cost) / hours
    assert counted == pytest.approx(float(target.utility_cost))
