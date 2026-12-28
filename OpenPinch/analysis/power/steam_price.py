"""The price of steam at a level when a turbine makes power on the way to it."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from ...domain.configuration import T_CRIT, Configuration
from ...domain.stream import Stream
from .service import _condensing_temperature, _prepare_turbine_parameters
from .steam_turbine import MultiStageSteamTurbine

__all__ = [
    "SteamMain",
    "given_steam_main",
    "steam_level_price",
    "turbine_inlet_steam",
]

# The heat (kW) of a stage so large that a turbine model's no-load loss does
# not count: its work per heat is that of one more kWh at the level.
_LARGE_STAGE = 1e9


class SteamMain(NamedTuple):
    """Steam a case can buy: its condensing temperature (degC), price
    ($/MWh) and emission factor (kg CO2/kWh)."""

    temperature: float
    price: float
    factor: float


def given_steam_main(utility: Stream, period_idx: int) -> SteamMain | None:
    """``utility`` as steam to buy in one period, or ``None`` for a hot water
    loop or hot oil: it gives most of its heat within 1 K, and in water's
    saturation range, where steam condenses."""
    temperature = _condensing_temperature(utility, idx=period_idx)
    if temperature is None or not 0.01 < temperature < T_CRIT:
        return None
    return SteamMain(
        temperature, float(utility.price[period_idx]), float(utility.emission_factor)
    )


def steam_level_price(
    temperature: float, mains: list[SteamMain], config: Configuration
) -> tuple[float, float]:
    """The price ($/MWh) and emission factor (kg CO2/kWh) of the heat of steam
    that condenses at ``temperature`` (degC).

    With ``POWER_TURBINE_WORK_ENABLED`` off it is the cheapest of ``mains``
    that is hot enough, let down through a valve. With it on, one kWh at the
    level leaves w kWh of power on its way from the turbine inlet, so it
    costs 1 + w of the inlet steam less w of ``POWER_ELE_PRICE``, and never
    more than through the valve. Its CO2 is the same sum with
    ``COSTING_ELE_EMISSION_FACTOR``; costs are compared with carbon priced in.

    w is that of the case's turbine model at a stage of ``_LARGE_STAGE``
    (1e9 kW), the work of one more kWh of heat. So a level has one price in a
    period, whatever its duty, and the model's no-load loss, a fixed amount
    per turbine, is left out.
    """
    costing, power = config.costing, config.power

    def cost(steam: tuple[float, float]) -> float:
        price, factor = steam
        return price + float(costing.carbon_price) * factor

    hot_enough = [main for main in mains if main.temperature >= temperature]
    valve = min(((main.price, main.factor) for main in hot_enough), key=cost)
    if not power.turbine_work_enabled:
        return valve
    work = _work_per_heat(temperature, _turbine(config))
    inlet = turbine_inlet_steam(mains, config)
    if work is None or inlet is None:
        return valve
    price = (1.0 + work) * inlet.price - work * float(power.ele_price)
    factor = (1.0 + work) * inlet.factor - work * float(costing.ele_emission_factor)
    return min(valve, (price, factor), key=cost)


def turbine_inlet_steam(
    mains: list[SteamMain], config: Configuration
) -> SteamMain | None:
    """The one of ``mains`` whose price the turbine's inlet steam has: the
    hottest that the turbine can feed, the cheapest with its carbon of several
    as hot, or ``None`` where it can feed none."""
    turbine = _turbine(config)
    carbon = float(config.costing.carbon_price)
    fed = [
        main for main in mains if _work_per_heat(main.temperature, turbine) is not None
    ]
    return max(
        fed,
        key=lambda main: (main.temperature, -main.price - carbon * main.factor),
        default=None,
    )


def _turbine(config: Configuration) -> tuple:
    return tuple(_prepare_turbine_parameters(config).items())


@lru_cache(maxsize=256)
def _work_per_heat(temperature: float, turbine: tuple) -> float | None:
    """The shaft work (kWh) a kWh of heat at ``temperature`` leaves, or
    ``None`` where the turbine has no stage there: its steam would condense
    above the inlet pressure or outside water's saturation range."""
    work, details = MultiStageSteamTurbine().solve(
        [temperature], [_LARGE_STAGE], mode="above_pinch", **dict(turbine)
    )
    return work / _LARGE_STAGE if details["stages"] else None
