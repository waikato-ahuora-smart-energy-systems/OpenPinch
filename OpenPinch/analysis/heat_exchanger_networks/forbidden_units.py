"""The units of a given network on pairs ``HENS_FORBIDDEN_MATCHES`` rules out."""

from __future__ import annotations

from collections.abc import Sequence

from ...domain.enums import HeatExchangerKind
from ...domain.heat_exchanger import HeatExchanger
from ...domain.heat_exchanger_network import HeatExchangerNetwork
from .solver.arrays import forbidden_match_masks

# Each kind's mask, and the axes of its two ends, hot side first.
_MASKS = {
    HeatExchangerKind.RECOVERY: ("forbidden_recovery", "hot", "cold"),
    HeatExchangerKind.HOT_UTILITY: ("forbidden_hu", "hot_utilities", "cold"),
    HeatExchangerKind.COLD_UTILITY: ("forbidden_cu", "hot", "cold_utilities"),
}


def forbidden_units(
    problem, network: HeatExchangerNetwork, pairs: Sequence[Sequence[str]]
) -> tuple[HeatExchanger, ...]:
    """``network``'s exchangers on the listed ``pairs``, each named as the
    network or the list names it, with or without its zone.

    A pair that names no stream or utility of ``problem`` raises the
    ``ValueError`` synthesis raises. An exchanger end ``problem`` does not
    hold is on no pair: the solve refuses it in its own words.
    """

    if not pairs:
        return ()
    keys, masks = forbidden_match_masks(problem, pairs)

    def index(name: str, axis: str) -> int | None:
        if name in keys[axis]:
            return keys[axis].index(name)
        tails = [n for n, key in enumerate(keys[axis]) if key.endswith("." + name)]
        return tails[0] if len(tails) == 1 else None

    def listed(exchanger: HeatExchanger) -> bool:
        mask, hot, cold = _MASKS[exchanger.kind]
        i, j = index(exchanger.source_stream, hot), index(exchanger.sink_stream, cold)
        if i is None or j is None:
            return False
        # The cooler mask runs along the utilities first.
        return bool(masks[mask][j][i] if mask == "forbidden_cu" else masks[mask][i][j])

    return tuple(e for e in network.exchangers if listed(e))


__all__ = ["forbidden_units"]
