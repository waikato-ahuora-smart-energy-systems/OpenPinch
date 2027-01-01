"""One small case written at each zone level, and in each kind of stream.

No packaged case is a region or a community, or has phase-change streams.
"""

from __future__ import annotations

# Supply (degC), target (degC) and heat (kW) by process.
_STREAMS = {
    "A": {
        "H1": (130.0, 70.0, 1200.0),
        "H2": (90.0, 40.0, 1000.0),
        "C1": (30.0, 80.0, 900.0),
        "C2": (100.0, 150.0, 1000.0),
    },
    "B": {
        "H1": (180.0, 100.0, 800.0),
        "C1": (60.0, 140.0, 1600.0),
        "C2": (20.0, 60.0, 400.0),
    },
    "C": {"H1": (160.0, 60.0, 1500.0), "C1": (90.0, 120.0, 600.0)},
    "D": {"H1": (110.0, 50.0, 600.0), "C1": (40.0, 130.0, 1350.0)},
}
_SITES = {"S1": "AB", "S2": "CD"}


def level_case(level: str, *, kind: str = "plain", periods: bool = False) -> dict:
    """The case with ``level`` on top: a region or community of two sites of two
    processes each, one of its sites, or one process.

    ``kind`` "segmented" gives stream H1 of process A in two segments, and
    "phase change" adds 400 kW of condensing steam to process A. ``periods``
    gives a low period, a quarter of the year, beside the full one.
    """
    if level in ("Region", "Community"):
        places = {z: f"Top/{site}/{z}" for site, zs in _SITES.items() for z in zs}
        children = [
            {"name": site, "type": "Site", "children": [_process(z) for z in zs]}
            for site, zs in _SITES.items()
        ]
    elif level == "Site":
        places = {z: f"Top/{z}" for z in _SITES["S1"]}
        children = [_process(z) for z in _SITES["S1"]]
    else:
        places, children = {"A": "Top"}, []
    # Power cheap enough that a heat pump pays for itself, and dear enough to
    # sell that an ORC does.
    options = {"COSTING_HPR_ELE_PRICE": 10.0, "COSTING_ORC_ELE_PRICE": 100.0}
    if periods:
        options |= {
            "PROBLEM_PERIOD_IDS": ["low", "full"],
            "PROBLEM_PERIOD_WEIGHTS": [0.25, 0.75],
        }
    return {
        "streams": _records(places, kind, periods),
        "utilities": [
            _utility("HPS", "Hot", 200.0, 199.0, 40.0),
            _utility("MPS", "Both", 165.0, 164.0, 35.0),
            _utility("LPS", "Both", 125.0, 124.0, 30.0),
            _utility("CW", "Cold", 20.0, 25.0, 2.0),
        ],
        "zone_tree": {"name": "Top", "type": level, "children": children},
        "options": options,
    }


def _records(places: dict[str, str], kind: str, periods: bool) -> list[dict]:
    records = []
    for process, address in places.items():
        for name, (supply, target, heat) in _STREAMS[process].items():
            record = {"zone": address, "name": process + name} | _FILM
            if kind == "segmented" and record["name"] == "AH1":
                record["segments"] = [
                    {"t_supply": 130.0, "t_target": 100.0, "heat_flow": 840.0},
                    {"t_supply": 100.0, "t_target": 70.0, "heat_flow": 360.0},
                ]
            else:
                low = heat * (0.5 if supply > target else 0.7)
                record |= {
                    "t_supply": supply,
                    "t_target": target,
                    "heat_flow": {"values": [low, heat], "unit": "kW"}
                    if periods
                    else heat,
                }
            records.append(record)
    if kind == "phase change":
        records.append(
            {
                "zone": places["A"],
                "name": "AP1",
                "t_supply": 95.0,
                "t_target": 95.0,
                "h_supply": {"value": 2668.0, "unit": "kJ/kg"},
                "h_target": {"value": 398.0, "unit": "kJ/kg"},
                "heat_flow": 400.0,
            }
            | _FILM
        )
    return records


_FILM = {"dt_cont": 5.0, "htc": 1.0}


def _process(name: str) -> dict:
    return {"name": name, "type": "Process Zone"}


def _utility(name, kind, supply, target, price) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
    } | _FILM
