"""How reliably the heat pump searches find the best design.

The Carnot objective kinks at the background profile's kinks, with shallow
basins between them, so a restart finds a basin by chance. For each sample
case and duty this runs the default search under several ``HPR_SEARCH_SEED``
values and reports each seed's gap to the best objective seen for that case
(in this run, and in any ``--reference`` records). ``--cycle`` picks the
Carnot targets (default) or the vapour compression ones, whose search has no
seed or restarts and so runs once a case, and ``--options`` (JSON) adds
options to every run. Non-gating; it takes
minutes. Records are JSON lines, so runs before and after a change can be
compared.

    uv run --no-sync python scripts/benchmark_hpr_search.py --out after.jsonl \
        --reference before.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "OpenPinch/tutorials/sample_cases"

# (sample case, duty): the cases the seed spread was measured on (2026-12-11).
CASES = (
    ("basic_pinch", "heat_pump"),
    ("pulp_mill", "heat_pump"),
    ("chocolate_factory", "heat_pump"),
    ("chocolate_factory", "refrigeration"),
    ("crude_preheat_train", "refrigeration"),
    ("Five-stream-Ciric-and-Floudas-1989", "heat_pump"),
    ("Four-stream-Yee-and-Grossmann-1990-1", "heat_pump"),
)


METHODS = {
    ("carnot", "heat_pump"): "carnot_heat_pump",
    ("carnot", "refrigeration"): "carnot_refrigeration",
    ("vapour_compression", "heat_pump"): "vapour_compression_heat_pump",
    ("vapour_compression", "refrigeration"): "vapour_compression_refrigeration",
}


def seeds(cycle: str, count: int) -> range:
    """The seeds a cycle's search is run under."""
    return range(count if cycle == "carnot" else 1)


def search_settings(
    cycle: str, *, seed: int, restarts: int | None
) -> tuple[dict, dict]:
    """The options and arguments that set a search's seed and restarts."""
    if cycle != "carnot":
        return {}, {}
    return (
        {"HPR_SEARCH_SEED": seed},
        {} if restarts is None else {"maximum_restarts": restarts},
    )


def run_case(
    case: str,
    duty: str,
    seed: int,
    restarts: int | None,
    cycle: str = "carnot",
    options: dict | None = None,
) -> dict:
    """One default search: its objective and time, or its error."""
    warnings.simplefilter("ignore")
    from OpenPinch import PinchProblem

    problem = PinchProblem(str(SAMPLES / f"{case}.json"), project_name=case)
    method = getattr(problem.target, METHODS[(cycle, duty)])
    seeded, kwargs = search_settings(cycle, seed=seed, restarts=restarts)
    record = {
        "case": case,
        "duty": duty,
        "cycle": cycle,
        "seed": seed,
        "restarts": restarts,
        "options": options or {},
    }
    start = time.perf_counter()
    try:
        target = method(options={**(options or {}), **seeded}, **kwargs)
        record["objective"] = float(target.hpr_details.obj)
    except Exception as exc:  # A search that finds no design is a result here.
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    record["seconds"] = round(time.perf_counter() - start, 2)
    return record


def summarise(records: list[dict], reference: list[dict] = ()) -> dict:
    """Each case's best objective (over ``records`` and ``reference``), each
    seed's gap to it in ``records``, the worst gap and the mean time."""
    best: dict[tuple, float] = {}
    for record in (*records, *reference):
        if "objective" in record:
            key = _key(record)
            best[key] = min(best.get(key, float("inf")), record["objective"])
    by_case: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        by_case[_key(record)].append(record)
    summary = {}
    for key, rows in by_case.items():
        gaps = {
            row["seed"]: (
                (row["objective"] - best[key]) / abs(best[key])
                if "objective" in row
                else None
            )
            for row in rows
        }
        found = [gap for gap in gaps.values() if gap is not None]
        name = " ".join(key[:2]) + ("" if key[2] == "carnot" else f" {key[2]}")
        summary[name + ("" if key[3] == "{}" else f" {key[3]}")] = {
            "best": best.get(key),
            "worst_gap": max(found) if found else None,
            "failed_seeds": sorted(seed for seed, gap in gaps.items() if gap is None),
            "gaps": gaps,
            "mean_seconds": sum(row["seconds"] for row in rows) / len(rows),
        }
    return summary


def _key(record: dict) -> tuple[str, str, str, str]:
    """A record's case, duty, cycle (Carnot for records made before
    ``--cycle``) and options (none for records made before ``--options``).

    Runs with other options solve another problem, so they are compared only
    with each other: a reference at another electricity price must not set
    the best design.
    """
    return (
        record["case"],
        record["duty"],
        record.get("cycle", "carnot"),
        json.dumps(record.get("options") or {}, sort_keys=True),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=8, help="seeds 0..N-1 (Carnot)")
    parser.add_argument("--restarts", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--cycle", choices=("carnot", "vapour_compression"), default="carnot"
    )
    parser.add_argument(
        "--options", type=json.loads, default={}, help="more options, as JSON"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    args = parser.parse_args(argv)

    jobs = [
        (case, duty, seed, args.restarts, args.cycle, args.options)
        for case, duty in CASES
        for seed in seeds(args.cycle, args.seeds)
    ]
    records = []
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        args.out.open("w") as out,
    ):
        for record in pool.map(run_case, *zip(*jobs)):
            records.append(record)
            out.write(json.dumps(record) + "\n")
            out.flush()
    reference = [
        json.loads(line)
        for path in args.reference
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    summary = summarise(records, reference)
    for name, row in summary.items():
        worst = row["worst_gap"]
        print(
            f"{name:52s} worst {'-' if worst is None else f'{worst:.4%}':>9s}"
            f"  failed {row['failed_seeds']}  {row['mean_seconds']:.1f} s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
