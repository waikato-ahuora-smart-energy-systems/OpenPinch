"""CSV presentation for domain stream collections."""

from __future__ import annotations

import csv
from pathlib import Path

from ...domain.stream_collection import StreamCollection

# Each quantity's column and the unit its numbers are written in.
_COLUMNS = (
    ("t_supply", "supply_temperature", "degC"),
    ("t_target", "target_temperature", "degC"),
    ("heat_flow", "heat_flow", "kW"),
    ("dt_cont", "delta_t_contribution", "delta_degC"),
    ("htc", "heat_transfer_coefficient", "kW/delta_degC/m^2"),
)


def export_stream_collection(
    streams: StreamCollection,
    filename: str = "heat pump streams",
    *,
    output_dir: Path | None = None,
) -> Path:
    """Write ordered stream data as CSV and return the resulting path.

    Values are numbers: temperatures in degC, heat flows in kW, ``dt_cont``
    in K and ``htc`` in kW/m^2/K. With a stream of several periods, each
    stream has a row per period and a ``period_id`` column names it.
    """
    if output_dir is None:
        # The working directory, never a folder inside the installed package.
        output_dir = Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{filename}.csv"

    ordered_streams = list(streams)
    # Unit-suffixed text ("250.0 degC") read back as strings (review
    # finding 79): magnitudes only, in fixed units.
    # One entry per stream, in order: two streams may share a name.
    values = [_magnitudes(stream) for stream in ordered_streams]
    # The collection's periods count too: scalar streams in a collection of
    # several periods are written once per period (Codex review of #702).
    periods = max(
        (len(series) for row in values for series in row.values()),
        default=1,
    )
    periods = max(periods, len(streams.period_ids or ()))
    # In the order of their indices: a mapping need not be inserted in it.
    mapping = streams.period_ids or {}
    period_ids = (
        [str(item) for item in sorted(mapping, key=mapping.__getitem__)]
        if isinstance(mapping, dict) and mapping
        else [str(item) for item in (mapping or range(periods))]
    )
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        names = [column for column, _attribute, _unit in _COLUMNS]
        lead = ["name"] if periods == 1 else ["name", "period_id"]
        writer.writerow([*lead, *names[:4], "dt_cont_multiplier", names[4]])
        for stream, magnitudes in zip(ordered_streams, values, strict=True):
            for period in range(periods):
                at = [
                    series[period] if len(series) > 1 else series[0]
                    for series in magnitudes.values()
                ]
                lead = (
                    [stream.name] if periods == 1 else [stream.name, period_ids[period]]
                )
                multiplier = float(stream.delta_t_contribution_multiplier)
                writer.writerow([*lead, *at[:4], multiplier, at[4]])
    return output_path


def _magnitudes(stream) -> dict[str, list[float]]:
    """Each column's numbers for ``stream``, one per period, in its unit."""
    return {
        column: [float(v) for v in getattr(stream, attribute).to(unit).period_values]
        for column, attribute, unit in _COLUMNS
    }


__all__ = ["export_stream_collection"]
