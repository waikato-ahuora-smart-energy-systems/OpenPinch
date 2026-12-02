"""Label placement and tooltip construction for network-grid diagrams."""

from __future__ import annotations

from typing import Any

from ._constants import _LABEL_BACKGROUND_COLOR
from .plotly import _plotly_marker_size
from .state import GridDiagramMatch


def add_label(renderer: Any, x: float, y: float, text: str, **kwargs: Any) -> None:
    """Place one label while separating duplicate annotation slots."""
    xytext = kwargs.pop("xytext", None)
    offset_key = xytext if xytext is not None else (0.0, 0.0)
    key = (
        round(x, 2),
        round(y, 2),
        round(offset_key[0], 2),
        round(offset_key[1], 2),
    )
    duplicate_count = renderer._label_slot_counts.get(key, 0)
    renderer._label_slot_counts[key] = duplicate_count + 1
    if duplicate_count:
        if xytext is None:
            y -= duplicate_count * 0.35
        else:
            xytext = (
                xytext[0],
                xytext[1] - duplicate_count * renderer.size_of_font,
            )
    kwargs.setdefault("zorder", 10)
    if xytext is None:
        renderer.ax.text(x, y, text, **kwargs)
        return
    renderer.ax.annotate(
        text,
        xy=(x, y),
        xytext=xytext,
        textcoords="offset points",
        annotation_clip=False,
        clip_on=False,
        **kwargs,
    )


def add_duty_labels(renderer: Any) -> None:
    """Add recovery and utility duties to a rendered grid."""
    from .temperatures import (
        cold_utility_x,
        hot_utility_x,
        recovery_match_x_pair,
    )

    duty_y_offset = -duty_label_offset(renderer)
    for stage_index in range(renderer.S):
        for hot_index in range(renderer.I):
            for cold_index in range(renderer.J):
                if renderer.recovery_match[hot_index][cold_index][stage_index] != 1:
                    continue
                match = renderer.recovery_match_by_position[
                    (hot_index, cold_index, stage_index)
                ]
                if renderer.temperature_scaled:
                    _, duty_x = recovery_match_x_pair(renderer, match)
                else:
                    duty_x = renderer._staged_match_x(
                        hot_index,
                        cold_index,
                        stage_index,
                    )
                add_label(
                    renderer,
                    duty_x,
                    renderer.match_coords[(hot_index, cold_index, stage_index)][1],
                    duty_text(match.duty),
                    fontsize=renderer.duty_font_size,
                    color="purple",
                    ha="center",
                    va="top",
                    xytext=(0, duty_y_offset),
                    bgcolor=_LABEL_BACKGROUND_COLOR,
                    borderpad=1,
                )

    for cold_index in range(renderer.J):
        for match in renderer.hot_utilities_by_cold_index.get(cold_index, ()):
            add_label(
                renderer,
                hot_utility_x(renderer, match),
                renderer.cold_y_coords[-1 - cold_index],
                duty_text(match.duty),
                fontsize=renderer.duty_font_size,
                color="purple",
                ha="center",
                va="top",
                xytext=(0, duty_y_offset),
                bgcolor=_LABEL_BACKGROUND_COLOR,
                borderpad=1,
            )

    for hot_index in range(renderer.I):
        for match in renderer.cold_utilities_by_hot_index.get(hot_index, ()):
            add_label(
                renderer,
                cold_utility_x(renderer, match),
                renderer.hot_y_coords[-1 - hot_index],
                duty_text(match.duty),
                fontsize=renderer.duty_font_size,
                color="purple",
                ha="center",
                va="top",
                xytext=(0, duty_y_offset),
                bgcolor=_LABEL_BACKGROUND_COLOR,
                borderpad=1,
            )


def configure_figure(renderer: Any) -> None:
    """Configure axes, stream names, dimensions, and margins."""
    from .temperatures import stream_endpoint_temperatures

    # Each row carries its stream's own name (review finding 12).
    hot_names, cold_names = row_names(
        renderer.grid_model.hot_streams, renderer.grid_model.cold_streams
    )
    cold_stream_names = [cold_names[index] for index in reversed(range(renderer.J))]
    hot_stream_names = [hot_names[index] for index in reversed(range(renderer.I))]
    renderer.ax.set_yticks(
        renderer.hot_y_coords + renderer.cold_y_coords,
        hot_stream_names + cold_stream_names,
    )
    stream_label_offset = -font_points(renderer, renderer.size_of_font, 3.7)
    for name, y in zip(hot_stream_names, renderer.hot_y_coords, strict=True):
        add_label(
            renderer,
            renderer.x_start,
            y,
            name,
            fontsize=renderer.size_of_font,
            ha="right",
            va="center_baseline",
            xytext=(stream_label_offset, 0),
        )
    for name, y in zip(cold_stream_names, renderer.cold_y_coords, strict=True):
        add_label(
            renderer,
            renderer.x_start,
            y,
            name,
            fontsize=renderer.size_of_font,
            ha="right",
            va="center_baseline",
            xytext=(stream_label_offset, 0),
        )
    renderer.ax.set_xticks([])
    renderer.ax.set_xlim(renderer.x_start - 0.02, renderer.x_finish + 0.02)
    left_margin, right_margin = side_margins(
        renderer,
        stream_endpoint_temperatures(renderer.grid_model),
        row_labels=hot_stream_names + cold_stream_names,
    )
    renderer.fig.update_layout(
        width=renderer.figure_width,
        height=renderer.figure_height,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        margin={"l": left_margin, "r": right_margin, "t": 25, "b": 25},
    )
    renderer.fig.update_xaxes(showgrid=False, zeroline=False, visible=False)
    renderer.fig.update_yaxes(showgrid=False, zeroline=False, visible=False)


def side_margins(
    renderer: Any,
    temperatures: dict[str, dict[str, float]],
    *,
    row_labels=None,
) -> tuple[int, int]:
    """Compute margins from visible endpoint and stream-label lengths:
    ``row_labels`` when given, else ``H1..`` and ``C1..``."""
    endpoint_labels = [
        f"{temperature - 273.15:.0f} °C"
        for values in temperatures.values()
        for temperature in values.values()
    ]
    longest_endpoint = max((len(label) for label in endpoint_labels), default=0)
    stream_label_chars = max(
        (len(f"H{index + 1}") for index in range(renderer.I)),
        default=0,
    )
    stream_label_chars = max(
        stream_label_chars,
        max((len(f"C{index + 1}") for index in range(renderer.J)), default=0),
    )
    if row_labels is not None:
        stream_label_chars = max((len(label) for label in row_labels), default=0)
    character_width = renderer.size_of_font * 0.55
    left = font_points(renderer, renderer.size_of_font, 3.7) + character_width * (
        stream_label_chars + longest_endpoint
    )
    right = font_points(renderer, renderer.temp_font_size, 1.2) + (
        renderer.temp_font_size * 0.55 * longest_endpoint
    )
    return max(70, int(left)), max(70, int(right))


def duty_label_offset(renderer: Any) -> float:
    """Return a marker-aware vertical offset for duty labels."""
    font_offset = font_points(renderer, renderer.duty_font_size, 0.5)
    marker_clearance = _plotly_marker_size(renderer.match_radius) * 0.5
    return max(font_offset, marker_clearance)


def temperature_label_offset(renderer: Any) -> float:
    """Return a line-aware vertical offset for temperature labels."""
    font_offset = font_points(renderer, renderer.temp_font_size, 0.1875)
    stream_clearance = renderer.stream_line_width * 0.5
    return max(font_offset, stream_clearance)


def font_points(renderer: Any, fontsize: float, multiplier: float = 1.0) -> float:
    """Scale a label offset against both font and stream widths."""
    return max(float(fontsize), renderer.stream_line_width) * multiplier


def register_stream_match_position(
    renderer: Any,
    stream: str,
    x: float,
    y: float,
    match: GridDiagramMatch,
) -> None:
    """Record a stream/exchanger intersection for later labels."""
    renderer._stream_match_positions.setdefault(stream, []).append((x, y, match))


def register_exchanger_artist(
    renderer: Any,
    artist: Any,
    match: GridDiagramMatch,
) -> None:
    """Attach a domain tooltip to one rendered exchanger trace."""
    tooltip = exchanger_tooltip(match)
    artist.openpinch_tooltip = tooltip
    if hasattr(renderer.ax, "update_line_hover"):
        renderer.ax.update_line_hover(artist, tooltip)
    renderer.exchanger_tooltips[artist] = tooltip


_ROW_NAME_LENGTH = 16


def duty_text(duty_kw: float) -> str:
    """A duty in a unit that shows its value: kW below 1 MW, MW from it
    (a 9 kW duty read "0.00 MW")."""
    if abs(duty_kw) < 1000.0:
        return f"{duty_kw:,.1f} kW"
    return f"{duty_kw / 1000:.2f} MW"


def row_names(hot_streams, cold_streams) -> tuple[list[str], list[str]]:
    """Each hot and cold stream's row label: its short name, or its full
    key where two short names clash (over the hot and cold rows together),
    cut to ``_ROW_NAME_LENGTH`` characters."""
    streams = [*hot_streams, *cold_streams]
    short = [short_stream_name(stream) for stream in streams]
    names = [
        # A key that ends in a separator shortens to nothing: keep it whole.
        stream if short.count(name) > 1 or not name else name
        for stream, name in zip(streams, short, strict=True)
    ]
    cut = [_cut(name) for name in names]
    # Two long names that differ only at the end keep their ends instead.
    cut = [
        _cut(name, tail=_ROW_NAME_LENGTH // 2) if cut.count(short) > 1 else short
        for name, short in zip(names, cut, strict=True)
    ]
    # Any still alike end in a number no other label has.
    taken = {short for short in cut if cut.count(short) == 1}
    labels = []
    for index, short in enumerate(cut, start=1):
        if cut.count(short) == 1:
            labels.append(short)
            continue
        number = index
        while (label := _numbered(short, number)) in taken:
            number += 1
        taken.add(label)
        labels.append(label)
    return labels[: len(hot_streams)], labels[len(hot_streams) :]


def _numbered(label: str, number: int) -> str:
    """``label`` cut to end in an ellipsis and ``number``, within
    ``_ROW_NAME_LENGTH`` characters."""
    suffix = f"…{number}"
    return label[: _ROW_NAME_LENGTH - len(suffix)] + suffix


def _cut(name: str, *, tail: int = 0) -> str:
    """``name`` within ``_ROW_NAME_LENGTH`` characters: its start, an
    ellipsis and its last ``tail`` characters."""
    if len(name) <= _ROW_NAME_LENGTH:
        return name
    head = _ROW_NAME_LENGTH - 1 - tail
    return name[:head] + "…" + (name[-tail:] if tail else "")


def short_stream_name(stream: str) -> str:
    """Return the final user-facing portion of a qualified stream name."""
    for separator in (".", "/", ":"):
        if separator in stream:
            stream = stream.rsplit(separator, maxsplit=1)[-1]
    return stream.strip() or stream


def exchanger_tooltip(match: GridDiagramMatch) -> str:
    """Build the hover label for one exchanger match."""
    area = "n/a" if match.area is None else f"{match.area:.2f} m^2"
    stage = "" if match.stage is None else f" | stage {match.stage}"
    return (
        f"{short_stream_name(match.source_stream)} -> "
        f"{short_stream_name(match.sink_stream)}{stage}\n"
        f"Duty: {duty_text(match.duty)}\n"
        f"Area: {area}"
    )


__all__: list[str] = []
