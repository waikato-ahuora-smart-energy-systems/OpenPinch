"""Graph-accessor helpers for selecting, rendering, and exporting solved plots."""

from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import pandas as pd

from ...analysis.graphs.service import get_output_graph_data
from ...domain.enums import GraphType
from .plotly import build_plotly_figure

PathLike = Union[str, Path]
GraphRecord = Dict[str, Any]
GraphData = Dict[str, GraphRecord]
HprGraphSelector = Callable[..., list[GraphRecord]]
# The graph type each plot method draws, by method name.
PLOT_METHOD_GRAPH_TYPES: dict[str, GraphType] = {
    "composite_curve": GraphType.CC,
    "shifted_composite_curve": GraphType.SCC,
    "balanced_composite_curve": GraphType.BCC,
    "grand_composite_curve": GraphType.GCC,
    "real_grand_composite_curve": GraphType.GCC_R,
    "exergetic_grand_composite_curve": GraphType.GCC_X,
    "grand_composite_curve_with_heat_pump": GraphType.GCC_HP,
    "net_load_profiles": GraphType.NLP,
    "net_load_profiles_with_heat_pump": GraphType.NLP_HP,
    "grand_composite_curve_with_refrigeration": GraphType.GCC_RFRG,
    "net_load_profiles_with_refrigeration": GraphType.NLP_RFRG,
    "grand_composite_curve_with_orc": GraphType.GCC_ORC,
    "net_load_profiles_with_orc": GraphType.NLP_ORC,
    "exergetic_net_load_profiles": GraphType.NLP_X,
    "total_site_profiles": GraphType.TSP,
    "site_utility_grand_composite_curve": GraphType.SUGCC,
    "energy_transfer_diagram": GraphType.ETD,
}
_PLOT_METHOD_BY_GRAPH_TYPE = {
    graph_type.value: method for method, graph_type in PLOT_METHOD_GRAPH_TYPES.items()
}

# How an exported HTML file loads plotly.js (plotly's ``include_plotlyjs``).
PlotlyJs = Literal[True, "cdn", "directory"]


def _graph_record(value: Any) -> GraphRecord:
    return value.model_dump() if hasattr(value, "model_dump") else dict(value)


class PlotAccessor:
    """Read-only graph inventory, selection, rendering, and export helpers."""

    def __init__(
        self, problem: Any, *, select_hpr_graphs: HprGraphSelector | None = None
    ) -> None:
        """Bind the accessor to one solved or solveable ``PinchProblem``.

        ``select_hpr_graphs(problem, *, target, mode, zone_name)`` returns the
        graphs of a validated HPR target; the application layer supplies it.
        """
        self._problem = problem
        self._select_hpr_graphs = select_hpr_graphs

    def catalog(self) -> pd.DataFrame:
        """Return a table describing the available graph outputs."""
        rows = []
        for graph_key, graph_set in self.data().items():
            graph_zone_name = graph_set.get("zone_name", graph_key)
            graph_zone_address = graph_set.get("zone_address", graph_zone_name)
            target_name = graph_set.get("name", graph_key)
            target_type = graph_set.get("target_type")
            for index, graph in enumerate(graph_set.get("graphs", [])):
                rows.append(
                    {
                        "Zone": graph_zone_name,
                        "Zone Address": graph_zone_address,
                        "Target": target_name,
                        "Target Type": target_type,
                        "Period ID": graph_set.get("period_id"),
                        "Graph Type": graph.get("type"),
                        "Plot Method": _PLOT_METHOD_BY_GRAPH_TYPE.get(
                            graph.get("type")
                        ),
                        "Graph Name": graph.get("name", f"Graph {index + 1}"),
                        "Index": index,
                    }
                )
        return pd.DataFrame(rows)

    def _plot_graph(
        self,
        *,
        zone_name: Optional[str] = None,
        graph_type: GraphType | None = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Select one graph and return either its figure or raw data."""
        graph_data = self._select_graph(
            zone_name=zone_name,
            graph_type=graph_type,
            index=index,
        )
        if return_graph_data:
            if show:
                raise ValueError(
                    "show=True is only supported when returning a Plotly figure."
                )
            return graph_data
        return self._build_graph_figure(graph_data, show=show)

    def _build_graph_figure(
        self,
        graph_data: GraphRecord,
        *,
        show: bool = False,
    ):
        """Build a Plotly figure from serialized graph data."""
        figure = build_plotly_figure(graph_data)
        if hasattr(figure, "show") and show:
            figure.show()
        return figure

    def _select_graph(
        self,
        *,
        zone_name: Optional[str] = None,
        graph_type: GraphType | None = None,
        index: int = 0,
    ) -> GraphRecord:
        """Return one graph from the filtered graph selection."""
        graphs = self._select_graphs(zone_name=zone_name, graph_type=graph_type)
        if not graphs:
            raise ValueError("No graphs matched the requested selection.")
        try:
            return graphs[index][1]
        except IndexError as exc:
            raise IndexError(
                f"Graph index {index} is out of range for the selected graphs."
            ) from exc

    def _select_graphs(
        self,
        *,
        zone_name: Optional[str] = None,
        graph_type: GraphType | None = None,
    ) -> list[tuple[str, GraphRecord]]:
        """Return all graphs matching the optional zone and type filters."""
        graph_data = self.data()
        if graph_type is not None and not isinstance(graph_type, GraphType):
            raise TypeError("graph_type must be a GraphType selected by a plot method.")
        selected_graph_type = graph_type.value if graph_type is not None else None

        zone_items = graph_data.items()
        if zone_name is not None:
            matched_zone_items = [
                (graph_key, graph_set)
                for graph_key, graph_set in graph_data.items()
                if _graph_set_matches_zone_selector(
                    selector=str(zone_name),
                    graph_key=graph_key,
                    graph_set=graph_set,
                )
            ]
            if not matched_zone_items:
                raise KeyError(
                    f"Unknown zone {zone_name!r}. "
                    f"Available zones: {', '.join(graph_data)}"
                )
            zone_items = matched_zone_items

        selected = []
        for graph_key, graph_set in zone_items:
            zone_identifier = graph_set.get("zone_address") or graph_set.get(
                "zone_name", graph_key
            )
            period = _graph_key_period(graph_key)
            if period is not None:
                # One label per period after an all-periods run (G-PRES-2).
                zone_identifier = f"{zone_identifier} [{period}]"
            for graph in graph_set.get("graphs", []):
                if (
                    selected_graph_type is not None
                    and graph.get("type") != selected_graph_type
                ):
                    continue
                selected.append((zone_identifier, graph))
        return selected

    def data(self) -> GraphData:
        """Return the serialized graph data for the solved problem.

        When an all-periods run came last, its graphs are returned, one entry
        per period and graph set.
        """
        graph_data = self._graph_data()
        if graph_data is None:
            raise RuntimeError(
                "No graph data is available. Run a problem.target.<method>() "
                "workflow before requesting plots."
            )
        return graph_data

    def _graph_data(self) -> GraphData | None:
        """The graph data of :meth:`data`, ``None`` where no run left any."""
        graphs = getattr(self._problem._results, "graphs", None)
        if graphs is None or getattr(self._problem, "_last_run_all_periods", False):
            period_graphs = {
                f"{key} [{period_id}]": _graph_record(value)
                for period_id, output in self._problem._period_results.items()
                for key, value in (output.graphs or {}).items()
            }
            return period_graphs or None

        if graphs:
            return {key: _graph_record(value) for key, value in graphs.items()}
        return get_output_graph_data(self._problem._master_zone)

    def export(
        self,
        output_dir: PathLike,
        *,
        zone_name: Optional[str] = None,
        plot: Callable | None = None,
        include_plotlyjs: PlotlyJs = True,
    ) -> list[Path]:
        """Write selected graph outputs as standalone HTML files.

        ``include_plotlyjs`` is as for :meth:`export_gallery`.
        """
        _check_include_plotlyjs(include_plotlyjs)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        selected = self._select_graphs(
            zone_name=zone_name,
            graph_type=self._graph_type_for_method(plot),
        )
        written_paths = []
        for idx, (graph_zone_name, graph) in enumerate(selected, start=1):
            figure = self._build_graph_figure(graph)
            stem = _slugify(f"{graph_zone_name}_{graph.get('type', 'graph')}_{idx}")
            destination = output_path / f"{stem}.html"
            figure.write_html(destination, include_plotlyjs=include_plotlyjs)
            written_paths.append(destination)
        return written_paths

    def export_gallery(
        self,
        output_dir: PathLike,
        *,
        zone_name: Optional[str] = None,
        plot: Callable | None = None,
        index_name: str = "index.html",
        include_plotlyjs: PlotlyJs = True,
    ) -> Path:
        """Write selected graphs and a browsable HTML index to ``output_dir``.

        ``include_plotlyjs`` is how each file loads plotly.js: embedded
        (``True``, the default), from its CDN (``"cdn"``), or from one shared
        ``plotly.min.js`` written beside the files (``"directory"``).
        """
        _check_include_plotlyjs(include_plotlyjs)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        selected = self._select_graphs(
            zone_name=zone_name,
            graph_type=self._graph_type_for_method(plot),
        )
        links = []
        for idx, (graph_zone_name, graph) in enumerate(selected, start=1):
            figure = self._build_graph_figure(graph)
            graph_title = str(graph.get("name") or graph.get("type") or f"Graph {idx}")
            stem = _slugify(f"{graph_zone_name}_{graph.get('type', 'graph')}_{idx}")
            destination = output_path / f"{stem}.html"
            figure.write_html(destination, include_plotlyjs=include_plotlyjs)
            links.append((destination.name, graph_zone_name, graph_title))

        index_path = output_path / index_name
        index_path.write_text(_gallery_index_html(links), encoding="utf-8")
        return index_path

    def _graph_type_for_method(self, plot: Callable | None) -> GraphType | None:
        if plot is None:
            return None
        if not callable(plot):
            raise TypeError("plot must be one of the bound problem.plot methods.")
        owner = getattr(plot, "__self__", None)
        name = getattr(plot, "__name__", "")
        if not isinstance(owner, PlotAccessor) or owner._problem is not self._problem:
            raise ValueError(
                "plot must be a method bound to this problem.plot accessor."
            )
        try:
            return PLOT_METHOD_GRAPH_TYPES[name]
        except KeyError as exc:
            raise ValueError(f"Unsupported plot method {name!r}.") from exc

    def composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.CC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def shifted_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Shifted Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.SCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def balanced_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Balanced Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.BCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Grand Composite Curve figure or raw data."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.GCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def real_grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching real temperature GCC data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.GCC_R,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def exergetic_grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching exergetic GCC output or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.GCC_X,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def grand_composite_curve_with_heat_pump(
        self,
        *,
        target=None,
        zone_name=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected heat-pump target without executing targeting."""
        return self._plot_hpr(
            target=target,
            mode="heat_pump",
            graph_type=GraphType.GCC_HP,
            zone_name=zone_name,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching net load profile data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.NLP,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles_with_heat_pump(
        self,
        *,
        target=None,
        zone_name=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected heat-pump target without executing targeting."""
        return self._plot_hpr(
            target=target,
            mode="heat_pump",
            graph_type=GraphType.NLP_HP,
            zone_name=zone_name,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def grand_composite_curve_with_refrigeration(
        self,
        *,
        target=None,
        zone_name=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected refrigeration grand composite curve."""
        return self._plot_hpr(
            target=target,
            mode="refrigeration",
            graph_type=GraphType.GCC_RFRG,
            zone_name=zone_name,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles_with_refrigeration(
        self,
        *,
        target=None,
        zone_name=None,
        index=0,
        show=False,
        return_graph_data=False,
    ):
        """Render the selected refrigeration net load profiles."""
        return self._plot_hpr(
            target=target,
            mode="refrigeration",
            graph_type=GraphType.NLP_RFRG,
            zone_name=zone_name,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def _plot_hpr(
        self, *, target, mode, graph_type, zone_name, index, show, return_graph_data
    ):
        if self._select_hpr_graphs is None:
            raise RuntimeError("HPR plots need an accessor bound to a PinchProblem.")
        graphs = [
            g
            for g in self._select_hpr_graphs(
                self._problem, target=target, mode=mode, zone_name=zone_name
            )
            if g["type"] == graph_type.value
        ]
        if not graphs:
            raise ValueError("No graphs matched the selected HPR target.")
        graph = graphs[index]
        if return_graph_data:
            if show:
                raise ValueError("show=True requires a Plotly figure.")
            return graph
        return self._build_graph_figure(graph, show=show)

    def grand_composite_curve_with_orc(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the GCC before and after the ORC evaporators.

        Needs a solved ``problem.target.carnot_orc`` or
        ``problem.target.organic_rankine_cycle`` result.
        """
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.GCC_ORC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def net_load_profiles_with_orc(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the process net loads with the ORC evaporators as a sink.

        Needs a solved ``problem.target.carnot_orc`` or
        ``problem.target.organic_rankine_cycle`` result.
        """
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.NLP_ORC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def exergetic_net_load_profiles(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching exergetic NLP data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.NLP_X,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def total_site_profiles(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching Total Site profiles data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.TSP,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def site_utility_grand_composite_curve(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching site-utility GCC data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.SUGCC,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )

    def energy_transfer_diagram(
        self,
        *,
        zone_name: Optional[str] = None,
        index: int = 0,
        show: bool = False,
        return_graph_data: bool = False,
    ):
        """Return the first matching energy-transfer diagram data or figure."""
        return self._plot_graph(
            zone_name=zone_name,
            graph_type=GraphType.ETD,
            index=index,
            show=show,
            return_graph_data=return_graph_data,
        )


def _graph_set_matches_zone_selector(
    *,
    selector: str,
    graph_key: str,
    graph_set: dict[str, Any],
) -> bool:
    """Return ``True`` when one graph set matches a user-facing zone selector.

    An all-periods run keys each graph set ``"<key> [<period_id>]"``; there a
    selector ending in the same ``[<period_id>]``, or the period id alone,
    selects by the rest (review G-PRES-2).
    """
    text = str(selector).strip()
    period = _graph_key_period(graph_key)
    if period is not None and text != graph_key:
        if text == period:
            return True
        selected_period = _graph_key_period(text)
        if selected_period is not None:
            if selected_period != period:
                return False
            text = text[: -len(f" [{period}]")].strip()
    suffix = text.split("/", 1)[-1]
    candidates = (
        graph_key,
        graph_set.get("name"),
        graph_set.get("zone_name"),
        graph_set.get("zone_address"),
        graph_set.get("target_type"),
    )
    for candidate in candidates:
        if not candidate:
            continue
        candidate_text = str(candidate)
        if text == candidate_text or suffix == candidate_text:
            return True
        if "/" in candidate_text and suffix == candidate_text.split("/", 1)[-1]:
            return True
    return False


def _graph_key_period(graph_key: str) -> str | None:
    """The period id of an all-periods graph key, ``"<key> [<period_id>]"``."""
    key = str(graph_key)
    if not key.endswith("]") or " [" not in key:
        return None
    return key[key.rindex(" [") + 2 : -1] or None


def _check_include_plotlyjs(include_plotlyjs: Any) -> None:
    if include_plotlyjs is not True and include_plotlyjs not in ("cdn", "directory"):
        raise ValueError(
            "include_plotlyjs must be True, 'cdn' or 'directory'; "
            f"got {include_plotlyjs!r}."
        )


def _slugify(value: str) -> str:
    """Convert a graph-derived label into a filesystem-friendly HTML stem."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in value)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "graph"


def _gallery_index_html(links: list[tuple[str, str, str]]) -> str:
    """Return a small static graph-gallery index page."""
    items = "\n".join(
        "<li>"
        f'<a href="{escape(filename)}">{escape(title)}</a>'
        f" <span>{escape(zone)}</span>"
        "</li>"
        for filename, zone, title in links
    )
    if not items:
        items = "<li>No graphs matched the requested selection.</li>"
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>OpenPinch Graph Gallery</title>\n"
        "  <style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;line-height:1.5}"
        "span{color:#666;margin-left:.5rem}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>OpenPinch Graph Gallery</h1>\n"
        f"  <ul>{items}</ul>\n"
        "</body>\n"
        "</html>\n"
    )
