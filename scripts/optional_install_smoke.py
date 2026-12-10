"""Smoke checks for the published optional install surfaces."""

from __future__ import annotations

import argparse
import importlib.metadata
import tempfile
from pathlib import Path


def _assert_module_present(module_name: str) -> None:
    __import__(module_name)


def _assert_module_absent(module_name: str) -> None:
    try:
        __import__(module_name)
    except ImportError:
        return
    raise AssertionError(
        f"Optional dependency {module_name!r} should not be installed for the core "
        "surface."
    )


def _exercise_cli_help() -> None:
    import OpenPinch.__main__ as cli

    try:
        cli.main(["notebook", "--help"])
    except SystemExit as exc:
        if exc.code != 0:
            raise AssertionError(
                f"openpinch notebook --help exited with {exc.code!r}"
            ) from exc
    else:
        raise AssertionError("CLI help should terminate via SystemExit.")


def _check_core_surface() -> None:
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps.cycles.brayton_heat_pump import (
        SimpleBraytonHeatPumpCycle,
    )
    from OpenPinch.analysis.heat_pumps.performance_maps import (
        HprTargetMapBasis,
        get_hpr_point_simulator,
    )
    from OpenPinch.analysis.heat_pumps.performance_maps.resources import (
        load_tespy_compressor_characteristic,
    )
    from OpenPinch.presentation.dashboard import dependencies as dashboard_dependencies
    from OpenPinch.presentation.graphs.simple import graph_simple_cc_plot

    # The package has no __version__; its installed metadata names the
    # version (the assertion here was always true, review finding 81).
    assert importlib.metadata.version("openpinch")
    assert PinchProblem is not None
    assert HprTargetMapBasis is not None
    assert get_hpr_point_simulator("coolprop") is not None
    assert (
        load_tespy_compressor_characteristic().characteristic_set_id
        == "openpinch-single-stage-compressor-v1"
    )
    _exercise_cli_help()

    for module_name in [
        "streamlit",
        "plotly",
        "openpyxl",
        "pyxlsb",
        "tespy",
        "ipykernel",
        "nbformat",
        "pyomo",
        "matplotlib",
        "kaleido",
        "wakepy",
    ]:
        _assert_module_absent(module_name)

    try:
        dashboard_dependencies._require_streamlit()
    except ImportError:
        pass
    else:
        raise AssertionError("core install should not expose Streamlit.")

    try:
        graph_simple_cc_plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    except ImportError:
        pass
    else:
        raise AssertionError("core install should not expose Plotly helpers.")

    try:
        SimpleBraytonHeatPumpCycle()
    except ImportError:
        pass
    else:
        raise AssertionError("core install should not expose TESPy tooling.")


def _check_dashboard_surface() -> None:
    from OpenPinch.presentation.dashboard import dependencies as dashboard_dependencies
    from OpenPinch.presentation.graphs import plotly as plotly_graphs

    _exercise_cli_help()
    for module_name in ["streamlit", "plotly", "openpyxl", "pyxlsb"]:
        _assert_module_present(module_name)

    assert plotly_graphs._require_plotly() is not None
    assert dashboard_dependencies._require_streamlit() is not None
    assert dashboard_dependencies._require_openpyxl() is not None


def _check_notebook_surface() -> None:
    import nbformat

    from OpenPinch.presentation.graphs.simple import _require_plotly
    from OpenPinch.resources import copy_notebook, list_notebooks

    _exercise_cli_help()
    for module_name in ["plotly", "openpyxl", "pyxlsb", "ipykernel", "nbformat"]:
        _assert_module_present(module_name)

    assert _require_plotly() is not None

    notebook_name = list_notebooks()[0]
    with tempfile.TemporaryDirectory() as tmp_dir:
        notebook_path = copy_notebook(notebook_name, Path(tmp_dir) / notebook_name)
        with notebook_path.open("r", encoding="utf-8") as handle:
            notebook = nbformat.read(handle, as_version=4)
    assert notebook["nbformat"] == 4


def _check_brayton_cycle_surface() -> None:
    from OpenPinch.analysis.heat_pumps.cycles.brayton_heat_pump import (
        SimpleBraytonHeatPumpCycle,
    )

    _exercise_cli_help()
    _assert_module_present("tespy")
    assert SimpleBraytonHeatPumpCycle() is not None


def _check_tespy_surface() -> None:
    import inspect

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps.performance_maps.adapters.tespy import (
        TespyHprPointSimulator,
    )
    from OpenPinch.analysis.heat_pumps.performance_maps.factory import (
        get_hpr_point_simulator,
    )
    from OpenPinch.analysis.heat_pumps.performance_maps.resources import (
        load_tespy_compressor_characteristic,
    )
    from OpenPinch.analysis.heat_pumps.performance_maps.target_basis import (
        build_hpr_target_map_basis,
    )
    from OpenPinch.analysis.heat_pumps.performance_maps.targeting import (
        HprTargetEvaluatorCoordinator,
    )
    from OpenPinch.contracts.hpr import HprTargetSimulationRecord

    _exercise_cli_help()
    _assert_module_present("tespy")
    assert isinstance(get_hpr_point_simulator("tespy"), TespyHprPointSimulator)
    assert len(load_tespy_compressor_characteristic().points) == 17
    assert HprTargetSimulationRecord.model_json_schema()["title"] == (
        "HprTargetSimulationRecord"
    )
    assert HprTargetEvaluatorCoordinator is not None
    assert build_hpr_target_map_basis is not None
    target = PinchProblem().target
    assert (
        inspect.signature(target.vapour_compression_heat_pump)
        .parameters["simulation_backend"]
        .default
        == "coolprop"
    )
    assert callable(target.hpr_performance_map)


def _check_synthesis_surface() -> None:
    from OpenPinch.analysis.heat_exchanger_networks.solver import (
        dependencies,
    )

    _exercise_cli_help()
    assert dependencies.require_declared_synthesis_dependencies()


def _check_highs_surface() -> None:
    _assert_module_present("highspy")


def _check_couenne_surface() -> None:
    _assert_module_present("idaes")


def _check_full_surface() -> None:
    _check_dashboard_surface()
    _check_notebook_surface()
    _check_brayton_cycle_surface()
    _check_tespy_surface()
    _check_synthesis_surface()
    _check_highs_surface()
    _check_couenne_surface()


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for smoke checks."""
    parser = argparse.ArgumentParser(
        prog="optional_install_smoke.py",
        description="Smoke-check the current OpenPinch install surface.",
    )
    parser.add_argument(
        "surface",
        choices=[
            "core",
            "dashboard",
            "notebook",
            "brayton_cycle",
            "tespy",
            "synthesis",
            "highs",
            "couenne",
            "full",
        ],
        help="Install surface to verify.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected smoke-check surface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.surface == "core":
        _check_core_surface()
    elif args.surface == "dashboard":
        _check_dashboard_surface()
    elif args.surface == "notebook":
        _check_notebook_surface()
    elif args.surface == "brayton_cycle":
        _check_brayton_cycle_surface()
    elif args.surface == "tespy":
        _check_tespy_surface()
    elif args.surface == "synthesis":
        _check_synthesis_surface()
    elif args.surface == "highs":
        _check_highs_surface()
    elif args.surface == "couenne":
        _check_couenne_surface()
    elif args.surface == "full":
        _check_full_surface()

    print(f"OpenPinch optional install smoke passed for: {args.surface}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
