"""Settings shared by every environment the suite runs in."""

import importlib
import os

import pytest
from hypothesis import settings

# Hypothesis loads its own "ci" profile (derandomize=True) when CI is set, so
# --hypothesis-seed would be ignored on GitHub but honoured locally and in
# Pyodide. This profile makes the seed choose the examples everywhere.
# deadline=None: timing depends on the machine, and WebAssembly runs several
# times slower than native CPython. database=None: examples saved by earlier
# local runs would otherwise change what a seeded run tries.
settings.register_profile(
    "openpinch", derandomize=False, deadline=None, database=None, print_blob=True
)
settings.load_profile("openpinch")


def _make_idaes_directories(environ=os.environ) -> None:
    """Make IDAES's data folder and its bin and testing folders.

    IDAES makes each on import only if it is missing, so two pytest-xdist
    workers importing it at once raced, and the second raised
    ``FileExistsError`` for ``~/.idaes``. The location is
    ``idaes.config.get_data_directory``'s: ``IDAES_DATA``, else ``idaes``
    under ``LOCALAPPDATA`` on Windows, else ``.idaes`` under ``HOME``.
    """
    if "IDAES_DATA" in environ:
        data = environ["IDAES_DATA"]
    elif os.name == "nt" and "LOCALAPPDATA" in environ:
        data = os.path.join(environ["LOCALAPPDATA"], "idaes")
    elif "HOME" in environ:
        data = os.path.join(environ["HOME"], ".idaes")
    else:
        return
    if not os.path.isdir(os.path.dirname(data)):
        # IDAES then uses no data folder.
        return
    for folder in (data, os.path.join(data, "bin"), os.path.join(data, "testing")):
        os.makedirs(folder, exist_ok=True)


def pytest_configure(config):
    # The controller configures before its workers start, so they import
    # IDAES with its folders made.
    _make_idaes_directories()


@pytest.fixture(scope="session", autouse=True)
def _heat_pump_retrofit_binds_the_real_search():
    """Import heat_pump_retrofit before any test patches the retrofit search.

    design.retrofit imports the module lazily, and the module binds
    run_retrofit_search by name on import. A test that patches the search on
    its own module before that first import would leave its patch bound
    there for every later test in the process; the Pyodide lanes run one
    process.
    """
    importlib.import_module("OpenPinch.application.workflows.heat_pump_retrofit")


# Each pool re-imports OpenPinch in every worker, which costs seconds per solve
# and fights pytest-xdist for cores. The release lanes set this to keep them.
_REAL_POOLS = os.environ.get("OPENPINCH_TEST_REAL_POOLS") == "1"


@pytest.fixture(scope="session", autouse=True)
def _real_pool_worker_count():
    """Run optimisation tasks serially; session scope covers shared fixtures."""
    from OpenPinch.optimisation import execution

    real = execution._pool_worker_count
    if _REAL_POOLS:
        yield real
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "_pool_worker_count", lambda requested, count: 1)
        yield real


@pytest.fixture(autouse=True)
def _pools_where_marked(request, _real_pool_worker_count):
    """Give tests marked ``process_pools`` the real worker count."""
    if request.node.get_closest_marker("process_pools") is None:
        yield
        return
    from OpenPinch.optimisation import execution

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "_pool_worker_count", _real_pool_worker_count)
        yield


@pytest.fixture(scope="module", autouse=True)
def _heat_at_electricity_price_where_marked(request):
    """In a module marked ``heat_at_electricity_price``, heat pump targets
    price heat at the electricity price (ratio 1), the default before it was
    drawn from the case (decided 2026-12-03). Its tests check heat pump
    mechanics with a one-evaluation search, which at the case's cheaper heat
    finds no heat pump worth its work. Module scope reaches module fixtures.
    """
    if request.node.get_closest_marker("heat_at_electricity_price") is None:
        yield
        return
    from dataclasses import replace

    from OpenPinch.domain.configuration_fields import CONFIG_FIELD_SPECS

    key = "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE"
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            CONFIG_FIELD_SPECS, key, replace(CONFIG_FIELD_SPECS[key], default=1.0)
        )
        yield


@pytest.fixture(scope="module", autouse=True)
def _carnot_lift_unlimited_where_marked(request):
    """In a module marked ``carnot_lift_unlimited``, a Carnot target has no
    maximum lift (``HPR_MAX_CARNOT_LIFT`` None), the default before the 140 K
    limit came back (review finding 28). Its tests check heat pump mechanics
    on designs or small searches that lift further."""
    if request.node.get_closest_marker("carnot_lift_unlimited") is None:
        yield
        return
    from dataclasses import replace

    from OpenPinch.domain.configuration_fields import CONFIG_FIELD_SPECS

    key = "HPR_MAX_CARNOT_LIFT"
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            CONFIG_FIELD_SPECS, key, replace(CONFIG_FIELD_SPECS[key], default=None)
        )
        yield
