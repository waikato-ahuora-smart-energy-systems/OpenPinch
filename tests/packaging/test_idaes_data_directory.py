"""IDAES's folders exist before any test worker imports IDAES.

IDAES makes its data folder and its bin and testing folders on import, each
only if it is missing; two pytest-xdist workers importing it at once both
found ``~/.idaes`` missing and the second raised ``FileExistsError``. The
suite makes them first, where IDAES looks for them.
"""

from __future__ import annotations

import pytest

from tests.conftest import _make_idaes_directories


@pytest.mark.parametrize(
    ("variable", "folder"),
    [("IDAES_DATA", "chosen"), ("HOME", ".idaes"), ("LOCALAPPDATA", "idaes")],
)
def test_the_idaes_folders_are_made_where_idaes_looks(
    tmp_path, monkeypatch, variable, folder
):
    if variable == "LOCALAPPDATA":
        monkeypatch.setattr("tests.conftest.os.name", "nt")
    environ = {
        variable: str(tmp_path / "chosen" if variable == "IDAES_DATA" else tmp_path)
    }

    _make_idaes_directories(environ)
    # A second worker, or a second session, finds them made.
    _make_idaes_directories(environ)

    for name in ("bin", "testing"):
        assert (tmp_path / folder / name).is_dir()
