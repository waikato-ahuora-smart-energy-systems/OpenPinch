"""Every guide's python code blocks run, as a reader pasting them in turn would.

Review finding 34 (2026-12-16): the docs tests checked phrases and never ran a
block, so they passed while four blocks of the heat pump guide failed. Each
page under ``docs/guides`` with python blocks gets one test, in the ``docs``
lane, that runs its blocks in order in one namespace, from an empty working
directory. ``bash`` and ``text`` blocks are not run: they are install and test
commands and formulas.

Two guides are not in the list yet:

- ``heat-pump-workflows.rst``: its searches do not find their designs at the
  budgets the page documents (finding 1). It joins in review row R1, once
  they do.
- ``site-network-design.rst``: its placed-level site design runs to its
  300 s ``HENS_SITE_TIME_LIMIT``, too long for every pull request's docs
  lane (finding G-SITE-5 of the review). It joins once site design is faster.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

from tests.support.paths import REPOSITORY_ROOT

GUIDES_ROOT = REPOSITORY_ROOT / "docs" / "guides"
# See the module docstring for when each joins.
NOT_YET_RUN = frozenset({"heat-pump-workflows.rst", "site-network-design.rst"})
PYTHON_BLOCK = re.compile(r"^(?P<indent>\s*)\.\. code-block:: python\s*$")


def python_blocks(page: Path) -> list[tuple[int, str]]:
    """Return each python block of a reST page with its directive's line."""
    lines = page.read_text(encoding="utf-8").splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        directive = PYTHON_BLOCK.match(lines[index])
        index += 1
        if directive is None:
            continue
        line = index
        indent = len(directive["indent"])
        body = []
        while index < len(lines) and (
            not lines[index].strip()
            or len(lines[index]) - len(lines[index].lstrip()) > indent
        ):
            body.append(lines[index])
            index += 1
        blocks.append((line, textwrap.dedent("\n".join(body)).strip("\n")))
    return blocks


GUIDES = sorted(
    page
    for page in GUIDES_ROOT.glob("*.rst")
    if page.name not in NOT_YET_RUN and python_blocks(page)
)


@pytest.mark.docs
@pytest.mark.parametrize("guide", GUIDES, ids=lambda page: page.name)
def test_guide_code_blocks_run(guide: Path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    for line, code in python_blocks(guide):
        try:
            exec(compile(code, f"{guide.name}:{line}", "exec"), namespace)
        except Exception as error:
            raise AssertionError(
                f"{guide.name}: the block at line {line} failed: {error!r}"
            ) from error
