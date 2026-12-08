"""Whether PyPI holds a version, told apart from a failed lookup (Codex review
of #704): a server or connection error must not read as "absent"."""

from __future__ import annotations

import urllib.error

import pytest

from scripts.pypi_version_state import LookupFailed, version_state


def _raising(code):
    def opener(url, timeout):
        raise urllib.error.HTTPError(url, code, "error", hdrs=None, fp=None)

    return opener


def test_a_server_error_is_a_failed_lookup_not_an_absent_version():
    with pytest.raises(LookupFailed, match="503"):
        version_state("0.10.3", opener=_raising(503))


def test_only_a_not_found_answer_is_an_absent_version():
    assert version_state("0.10.3", opener=_raising(404)) == "absent"
