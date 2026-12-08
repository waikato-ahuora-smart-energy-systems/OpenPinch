"""Tell whether PyPI holds an OpenPinch version.

Prints ``present`` (HTTP 200) or ``absent`` (HTTP 404) for the version's JSON
page. Any other answer, a server error or a failed connection, exits 1: a
release must not read a failed lookup as an absent version, or a version PyPI
holds with no tag could be tagged on another commit (Codex review of #704).
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from collections.abc import Callable

URL = "https://pypi.org/pypi/OpenPinch/{version}/json"


class LookupFailed(RuntimeError):
    """PyPI gave no answer that says whether it holds the version."""


def version_state(
    version: str,
    *,
    opener: Callable = urllib.request.urlopen,
    timeout: float = 30.0,
) -> str:
    """``"present"`` or ``"absent"``; :class:`LookupFailed` otherwise."""
    url = URL.format(version=version)
    try:
        with opener(url, timeout=timeout) as response:
            status = response.status
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "absent"
        raise LookupFailed(f"PyPI answered {exc.code} for {url}.") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LookupFailed(f"PyPI could not be reached for {url}: {exc}.") from exc
    if status == 200:
        return "present"
    raise LookupFailed(f"PyPI answered {status} for {url}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    try:
        print(version_state(args.version))
    except LookupFailed as exc:
        print(f"::error title=PyPI lookup failed::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
