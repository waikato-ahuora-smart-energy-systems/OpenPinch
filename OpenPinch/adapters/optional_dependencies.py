"""Shared optional dependency error messages."""

from __future__ import annotations

from collections.abc import Iterable


def optional_dependency_error(
    *,
    package: str,
    purpose: str,
    extras: str | Iterable[str],
    docs: str | None = None,
) -> str:
    """Return a consistent message for unavailable optional dependencies."""
    extras_list = [extras] if isinstance(extras, str) else list(extras)
    installs = " or ".join(
        f'python -m pip install "openpinch[{extra}]"' for extra in extras_list
    )
    docs_text = f" See {docs}." if docs else ""
    return (
        f"{package} is required for {purpose}. "
        f"Install the optional dependency with {installs}.{docs_text}"
    )


def require_plotly(*, purpose: str, docs: str | None = None):
    """Return ``plotly.graph_objects``, or raise ``ImportError`` naming the extras.

    ``purpose`` and ``docs`` say what the caller needs Plotly for and where it
    is described.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError(
            optional_dependency_error(
                package="Plotly",
                purpose=purpose,
                extras=("notebook", "dashboard"),
                docs=docs,
            )
        ) from exc
    return go


__all__ = ["optional_dependency_error", "require_plotly"]
