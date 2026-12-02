"""A workspace's case dashboards are told apart on one page.

Cases of one workspace share their root zone's address, so two of their
dashboards on one page registered the same widget keys, and the workspace's
``show_dashboard`` had no way to pass a namespace (raised by the review of
#600).
"""

from __future__ import annotations

from OpenPinch import PinchProblem, PinchWorkspace


def test_a_case_dashboard_is_namespaced_by_its_case(monkeypatch):
    keys = []
    monkeypatch.setattr(
        PinchProblem,
        "show_dashboard",
        lambda self, **kwargs: keys.append(kwargs["key"]),
    )
    workspace = PinchWorkspace(source="chocolate_factory.json")

    workspace.show_dashboard(case_name="baseline")
    workspace.show_dashboard(case_name="baseline", key="mine")

    assert keys == ["baseline", "mine"]
