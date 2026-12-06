"""Public members of the user-facing classes declare what they return."""

from __future__ import annotations

import inspect

import pytest

from OpenPinch import PinchProblem, PinchWorkspace
from OpenPinch.application._problem.accessors.target import (
    _AllPeriodsTargetAccessor,
    _TargetAccessor,
)

ANNOTATED_CLASSES = [
    PinchProblem,
    PinchWorkspace,
    _TargetAccessor,
    _AllPeriodsTargetAccessor,
]


def _unannotated(cls) -> list[str]:
    missing = []
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            function = member.fget
        elif isinstance(member, (staticmethod, classmethod)):
            function = member.__func__
        elif inspect.isfunction(member):
            function = member
        else:
            continue
        if inspect.signature(function).return_annotation is inspect.Signature.empty:
            missing.append(name)
    return missing


@pytest.mark.parametrize("cls", ANNOTATED_CLASSES, ids=lambda cls: cls.__name__)
def test_every_public_member_has_a_return_annotation(cls):
    assert _unannotated(cls) == []
