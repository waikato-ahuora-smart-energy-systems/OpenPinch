"""Public members of the user-facing classes declare what they return."""

from __future__ import annotations

import inspect
import json

import pytest

from OpenPinch import PinchProblem, PinchWorkspace
from OpenPinch.application._problem.accessors.design import (
    DesignAccessor,
)
from OpenPinch.application._problem.accessors.target import (
    AllPeriodsTargetAccessor,
    TargetAccessor,
)
from OpenPinch.application._problem.output.design_view import (
    HeatExchangerNetworkDesignView,
)
from OpenPinch.resources import read_sample_case

ANNOTATED_CLASSES = [
    PinchProblem,
    PinchWorkspace,
    TargetAccessor,
    AllPeriodsTargetAccessor,
    DesignAccessor,
    HeatExchangerNetworkDesignView,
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


def test_the_objects_users_receive_have_public_class_names():
    problem = PinchProblem()
    workspace = PinchWorkspace()
    workspace.load(json.loads(read_sample_case("basic_pinch.json")), case_name="a")
    batch = workspace.cases(["a"])
    received = [
        problem.target,
        problem.target.all_periods,
        problem.plot,
        problem.components,
        problem.design,
        batch,
        batch.target,
        batch.target.all_periods,
        batch.design,
    ]

    assert [
        type(item).__name__ for item in received if type(item).__name__[0] == "_"
    ] == []
