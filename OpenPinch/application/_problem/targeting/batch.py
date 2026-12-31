"""What a call for many zones or periods could not answer.

One zone or period whose target fails does not end the call: the others keep
their targets, one warning names it with its reason, and the error is raised
only where nothing has an answer.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from ....analysis.orc.search import OrcTargetingError
from ....analysis.targeting.context import place_name
from ....contracts.hpr import HPRTargetingError
from ....domain.zone import Zone

__all__ = [
    "TARGET_FAILURES",
    "Answers",
    "Batch",
    "answers_of_one_call",
    "for_every_period",
]

# A target that ran and failed. Any other error goes through.
TARGET_FAILURES = (HPRTargetingError, OrcTargetingError)

# The package's own files, which a warning to its caller skips.
_PACKAGE = __file__.rpartition("application")[0]


@dataclass
class Answers:
    """The targets one call asked for, and those it could not give."""

    asked: int = 0
    failures: list[str] = field(default_factory=list)
    # Why each target that has no machine has none.
    no_machine: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # A call for every period settles them together: a period without any
    # answer is then no error of its own.
    all_periods: bool = False
    # The periods with an answer, and the last error of each period.
    answered: set[str | None] = field(default_factory=set)
    errors: dict[str | None, ValueError] = field(default_factory=dict)

    def warn(self) -> None:
        """Name each zone and period without an answer, or without a machine, in
        one warning."""
        said = []
        if self.failures:
            said = [f"No answer for {len(self.failures)} of {self.asked} targets."]
            said += self.failures
        if self.no_machine:
            said.append(
                f"{len(self.no_machine)} of {self.asked} targets have no machine: "
                "each is the case without one."
            )
            said += self.no_machine
        said += self.notes
        if said:
            warnings.warn(
                " ".join(said),
                UserWarning,
                # Python 3.12 and 3.13 never match a prefix that is the whole
                # file name.
                skip_file_prefixes=(
                    _PACKAGE,
                    contextlib.__file__.removesuffix(".py"),
                ),
            )


# The answers of the running call; None outside one.
_ANSWERS: ContextVar[Answers | None] = ContextVar("answers", default=None)


@contextmanager
def answers_of_one_call() -> Iterator[Answers]:
    """The answers of one call, also of the calls it makes for each period,
    warned of once when it ends."""
    outer = _ANSWERS.get()
    if outer is not None:
        yield outer
        return
    answers = Answers()
    token = _ANSWERS.set(answers)
    try:
        yield answers
    finally:
        _ANSWERS.reset(token)
    answers.warn()


def for_every_period() -> bool:
    """Whether the running call is one for every period."""
    answers = _ANSWERS.get()
    return answers is not None and answers.all_periods


class Batch:
    """The zones of one call for ``target_id`` in one period, a name or, where the
    service chooses the target of each zone, a function of the zone."""

    def __init__(
        self, target_id: str | Callable[[Zone], str | None], answers: Answers
    ) -> None:
        self._target_of = target_id if callable(target_id) else lambda _: target_id
        self._answers = answers
        self._answered = 0
        self._failures: list[ValueError] = []
        self._before = replace(
            answers,
            failures=list(answers.failures),
            no_machine=list(answers.no_machine),
        )

    def attempt(self, service: Callable | None) -> Callable | None:
        """``service``, which leaves a zone it fails on without its target."""
        if service is None:
            return None

        def run(zone: Zone, args: dict[str, Any] | None):
            self._answers.asked += 1
            period_id = (args or {}).get("period_id")
            try:
                service(zone, args)
            except TARGET_FAILURES as error:
                if (target_type := self._target_of(zone)) is not None:
                    zone.fail_target(target_type, error)
                error.zone = zone.address
                error.period_id = period_id
                self._failures.append(error)
                self._answers.errors[period_id] = error
                self._answers.failures.append(
                    f"{place_name(zone, error.period_id)}: {error}"
                )
            else:
                self._answered += 1
                self._answers.answered.add(period_id)
                target = zone.targets.get(self._target_of(zone))
                if reason := getattr(target, "no_machine_reason", None):
                    self._answers.no_machine.append(reason)
            return zone

        return run

    def withdraw(self) -> None:
        """Take its answers back, for a call that is run again."""
        before, answers = self._before, self._answers
        answers.asked = before.asked
        answers.failures[:] = before.failures
        answers.no_machine[:] = before.no_machine

    @property
    def unanswered(self) -> frozenset[str]:
        """The addresses of the zones without an answer."""
        return frozenset(error.zone for error in self._failures)

    def settle(self) -> None:
        """Raise where no zone has an answer: the error of the zone asked for,
        which comes after those below it. A call for every period does so where
        no period has one."""
        if self._failures and not self._answered and not self._answers.all_periods:
            raise self._failures[-1]
