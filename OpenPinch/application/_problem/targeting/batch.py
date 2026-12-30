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
from dataclasses import dataclass, field
from typing import Any

from ....analysis.orc.search import OrcTargetingError
from ....contracts.hpr import HPRTargetingError
from ....domain.zone import Zone

__all__ = ["TARGET_FAILURES", "Answers", "Batch", "answers_of_one_call"]

# A target that ran and failed. Any other error goes through.
TARGET_FAILURES = (HPRTargetingError, OrcTargetingError)

# The package's own files, which a warning to its caller skips.
_PACKAGE = __file__.rpartition("application")[0]


@dataclass
class Answers:
    """The targets one call asked for, and those it could not give."""

    asked: int = 0
    failures: list[str] = field(default_factory=list)

    def warn(self) -> None:
        """Name each zone and period without an answer in one warning."""
        if self.failures:
            warnings.warn(
                f"No answer for {len(self.failures)} of {self.asked} targets. "
                + " ".join(self.failures),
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


class Batch:
    """The zones of one call for ``target_id`` in one period."""

    def __init__(self, target_id: str, answers: Answers) -> None:
        self._target_id = target_id
        self._answers = answers
        self._answered = 0
        self._failures: list[ValueError] = []

    def attempt(self, service: Callable | None) -> Callable | None:
        """``service``, which leaves a zone it fails on without its target."""
        if service is None:
            return None

        def run(zone: Zone, args: dict[str, Any] | None):
            self._answers.asked += 1
            try:
                service(zone, args)
            except TARGET_FAILURES as error:
                zone.targets.pop(self._target_id, None)
                error.zone = zone.address
                error.period_id = (args or {}).get("period_id")
                self._failures.append(error)
                self._answers.failures.append(
                    f"{_place(zone, error.period_id)}: {error}"
                )
            else:
                self._answered += 1
            return zone

        return run

    @property
    def unanswered(self) -> frozenset[str]:
        """The addresses of the zones without an answer."""
        return frozenset(error.zone for error in self._failures)

    def settle(self) -> None:
        """Raise where no zone has an answer: the error of the zone asked for,
        which comes after those below it."""
        if self._failures and not self._answered:
            raise self._failures[-1]


def _place(zone: Zone, period_id: str | None) -> str:
    if period_id is None or len(zone.period_ids or {}) < 2:
        return zone.address
    return f"{zone.address} in period {period_id!r}"
