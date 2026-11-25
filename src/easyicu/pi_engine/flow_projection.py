"""Shared cohort attrition denominators for result exports."""

from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar


Step = TypeVar("Step")


def flow_with_denominators(
    steps: Iterable[Step], count: Callable[[Step], int | None]
) -> Iterator[tuple[Step, int | None]]:
    previous_n = None
    for index, step in enumerate(steps):
        n = count(step)
        yield step, previous_n if index else n
        previous_n = n
