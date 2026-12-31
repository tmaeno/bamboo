"""A stuck question that says where the row should have gone (``to``; the output contract's v0.10.21): taken, its rows
read by :class:`~.reads.Reading`, and answered as the contract's ``why_not``.

The question ends at a stop where it names no task or job status, where the row is not there or holds another value
than the one asked about, and where that is already the status to go to.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Union

from ..answer import Run, Step
from ..contract import WHY_NOT_LAID
from ..intake import (
    ROW,
    ROW_MISSING,
    STUCK,
    TO_IS_HELD,
    TO_NOT_A_STATUS,
    VALUE_NOT_HELD,
    Stop,
)
from .answer import Answerer
from .book import Book
from .entity import ENTITIES
from .reads import Laid, Reading

#: What every answer is limited by.
LIMITS = {
    "pin_checked": False,
    "config_values_seen": False,
    "clock": "the database's, as UTC, at the last as_of",
    "outside_processes_seen": False,
    "earlier_writes": "looked for in the SELECT's own def only, not in its callers or what it calls",
}


def take(question: Mapping[str, Any], book: Book) -> Union[Reading, Stop]:
    """The reading of the rows the question needs, or the stop it ends at."""
    to = question.get("to")
    if question["kind"] != STUCK or not to:
        raise ValueError("only a stuck question with a to is answered here")
    entity = next(
        (e for e in ENTITIES.values() if e.status == question["subject"]), None
    )
    if entity is None:
        known = " and ".join(e.status for e in ENTITIES.values())
        return Stop(TO_NOT_A_STATUS, f"a row goes on to a value only of {known}")
    if to == question["observed"]:
        return Stop(TO_IS_HELD, f"the row is asked about as {to}, where it should go")
    return Reading(book, entity.name, int(question["key"]), to)


def answered(
    question: Mapping[str, Any], reading: Reading, answerer: Answerer
) -> Union[Run, Stop]:
    """The run that answers the question from the rows *reading* took, or the stop it ends at."""
    laid = reading.laid()
    if not laid.statuses:
        why = "no live table holds a row of this id"
        if not laid.own_read:
            why = "a table the row may stand in was not read"
        return Stop(ROW_MISSING, why, need=ROW)
    if question["observed"] not in laid.statuses:
        found = laid.statuses[0]
        why = "the row at the fetch holds another value"
        return Stop(VALUE_NOT_HELD, why, found=found, found_at=laid.as_of[0])
    why_not = _why_not(reading, laid, answerer)
    about = {k: why_not[k] for k in ("entity", "to")} | {"key": question["key"]}
    step = Step("q0", "WHY-NOT", about, "DRIVER")
    end = {"part": "DRIVER", "form": WHY_NOT_LAID, "reason": None}
    return Run(dict(question), [step], end, why_not=why_not, limits=dict(LIMITS))


def _why_not(reading: Reading, laid: Laid, answerer: Answerer) -> dict[str, Any]:
    book, entity = reading.book, reading.entity.name
    out: dict[str, Any] = {
        "entity": entity,
        "to": reading.to,
        "to_known": reading.to in book.ways[entity],
        "as_of": laid.as_of,
        "rows_changed": laid.changed,
        "book": {"dump": book.dump, "version": book.version, "pin": book.pin},
        "tables": [asdict(t) for t in laid.tables],
        "ways": [],
        "whole": _counts([]),
        "messages": [],
        "by_value": [],
    }
    if laid.question is None:
        return out
    got = answerer.answer(laid.question)
    return out | {
        "ways": got["ways"],
        "whole": _counts(got["ways"]),
        "messages": got.get("messages", []),
        "by_value": got["by_value"],
    }


def _counts(ways: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts alone: that no way is found open does not say that there is none."""
    says = Counter(w["says"] for w in ways if "says" in w)
    return {
        "kinds": dict(sorted(Counter(w["kind"] for w in ways).items())),
        "says": dict(sorted(says.items())),
        "not_traced": sum(w.get("mark") == "open" for w in ways),
        "not_read": says["cannot-say"],
    }
