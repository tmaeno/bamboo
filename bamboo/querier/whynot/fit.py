"""Whether a SELECT would pick the row now, said by caller: each way its def is called sends its own texts with its
own values, and each text is laid on the rows read (:mod:`.conditions`)."""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from .conditions import Outcome, Rows, worked
from .statement import Reader

#: What is said of a SELECT.
PICKED, DEPENDS, NOT_PICKED, NO_ROW, CANNOT_SAY = (
    "picked",
    "depends",
    "not-picked",
    "no-row",
    "cannot-say",
)


class Form(NamedTuple):
    """One text a caller sends, with the values the map knows for it."""

    caller: str
    text: str
    known: Mapping[str, Any]


@dataclass
class Fails:
    """A condition no pairing of the rows meets, with every value it was compared with."""

    text: str
    now: dict[str, list]
    against: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Open:
    """A condition that cannot be said, and why."""

    text: str
    now: dict[str, list]
    kind: str
    why: str


@dataclass
class Way:
    """What one caller's texts do with the rows: ``picked``, ``open``, ``not`` or ``empty``."""

    caller: str
    state: str
    states: dict[str, int]
    fails: list[Fails]
    open: list[Open]
    no_row: list[str]
    unread: list[str]  #: tables whose rows were not read
    settled_by_unread: bool  #: whether all that is open hangs on those tables


@dataclass
class Fit:
    end: str
    says: str
    ways: list[Way]
    limits: list[str]
    unread: list[str]


def _state(states: Sequence[str]) -> str:
    kinds = set(states)
    if kinds <= {"not", "empty"} and "not" in kinds:
        return "not"
    if kinds == {"empty"}:
        return "empty"
    return (
        "picked" if kinds == {"picked"} else "open"
    )  # one text that fits is not enough: every text must


def _way(caller: str, outcomes: Sequence[Outcome]) -> Way:
    state = _state([o.state for o in outcomes])
    fails: dict[str, Fails] = {}
    opens: dict[str, Open] = {}
    no_row: set[str] = set()
    unread: set[str] = set()
    only = state == "open"
    for outcome in outcomes:
        selects = outcome.selects()
        unread |= {t for s in selects if s.state == "open" for t in s.unread}
        only = only and not any(s.state == "open" and not s.unread for s in selects)
        for select in selects:
            if select.state == "not" and (together := _together(select)):
                fails.setdefault(together.text, together)
            if select.state == "empty":
                no_row |= set(select.empty)
            every = (1 << select.pairings) - 1
            alive = every
            for one in select.conditions:
                alive &= ~one.failed
            for one in select.conditions:
                if every and one.failed == every:
                    said = fails.setdefault(one.text, Fails(one.text, one.now))
                    if one.binds not in said.against:
                        said.against.append(one.binds)
                elif outcome.state == "open" and select.state != "empty":
                    if select.unread:  # said by the tables, not condition by condition
                        continue
                    if one.why and not every or alive & ~(one.met | one.failed):
                        kind, why = one.why or ("", "")
                        opens.setdefault(one.text, Open(one.text, one.now, kind, why))
    states = dict(Counter(o.state for o in outcomes))
    return Way(
        caller,
        state,
        states,
        list(fails.values()),
        list(opens.values()),
        sorted(no_row),
        sorted(unread),
        only and bool(unread),
    )


def _together(select: Any) -> Fails | None:
    """The conditions that leave out each pairing of the rows, where no single one leaves out them all."""
    every = (1 << select.pairings) - 1
    some = [c for c in select.conditions if c.failed]
    left_out = 0
    for one in some:
        left_out |= one.failed
    if not every or left_out != every or any(c.failed == every for c in some):
        return None
    now = {column: held for c in some for column, held in c.now.items()}
    text = "no one row meets both " if len(some) == 2 else "no one row meets all of "
    return Fails(text + " AND ".join(f"({c.text})" for c in some), now, [{}])


def _merged(outcomes: Sequence[Outcome], columns: str) -> Outcome:
    """One text's outcome over the states the rows may be in.  Where they differ, the conditions that differ are open.

    columns: what the run writes before the SELECT
    """
    now = outcomes[0]
    states = {o.state for o in outcomes}
    if len(outcomes) == 1 or states == {"picked"} or states <= {"not", "empty"}:
        return now
    out = copy.deepcopy(now)
    out.state = "open"
    for select, *others in zip(*(o.selects() for o in (out, *outcomes)), strict=True):
        states = {o.state for o in others}
        if len(states) > 1:
            select.state = "open"
        for one, *same in zip(
            select.conditions, *(o.conditions for o in others), strict=True
        ):
            if len({(c.met, c.failed, c.why) for c in same}) > 1:
                one.met = one.failed = 0
                one.why = ("written", f"the same run writes {columns} before it")
    return out


def fit(
    end: str,
    forms: Sequence[Form],
    reader: Reader,
    held: Sequence[Rows],
    columns: str = "",
) -> Fit:
    """What the SELECT at *end* does with the rows, over every caller's *forms*.

    held: the rows as they are now, first, and as the same run may leave them before the SELECT; *columns*: what differs
    """
    done: dict[tuple, Outcome] = {}
    by: dict[str, list[Outcome]] = {}
    for form in forms:
        key = (form.text, repr(sorted(form.known.items())))
        if key not in done:
            done[key] = _merged(
                [worked(reader, form.text, form.known, rows) for rows in held], columns
            )
        by.setdefault(form.caller, []).append(done[key])
    ways = [_way(caller, outcomes) for caller, outcomes in by.items()]
    states = {w.state for w in ways}
    if not ways:
        says = CANNOT_SAY
    elif "picked" in states:
        says = PICKED
    elif "open" in states:
        hangs = all(w.settled_by_unread for w in ways if w.state == "open")
        says = CANNOT_SAY if hangs else DEPENDS
    else:
        says = NO_ROW if states == {"empty"} else NOT_PICKED
    limits = sorted(
        {text for o in done.values() for s in o.selects() for text in s.limits}
    )
    unread = sorted({t for w in ways for t in w.unread})
    return Fit(end, says, ways, limits, unread)
