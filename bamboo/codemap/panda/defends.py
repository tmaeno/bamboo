"""Where each def begins and ends its transactions, by keys (M9 stage 2).

What :mod:`bamboo.codemap.panda.transactions` says of a function by its spelling and its lines, said of the def by its
DefKey and of each place by its statement's key: two defs of one spelling, and two statements that begin on one line, are
told apart.  The locks of the statements it runs are not here: no reader asks them.

One record per def that begins, commits or rolls back a transaction, by itself or below a call
(:class:`DefEnds`).  A def of the corpus with no record does none of them, by the same reading.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, cast

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.corpus import DefIndex, span_of
from bamboo.codemap.core.keys import DefKey, StmtKey, from_json, to_json
from bamboo.codemap.core.models import ThroughEnd
from bamboo.codemap.panda import transactions

#: The keys-schema versions whose dumps hold the records: an older one's silence says nothing.
DEF_ENDS_KEYS = ("0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")

COMMIT, ROLLBACK = "commit", "rollback"


class DefEndsMissing(ValueError):
    """A dump older than :data:`DEF_ENDS_KEYS`, or of a build that read no def."""


@dataclass(frozen=True, slots=True)
class EndBelow:
    """A statement of a def with a call that may end the def's transaction below it: *kinds*, a commit first, and
    *leaves* as :class:`bamboo.codemap.core.models.ThroughEnd` says it."""

    at: StmtKey
    kinds: tuple[str, ...]
    leaves: bool = False

    def __post_init__(self) -> None:
        if self.kinds not in ((COMMIT,), (ROLLBACK,), (COMMIT, ROLLBACK)):
            raise ValueError(f"an end below a call is a commit, a rollback or either: {self}")


@dataclass(frozen=True, slots=True)
class DefEnds:
    """The statements of *def_* that begin, commit and roll back a transaction, and those with a call that may end it
    *below*; None there where the build read no call."""

    def_: DefKey
    begins: tuple[StmtKey, ...] = ()
    commits: tuple[StmtKey, ...] = ()
    rollbacks: tuple[StmtKey, ...] = ()
    below: Optional[tuple[EndBelow, ...]] = ()


def read(index: DefIndex, below: Optional[Callable[[DefKey], Iterable[tuple[ast.expr, ThroughEnd]]]]
         ) -> list[DefEnds]:  # fmt: skip
    """The record of each def of *index* that has one, by its key.  *below*: the calls of a def that may end its
    transaction (:meth:`bamboo.codemap.panda.hiddenends.HiddenEnds.at`); None where no call was read."""
    found = []
    for tree in index.trees.values():
        if tree.body and getattr(tree.body[0], "parent", None) is None:
            pathcond.attach_parents(tree)
        for node in ast.walk(tree):
            record = index.record_of(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            if record is None:
                continue
            key = record.key
            begins, commits, rollbacks = (
                tuple(sorted((span_of(key.module, one) for one in some), key=_place)) for some in transactions._ends_of(node))
            held = _below(key, below(key)) if below is not None else None
            if begins or commits or rollbacks or held or held is None:
                found.append(DefEnds(key, begins, commits, rollbacks, held))
    return sorted(found, key=lambda one: str(one.def_))


def _place(one: StmtKey) -> tuple[int, int, int, int]:
    return (one.line, one.col, one.end_line, one.end_col)


def _below(def_: DefKey, calls: Iterable[tuple[ast.expr, ThroughEnd]]) -> tuple[EndBelow, ...]:
    """The calls of one statement together, those that end as a ``with`` is left apart."""
    kinds: dict[tuple[StmtKey, bool], set[str]] = defaultdict(set)
    for call, one in calls:
        statement = transactions._statement_of(call)
        if statement is None:
            raise ValueError(f"a call that may end a transaction stands in no statement: {def_}, line {one.line}")
        kinds[span_of(def_.module, statement), one.leaves] |= {way.kind for way in one.ends}
    return tuple(EndBelow(at, tuple(sorted(some)), leaves)
                 for (at, leaves), some in sorted(kinds.items(), key=lambda held: (_place(held[0][0]), held[0][1])))  # fmt: skip


def def_ends_json(one: DefEnds) -> dict[str, Any]:
    below = None if one.below is None else [
        {"at": to_json(two.at), "kinds": list(two.kinds), "leaves": two.leaves} for two in one.below]  # fmt: skip
    return {"def": to_json(one.def_), "begins": [to_json(at) for at in one.begins],
            "commits": [to_json(at) for at in one.commits], "rollbacks": [to_json(at) for at in one.rollbacks],
            "below": below}  # fmt: skip


def def_ends_of(fragment: Any) -> Mapping[DefKey, DefEnds]:
    """The fragment's records by the def.  A def of the corpus that has none neither begins nor ends a transaction."""
    version = getattr(fragment, "keys_schema", None)
    if version not in DEF_ENDS_KEYS:
        raise DefEndsMissing(f"keys schema {version!r} says by no key where a def ends its transactions ({DEF_ENDS_KEYS})")
    if not fragment.defs:  # a build with no roots reads no call, and writes neither the defs nor this record
        raise DefEndsMissing("the build read no def: where one ends its transactions is not said")
    found: dict[DefKey, DefEnds] = {}
    for one in fragment.def_ends:
        key = from_json(one["def"], "DefKey")
        assert isinstance(key, DefKey)
        begins, commits, rollbacks = (
            tuple(_statement(at) for at in one[name]) for name in ("begins", "commits", "rollbacks"))  # fmt: skip
        below = None if one["below"] is None else tuple(
            EndBelow(_statement(two["at"]), tuple(two["kinds"]), two["leaves"]) for two in one["below"])  # fmt: skip
        found[key] = DefEnds(key, begins, commits, rollbacks, below)
    return found


def _statement(value: Any) -> StmtKey:
    return cast(StmtKey, from_json(value, "StmtKey"))
