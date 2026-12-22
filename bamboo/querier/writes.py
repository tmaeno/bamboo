"""WRITES (design B.5), increment W-a: the candidates of both readings and their value fit (design 3.15.100; the
auditor's R1565 - R1568).

The map answers which Writes may write the attribute A (``writers_of(A)``) and which may move it off V
(``moving_off(A, V)``); W-a reads those answers as given and adds only the fit of each candidate to V:

- INTO, for each Write of writers_of(A) (a DELETE is moving_off's, never here): the map's ``values_of(write)`` is the
  value fit (literals, flushes through persisted_by, SQL binds with their lists).  may_write(V) True fits; False rules
  the Write out, with the values' premises (bind-runner-reads-only for a closed bind list); None is unknown, kept with
  the values' reasons -- unless the value is a runtime Template, which core.texts.match reads against str(V) (its
  answer tested by ``is None``: a hole-less Template that matches gives {}).  A match fits, as possible.  A no-match
  rules the Write out only where nothing lies between the rendered string and the stored column (R1567 1): an
  attribute store whose every persisted_by entry is ``as-stored`` and whose persisted_open is empty.  An SQL Write is
  never taken as stored as rendered (R1571): the corpus truncates binds (truncateStringAttr) before they reach the
  column, and only the map's bind reader could state per bind that the value reaches it unchanged.  A
  ``transformed`` entry (truncate:N among them), an ``unknown`` one, or an open cause keeps it unknown, naming the
  transform or the cause.  The hole semantics are template_regex's (re.S: a hole
  reads any text, line breaks included; an integer-format hole reads Python's int text, R1568), so a no-match rests on
  no premise of its own.  A passthrough is unknown, naming its attribute for ORIGIN (B.9).
- NOT-OUT: moving_off's movers as given.  A mover whose can_run is False is ruled out with its premises; True or None
  is kept.  The Writes dropped as writing only V ride along.

Both readings carry the answer's ``complete``, ``premises``, ``opened`` and ``unresolved`` as given: a list that is not
complete never lets a step claim "no other writer".  The answer's premises (writers_of's / moving_off's census ones)
back that completeness only; a Candidate carries its own Write's premises (its values', its can_run's), never the
census's, so a fit or ruled-out of a named Write does not rest on what the census did not find (R1569 1).  Row fit,
``many`` per row and the pass-through of co-writes and records_history are W-b's, after ROWS gives the row's values.

The map's views are handed in, typed by Protocols that mirror its definitions (listed with the blobs).  Over a dump
they are panda.view.WritesReader's (M3 row 2); without a FlowView it reads no Python condition of a store, and the
answer says so (``conditions_read``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core import expr as core_expr

INTO, NOT_OUT = "INTO", "NOT-OUT"
#: panda.persisted's ways a stored value reaches its statement (persisted.py:143-145)
AS_STORED = "as-stored"
#: Why a candidate is unknown or ruled out (kept for the measure; not a Code)
TEMPLATE_CANNOT_GIVE = "the template cannot give V"
PASSTHROUGH = "passthrough"
FLUSH_TRANSFORMED, FLUSH_UNKNOWN, FLUSH_OPEN, NO_FLUSH = ("a flush transforms the value", "a flush not read",
                                                          "persisted_open", "no flush read")
SQL_BIND_NOT_TRACED = "an SQL bind not traced to its template"
CANNOT_RUN = "cannot run with A = V"


class WriteValueLike(Protocol):
    """panda.writes.WriteValue (writes.py:93): the written value's kind, its Expr, the passed-through attribute."""

    @property
    def kind(self) -> str: ...
    @property
    def value(self) -> Any: ...
    @property
    def attr(self) -> Any: ...


class PersistedEntryLike(Protocol):
    """panda.writes.PersistedEntry (writes.py:67): a statement a store reaches its row by, how the value reaches it."""

    @property
    def statement(self) -> Any: ...
    @property
    def kind(self) -> str: ...
    @property
    def transforms(self) -> Sequence[str]: ...


class WriteLike(Protocol):
    """panda.writes.Write (writes.py:111): the fields W-a reads."""

    @property
    def site(self) -> Any: ...
    @property
    def kind(self) -> str: ...
    @property
    def value(self) -> WriteValueLike: ...
    @property
    def statement(self) -> Any: ...
    @property
    def persisted_by(self) -> Sequence[PersistedEntryLike]: ...
    @property
    def persisted_open(self) -> Sequence[Mapping[str, Any]]: ...


class WritersLike(Protocol):
    """panda.writes.Writers (writes.py:806): writers_of's answer."""

    @property
    def writes(self) -> Sequence[WriteLike]: ...
    @property
    def complete(self) -> bool: ...
    @property
    def premises(self) -> Sequence[str]: ...
    @property
    def opened(self) -> Sequence[str]: ...
    @property
    def unresolved(self) -> Sequence[Any]: ...


class WriteValuesLike(Protocol):
    """panda.movers.WriteValues (movers.py:76): the values a Write may write, with may_write for INTO."""

    @property
    def reasons(self) -> Sequence[str]: ...
    @property
    def premises(self) -> Sequence[str]: ...

    def may_write(self, value: object) -> Optional[bool]: ...


class VerdictLike(Protocol):
    """panda.movers.Verdict (movers.py:178): True / False / None with its reasons and premises."""

    @property
    def value(self) -> Optional[bool]: ...
    @property
    def reasons(self) -> Sequence[str]: ...
    @property
    def premises(self) -> Sequence[str]: ...


class MoverLike(Protocol):
    """panda.movers.Mover (movers.py:395): a Write that may move A off V, its verb, conditions and can_run."""

    @property
    def write(self) -> WriteLike: ...
    @property
    def verb(self) -> str: ...
    @property
    def conditions(self) -> Sequence[Any]: ...
    @property
    def can_run(self) -> VerdictLike: ...


class MoversLike(Protocol):
    """panda.movers.Movers (movers.py:403): moving_off's answer."""

    @property
    def movers(self) -> Sequence[MoverLike]: ...
    @property
    def complete(self) -> bool: ...
    @property
    def premises(self) -> Sequence[str]: ...
    @property
    def opened(self) -> Sequence[str]: ...
    @property
    def unresolved(self) -> Sequence[Any]: ...
    @property
    def dropped(self) -> Sequence[WriteLike]: ...
    @property
    def conditions_read(self) -> bool: ...


@dataclass(frozen=True)
class Candidate:
    """A Write (or a mover's Write) with why it fits, is unknown or is ruled out, and the premises that rests on."""

    write: Any
    reasons: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()
    #: NOT-OUT: the mover's verb and conditions, as moving_off gives them
    verb: Optional[str] = None
    conditions: tuple[Any, ...] = ()


@dataclass(frozen=True)
class WritesAnswer:
    """W-a's answer for one reading: the candidates by fit, and the map's answer's completeness as given."""

    reading: str
    fits: tuple[Candidate, ...]
    unknown: tuple[Candidate, ...]
    ruled_out: tuple[Candidate, ...]
    complete: bool
    premises: tuple[str, ...]
    opened: tuple[str, ...]
    unresolved: tuple[Any, ...]
    dropped: tuple[Any, ...] = ()
    #: NOT-OUT: whether the map read the Python conditions a store runs under (Movers.conditions_read).  Where False a
    #: store's empty ``conditions`` says nothing, never "runs under none"; INTO lists no conditions, so it is False
    conditions_read: bool = False


def _stored_as_rendered(write: WriteLike) -> tuple[bool, tuple[str, ...]]:
    """Whether nothing lies between the rendered value and the stored column (R1567 1), and else why not."""
    if write.statement is not None:
        return False, (SQL_BIND_NOT_TRACED,)  # R1571: until a bind reader states the value reaches the column as is
    if write.persisted_open:
        return False, (FLUSH_OPEN, *sorted({str(one.get("cause")) for one in write.persisted_open}))
    if not write.persisted_by:
        return False, (NO_FLUSH,)
    why: list[str] = []
    for entry in write.persisted_by:
        if entry.kind == AS_STORED and not entry.transforms:
            continue
        if entry.transforms:
            why.extend((FLUSH_TRANSFORMED, *entry.transforms))
        else:
            why.append(FLUSH_UNKNOWN)
    return not why, tuple(dict.fromkeys(why))


def into(writers: WritersLike, value: object, *, values_of: Callable[[WriteLike], WriteValuesLike],
         match: Callable[[Any, str], Optional[Mapping[Any, str]]]) -> WritesAnswer:
    """INTO's candidates: each Write of *writers* (writers_of(A)) fitted to *value* V (module docstring).  *values_of*
    is the map's values_of with the asked row's table and the statements bound; *match* is core.texts.match with its
    owner bound."""
    fits: list[Candidate] = []
    unknown: list[Candidate] = []
    ruled_out: list[Candidate] = []
    for write in writers.writes:
        held = values_of(write)
        may = held.may_write(value)
        if may is True:
            fits.append(Candidate(write, (), tuple(held.premises)))
            continue
        if may is False:
            ruled_out.append(Candidate(write, tuple(held.reasons), tuple(held.premises)))
            continue
        written = write.value
        if written.kind == "passthrough":
            unknown.append(Candidate(write, (PASSTHROUGH, str(written.attr)), tuple(held.premises)))
            continue
        if written.kind == "runtime" and isinstance(written.value, core_expr.Template):
            if match(written.value, str(value)) is not None:
                fits.append(Candidate(write, (), tuple(held.premises)))
                continue
            plain, why = _stored_as_rendered(write)
            if plain:
                ruled_out.append(Candidate(write, (TEMPLATE_CANNOT_GIVE,), tuple(held.premises)))
            else:
                unknown.append(Candidate(write, (TEMPLATE_CANNOT_GIVE, *why), tuple(held.premises)))
            continue
        unknown.append(Candidate(write, tuple(held.reasons), tuple(held.premises)))
    return WritesAnswer(INTO, tuple(fits), tuple(unknown), tuple(ruled_out), bool(writers.complete),
                        tuple(writers.premises), tuple(writers.opened), tuple(writers.unresolved))


def not_out(movers: MoversLike) -> WritesAnswer:
    """NOT-OUT's candidates: moving_off(A, V)'s movers as given, those whose can_run is False ruled out with its
    premises (module docstring)."""
    kept: list[Candidate] = []
    unknown: list[Candidate] = []
    ruled_out: list[Candidate] = []
    for mover in movers.movers:
        verdict = mover.can_run
        one = Candidate(mover.write, tuple(verdict.reasons), tuple(verdict.premises), mover.verb,
                        tuple(mover.conditions))
        if verdict.value is False:
            ruled_out.append(Candidate(one.write, (CANNOT_RUN, *one.reasons), one.premises, one.verb, one.conditions))
        elif verdict.value is True:
            kept.append(one)
        else:
            unknown.append(one)
    return WritesAnswer(NOT_OUT, tuple(kept), tuple(unknown), tuple(ruled_out), bool(movers.complete),
                        tuple(movers.premises), tuple(movers.opened), tuple(movers.unresolved),
                        tuple(movers.dropped), bool(movers.conditions_read))


def writes_of(answers: Iterable[WritesAnswer]) -> tuple[Any, ...]:
    """Every Write the answers keep as a candidate (fits and unknown), each once, in order."""
    return tuple(dict.fromkeys(one.write for answer in answers for one in (*answer.fits, *answer.unknown)))
