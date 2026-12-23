"""DRIVER's first INTO slice, D1 (design B.14, 3.15.107 - 3.15.113), its core: which SQL statement's write began V's
present stay on the asked row.

Only a statement writes a row, so the candidates are the SQL Writes of W-a's INTO answer, one per site (R1666).  This
module holds what D1 concludes from answers handed to it: the candidates and what their value rules out (step 2), each
one's window (step 4, the database clock only), what its runs say (step 5's b to e) and the outcome (steps 6 and 7).
The asks, the placed records and RAN's answers are made by the wiring around it.  It writes no result.json (step 8).

- A candidate is ruled out by value only where each of its Writes is (one site may run one of several texts), and never
  where its statement is a flush: a flush writes what its object holds, loaded values too, and no list says anything of
  a load (step 2).  That holds until the dump tells the flushes made from the changed set alone.
- A copy (kind ``copy``) carries a value from another row.  It is neither ruled out nor the answer here (step 3).
- A run tied to the row wrote between its last before-print and its reached_by line (3.15.111).  It ran in the window
  only where that whole interval is inside it; one across an edge may have.  Log times and the database's differ by up
  to ``skew``: an interval is inside only with that much to spare, and across with that much more.  Its line shows that
  the statement ran, not that the write stands: a run counts as this candidate's only where its transaction is shown to
  have committed (RAN's write ``persisted``), else it may be (3.15.117).  Committed says nothing of the rows matched: an
  UPDATE that compares the status first may have matched none.
- Not-seen rules a candidate out; RAN gives it only with every print searched and its level known.
- The outcome is SETTLED where one candidate is left and the list of statements is whole; ``way`` says on what: its run
  was seen, a run that may be it was seen, or nothing was seen of it (elimination).  The claim is the statement, not a
  run: another run of it may stand unseen, so ``at`` is its window and the runs seen are evidence.
- A copy left alone is no answer: CARRIER, the question goes on at the row it copied from.
- Where the list is not whole the outcome is WRITERS_OPEN, whatever is left.  Where nothing is left, a rule-out, a
  premise or the list is wrong, since the row holds V: NONE_LEFT, never an answer.

Premises are carried as (key, verdict), for positive.stand to let a claim stand or not, in two parts (R1691).  The
claim rests on the list of statements and on what set the others aside; the row holds V, so the one left wrote it.  What
was seen of the one left (its value's fit, its run by the clocks) is more to say, never what the claim needs: were it
added, a run seen would make the claim weaker.  So ``way_premises`` holds it apart, and ``said`` falls back to
ELIMINATION where only that part does not stand.  A log time read against the database's rests on the clock keys
wherever one is, the absence of a run included.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Callable, Collection, Mapping, Optional, Protocol, Sequence

from bamboo.querier import ran as R
from bamboo.querier.writes import Candidate, WritesAnswer

Span = tuple[datetime.datetime, datetime.datetime]
Premise = tuple[str, Optional[str]]

#: a candidate's fit to V by its value (step 2)
FITS, OPEN, RULED_OUT = "fits", "open", "ruled out"
FLUSH = "a flush writes what its object holds"
COPY = "a copy carries a value from another row"
#: what is known of a candidate after its runs (step 5): it ran in its window, it may have, it cannot be told, and the
#: two ways it is set aside
RAN, MAY, UNTOLD, BY_VALUE, BY_ABSENCE = "ran", "may have run", "cannot be told", "by value", "by absence"
ACROSS = "a run across the window's edge"
NOT_COMMITTED = "a run whose commit is not shown"
CAME_ONLY = "a run came and its write is not seen"
NAMES_NO_ROW = "a run that names no row"
ELSEWHERE = "its runs seen stand outside the window"
NOT_LOOKED = "no run looked for"
#: the outcomes (step 6) and, of a settled one, what it stands on
SETTLED, POSSIBILITIES, WRITERS_OPEN, NONE_LEFT, CARRIER = ("settled", "possibilities", "writers open", "none left",
                                                            "a copy left")
#: SEEN is a committed run of the statement, its rows matched not known, never "the row's write seen"
SEEN, SEEN_UNNAMED, ELIMINATION = "its run seen", "a run that may be it seen", "elimination, no run seen"


class StatementListLike(Protocol):
    """The statement half of panda.writes.Writers (the map's dbwriters step): whether every statement that may write the
    column is in the list, why not, in its order, and what that rests on."""

    @property
    def statements_complete(self) -> bool: ...
    @property
    def statements_open(self) -> Sequence[str]: ...
    @property
    def premises(self) -> Sequence[Premise]: ...


@dataclass(frozen=True)
class Statement:
    """A candidate: the *writes* of one site, and what their values say of V."""

    site: Any
    writes: tuple[Any, ...]
    fit: str
    reasons: tuple[str, ...] = ()
    premises: tuple[Premise, ...] = ()
    #: every Write of the site sets the column to the database's clock, nothing added: V is the statement's own time
    clock: bool = False


@dataclass(frozen=True)
class Run:
    """A run of the candidate's function tied to the row that reached the write: it wrote between its last before-print
    and its reached_by line.  *persisted*: a committed print of the same run shows that its transaction committed, by
    what *rests* names (PATH.committed_by)."""

    after: datetime.datetime
    by: datetime.datetime
    persisted: bool
    evidence: Any = None
    rests: tuple[Premise, ...] = ()


@dataclass(frozen=True)
class Looked:
    """What was looked for of one candidate: RAN's *answer* over its window, the *runs* that reached the write wherever
    they stand, and the asks still open that could decide it."""

    answer: R.SpanAnswer
    runs: tuple[Run, ...] = ()
    asks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.answer.answer == R.REACHED and not self.runs:
            raise ValueError("RAN says reached and no run is handed")


@dataclass(frozen=True)
class Told:
    """One candidate after step 5: its *state*, why, and what that rests on."""

    statement: Statement
    state: str
    reasons: tuple[str, ...] = ()
    premises: tuple[Premise, ...] = ()
    runs: tuple[Run, ...] = ()
    asks: tuple[str, ...] = ()

    @property
    def aside(self) -> bool:
        return self.state in (BY_VALUE, BY_ABSENCE)


@dataclass(frozen=True)
class Outcome:
    """D1's answer (step 6).  *left* holds the candidates not set aside, *aside* the others with their reasons;
    *way* and *at* (when the statement wrote) are a settled outcome's.  *premises* are the claim's, *way_premises* what
    is said of the ones left (module docstring).  *opened* is the list's, for WRITERS_OPEN."""

    kind: str
    left: tuple[Told, ...]
    aside: tuple[Told, ...]
    way: Optional[str] = None
    at: Optional[Span] = None
    premises: tuple[Premise, ...] = ()
    way_premises: tuple[Premise, ...] = ()
    opened: tuple[str, ...] = ()

    def said(self, stands: Callable[[Sequence[Premise]], bool]) -> Optional[str]:
        """What a settled outcome may say under *stands* (positive.stand's answer for premises): its way; ELIMINATION
        where only what the way rests on does not stand; None where the claim does not, or nothing is settled."""
        if self.kind != SETTLED or not stands(self.premises):
            return None
        return self.way if stands((*self.premises, *self.way_premises)) else ELIMINATION


def _once(items: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(dict.fromkeys(items))


def _own_clock(write: Any) -> bool:
    return write.value.clock == "db" and write.value.offset is None


def statements(answer: WritesAnswer, flushed: Collection[Any]) -> tuple[Statement, ...]:
    """The candidates of W-a's INTO *answer*, one per site, in the answer's order; *flushed* holds the statements some
    store reaches its row by (Write.persisted_by)."""
    by_site: dict[Any, list[tuple[str, Candidate]]] = {}
    for fit, found in ((FITS, answer.fits), (OPEN, answer.unknown), (RULED_OUT, answer.ruled_out)):
        for one in found:
            if one.write.statement is not None:
                by_site.setdefault(one.write.site, []).append((fit, one))
    out: list[Statement] = []
    for site, held in by_site.items():
        writes = tuple(one.write for _, one in held)
        clock = all(_own_clock(write) for write in writes)
        if any(write.kind == "copy" for write in writes):
            out.append(Statement(site, writes, OPEN, (COPY,)))
            continue
        fits = [fit for fit, _ in held]
        kept = [one for fit, one in held if fit != RULED_OUT]
        if kept:
            fit = FITS if FITS in fits else OPEN
            out.append(Statement(site, writes, fit, _once([why for one in kept for why in one.reasons]),
                                 _once([key for one in kept for key in one.premises]), clock))
        elif any(write.statement in flushed for write in writes):
            out.append(Statement(site, writes, OPEN, (FLUSH,), (), clock))
        else:
            out.append(Statement(site, writes, RULED_OUT, _once([why for _, one in held for why in one.reasons]),
                                 _once([key for _, one in held for key in one.premises]), clock))
    return tuple(out)


def window(statement: Statement, *, value_at: Optional[datetime.datetime], grain: datetime.timedelta,
           born: datetime.datetime, fetched: datetime.datetime) -> Span:
    """When *statement* may have written V (step 4): V's own time where it writes the database's clock, *value_at* being
    V read as one and *grain* what the column keeps of it (a DATE's second); else from the first birth to the fetch."""
    if statement.clock and value_at is not None:
        return value_at, min(value_at + grain, fetched)
    return born, fetched


def told(statement: Statement, span: Span, looked: Optional[Looked], *, born: datetime.datetime,
         skew: datetime.timedelta, clocks: Sequence[str], verdicts: Mapping[str, Optional[str]]) -> Told:
    """Step 5 for one candidate over its window *span*; *looked* None where no run was looked for.  *span* and *born*,
    the identity's first birth, are the database's times; *skew* is what a log's may differ from them, and *clocks* the
    keys that rests on (host-clocks-in-step, the machines' log clock keys).  *verdicts* holds each premise key's
    verdict.  A not-seen that did not look from the birth to the window's end, the skew added at both, is refused (R1691
    3): a run logged late would be taken for none."""

    def named(keys: Sequence[Any]) -> tuple[Premise, ...]:
        return _once([key if isinstance(key, tuple) else (key, verdicts.get(key)) for key in keys])

    if statement.fit == RULED_OUT:
        return Told(statement, BY_VALUE, statement.reasons, named(statement.premises))
    own = named(statement.premises)
    if looked is None:
        return Told(statement, UNTOLD, (*statement.reasons, NOT_LOOKED), own)
    lo, hi = span
    seen = named([*statement.premises, *clocks])
    inside = tuple(one for one in looked.runs if lo + skew <= one.after and one.by <= hi - skew)
    stands = tuple(one for one in inside if one.persisted)
    if stands:
        return Told(statement, RAN, statement.reasons, _once([*seen, *(pair for one in stands for pair in one.rests)]),
                    stands, looked.asks)  # fmt: skip
    # every run that may be the one, with each reason it is not known to be
    across = tuple(one for one in looked.runs
                   if one not in inside and one.after <= hi + skew and one.by >= lo - skew)  # fmt: skip
    if inside or across:
        why = (*((NOT_COMMITTED,) if inside else ()), *((ACROSS,) if across else ()))
        return Told(statement, MAY, (*statement.reasons, *why), seen, (*inside, *across), looked.asks)
    answer = looked.answer
    if answer.answer == R.NOT_SEEN:
        if answer.span[0] > born - skew or answer.span[1] < hi + skew:
            raise ValueError(f"not seen over {answer.span}, which does not cover {(born - skew, hi + skew)}")
        return Told(statement, BY_ABSENCE, answer.reasons, named([*answer.premises, *clocks]))
    if answer.answer == R.REACHED:
        return Told(statement, UNTOLD, (*statement.reasons, ELSEWHERE), own, (), looked.asks)
    may = {R.CAME: CAME_ONLY}.get(answer.answer)
    if may is None:
        may = next((why for reason, why in ((R.NO_ID_HOLE, NAMES_NO_ROW), (R.RUN_BEFORE_SPAN, R.RUN_BEFORE_SPAN))
                    if reason in answer.reasons), None)
    if may is not None:
        return Told(statement, MAY, (*statement.reasons, may), seen, (), looked.asks)
    return Told(statement, UNTOLD, (*statement.reasons, *answer.reasons), own, (), looked.asks)


def outcome(candidates: Sequence[Told], listed: StatementListLike, spans: Mapping[Any, Span]) -> Outcome:
    """Steps 6 and 7 over every candidate; *spans* each site's window."""
    left = tuple(one for one in candidates if not one.aside)
    aside = tuple(one for one in candidates if one.aside)
    premises = _once([*listed.premises, *(key for one in aside for key in one.premises)])
    of_left = _once([key for one in left for key in one.premises])
    if not listed.statements_complete:
        return Outcome(WRITERS_OPEN, left, aside, premises=premises, way_premises=of_left,
                       opened=tuple(listed.statements_open))
    if not left:
        return Outcome(NONE_LEFT, left, aside, premises=premises)
    if len(left) > 1:
        return Outcome(POSSIBILITIES, left, aside, premises=premises, way_premises=of_left)
    one = left[0]
    if COPY in one.statement.reasons:
        return Outcome(CARRIER, left, aside, premises=premises, way_premises=of_left)
    way = {RAN: SEEN, MAY: SEEN_UNNAMED}.get(one.state, ELIMINATION)
    return Outcome(SETTLED, left, aside, way, spans[one.statement.site], premises, of_left)
