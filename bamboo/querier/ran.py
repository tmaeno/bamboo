"""RAN (design B.11), increment RAN-a: did a run of the mover come to its write, or reach it, in a span, for the asked
row (design 3.15.101; the auditor's R1573 - R1576).

``ran(span, ...)`` answers per span (R1573 1): the window W is the only span handed until TRIGGER exists, whose spans
then call the same function.  It reads only placed records and what the asks searched:

- whose run (R1575): A1's asks fetch every line holding the strings, so a placed record counts for the asked row only
  where PLACE's tie ties it to that row (``THIS_ROW``).  A record tied to another row (``OTHER_ROW``) is that row's.  A
  refused tie (place's NO_IDENTITY, NOT_LAID, NOT_COVERED, UNPRINTABLE, NOT_PLACED) may be this row's, and a print
  with no hole PLACE can tie to the identity (``NO_ID_HOLE``) gives no per-row reading: either makes the answer
  unknown, naming it, and never counts toward not-seen;
- ``reached``: a record of a reached_by print (PATH.reached_by: the target's statement completed) in the span, tied
  to the row;
- ``came``: a record of a before-print (PATH.must_show(target).before) in the span, tied to the row, and no reached
  one;
- came and reached hold over W only (``scope`` "W", R1573 2): the run may have come outside a sub-span, so no reader
  may take them for one (``in_sub_span`` refuses).  Only not-seen carries over to a sub-span;
- ``not-seen`` (R1573 3): in the span no record of a before-print is placed, or every placed one is tied to another
  row.  A run may print it before the span and write inside it, so all this is read from ``since`` (3.15.111), the
  earliest time a run on this row could have started, to the span's end: a before-print tied to the row in [since, the
  span's start) gives unknown (``RUN_BEFORE_SPAN``).  That time is the identity's first birth, never the insert into
  the row's present table (``Since``); a run that creates the row starts before it, so a target whose def may do that
  gives unknown (``RUN_MAY_CREATE``).  And for every before-print, every file of its files answer was
  found ``followed``, or ``stream`` with files (their premises named, B.11 (iii)), was asked, and on every machine
  RECORDS' coverage() gives searched stretches covering [since, the span's end] with no unsearched part touching it (a
  machine's list cut or failed, a file not answered, a truncated read, a clock not known all show there as unsearched,
  in record.py's words).  A machine holding no such log is no gap.  The print's line must also be one its logger and
  handler write, by its level (3.15.108, B.7 F01, B.11 (iii)): the files answer's ``landing`` says what that rests on.
  An answer that does not say (a dump before the field), or names a key that does not hold (an assumed one included,
  until it is settled), gives no not-seen (unknown, ``LEVEL_UNKNOWN``);
- a record the asks fetched in [since, the span's end] that PLACE placed at no site, or placed run-ambiguous among
  sites that include a before or reached_by print (R1578), holds one of the asked strings and may be this print's
  record for this row: it blocks not-seen (unknown, ``UNPLACED_IN_SPAN``).  A record placed at another def's print is
  that print's and blocks nothing;
- ``unknown``: anything else, with its reasons.

A reached answer carries ``write`` (B.11's Out; design 3.15.103, R1596 2 / R1599 / R1603): ``persisted`` where a
record of a committed print (PATH.committed_by: a print every way to which passes a commit that itself runs only after
the target completed, in the same loop turn, and with no other end of the transaction before it; what that rests on is
its caller's to name) in the span is tied to the row -- its transaction committed, which covers a run that matched no
row, so the write says "rows matched unknown" and is never "V is the row's value now".
Otherwise ``unknown``, naming why: no committed print, one tied to another row, its tie refused or no identity hole,
or none placed in the span.  came, not-seen and unknown answers carry no ``write``.

Not here: not-reached and its reasons (with its span rule, carried to M3 with TIMELINE's T-a, R1597), caps
(F30 / F31), and a write rolled back or none, which come with must_show's after / cannot, TRIGGER and ROWS.  The map's
and RECORDS' answers are handed in, typed by Protocols; the commits behind ``committed`` come from the map's
transactions record (panda.view.transactions_of), by called name only.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

REACHED, CAME, NOT_SEEN, UNKNOWN = "reached", "came", "not-seen", "unknown"
#: came and reached hold over the window W only (R1573 2)
SCOPE_W = "W"
#: whose run a placed record is (R1575); a refusal is place's own reason
THIS_ROW, OTHER_ROW, NO_ID_HOLE = "this row", "another row", "no identity hole"
#: a line that another print may have written too, and that names the row if it is the one looked for (design 3.15.123):
#: RAN reads it as it reads a refused tie, and only T-2 and T-3 (stays) take it, as a possibility
MAY_BE_THIS_ROW = "may be this row"
#: the files answers RAN-a can rest a not-seen on (B.11 (iii))
FOLLOWED, STREAM = "followed", "stream"
NO_BEFORE_PRINT = "no print must show before the target"
NOT_ASKED, NOT_SEARCHED, FILES_HOW = "not asked", "not searched", "files"
ONLY_IN_W = "came / reached hold over W only"
PERSISTED, WRITE_UNKNOWN = "persisted", "unknown"
ROWS_MATCHED_UNKNOWN = "rows matched unknown"
NO_COMMITTED, COMMITTED_NOT_PLACED = "no committed print", "no committed print placed in the span"
UNPLACED_IN_SPAN = "a record of the asked strings in the span not placed"
RUN_BEFORE_SPAN = "a run came before the span and may write in it"
RUN_MAY_CREATE = "the target's def may create the row, so its run may start before the row's birth"
LEVEL_UNKNOWN = "the print's level not known to be logged"
#: the one verdict of a landing key a not-seen may rest on
HOLDS = "holds"

Span = tuple[datetime.datetime, datetime.datetime]


@dataclass(frozen=True)
class Since:
    """From when a run on the asked row is looked for (3.15.112).  *born* is the identity's first birth, the creation of
    the object (JobSpec.creationTime, JediTaskSpec.creationDate), never the insert into the row's present table: a job's
    row moves between tables, and its run may start while it stands in an earlier one.  *at* is no later than that,
    unless *shown* names what shows that no run from before *at* is still in flight."""

    at: datetime.datetime
    born: datetime.datetime
    shown: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.at > self.born and self.shown is None:
            raise ValueError(f"looked for from {self.at}, after the identity's birth {self.born}, with nothing shown")


class CoverageLike(Protocol):
    """bamboo.querier.logrecords.Coverage (RECORDS R-d2): one machine and string of an ask's record."""

    @property
    def machine(self) -> str: ...
    @property
    def searched(self) -> Sequence[tuple[datetime.datetime, datetime.datetime]]: ...
    @property
    def unsearched(self) -> Sequence[tuple[datetime.datetime, datetime.datetime, str]]: ...
    @property
    def premises(self) -> Sequence[str]: ...
    @property
    def nothing_to_search(self) -> bool: ...


class FilesAnswer(Protocol):
    """The map's log_files_of answer (panda LogFiles): each file and how it was found, the premises, the reasons.  Its
    ``landing`` comes with the log-premises build (3.15.40); a dump before it has none."""

    @property
    def files(self) -> Sequence[Any]: ...
    @property
    def premises(self) -> tuple[tuple[str, str], ...]: ...
    @property
    def reasons(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class Placement:
    """A placed record of one of the def's prints: its *site*, its time, and whose run PLACE's tie says it is
    (``THIS_ROW``, ``OTHER_ROW``, ``NO_ID_HOLE`` or the tie's refusal); *evidence* its record's token; *place* the
    file it stands in and its offset there, None where not handed."""

    site: Any
    at: datetime.datetime
    row: str
    evidence: Any = None
    place: Optional[tuple[str, int]] = None


@dataclass(frozen=True)
class Unplaced:
    """A record the asks fetched that PLACE placed at no site, or run-ambiguous among sites including a before or
    reached_by print (R1578): its time and its token."""

    at: datetime.datetime
    evidence: Any = None


@dataclass(frozen=True)
class FileAsked:
    """One file of an expected print's files answer: how it was found, and the coverage of the asks' records over it
    (None: not asked, or no record came back)."""

    file: str
    how: str
    coverage: Optional[Sequence[CoverageLike]]


@dataclass(frozen=True)
class Expected:
    """A before-print RAN-a looks for: its files, the files answer's premises and reasons, and A1's why where it was not
    asked at all.  *landing* is the files answer's own (3.15.40): the (key, verdict) pairs a line's landing rests on
    past the file list, () where it rests on nothing more, None where the answer does not say (keyword-only with no
    default: a caller that forgets it fails instead of reading not-seen past it)."""

    site: Any
    files: tuple[FileAsked, ...]
    premises: tuple[tuple[str, str], ...] = ()
    reasons: tuple[str, ...] = ()
    not_asked: Optional[str] = None
    landing: Optional[tuple[tuple[str, str], ...]] = field(kw_only=True)

    @classmethod
    def of(cls, site: Any, answer: FilesAnswer, coverage: Mapping[str, Sequence[CoverageLike]],
           not_asked: Optional[str] = None) -> Expected:
        """*site*'s, from its files *answer* and each asked file's *coverage*; a file not in it was not asked."""
        return cls(site, tuple(FileAsked(one.file, one.how, coverage.get(one.file)) for one in answer.files),
                   answer.premises, answer.reasons, not_asked, landing=getattr(answer, "landing", None))


@dataclass(frozen=True)
class SpanAnswer:
    span: Span
    answer: str
    #: "W" for came / reached (R1573 2); None for not-seen and unknown
    scope: Optional[str]
    evidence: tuple[Any, ...] = ()
    premises: tuple[Any, ...] = ()
    reasons: tuple[str, ...] = ()
    #: a reached answer's write (3.15.103): PERSISTED or WRITE_UNKNOWN, its reasons and evidence; None otherwise
    write: Optional[str] = None
    write_reasons: tuple[str, ...] = ()
    write_evidence: tuple[Any, ...] = ()

    def in_sub_span(self, sub: Span) -> SpanAnswer:
        """This answer read over *sub*, a part of its span: not-seen carries over; came and reached do not (R1573 2)."""
        if not (self.span[0] <= sub[0] <= sub[1] <= self.span[1]):
            raise ValueError(f"{sub} is not within {self.span}")
        if self.answer == NOT_SEEN:
            return SpanAnswer(sub, NOT_SEEN, None, self.evidence, self.premises, self.reasons)
        if self.answer in (CAME, REACHED) and sub != self.span:
            return SpanAnswer(sub, UNKNOWN, None, (), (), (ONLY_IN_W, self.answer))
        return SpanAnswer(sub, self.answer, self.scope, self.evidence, self.premises, self.reasons, self.write,
                          self.write_reasons, self.write_evidence)


def _gaps(span: Span, coverage: Sequence[CoverageLike]) -> tuple[list[str], list[str]]:
    """The gaps of *coverage* over *span* (record.py's words, "not searched" for a part no stretch covers) and the
    premises the searched stretches rest on."""
    gaps: list[str] = []
    premises: list[str] = []
    lo, hi = span
    for one in coverage:
        if one.nothing_to_search:
            continue
        for a, b, why in one.unsearched:
            if a <= hi and b >= lo:
                gaps.append(f"{one.machine}: {why}")
        at = lo
        for a, b in sorted(one.searched):
            if a <= at <= b:
                at = max(at, b)
        if at < hi:
            gaps.append(f"{one.machine}: {NOT_SEARCHED}")
        premises.extend(one.premises)
    return gaps, premises


def _write(inside: Sequence[Placement], committed: Sequence[Any]) -> tuple[str, tuple[str, ...], tuple[Any, ...]]:
    """A reached answer's write (module docstring): (PERSISTED or WRITE_UNKNOWN, reasons, evidence)."""
    if not committed:
        return WRITE_UNKNOWN, (NO_COMMITTED,), ()
    mine = [one.evidence for one in inside if one.site in committed and one.row == THIS_ROW]
    if mine:
        return PERSISTED, (ROWS_MATCHED_UNKNOWN,), tuple(mine)
    others = [one for one in inside if one.site in committed]
    if others:
        return WRITE_UNKNOWN, tuple(dict.fromkeys(one.row for one in others)), tuple(one.evidence for one in others)
    return WRITE_UNKNOWN, (COMMITTED_NOT_PLACED,), ()


def ran(span: Span, *, since: Since, may_create: bool, before: Sequence[Any], reached_by: Sequence[Any],
        placed: Sequence[Placement], unplaced: Sequence[Unplaced], expected: Mapping[Any, Expected],
        committed: Sequence[Any] = ()) -> SpanAnswer:
    """RAN-a's answer over *span* (module docstring): *before* and *reached_by* the target's print sites, *placed* the
    def's placed records, *unplaced* the asks' records PLACE did not place (R1578; keyword-only with no default, so a
    caller that forgets them fails instead of reading not-seen past them), *expected* each before-print's files and
    what the asks searched.  *since* (3.15.111): no run on this row started before it -- the identity's first birth
    across the tables it stands in, never the insert into the present one, unless something later is shown; *placed* and
    *unplaced* hold the records from there on.  *may_create* (3.15.112): the target's def may insert the identity's
    first row, itself or through what it calls."""
    lo, hi = span
    first = since.at
    if first > lo:
        raise ValueError(f"looked for from {first}, after the span's start {lo}")
    inside = [one for one in placed if lo <= one.at <= hi]
    mine = [one for one in inside if one.row == THIS_ROW]
    reached = [one.evidence for one in mine if one.site in reached_by]
    if reached:
        write, why, evidence = _write(inside, committed)
        return SpanAnswer(span, REACHED, SCOPE_W, tuple(reached), write=write, write_reasons=why,
                          write_evidence=evidence)
    came = [one.evidence for one in mine if one.site in before]
    if came:
        return SpanAnswer(span, CAME, SCOPE_W, tuple(came))
    region = [one for one in placed if first <= one.at <= hi]
    doubtful = [one for one in region if one.site in (*before, *reached_by) and one.row not in (THIS_ROW, OTHER_ROW)]
    if doubtful:
        return SpanAnswer(span, UNKNOWN, None, tuple(one.evidence for one in doubtful),
                          reasons=tuple(dict.fromkeys(one.row for one in doubtful)))
    earlier = [one.evidence for one in region if one.at < lo and one.row == THIS_ROW and one.site in before]
    if earlier:
        return SpanAnswer(span, UNKNOWN, None, tuple(earlier), reasons=(RUN_BEFORE_SPAN,))
    loose = [one.evidence for one in unplaced if first <= one.at <= hi]
    if loose:
        return SpanAnswer(span, UNKNOWN, None, tuple(loose), reasons=(UNPLACED_IN_SPAN,))
    if not before:
        return SpanAnswer(span, UNKNOWN, None, reasons=(NO_BEFORE_PRINT,))
    if may_create:
        return SpanAnswer(span, UNKNOWN, None, reasons=(RUN_MAY_CREATE,))
    reasons: list[str] = []
    premises: list[Any] = [] if since.shown is None else [since.shown]
    for site in before:
        one = expected.get(site)
        if one is None or one.not_asked is not None:
            reasons.append(f"{NOT_ASKED}: {one.not_asked if one is not None else 'no ask'}")
            continue
        reasons.extend(one.reasons)
        premises.extend(one.premises)
        if one.landing is None:
            reasons.append(LEVEL_UNKNOWN)
        else:
            # R1677 2: once an assumed landing key (level-logged) is listed, positive.stand decides it as it does every
            # other assumed key.  Then this rule refuses only a key that is neither held nor assumed.
            reasons.extend(f"{LEVEL_UNKNOWN}: {key} {verdict}" for key, verdict in one.landing if verdict != HOLDS)
            premises.extend(one.landing)
        if not one.files:
            reasons.append(f"{FILES_HOW}: none")
        for file in one.files:
            if file.how not in (FOLLOWED, STREAM):
                reasons.append(f"{FILES_HOW}: {file.how}")
                continue
            if file.coverage is None:
                reasons.append(f"{NOT_ASKED}: {file.file}")
                continue
            gaps, held = _gaps((first, hi), file.coverage)
            reasons.extend(f"{file.file}: {gap}" for gap in gaps)
            premises.extend(held)
    if reasons:
        return SpanAnswer(span, UNKNOWN, None, reasons=tuple(dict.fromkeys(reasons)))
    return SpanAnswer(span, NOT_SEEN, None, premises=tuple(dict.fromkeys(premises)))
