"""T-1 to T-3 (designs 3.15.118 - 3.15.121): the history row R that begins V's stay on the asked row, with its time and
host, the pass of a def that wrote R, and the calls that may have recorded it.

R's time is the database's time of the history INSERT itself, and its host the machine of the run that wrote it.  So R
dates and places a run, not the write of V: which statement wrote is DRIVER's, from the runs that hold R's time.

``beginning`` reads the question INTAKE typed, the laid value and the laid history rows, and answers only where:

- the attribute's history is followed.  The answer rests on that premise (``premises``), with the verdict handed in: it
  is broken where the map names a write whose history row may be missing or false, and DRIVER withholds;
- the log was read no earlier than the row, and its last row at or before the row's read time holds the laid value.  The
  premise says these two agree; where they do not, nothing is read from this row's history;
- the stay is seen to begin at R.  The row before R holds another value and was written since *stands_from*, the time
  since when every machine that may write the attribute runs the code the premise was read from: an older code may have
  changed the value and written no row, and a missing row names no machine.  Where that time is not known nothing is
  read.  Where R is the first row, the identity was born no earlier than *stands_from* and than the rows are kept
  (older ones are dropped), else V may have been there before R;
- R has a host.

Which stay: the one whose first row INTAKE read V from; where it read V from the laid row, the last one at the row's
read time.  A row laid from an archive copy is not told apart here: that is ``Question.held``, DRIVER's to keep.

``passes`` cuts the lines of one def, tied to the asked row, on one host and in one file, into its passes: each with
the last line every way to the target prints (``after``) and the first line past which the target cannot run any more
(``by``).  The target is the history INSERT, or the call that leads to it.  A pass that skipped its target is a pass
too, as one that never committed is, so more passes than rows is what both show, and no match.  Lines come in the
file's order, since two may bear one time.  Where a pass begins before the one before it is seen past its target,
whose the lines after are is not known: both keep their first line, and neither has a ``by``.

Which pass wrote R (3.15.120):

- ``matched``, where the recorder itself prints around the INSERT, so that each of its passes writes one row.  The rows
  of R's host and the recorder's passes there are joined where the pass may have written the row by its time, *skew*
  allowed at both ends.  R's component of that graph holds every pass its rows may be of, so with as many passes as
  rows, one after the other, the k-th pass wrote the k-th row.  The clocks need only be within *skew* and keep their
  order.  A pass that never committed makes one more than the rows and one missing from the files one less; the two
  together make a wrong match.  So a match rests on every pass there being held, an absence claim (RAN's not-seen), and
  until that can be shown the pass is one that may be it.
- ``holding``, where only the candidates' own lines stand around the INSERT.  A pass of theirs may write no row, so
  numbers say nothing: every pass that may have written R is given.

Which call recorded R, and so which statement wrote V (3.15.121, corrected in 3.15.128): ``recorded`` keeps, of the
calls of the recorder, those a pass of whose def may have made it write R, and those not seen: a def that prints
nothing of the row is not absent.  A call carries the statements of its def whose write it may record
(PATH.last_before).

R begins a stay, so in its transaction something changed the attribute before it was written, by the history's premise.
That need not be a statement of the def that calls the recorder: a def it calls may have written the row, or a caller,
or a run that left its transaction open on the connection.  Nor does the premise hold for a run that ends its
transaction between the write and the call (3.15.135).  A call is *alone* where none of these is, and only its own
statements may be the last (PATH.alone); those that count set the attribute whenever they run (ownwrite.surely_set,
3.15.130).  A statement that matched no row wrote nothing either, so each call also says how its statement is shown to
have matched one (ownwrite.matched, 3.15.129).  So one statement over the calls kept is the one where every call kept is
alone, matched, was seen and wrote R's value on the asked row (3.15.141), and there is no other: no caller of the
recorder and no statement that writes the attribute is missing.  That holds under rows-written-by-corpus, and as long as
one run at a time uses a connection.  A call that carries none records a value its def did not write, and leaves the
statement open.  A def's pass with no line past its call is kept however long ago it began.

- With the recorder's own pass matched, a def's pass is set against that pass: it must hold it.  Both are log lines of
  one host, so there is no skew.  In one file the file's order decides; in two, equal times set nothing aside.
- Without one, against R's time, *skew* allowed.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, replace
from typing import Any, Collection, Optional, Sequence, Union

from bamboo.querier.intake import Question
from bamboo.querier.laidrows import HistoryLike, HistoryRow, HistoryRows, RawValue, when
from bamboo.querier.ran import THIS_ROW, Placement

NOT_FOLLOWED = "the attribute's history is not followed"
NO_READ_TIME, READ_BEFORE = "the log's or the row's read time is not laid", "the log was read before the row"
DISAGREES = "the log's last row does not hold the row's value"
NOT_THE_STAY = "no history row begins the stay asked about"
NO_CODE_TIME = "when the code the premise was read from went in is not known"
BEFORE_THE_CODE = "the stay may begin before the code the premise was read from"
BEFORE_THE_LOG = "the stay may begin before the rows the log keeps"
NO_BIRTH = "the stay begins at the first row, and the identity's birth is not laid"
NO_HOST = "the row that begins the stay names no host"
#: why no pass is matched with R
NONE_NEAR, FEWER, MORE = "no pass near the row", "fewer passes than rows", "more passes than rows"
OVERLAP, NOT_ITS_TIME = "two passes at once", "the pass in the row's place cannot have written it"
MAY_BE_ONE = "a line near the row that may be a pass of this row"


@dataclass(frozen=True)
class Beginning:
    """V's stay begins at *row*, the *n*-th of *rows* (every laid row, in time order)."""

    row: HistoryRow
    n: int
    rows: tuple[HistoryRow, ...]
    premises: tuple[tuple[str, Optional[str]], ...]


def beginning(question: Question, history: HistoryLike, laid: RawValue, read: HistoryRows, *, holds: str,
              born: Optional[datetime.datetime], stands_from: Optional[datetime.datetime]) -> Union[Beginning, str]:
    """The row that begins the stay *question* asks about, or why it is not had (module docstring).  *holds*: the
    verdict of the history's premise (PinViews.record_holds).  *born* is the identity's first birth (ran.Since); None
    where it is not laid."""
    if not history.followed or history.attribute != question.attribute:
        return NOT_FOLLOWED
    if stands_from is None:
        return NO_CODE_TIME
    if read.why is not None:
        return read.why
    row_read = when(laid.as_of)
    if row_read is None or read.read_at is None:
        return NO_READ_TIME
    if read.read_at < row_read:
        return READ_BEFORE
    rows = read.rows
    last = max((n for n, one in enumerate(rows) if one.time <= row_read), default=None)
    if last is None or rows[last].value != laid.laid.value:
        return DISAGREES
    n = next((i for i, one in enumerate(rows) if one.token == question.token), last)
    if rows[n].value != question.value:
        return NOT_THE_STAY
    while n and rows[n - 1].value == rows[n].value:
        n -= 1
    if n:
        if rows[n - 1].time < stands_from:
            return BEFORE_THE_CODE
    elif born is None:
        return NO_BIRTH
    elif born < stands_from:
        return BEFORE_THE_CODE
    elif read.kept_from is None or born < read.kept_from:
        return BEFORE_THE_LOG
    if rows[n].host is None:
        return NO_HOST
    return Beginning(rows[n], n, rows, ((str(history.followed), holds),))


Place = tuple[str, int]


def _surely_before(one: tuple[datetime.datetime, Optional[Place]],
                   other: tuple[datetime.datetime, Optional[Place]]) -> bool:
    """Whether the line *one* was printed before *other*, both by one host's clock: by their offsets in one file, else
    by their times, where equal ones say nothing."""
    if one[1] is not None and other[1] is not None and one[1][0] == other[1][0]:
        return one[1][1] < other[1][1]
    return one[0] < other[0]


@dataclass(frozen=True)
class Pass:
    """One pass of *by_def* on the asked row (module docstring).  *by* None: no line shows it past its target."""

    by_def: Any
    after: datetime.datetime
    by: Optional[datetime.datetime]
    evidence: tuple[Any, ...] = ()
    #: the file and offset of the *after* line and of the *by* line, None where not handed
    after_place: Optional[Place] = None
    by_place: Optional[Place] = None
    #: the file and offset of each of its lines: *evidence* names the ask's record, which holds many
    places: tuple[Place, ...] = ()

    def may_hold(self, inner: Pass) -> bool:
        """Whether *inner*, a pass on the same host of a def its target leads to, may lie within it: it is not seen to
        begin before this one's target could run, nor to go on after this one is past it."""
        if _surely_before((inner.after, inner.after_place), (self.after, self.after_place)):
            return False
        last = (inner.after, inner.after_place) if inner.by is None else (inner.by, inner.by_place)
        return self.by is None or not _surely_before((self.by, self.by_place), last)

    def may_have_written(self, row: HistoryRow, skew: datetime.timedelta) -> bool:
        """Whether its target may have run at *row*'s time, a time with no fraction being any of its second."""
        until = row.time if row.time.microsecond else row.time + datetime.timedelta(seconds=1)
        return self.after - skew <= until and (self.by is None or row.time <= self.by + skew)


@dataclass(frozen=True)
class Match:
    """The pass that wrote R by number and order, or *why* there is none; *may*: every pass that may have."""

    one: Optional[Pass]
    may: tuple[Pass, ...]
    why: Optional[str] = None


def _pass(by_def: Any, held: Sequence[Placement], past: Optional[Placement] = None) -> Pass:
    """The pass whose lines before the target are *held*, and whose first line past it is *past*."""
    last, every = held[-1], (*held, *([past] if past is not None else []))
    return Pass(by_def, last.at, past.at if past is not None else None, tuple(one.evidence for one in every),
                last.place, past.place if past is not None else None,
                tuple(one.place for one in every if one.place is not None))  # fmt: skip


def passes(by_def: Any, lines: Sequence[Placement], before: Collection[Any], past: Collection[Any],
           rows: Collection[str] = (THIS_ROW,)) -> tuple[Pass, ...]:
    """The passes of *by_def* among *lines*, its placed lines on one host and in one file, in the file's order;
    *before* holds its target's before-prints and *past* those after which the target cannot run any more (PATH).
    *rows*: the lines taken, by whose they are said to be; a pass cut from any that is not surely this row's is only
    one that may be (``matched``'s *may*)."""
    out: list[Pass] = []
    begun: list[list[Placement]] = []  # the passes not yet seen past the target
    for line in lines:
        if line.row not in rows:
            continue
        if line.site in before:
            if not begun or line.site in {one.site for one in begun[-1]}:
                begun = [held[:1] for held in begun] + [[line]]
            elif len(begun) == 1:
                begun[0].append(line)
        elif line.site in past and begun:
            out += [_pass(by_def, begun[0], line)] if len(begun) == 1 else [_pass(by_def, held) for held in begun]
            begun = []
    out += [_pass(by_def, held) for held in begun]
    return tuple(sorted(out, key=lambda one: one.after))


def holding(begins: Beginning, found: Sequence[Pass], skew: datetime.timedelta) -> tuple[Pass, ...]:
    """Every pass of *found*, on R's host, that may have written R."""
    return tuple(one for one in found if one.may_have_written(begins.row, skew))


def matched(begins: Beginning, found: Sequence[Pass], skew: datetime.timedelta, *, may_be: Sequence[Pass],
            loose: Sequence[datetime.datetime]) -> Match:
    """The recorder's pass that wrote R (module docstring); *found* its passes on R's host.  What is not surely its line
    only widens: *may_be*, the passes cut from lines another print may have written, stand among those that may have
    written R, and *loose* holds the times of its lines there that no tie gives to a row.  Any of either near the rows
    counted leaves no match, since a pass counted by mistake can make the numbers equal."""
    may = holding(begins, sorted((*found, *may_be), key=lambda one: one.after), skew)
    rows, own = [one for one in begins.rows if one.host == begins.row.host], {begins.row}
    near: set[Pass] = set()
    while True:
        joined = {one for one in found if any(one.may_have_written(row, skew) for row in own)}
        wider = own | {row for row in rows if any(one.may_have_written(row, skew) for one in joined)}
        if joined == near and wider == own:
            break
        near, own = joined, wider
    unsure = (*may_be, *(Pass(None, at, at) for at in loose))
    if any(one.may_have_written(row, skew) for one in unsure for row in own):
        return Match(None, may, MAY_BE_ONE)
    if not near:
        return Match(None, may, NONE_NEAR)
    if len(near) != len(own):
        return Match(None, may, FEWER if len(near) < len(own) else MORE)
    ordered = [one for one in found if one in near]
    if any(a.by is None or a.by > b.after for a, b in zip(ordered, ordered[1:], strict=False)):
        return Match(None, may, OVERLAP)
    one = ordered[[row for row in rows if row in own].index(begins.row)]
    return Match(one, may) if one in may else Match(None, may, NOT_ITS_TIME)


@dataclass(frozen=True)
class Call:
    """A direct call of the attribute's recorder: its *site*, the *statements* whose write it may record
    (PATH.last_before) and the *passes* of its def on R's host, cut at it.

    *alone*: the assumptions under which no other def's statement may be the last before it (PATH.alone, and PATH.quiet
    of the recorder's INSERT), as premises, () for none; None where one may be, or where it was not asked.  *matched*:
    how its one statement is shown to have matched a row (ownwrite.matched); None where it is not, where it was not
    asked, and where the call carries more than one, of which nothing says which was the last; *rests*: what that rests
    on.  *absent*: it is shown that no pass of its def made it write R (RAN's not-seen over the recorder's file,
    3.15.125); a call merely not seen is not absent.  The line not seen must be one that surely names the row
    (TargetHolds.sure): a pass on it may have printed another value of ``x.a``.  *wrote*: in each of its passes the one
    statement is shown to have given the asked row R's value (design 3.15.141): *alone* and *matched* are then those
    passes'."""

    site: Any
    statements: tuple[Any, ...]
    passes: tuple[Pass, ...]
    alone: Optional[tuple[tuple[str, Optional[str]], ...]]
    matched: Optional[str]
    absent: bool = False
    rests: tuple[tuple[str, Optional[str]], ...] = ()
    wrote: bool = False


@dataclass(frozen=True)
class Recorded:
    """The *calls* that may have recorded R: each with the passes that may have made it, or with none where it was not
    seen and is not shown absent.  *whole*: the recorder has no other caller, and the attribute no other statement that
    writes it (Writers.statements_complete)."""

    calls: tuple[Call, ...]
    whole: bool

    @property
    def rests(self) -> tuple[tuple[str, Optional[str]], ...]:
        """What the calls kept rest on beside what makes them every one: that each is alone, and that its statement
        matched a row."""
        return tuple(dict.fromkeys(pair for call in self.calls for pair in (*(call.alone or ()), *call.rests)))

    @property
    def seen(self) -> tuple[Any, ...]:
        """The statements of the calls seen: each may be the one, and so may those of the calls not seen."""
        return tuple(dict.fromkeys(one for call in self.calls if call.passes for one in call.statements))

    @property
    def one(self) -> Optional[Any]:
        """The one statement left; None where there are more, a call that carries none, a call whose row another def may
        have written last, one whose statement may have matched no row, or is not shown to have given the asked row R's
        value, a call not seen and not shown absent, or a caller or a statement not known."""
        found = self.seen
        left = self.whole and len(found) == 1 and all(
            call.passes and call.statements and call.alone is not None and call.matched is not None and call.wrote
            for call in self.calls)  # fmt: skip
        return found[0] if left else None


def recorded(begins: Beginning, calls: Sequence[Call], skew: datetime.timedelta, own: Optional[Pass], *,
             whole: bool) -> Recorded:
    """The calls that may have recorded R (module docstring); *own* is the recorder's pass matched with R, None where it
    prints nothing around its INSERT or none is matched; *whole* whether *calls* are every one (callers_of) and their
    statements too (Writers.statements_complete)."""
    kept = []
    for call in calls:
        may = holding(begins, call.passes, skew) if own is None else tuple(
            one for one in call.passes if one.may_hold(own))  # fmt: skip
        if may or not call.absent:
            kept.append(replace(call, passes=may))
    return Recorded(tuple(kept), whole)
