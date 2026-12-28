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
  rows, one surely after the other, the k-th pass wrote the k-th row.  The clocks need only be within *skew*.
  A pass that never committed makes one more than the rows and one missing from the files one less; the two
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
have matched one (ownwrite.matched, 3.15.129).  A call that carries none records a value its def did not write, and
leaves the statement open.  A def's pass with no line past its call is kept however long ago it began.

**The run that made R is shown, not left over** (``made``; 3.15.142).  With Q, the recorder's own pass matched with R, a
pass P of a def that calls the recorder made R where Q is the one pass of the recorder within P, and P is shown to have
run its call (the caller's to say, by P's lines and the ways between them).  That call led to a pass of the recorder
within P, and there is only Q.  So whether the other calls are every one, and seen or not, does not matter.  The one
statement is then the one P's call carries, where only it can be the last, it matched a row and that row is the asked
one.  Every statement that writes the attribute has to be known, and every recorder (*listed*): alone and the match rest
on it.  And every line of the two defs has to be held for that time (*gaps*): a pass of the recorder not held may be the
one P led to, or make a wrong match.  It holds under rows-written-by-corpus, and as long as one run at a time uses a
connection (assumed.ONE_RUN).

- With the recorder's own pass matched, a def's pass is set against that pass: it must hold it.  Both are log lines of
  one host.  In one file their places decide; in two, their stamps where these lie far enough apart (surely_before).
- Without one, against R's time, *skew* allowed.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Optional, Sequence, Union

from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.querier.assumed import LINES_IN_ORDER
from bamboo.querier.intake import Question
from bamboo.querier.laidrows import HistoryLike, HistoryRow, HistoryRows, RawValue, when
from bamboo.querier.ran import THIS_ROW, Placement, PremisePair, Span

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
#: why no pass is shown to have made R
NO_MATCH, HELD_BY_NONE = "no pass of the recorder is matched with the row", "no pass holds the recorder's alone"
NOT_RUN, TWO_RAN = "the pass that holds it is not shown to have called it", "two passes are shown to have called it"
#: every handler on a file opens it to append, and writes a line by logging's own code: the map's census logger-handlers
#: (keys 0.45.46), handed on with no verdict, since the stamp's is PinViews.judged's to read
HANDLERS_APPEND = "log-handlers-append"
#: what a cut of a file's lines into passes (``passes``) rests on beside whose the lines are: that they stand there in
#: the order they were written in.  Every reader that cuts names both
IN_ORDER: tuple[PremisePair, ...] = ((LINES_IN_ORDER, CENSUS_ASSUMED), (HANDLERS_APPEND, None))


@dataclass(frozen=True)
class Beginning:
    """V's stay begins at *row*, the *n*-th of *rows* (every laid row, in time order)."""

    row: HistoryRow
    n: int
    rows: tuple[HistoryRow, ...]
    premises: tuple[tuple[str, Optional[str]], ...]
    #: when the history was read; None where that is not said
    read_at: Optional[datetime.datetime] = None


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
    return Beginning(rows[n], n, rows, ((str(history.followed), holds),), read.read_at)


Place = tuple[str, int]


def surely_before(one: tuple[datetime.datetime, Optional[Place]], other: tuple[datetime.datetime, Optional[Place]],
                  skew: datetime.timedelta) -> bool:  # fmt: skip
    """Whether the line *one* was written before *other*, both by processes of one host.  In one file by their places: a
    stamp is taken before the line is written, so two processes' lines may stand there against their stamps.  In two
    files, or where a place is not handed, by their stamps, and only where these lie further apart than the host's clock
    may have moved against the database's between them, *skew* each way."""
    if one[1] is not None and other[1] is not None and one[1][0] == other[1][0]:
        return one[1][1] < other[1][1]
    return other[0] - one[0] > 2 * skew


def made_by(row: HistoryRow) -> datetime.datetime:
    """The time by which *row* was made: a time with no fraction is any of its second."""
    return row.time if row.time.microsecond else row.time + datetime.timedelta(seconds=1)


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
    #: the print of each of its lines, in the file's order
    sites: tuple[Any, ...] = ()
    #: the time of its first line
    first: Optional[datetime.datetime] = None

    def may_hold(self, inner: Pass, skew: datetime.timedelta) -> bool:
        """Whether *inner*, a pass on the same host of a def its target leads to, may lie within it: it is not seen to
        begin before this one's target could run, nor to go on after this one is past it."""
        if surely_before((inner.after, inner.after_place), (self.after, self.after_place), skew):
            return False
        last = (inner.after, inner.after_place) if inner.by is None else (inner.by, inner.by_place)
        return self.by is None or not surely_before((self.by, self.by_place), last, skew)

    def holds(self, inner: Pass, skew: datetime.timedelta) -> bool:
        """Whether *inner* surely lies within it: it begins past this one's last line before its target, and is seen to
        end before this one's first line past it."""
        return self.by is not None and inner.by is not None and surely_before(
            (self.after, self.after_place), (inner.after, inner.after_place), skew) and surely_before(
            (inner.by, inner.by_place), (self.by, self.by_place), skew)  # fmt: skip

    def may_have_written(self, row: HistoryRow, skew: datetime.timedelta) -> bool:
        """Whether its target may have run at *row*'s time, a time with no fraction being any of its second."""
        return self.after - skew <= made_by(row) and (self.by is None or row.time <= self.by + skew)


@dataclass(frozen=True)
class Match:
    """The pass that wrote R by number and order, or *why* there is none; *may*: every pass that may have.  *until*: the
    last time of the rows and passes counted, *skew* added; one missing up to there makes a wrong match.  Not from the
    first of them on alone: a pass that is a row's may have begun long before it."""

    one: Optional[Pass]
    may: tuple[Pass, ...]
    why: Optional[str] = None
    until: Optional[datetime.datetime] = None

    @property
    def stands(self) -> bool:
        """Whether a pass stands at R's time, be it not told which of them wrote R; a line that may be of one counts as it.
        Where none does, or fewer do than rows, lines are missing."""
        return self.why not in (NONE_NEAR, FEWER, NOT_ITS_TIME)


def _pass(by_def: Any, held: Sequence[Placement], past: Optional[Placement] = None) -> Pass:
    """The pass whose lines before the target are *held*, and whose first line past it is *past*."""
    last, every = held[-1], (*held, *([past] if past is not None else []))
    return Pass(by_def, last.at, past.at if past is not None else None, tuple(one.evidence for one in every),
                last.place, past.place if past is not None else None,
                tuple(one.place for one in every if one.place is not None),
                tuple(one.site for one in every), held[0].at)  # fmt: skip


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
    rows = [one for one in begins.rows if one.host == begins.row.host]
    near, own = _joined(rows, found, skew, {begins.row}, set())
    unsure = (*may_be, *(Pass(None, at, at) for at in loose))
    if any(one.may_have_written(row, skew) for one in unsure for row in own):
        return Match(None, may, MAY_BE_ONE)
    if not near:
        return Match(None, may, NONE_NEAR)
    if len(near) != len(own):
        return Match(None, may, FEWER if len(near) < len(own) else MORE)
    in_one = len({one.after_place[0] if one.after_place is not None else None for one in near}) == 1
    ordered = sorted(near, key=lambda one: (one.after_place if in_one and one.after_place is not None else ("", 0), one.after))
    if any(a.by is None or not surely_before((a.by, a.by_place), (b.after, b.after_place), skew)
           for a, b in zip(ordered, ordered[1:], strict=False)):  # fmt: skip
        return Match(None, may, OVERLAP)
    one = ordered[[row for row in rows if row in own].index(begins.row)]
    if one not in may:
        return Match(None, may, NOT_ITS_TIME)
    times = [time for each in near for time in (each.after, each.by) if time is not None] + [row.time for row in own]
    return Match(one, may, None, max(times) + skew)


def _joined(rows: Collection[HistoryRow], found: Collection[Pass], skew: datetime.timedelta, own: set[HistoryRow],
            near: set[Pass]) -> tuple[set[Pass], set[HistoryRow]]:  # fmt: skip
    """The passes of *found* and the *rows* of one host that hang together with *near* and *own*, each row with the passes
    that may have written it by its time."""
    while True:
        joined = near | {one for one in found if any(one.may_have_written(row, skew) for row in own)}
        wider = own | {row for row in rows if any(one.may_have_written(row, skew) for one in joined)}
        if joined == near and wider == own:
            return near, own
        near, own = joined, wider


def each_left_a_row(rows: Collection[HistoryRow], found: Collection[Pass], skew: datetime.timedelta, over: Span) -> bool:
    """Whether every pass of *found* that printed its first line within *over* left a row of its own.  *found*: every pass
    of the recorder on the row and one host, *rows*: every one of the history's that this host wrote.  A pass writes one
    row or none, and hangs together with the row it wrote; so where as many rows as passes hang together, each wrote one.
    How long a pass took from its first line to its INSERT does not matter."""
    for one in found:
        if one.first is not None and over[0] <= one.first <= over[1]:
            near, own = _joined(rows, found, skew, set(), {one})
            if len(near) != len(own):
                return False
    return True


@dataclass(frozen=True)
class Call:
    """A direct call of the attribute's recorder: its *site*, the *statements* whose write it may record
    (PATH.last_before) and the *passes* of its def on R's host, cut at it."""

    site: Any
    statements: tuple[Any, ...]
    passes: tuple[Pass, ...]


@dataclass(frozen=True)
class Made:
    """The call at *site* made R, in the pass *by*.  *statements*: those whose write it may record.  *alone*: the
    assumptions under which no other def's statement may be the last before it (PATH.alone, and PATH.quiet of the
    recorder's INSERT), as premises, () for none; None where one may be.  *matched*: how its one statement is shown to
    have matched a row (ownwrite.matched).  *row*: what it rests on that this row is the one the call hands over.  The
    last two are None where that is not shown, or the call carries not one statement.  *rests*: what *matched* rests
    on."""

    site: Any
    by: Pass
    statements: tuple[Any, ...]
    alone: Optional[tuple[PremisePair, ...]]
    matched: Optional[str]
    row: Optional[tuple[PremisePair, ...]]
    rests: tuple[PremisePair, ...] = ()


@dataclass(frozen=True)
class Recorded:
    """The *calls* that may have recorded R: each with the passes that may have made it, or with none where it was not
    seen.  *made*: the one shown to have, or why there is none.  *listed*: every statement that writes the attribute is
    known (Writers.statements_complete), and every statement that writes the history.  *gaps*: why a line of the two
    defs may be missing from those held, for the time that *made* and the match rest on."""

    calls: tuple[Call, ...]
    listed: bool
    made: Union[Made, str]
    gaps: tuple[str, ...]

    @property
    def rests(self) -> tuple[PremisePair, ...]:
        """What the call that made R rests on: that it is alone, and that its statement matched the row."""
        if isinstance(self.made, str):
            return ()
        return tuple(dict.fromkeys((*(self.made.alone or ()), *self.made.rests, *(self.made.row or ()))))

    @property
    def seen(self) -> tuple[Any, ...]:
        """The statements of the calls seen: each may be the one, and so may those of the calls not seen."""
        return tuple(dict.fromkeys(one for call in self.calls if call.passes for one in call.statements))

    @property
    def one(self) -> Optional[Any]:
        """The one statement that wrote V; None where no pass is shown to have made R, where its call carries none or
        more, another def may have written last, the statement may have matched no row or another one, and where a
        statement, a recorder or a line may be missing."""
        made = self.made
        if isinstance(made, str) or not self.listed or self.gaps or len(made.statements) != 1 or None in (
                made.alone, made.matched, made.row):  # fmt: skip
            return None
        return made.statements[0]


def recorded(begins: Beginning, calls: Sequence[Call], skew: datetime.timedelta, own: Optional[Pass]
             ) -> tuple[Call, ...]:  # fmt: skip
    """*calls*, each with its passes that may have made it record R (module docstring), () where it is not seen; *own* is
    the recorder's pass matched with R, None where it prints nothing around its INSERT or none is matched."""
    return tuple(replace(call, passes=holding(begins, call.passes, skew) if own is None else tuple(
        one for one in call.passes if one.may_hold(own, skew))) for call in calls)  # fmt: skip


def made(calls: Sequence[Call], own: Optional[Pass], others: Collection[Pass], skew: datetime.timedelta,
         ran: Callable[[Call, Pass], bool]) -> Union[tuple[Call, Pass], str]:  # fmt: skip
    """The call that made R and the pass that ran it (module docstring), or why there is none.  *own*: the recorder's
    pass matched with R; *others*: every other pass on the row that may be the recorder's; *ran*: whether a pass is
    shown to have run its call.  One that may hold *own*, and is shown to have run its call too, leaves neither."""
    if own is None:
        return NO_MATCH
    within = [(call, one) for call in calls for one in call.passes
              if one.holds(own, skew) and not any(one.may_hold(other, skew) for other in others)]  # fmt: skip
    found = [(call, one) for call, one in within if ran(call, one)]
    if len(found) == 1 and not any(ran(call, one) for call in calls for one in call.passes
                                   if (call, one) != found[0] and one.by is not None and one.may_hold(own, skew)):  # fmt: skip
        return found[0]
    return TWO_RAN if found else NOT_RUN if within else HELD_BY_NONE
