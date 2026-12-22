"""T-1 and T-2 (designs 3.15.118 - 3.15.120): the history row R that begins V's stay on the asked row, with its time and
host, and the pass of a def that wrote R.

R's time is the database's time of the history INSERT itself, and its host the machine of the run that wrote it.  So R
dates and places a run, not the write of V: which statement wrote is DRIVER's, from the runs that hold R's time.

``beginning`` reads the question INTAKE typed, the laid value and the laid history rows, and answers only where:

- the attribute's history is followed.  The answer rests on that premise (``premises``), assumed until the contract
  lists it, and it is DRIVER that withholds;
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
the last line every way to the target prints (``after``) and the first line no way prints without it (``by``).  The
target is the history INSERT, or the call that leads to it.  Lines come in the file's order, since two may bear one
time.  Where a pass begins before the one before it is seen past its target, whose the lines after are is not known:
both keep their first line, and neither has a ``by``.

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
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Collection, Optional, Sequence, Union

from bamboo.codemap.core.view import CENSUS_ASSUMED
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


def beginning(question: Question, history: HistoryLike, laid: RawValue, read: HistoryRows, *,
              born: Optional[datetime.datetime], stands_from: Optional[datetime.datetime]) -> Union[Beginning, str]:
    """The row that begins the stay *question* asks about, or why it is not had (module docstring).  *born* is the
    identity's first birth (ran.Since); None where it is not laid."""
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
    return Beginning(rows[n], n, rows, ((str(history.followed), CENSUS_ASSUMED),))


@dataclass(frozen=True)
class Pass:
    """One pass of *by_def* on the asked row (module docstring).  *by* None: no line shows it past its target."""

    by_def: Any
    after: datetime.datetime
    by: Optional[datetime.datetime]
    evidence: tuple[Any, ...] = ()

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


def passes(by_def: Any, lines: Sequence[Placement], before: Collection[Any],
           reached_by: Collection[Any]) -> tuple[Pass, ...]:
    """The passes of *by_def* among *lines*, its placed lines on one host and in one file, in the file's order;
    *before* and *reached_by* are its target's print sites (PATH)."""
    out: list[Pass] = []
    begun: list[list[Placement]] = []  # the passes not yet seen past the target
    for line in lines:
        if line.row != THIS_ROW:
            continue
        if line.site in before:
            if not begun or line.site in {one.site for one in begun[-1]}:
                begun = [[one[0]] for one in begun] + [[line]]
            elif len(begun) == 1:
                begun[0].append(line)
        elif line.site in reached_by and begun:
            if len(begun) == 1:
                begun[0].append(line)
                out.append(Pass(by_def, begun[0][-2].at, line.at, tuple(one.evidence for one in begun[0])))
            else:
                out += [Pass(by_def, one.at, None, (one.evidence,)) for one, *_ in begun]
            begun = []
    out += [Pass(by_def, held[-1].at, None, tuple(one.evidence for one in held)) for held in begun]
    return tuple(sorted(out, key=lambda one: one.after))


def holding(begins: Beginning, found: Sequence[Pass], skew: datetime.timedelta) -> tuple[Pass, ...]:
    """Every pass of *found*, on R's host, that may have written R."""
    return tuple(one for one in found if one.may_have_written(begins.row, skew))


def matched(begins: Beginning, found: Sequence[Pass], skew: datetime.timedelta, *,
            loose: Sequence[datetime.datetime]) -> Match:
    """The recorder's pass that wrote R (module docstring); *found* its passes on R's host, *loose* the times of its
    lines there that no tie gives to a row, any of which may be a pass of this one."""
    may = holding(begins, found, skew)
    rows, own = [one for one in begins.rows if one.host == begins.row.host], {begins.row}
    near: set[Pass] = set()
    while True:
        joined = {one for one in found if any(one.may_have_written(row, skew) for row in own)}
        wider = own | {row for row in rows if any(one.may_have_written(row, skew) for one in joined)}
        if joined == near and wider == own:
            break
        near, own = joined, wider
    if any(Pass(None, at, at).may_have_written(row, skew) for at in loose for row in own):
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
