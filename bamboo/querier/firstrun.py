"""D1 over held records (design 3.15.132, (e)): for each question of a case set, how DRIVER's first slice ends, and
everything that holds it back.  No ask is sent and no result.json is written.

``FirstRun.of`` takes one question through the parts as they are: INTAKE, WRITES' INTO answer, D1's candidates, an Aim
and RAN's answer for each, the outcome; and, where the attribute's history is followed, the row that begins the stay
and the calls that may have written it (T-1 to T-3).  It decides nothing of its own.  What it adds:

- **The birth is not known** (R1813 1).  The windows begin before every row, at ``NO_ROW_BEFORE``, and no absence is
  read: a run on the row may stand unseen however far back.  So a candidate is set aside by its value alone.
- **A run of a candidate** (``runs_of``) is read in one file, from the lines that are surely the row's.  It wrote
  between the last print before the statement and the first that shows it ran, and counts as committed where a print
  after its commit follows and no run of the def was begun in between; what that rests on goes with it.  Once two are
  open at one time in a file, which of them a later line is of is not known: from there on a line that shows the
  statement ran says when it had, and nothing of when that run began.
- **What holds a question back** (``Found``) is a list and never the first reason alone: per candidate left, per
  question, and for T-3's one statement; and per write excepted from the history's word, why it is not set aside
  (ASIDE): with no ask sent, and no maker of an earlier row shown, only what the code and the value say sets one aside.
  Only counts and names written in the code go out: no key, host, value, time or line.

**By the history** (design 3.15.143).  With *by_history* the run asks another way, for a question on a followed status:
who wrote V is read off the history's row that begins its stay (byhistory), by the lines of one round of asks that the
run writes from the rows alone (``FirstRun.asks``) and reads by the same bodies when the records are there.  D1 is not
tried then, and the records of its asks are not read.  What holds a question back is told the same way: of the stay, of
each excepted write, and by premise.  The statement named is told as its place in the code.  Where no call of a recorder
names one, each statement that may have written V is told as a candidate left is, with why it is not set aside.
Where no history keeps the attribute's changes, and the cursor's class prints what it writes, its lines alone say it
(bylines).  What such lines name is asked for in a second round (``FirstRun.more``).

A question has *seconds* of wall clock.  One that takes more ends as ``DEADLINE``: an alarm raises in the process,
wherever it stands.  No reader here starts a thread, and none holds a lock past an exception, so all a reader stopped
halfway leaves behind is half an answer kept in the views.  They are opened again for the next question.

A kind D1 does not answer (late and stuck) is told and not tried."""

from __future__ import annotations

import datetime
import signal
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Union

from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, CENSUS_BROKEN
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import driver as D
from bamboo.querier import intake as I
from bamboo.querier import laidrows as R
from bamboo.querier import positive, stays, writes
from bamboo.querier.aims import Aim, NoAim, aim
from bamboo.querier.aside import Asides, ForRow, Stretch
from bamboo.querier.ask import log_asks
from bamboo.querier.assumed import LINES_KEPT
from bamboo.querier.bringer import Bringers, Brought, Never, deletes_of
from bamboo.querier.byhistory import ByHistory
from bamboo.querier.bylines import Born, ByLines, NamedByLines, Row
from bamboo.querier.heldlines import Held, HeldLines, Whose, placements
from bamboo.querier.logrecords import RecordsError, read_records
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair
from bamboo.querier.ran import THIS_ROW, Expected, Placement, Since, ran
from bamboo.querier.stayask import StayAsks
from bamboo.querier.stayed import Recorders, Stayed
from bamboo.querier.writtenline import Unnamed

#: before every row PanDA holds: the lower end of a window whose row's birth is not known
NO_ROW_BEFORE = datetime.datetime(1970, 1, 1)
#: what a column of dates keeps of a time
SECOND = datetime.timedelta(seconds=1)
#: the key a log time set against the database's rests on
CLOCKS = ("host-clocks-in-step",)

#: how a question ends, beside D1's outcomes and INTAKE's stops
ANOTHER_KIND, DEADLINE = "a kind D1 does not answer", "the deadline passed"
NO_ROWS, NO_READ_TIME = "no rows file is held", "the row's read time is not laid"
NO_IDENTITY, WITHHELD = "no table's whole identity is laid", "settled, and a premise withholds"
INTAKE_STOPS = "INTAKE stops"
#: what is known of a candidate left: its value, and what its def's lines give
VALUE_FITS, VALUE_OPEN, A_COPY = "its value is V's", "its value is not known", "it copies another row"
NO_BEFORE, FILES_UNKNOWN = "no print before it", "its prints' files are not known"
NO_LINE, ANOTHER_PRINTS = "no line held", "a line that may be another print's"
NAMES_NO_ROW, RUN_SEEN = "a line that does not name the row", "its run seen"
#: two controls: a candidate left of which the report says its value and nothing more, and one for which D1 gave a
#: reason that the report does not tell
UNSAID, UNTOLD = "candidates left with no reason", "candidates left with a reason of D1's not told"
#: how a question asked by the history ends, beside the stops before it
NAMED_BY, NOT_NAMED = "named by the history", "not named by the history"
NAMED_WITHHELD = "named by the history, and a premise withholds"
#: and where no call of the recorder names one: by what every statement is said to have done (bringer).  Of this report
#: alone: no result.json says them
NAMED_LEFT, LEFT_WITHHELD = "named as the only one left", "named as the only one left, and a premise withholds"
NAMED_WRITTEN = "named by the line of the cursor that ran it"
WRITTEN_WITHHELD = "named by the line of the cursor that ran it, and a premise withholds"
NONE_CAN = "no statement can have written it, so a premise is false"
#: every way a question ends, by its words before a colon; a control counts the ends that are none
ENDS = frozenset({NAMED_BY, NOT_NAMED, NAMED_WITHHELD, NAMED_LEFT, LEFT_WITHHELD, NAMED_WRITTEN,
                  WRITTEN_WITHHELD, NONE_CAN, D.SETTLED, D.POSSIBILITIES,
                  D.WRITERS_OPEN, D.NONE_LEFT, D.CARRIER, ANOTHER_KIND, DEADLINE, NO_ROWS, NO_READ_TIME, NO_IDENTITY,
                  WITHHELD, INTAKE_STOPS})  # fmt: skip
NO_END = "questions with no named end"
#: what holds the question
NO_LOWER_END, NO_RECORDS = "a window with no lower end", "no records are held"
RECORDS_UNREAD, LIST_OPEN, PREMISE = "its records are not read", "the statements' list is open", "a premise withholds"
#: of the row that begins the stay: found, and why its one statement is not named
BEGINS, NAMED = "its row is found", "one statement is named"
NONE_SEEN = "no call of a recorder is seen"
NO_STATEMENT, SEVERAL = "the call records no statement of its def", "the call may record one of several statements"
NOT_ALONE, NOT_MATCHED = "another may have written after it", "it may have matched no row"
NOT_THE_ROW = "its statement is not shown to have taken the row"
NOT_LISTED = "the statements or the recorders are not every one"
NO_ASK = "no ask shows every line of the time to be held"
#: what the code and a pass's own line say of the calls (design 3.15.141)
MADE = "a pass is shown to have made the row"
MADE_IF_HELD = "a pass would be the row's maker, were every line held"
BY_VALUE = "calls set aside, since no value of theirs is the row's"
BY_LINE = f"passes set aside by their own line, which rests on {LINES_KEPT}"
#: of a write excepted from the history's word: it is set aside for the question, by the code or the value; or by any way
AWAY, SET_ASIDE = "away by the code or the value", "set aside"
#: a line a print was dropped for (R1832), with what that rests on: the map's premise, and the boundary it names
DROPPED_BY_NAME = ("held lines with a print dropped by the logger's name (loggers-followed, whose boundary is "
                   "untyped-outside-loggers)")  # fmt: skip


class DeadlinePassed(BaseException):
    """The question's time is over; no reader's ``except Exception`` takes it."""


@contextmanager
def _within(seconds: float) -> Iterator[None]:
    """Raise :class:`DeadlinePassed` in the block once *seconds* of wall clock have gone.  For the main thread."""
    def passed(_signal: int, _frame: Any) -> None:
        raise DeadlinePassed

    held = signal.signal(signal.SIGALRM, passed)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, held)


@dataclass(frozen=True)
class Asked:
    """One question of the case set: its *name*, the output contract's *question*, its *rows* file's content and name
    (None: none is held), and the directory of the *records* its asks brought back (None: none)."""

    name: str
    question: Mapping[str, Any]
    rows: Optional[Mapping[str, Any]]
    rows_file: str
    records: Optional[Path]
    round: int = 1


@dataclass(frozen=True)
class Found:
    """How a question ended, and what holds it back (module docstring): *left* and *aside* count its candidates,
    *candidate* what holds each one left, by name, *question* the question, and *stay* T-1 to T-3: where the row that
    begins the stay is had, BEGINS and what its one statement lacks; *excepted* what is known of each write excepted from
    the history's word.  *asks*: the asks A1 would make; *unsaid*: how
    many of the candidates left have no reason told but their value, where the question is not settled, and *untold* how
    many a reason D1 gave that is not told; *lines*: the held lines read, *unnamed* those a print was dropped for as no
    logger of the line's name comes to it.  *statement*: the place in the code of the one named by the history."""

    name: str
    kind: str
    ended: str
    left: int = 0
    aside: int = 0
    candidate: Mapping[str, int] = field(default_factory=dict)
    question: tuple[str, ...] = ()
    stay: tuple[str, ...] = ()
    asks: int = 0
    unsaid: int = 0
    untold: int = 0
    lines: int = 0
    unnamed: int = 0
    excepted: Mapping[str, int] = field(default_factory=dict)
    statement: Optional[str] = None


@dataclass(frozen=True)
class _Opened:
    """A question on a laid row: INTAKE's *question*, its class and *laid* value, with the row's *values*, its *identity*
    columns and what that names one row rests on (*keys*); the columns that alone name it (*alone*); the *candidates*
    of WRITES' *answer*, and the *history* its attribute is followed by, None for none; *nevers*: per value, the runs
    whose value it cannot be."""

    question: I.Question
    spec: str
    laid: R.RawValue
    fetched: datetime.datetime
    values: Any
    identity: Sequence[ColumnKey]
    keys: tuple[PremisePair, ...]
    alone: frozenset[ColumnKey]
    answer: Any
    candidates: Sequence[D.Statement]
    history: Optional[Any]
    nevers: Never

    @property
    def never(self) -> dict[SiteKey, Sequence[PremisePair]]:
        """The runs whose value is ruled out, each with what that rests on."""
        return {one.site: one.premises for one in self.candidates if one.fit == D.RULED_OUT}


def runs_of(target: Aim, lines: Iterable[Held], whose: Whose) -> tuple[D.Run, ...]:
    """The runs of *target*'s def that reached its statement, by the *lines* that stand at one of its prints alone and
    are surely the row's (module docstring).  Where a run ends is told by the order of its file's lines."""
    files: dict[tuple[str, str], list[Placement]] = {}
    for one in lines:
        if len(one.sites) != 1 or not one.sites <= target.prints or whose(one)[0] != THIS_ROW:
            continue
        (site,), record = one.sites, one.record
        assert record.time is not None  # HeldLines holds no other
        files.setdefault((record.machine, record.file), []).append(
            Placement(site, record.time, THIS_ROW, record.token, (record.file, record.offset)))  # fmt: skip
    out: list[D.Run] = []
    for held in files.values():
        held.sort(key=lambda line: line.place or ("", 0))
        found = stays.passes(target.def_, held, target.before, target.reached_by)
        # from the first pass that is not told from the next, which one a line is of is not known
        mixed = min((one.after_place for one in found if one.by is None and one.after_place is not None), default=None)
        clean = {one.by_place: one for one in found
                 if mixed is None or one.after_place is not None and one.after_place < mixed}  # fmt: skip
        inside = False  # past the target in a pass told apart, and none begun since
        for line in held:
            if line.site in target.before:
                inside = False
                continue
            if line.site in target.reached_by and not inside:
                own = clean.get(line.place)
                inside = own is not None
                out.append(D.Run(own.after if own is not None else NO_ROW_BEFORE, line.at, False, line.evidence))
            if inside and line.site in target.committed:
                out[-1] = replace(out[-1], persisted=True, rests=(*target.committed_rests, *stays.IN_ORDER))
    return tuple(out)


def lacks(recorded: stays.Recorded) -> tuple[str, ...]:
    """Why T-3 names no one statement: every condition of ``Recorded.one`` that is not met; NAMED where none is."""
    made = recorded.made
    if isinstance(made, str):
        found = [(not recorded.seen, NONE_SEEN), (True, made)]
    else:
        found = [(not made.statements, NO_STATEMENT), (len(made.statements) > 1, SEVERAL), (made.alone is None, NOT_ALONE),
                 (made.matched is None, NOT_MATCHED), (made.row is None, NOT_THE_ROW)]  # fmt: skip
    found.append((not recorded.listed, NOT_LISTED))
    return (*(why for missing, why in found if missing), *recorded.gaps) or (NAMED,)


def _name(reason: str) -> str:
    """A reason's own words, without what it was said of (a time, a column)."""
    return reason.split(": ", 1)[0]


def alone_of(pin: PinViews, spec: str, identity: Iterable[ColumnKey]) -> frozenset[ColumnKey]:
    """The columns that alone name a row of *spec*: *identity*, those of its tables that have one each; and in a table
    of its rows that has no identity, the archive's, whose DDL gives no key, the column that keeps the same attribute by
    the map's records (SpecColumns.columns_of).  A row there that equals the asked id in it is of the asked object,
    however many copies there are: that a statement changes one row at most is not said by this."""
    alone = frozenset(identity)
    keyless = {TableKey(table.name.lower()) for table in pin.tables if table.rows_of == spec and not table.identity}
    kept = {attribute for column in alone if (attribute := pin.columns.attribute_of(column)) is not None}
    return alone | {column for attribute in kept for column in pin.columns_of(attribute) if column.table in keyless}


class FirstRun:
    """See the module docstring.  *opened* opens the views of the pin; *stands_from* is when the code the histories'
    premise was read from went in (stays.beginning), and *skew* how far a log's time may be from the database's;
    *by_history*: whether a question is asked by the history alone (module docstring)."""

    def __init__(self, opened: Callable[[], PinViews], *, stands_from: Optional[datetime.datetime],
                 skew: datetime.timedelta, seconds: float, by_history: bool = False) -> None:  # fmt: skip
        self._open = opened
        self.stands_from = stands_from
        self.skew = skew
        self.seconds = seconds
        self.by_history = by_history
        self._begin()

    def _begin(self) -> None:
        self.pin = self._open()
        self._aims: dict[Any, Union[Aim, NoAim]] = {}
        self._recorders: dict[Any, Recorders] = {}
        self._asides: dict[Any, Asides] = {}
        self._ways: dict[Any, Union[ByHistory, ByLines]] = {}
        self._nevers: dict[Any, dict[Any, Mapping[SiteKey, Sequence[PremisePair]]]] = {}

    def of(self, asked: Asked) -> Found:
        """How *asked* ends (module docstring)."""
        kind = str(asked.question["kind"])
        if I.READING[kind] != I.INTO:
            return Found(asked.name, kind, ANOTHER_KIND)
        if asked.rows is None:
            return Found(asked.name, kind, NO_ROWS)
        try:
            with _within(self.seconds):
                opened = self._opened(asked, asked.rows, kind)
                if isinstance(opened, Found):
                    return opened
                return self._named(asked, asked.rows, kind, opened) if self.by_history else self._into(
                    asked, asked.rows, kind, opened)  # fmt: skip
        except DeadlinePassed:
            self._begin()
            return Found(asked.name, kind, DEADLINE)

    def _opened(self, asked: Asked, rows: Mapping[str, Any], kind: str) -> Union[_Opened, Found]:
        pin, at = self.pin, (asked.round, asked.rows_file)
        question = I.intake(asked.question, rows, pin, pin.tables, pin, *at)
        if isinstance(question, I.Stop):
            return Found(asked.name, kind, f"{INTAKE_STOPS}: {question.form}")
        attribute = question.attribute
        spec = str(getattr(attribute.owner, "qualname", "")).rsplit(".", 1)[-1]
        laid = R.raw_value(rows, spec, attribute.name, *at)
        fetched = R.when(laid.as_of) if laid is not None else None
        if laid is None or fetched is None:
            return Found(asked.name, kind, NO_READ_TIME)
        own = [table for table in pin.tables if table.rows_of == spec and table.identity]
        values = R.key_values(rows, own, *at)
        keys: tuple[PremisePair, ...] = tuple(dict.fromkeys(
            pair for table in own for pair in PV.identity_unique_answer(table)[1]))  # fmt: skip
        columns = [[ColumnKey(TableKey(table.name.lower()), name.lower()) for name in table.identity] for table in own]
        identity = next((one for one in columns if all(values.value(column) is not None for column in one)), None)
        if identity is None:
            return Found(asked.name, kind, NO_IDENTITY)
        writers = pin.writes.writers_of(attribute)
        values_of: Callable[[Any], Any] = pin.writes.values_of
        fits: Callable[[Any, str], Any] = lambda template, text: PV.match(template, text, None)  # noqa: E731
        answer = writes.into(writers, question.value, values_of=values_of, match=fits)
        flushed = {entry.statement for write in writers.writes for entry in write.persisted_by}

        def never(value: Any) -> Mapping[SiteKey, Sequence[PremisePair]]:
            held = self._nevers.setdefault(attribute, {})
            if value not in held:
                said = writes.into(writers, value, values_of=values_of, match=fits)
                held[value] = {one.site: one.premises for one in D.statements(said, flushed) if one.fit == D.RULED_OUT}
            return held[value]

        history = next((one for one in pin.histories_of(spec) if one.followed and one.attribute == attribute), None)
        alone = alone_of(pin, spec, [one[0] for one in columns if len(one) == 1])
        return _Opened(question, spec, laid, fetched, values, identity, keys, alone, answer,
                       D.statements(answer, flushed), history, never)  # fmt: skip

    def _into(self, asked: Asked, rows: Mapping[str, Any], kind: str, opened: _Opened) -> Found:
        pin, question, answer, candidates = self.pin, opened.question, opened.answer, opened.candidates
        fetched, keys, alone, history = opened.fetched, opened.keys, opened.alone, opened.history
        back: list[str] = []
        lines = self._lines(asked, opened.identity, opened.values, back)
        told, spans, held_by = [], {}, {}
        before: list[SiteKey] = []
        whose = lines.by_class(keys)
        aims = {one.site: self._aim(one, alone) for one in candidates if one.fit != D.RULED_OUT}
        near = lines.at({site for one in aims.values() if isinstance(one, Aim) for site in one.prints})
        for one in candidates:
            span = D.window(one, value_at=R.when(question.value), grain=SECOND, born=NO_ROW_BEFORE, fetched=fetched)
            spans[one.site] = span
            looked, held_by[one.site], sites = self._looked(aims.get(one.site), span, near, whose)
            before += sites
            told.append(D.told(one, span, looked, born=NO_ROW_BEFORE, skew=self.skew, clocks=CLOCKS,
                               verdicts=dict.fromkeys(CLOCKS, CENSUS_ASSUMED)))  # fmt: skip
        listed = writes.statement_list(answer)
        got = D.outcome(told, listed, spans)
        holds = [self._holds(one, held_by[one.statement.site]) for one in got.left]
        candidate = Counter(why for one in holds for why in one)
        unsaid = sum(len(one) == 1 for one in holds) if got.kind != D.SETTLED else 0
        untold = sum(not {_name(why) for why in one.reasons[len(one.statement.reasons):]} <= set(said)
                     for one, said in zip(got.left, holds, strict=True))  # fmt: skip
        stand = positive.stand(pin.judged([*question.premises, *got.premises]), PV.premise_facts_of(pin.fragment), self._status())
        ended = got.kind if got.kind != D.SETTLED or stand.stands else WITHHELD
        back += [NO_LOWER_END] if any(spans[one.statement.site][0] == NO_ROW_BEFORE for one in got.left) else []
        back += [f"{LIST_OPEN}: {why}" for why in got.opened] + [f"{PREMISE}: {key}" for key, _ in stand.withheld]
        asks = log_asks(before, NO_ROW_BEFORE, fetched, files_of=pin.files_of, literals=PV.literals,
                        rows_of=lambda _: None, templates_of=lambda site: [
                            one.template for one in pin.logs.records.get(site, ())])  # fmt: skip
        stay, excepted = ((stays.NOT_FOLLOWED,), {}) if history is None else self._stay(
            question, history, opened.laid, R.history_rows(rows, opened.spec, history, asked.round, asked.rows_file), lines,
            keys, opened.never, {one.site: one for one in candidates}, alone, fetched)  # fmt: skip
        return Found(asked.name, kind, ended, len(got.left), len(got.aside), dict(candidate), tuple(back), stay,
                     len(asks.asks), unsaid, untold, len(lines.placed), sum(one.unnamed > 0 for one in lines.placed),
                     excepted)

    # --- by the history ---

    def asks(self, asked: Asked) -> Union[StayAsks, str]:
        """The asks of *asked* by the history, or why it has none: made from its rows, before any log is read."""
        kind = str(asked.question["kind"])
        if asked.rows is None or I.READING[kind] != I.INTO:
            return NO_ROWS if asked.rows is None else ANOTHER_KIND
        opened = self._opened(asked, asked.rows, kind)
        if isinstance(opened, Found):
            return opened.ended
        way = self._way(opened)
        return way if isinstance(way, str) else way.asks(self._row(asked, asked.rows, opened), opened.nevers)

    def more(self, asked: Asked) -> Union[StayAsks, str]:
        """The asks that follow from what those of :meth:`asks` brought, held of *asked*; or why there are none."""
        kind = str(asked.question["kind"])
        if asked.rows is None or I.READING[kind] != I.INTO:
            return NO_ROWS if asked.rows is None else ANOTHER_KIND
        opened = self._opened(asked, asked.rows, kind)
        if isinstance(opened, Found):
            return opened.ended
        way = self._way(opened)
        return way if isinstance(way, str) else way.more(
            self._row(asked, asked.rows, opened), self._read(asked, []), opened.nevers)  # fmt: skip

    def _named(self, asked: Asked, rows: Mapping[str, Any], kind: str, opened: _Opened) -> Found:
        way, back = self._way(opened), list[str]()
        got = way if isinstance(way, str) else way.of(
            self._row(asked, rows, opened), self._read(asked, back), opened.nevers)  # fmt: skip
        if isinstance(got, str):
            return Found(asked.name, kind, NOT_NAMED, question=tuple(back), stay=(_name(got),))
        if isinstance(got, NamedByLines):
            return self._by_lines(asked, kind, opened, got, back)
        stand = positive.stand(self.pin.judged([*opened.question.premises, *got.rests]), PV.premise_facts_of(
            self.pin.fragment), self._status(), read_from=dict.fromkeys((key for key, _verdict in got.rests), got.since))  # fmt: skip
        why = Counter(_name(one) for reasons in got.aside.open.values() for one in dict.fromkeys(map(_name, reasons)))
        ended = NOT_NAMED if got.statement is None else NAMED_BY if stand.stands else NAMED_WITHHELD
        brought, left, away, held = got.brought, 0, 0, Counter[str]()
        if isinstance(brought, Brought):
            left, away = len(brought.left), brought.away
            held = Counter(one for why in brought.left.values() for one in dict.fromkeys(map(_name, why)))
            ended = NONE_CAN if brought.none_can else ended if got.statement is None else (
                NAMED_LEFT if stand.stands else LEFT_WITHHELD)  # fmt: skip
        elif brought is not None:
            back.append(brought)
        if got.by_line:
            ended = NAMED_WRITTEN if stand.stands else WRITTEN_WITHHELD
        elif isinstance(got.written, str):
            back.append(got.written)
        if got.then is not None:
            back.append(got.then)
        back += [f"{PREMISE}: {key}" for key, _ in stand.withheld]
        return Found(asked.name, kind, ended, left, away, dict(held), tuple(back), asks=len(got.asks.asks),
                     lines=got.lines, stay=(BEGINS, *dict.fromkeys(map(_name, lacks(got.stayed.recorded)))),
                     excepted={SET_ASIDE: len(got.aside.away), **why},
                     statement=None if got.statement is None else f"{got.statement.module.path}:{got.statement.line}")  # fmt: skip

    def _by_lines(self, asked: Asked, kind: str, opened: _Opened, got: NamedByLines, back: list[str]) -> Found:
        stand = positive.stand(self.pin.judged([*opened.question.premises, *got.rests]), PV.premise_facts_of(
            self.pin.fragment), self._status(), read_from=dict.fromkeys((key for key, _verdict in got.rests), got.since))  # fmt: skip
        left = got.written.may if isinstance(got.written, Unnamed) else frozenset()
        back += [got.written] if isinstance(got.written, str) else [got.written.why] if isinstance(got.written, Unnamed) else []
        named = got.statement is not None
        back += [f"{PREMISE}: {key}" for key, _ in stand.withheld] if named else []
        return Found(asked.name, kind, NOT_NAMED if not named else NAMED_WRITTEN if stand.stands else WRITTEN_WITHHELD,
                     len(left), question=tuple(back), asks=len(got.asks.asks), lines=got.lines,
                     statement=f"{got.statement.module.path}:{got.statement.line}" if got.statement is not None else None)  # fmt: skip

    def _way(self, opened: _Opened) -> Union[ByHistory, ByLines, str]:
        attribute, history = opened.question.attribute, opened.history
        if self.stands_from is None:
            return stays.NO_CODE_TIME
        if history is None:
            followed = self._followed(opened.spec)
            if followed is None or not self.pin.cursor_prints.prints:
                return stays.NOT_FOLLOWED
            if attribute not in self._ways:
                self._ways[attribute] = ByLines(self.pin, attribute, Born(self.pin, followed.attribute), self.skew, self.stands_from)
            return self._ways[attribute]
        if attribute not in self._ways:
            gone = deletes_of(self.pin, self.pin.columns_of(attribute)) or {}
            asked = [*opened.candidates, *(D.Statement(site, held, D.FITS) for site, held in gone.items())]
            recorders, asides = self._sides(attribute, history, {one.site: one for one in asked}, opened.alone)
            self._ways[attribute] = ByHistory(self.pin, history, recorders, asides, Bringers(
                self.pin, recorders, asides), self.skew, self.stands_from)  # fmt: skip
        return self._ways[attribute]

    def _row(self, asked: Asked, rows: Mapping[str, Any], opened: _Opened) -> Row:
        at = asked.round, asked.rows_file
        # of a column with none, when the row was made is read off the one that its class has
        history = opened.history or self._followed(opened.spec)
        assert history is not None  # a way is had

        def time(column: ColumnKey) -> Optional[datetime.datetime]:
            got = R.raw_value(rows, opened.spec, column.column, *at)
            return None if got is None else R.when(got.laid.value)

        return Row(opened.question, opened.laid, R.history_rows(rows, opened.spec, history, *at), opened.identity,
                   opened.values, opened.keys, time, opened.fetched)  # fmt: skip

    def _followed(self, spec: str) -> Optional[Any]:
        """The history that the class *spec* is followed by."""
        return next((one for one in self.pin.histories_of(spec) if one.followed), None)

    def _sides(self, attribute: Any, history: Any, candidates: Mapping[Any, D.Statement], identity: frozenset[ColumnKey]
               ) -> tuple[Recorders, Asides]:  # fmt: skip
        if attribute not in self._recorders:
            self._recorders[attribute] = Recorders(self.pin, attribute, history)
        if attribute not in self._asides:
            self._asides[attribute] = Asides(self.pin, attribute, self._recorders[attribute], lambda site: self._aim(
                candidates[site], identity) if site in candidates else NoAim(site, NOT_LISTED))  # fmt: skip
        return self._recorders[attribute], self._asides[attribute]

    def _status(self) -> Mapping[str, str]:
        """Each premise key's status as the build read it, off the view that reads the dump's list of them."""
        return self.pin.sites.premise_status

    def _lines(self, asked: Asked, identity: Sequence[ColumnKey], values: Any, back: list[str]) -> HeldLines:
        return HeldLines(self.pin, self._read(asked, back), identity, values)

    @staticmethod
    def _read(asked: Asked, back: list[str]) -> Mapping[str, Any]:
        """The records held of *asked*, by their asks; why there are none goes *back*."""
        read: Mapping[str, Any] = {}
        if asked.records is None or not asked.records.exists():
            back.append(NO_RECORDS)
        else:
            try:
                read = read_records(asked.records)
            except RecordsError:
                back.append(RECORDS_UNREAD)
        return read

    def _aim(self, candidate: D.Statement, identity: frozenset[ColumnKey]) -> Union[Aim, NoAim]:
        at = (candidate.site, tuple(write.statement for write in candidate.writes), identity)
        if at not in self._aims:
            self._aims[at] = aim(self.pin, candidate, identity)
        return self._aims[at]

    def _looked(self, target: Union[Aim, NoAim, None], span: D.Span, near: Sequence[Held], whose: Whose
                ) -> tuple[Optional[D.Looked], tuple[str, ...], tuple[SiteKey, ...]]:  # fmt: skip
        """What the lines held say of the candidate *target* is the aim of (None: its value rules it out), what holds
        that back, and the prints to ask for."""
        if target is None:
            return None, (), ()
        if isinstance(target, NoAim):
            return None, (target.why,), ()
        held = [one for one in near if not one.sites.isdisjoint(target.prints)]
        placed = placements(held, target.prints, whose)
        # no absence is read (module docstring): with no ask told as searched none can be, and RAN says "not asked" of a
        # print whose missing line would tell.  So the lines not placed are left out, and whether the def may create the
        # row is not asked of the map
        expected = [Expected.of(one, {}, "no ask") for one in target.telling]
        got = ran(span, since=Since(NO_ROW_BEFORE, NO_ROW_BEFORE), may_create=False, before=target.before,
                  reached_by=target.reached_by, placed=placed, unplaced=(), expected=expected, free=())  # fmt: skip
        files = [self.pin.files_of(site) for site in target.before]
        found = ((not target.before, NO_BEFORE),
                 (any(answer is None or not answer.files for answer in files), FILES_UNKNOWN), (not held, NO_LINE),
                 (any(len(one.sites) > 1 for one in held), ANOTHER_PRINTS),
                 (any(one.row != THIS_ROW for one in placed), NAMES_NO_ROW))  # fmt: skip
        return D.Looked(got, runs_of(target, held, whose)), tuple(why for so, why in found if so), target.before

    @staticmethod
    def _holds(one: D.Told, looked: Sequence[str]) -> tuple[str, ...]:
        """What is known of a candidate left: its value first, then what its def's lines say, then every reason D1 adds
        to the statement's own, by its words."""
        value = A_COPY if D.COPY in one.statement.reasons else VALUE_FITS if one.statement.fit == D.FITS else VALUE_OPEN
        added = tuple(_name(why) for why in one.reasons[len(one.statement.reasons):])
        return tuple(dict.fromkeys((value, *looked, *((RUN_SEEN,) if one.state == D.RAN else ()), *added)))

    def _stay(self, question: I.Question, history: Any, laid: R.RawValue, read: R.HistoryRows, lines: HeldLines,
              keys: Sequence[PremisePair], never: Mapping[SiteKey, Sequence[PremisePair]],
              candidates: Mapping[Any, D.Statement], identity: frozenset[ColumnKey], fetched: datetime.datetime
              ) -> tuple[tuple[str, ...], Mapping[str, int]]:  # fmt: skip
        """T-1 to T-3, and what is known of the excepted writes (module docstring); *never*: the runs whose value is
        ruled out, with what that rests on; *identity*: the columns that alone name the row."""
        begins = stays.beginning(question, history, laid, read, holds=self.pin.record_holds(history), born=None,
                                 stands_from=self.stands_from)  # fmt: skip
        if isinstance(begins, str):
            return (_name(begins),), {}
        recorders, asides = self._sides(question.attribute, history, candidates, identity)
        excepted = self._excepted(asides, begins, lines, keys, never, fetched)
        got: Stayed = recorders.of_row(
            begins, lines, self.skew, keys, ruled_out=never, missing=lambda _prints, _until: (NO_ASK,))  # fmt: skip
        broken = [f"{PREMISE}: {key}" for key, verdict in begins.premises if verdict == CENSUS_BROKEN]
        told = [] if isinstance(got.recorded.made, str) else [MADE_IF_HELD if got.recorded.gaps else MADE]
        return (BEGINS, *broken, *lacks(got.recorded), *told, *[BY_VALUE] * len(got.by_value),
                *[BY_LINE] * got.by_line), excepted  # fmt: skip

    def _excepted(self, asides: Asides, begins: stays.Beginning, lines: HeldLines, keys: Sequence[PremisePair],
                  never: Mapping[SiteKey, Sequence[PremisePair]], fetched: datetime.datetime) -> Mapping[str, int]:
        """How many excepted writes are away by the code and the value, and why the others are not, by name.  The stretch
        begins with the last row before the stay's, whose maker is not known here."""
        since = begins.rows[max(begins.n - 1, 0)].time
        got = asides.of(Stretch(since, fetched, None, begins.rows[0].time), ForRow(
            lines, keys, {}, begins, self.skew), never)  # fmt: skip
        why = Counter(_name(one) for reasons in got.open.values() for one in dict.fromkeys(map(_name, reasons)))
        return {**({AWAY: len(got.away)} if got.away else {}), **why}


def counts(found: Sequence[Found]) -> dict[str, int]:
    """The run's counts by row: the questions of a kind D1 does not answer first, then how the others end and what holds
    them back.  A row is a name in the code, or a name the map gives."""
    others = [one for one in found if one.ended == ANOTHER_KIND]
    into = [one for one in found if one.ended != ANOTHER_KIND]
    rows = {"questions": len(found), ANOTHER_KIND: len(others),
            **_rows(ANOTHER_KIND, Counter(one.kind for one in others)), "INTO questions": len(into),
            **_rows("they end", Counter(one.ended for one in into)),
            "candidates left": sum(one.left for one in into), "candidates set aside": sum(one.aside for one in into)}
    for section, held in (("left", (one.candidate for one in into)), ("question", (one.question for one in into)),
                          ("stay", (one.stay for one in into)), ("excepted", (one.excepted for one in into)),
                          ("named", ([one.statement] if one.statement else [] for one in into))):  # fmt: skip
        rows |= _rows(section, sum(map(Counter, held), Counter()))
    return {**rows, UNSAID: sum(one.unsaid for one in into), UNTOLD: sum(one.untold for one in into),
            NO_END: sum(_name(one.ended) not in ENDS for one in found), "asks": sum(one.asks for one in into),
            "held lines read": sum(one.lines for one in into),
            DROPPED_BY_NAME: sum(one.unnamed for one in into)}  # fmt: skip


def _rows(section: str, found: Mapping[str, int]) -> dict[str, int]:
    return {f"{section}: {name}": n for name, n in sorted(found.items(), key=lambda one: (-one[1], one[0]))}


def report(found: Sequence[Found], expected: Mapping[str, int]) -> list[str]:
    """The run for a reader: each row of :func:`counts` beside the number *expected* of it, written down before the
    run, and the rows expected and not counted.  A row with none says so.  A question past its deadline is named."""
    got = counts(found)
    rows = [*got, *(row for row in expected if row not in got)]
    out = [f"{row}: {got.get(row, 0)} ({f'expected {expected[row]}' if row in expected else 'not predicted'})"
           for row in rows]  # fmt: skip
    return out + [f"past the deadline: {one.name}" for one in found if one.ended == DEADLINE]
