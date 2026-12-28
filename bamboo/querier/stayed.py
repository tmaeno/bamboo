"""T-1 to T-3 joined on (design 3.15.132, (d)): for an attribute whose history is followed, which calls of its recorders
may have written the history row that begins V's stay, and which statement each records.

``Recorders`` reads what the pin says of one attribute, once:

- a **recorder** is a def that holds a statement writing a row of the followed history's table.  What names the row it
  writes is the bind of the table's row key: the one the INSERT hands over for that column, or, where the row is copied
  from another table, the one that column of that table is compared with, alone in the whole WHERE.  The value there is
  what the map's fills of the bind say: one expression, and beside it constants at most.  Where that is not so, no line
  can name the row its calls record.  Where a constant may stand there as well (the jobs' recorder turns the text "NULL"
  into None), a run that stored it wrote another row, though its lines print the value all the same.  So such a line
  only may be the row's, and matches no pass of the recorder;
- the **calls** of every recorder (callers_of).  Each has the statements of its def whose write it may record
  (PATH.last_before), whether only these can be the last (PATH.alone, and PATH.quiet for each INSERT of the recorder),
  and how its one statement is shown to have matched a row (ownwrite.matched).  A call that may end the transaction
  below it (PinViews.may_end_of) takes no statement away, but a recorder's call past it is not alone.  An INSERT put
  aside to run later writes its row elsewhere, so nothing is said of what stands before the call: not alone.

The statements that write the attribute and those that write the history are every one (``listed``) where the map says so
of the first, no statement outside a def writes the history, and none is ``unread``: an INSERT may write it whose table no
Write of the map names, in the text or by what fills it.  Whether the callers of a recorder are every one is not asked:
the pass that made the row is shown, not left over.

That no other client of the database wrote the row is a premise, HISTORY_ROWS, assumed.  No other premise gives a part of
it: that the row's transaction changed the attribute (status-log-records-commits) does not hold for a run that ends its
transaction between the write and the recorder's call.

``Recorders.of_row`` sets these against the held lines of the host that wrote the row, and gives the calls that may have
made it, as stays.recorded does, and the one that did (stays.made).  Where a recorder prints around its INSERT, its own
passes are matched with the rows first (stays.matched), and a call's pass must hold the one matched; its lines that name
the row and are not surely of it leave no match.  With no match the row's time decides, and not the recorder's passes
that may have written it: the one that did may be missing from the files.  Then a call's def may say itself that it
recorded (ownrecord), whatever the recorder prints; the run that says so must hold the recorder's lines too.  A line
that may stand at a print before the target or at one past it cuts no pass, and counts as one that is not surely of the
row.

**A pass ran its call** (design 3.15.142, B) where

- every way from its last line before the call to its first line past it passes the call (PATH.only_through), and all its
  lines are surely the row's; or
- its own line shows the time the def took for itself, and so that a statement ran (owntime: the **mark**).  Every way
  from the mark to the def's commits, where the write changed a row, passes the call, the def's own flags read; and its
  first line past the call stands past such a commit and gives the write's row count, not 0.  That the time was taken in
  this very pass is for the lines of the host to say: it stands between the pass's first line and its own line, and in no
  file has another pass of the def on the row a line from a second before, or is open when this one begins, not seen to
  end however long ago it began.  Another thread may store into the same object: it does so in a pass of its own, whose
  first line comes before it takes the time.

Which pass made the row rests on every
line of the recorder and of that def being held, over the time counted: that they were written and are still there is
LINES_KEPT, and that the asks brought them is *missing*'s to say.  The row names the host, so which machines there are
does not matter.

**What a pass's own line says** (design 3.15.141).  Where the recorder copies the row, R holds what the last write
before the call left there.  For a call with one statement S:

- a pass seen past the call that holds one own line of S (ownline), on the asked row, says what S was to write.  The
  line shows the text S ran, so whether only S can be the last, and how it matched a row, are read again with that text
  alone, and S set the attribute.  Of the pass that made R these are what is said of the call (stays.Made).  Where both
  hold and the value is another than R's, R would hold that one: the pass did not make R and is left out (``by_line``).
  Were a line lost, two runs could read as one pass, so that rests on LINES_KEPT;
- where S can write no such value, whatever run it is, the call made no R at all (``by_value``): only S can be the last,
  it matched a row, and that row is the one the call hands over, by the same name with the same bindings.

A way on which S raised and the call still ran has S not written; such a call is not alone (PATH.alone wants every way
to the call past S once it has run).

What the answer rests on is in one list, ``Stayed.premises``: for the row that begins the stay, for the statements being
every one, for the call that made it (Recorded.rests), and for what the lines rest on."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Optional, cast

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import AttributeKey, DefKey, SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, ViewError
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql.keys import ColumnKey, StatementKey
from bamboo.querier import ownwrite, stays
from bamboo.querier.assumed import LINES_KEPT, ONE_RUN
from bamboo.querier.heldlines import Held, HeldLines
from bamboo.querier.laidrows import HistoryRow
from bamboo.querier.ownline import Said
from bamboo.querier.ownrecord import Own, OwnRecords
from bamboo.querier.owntime import shown_at
from bamboo.querier.path import premises_of
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair, pairs_of, printed_text
from bamboo.querier.ran import MAY_BE_THIS_ROW, THIS_ROW, Placement
from bamboo.querier.targetholds import (
    TargetHolds,
    Value,
    Wanted,
    filled_by,
    row_said,
    shows_the_value,
    value_of,
)
from bamboo.querier.tieholds import hole_expr

#: no client but the corpus puts a row into a history's table (R1853 1); what the database itself does there is to drop
#: old partitions (the map's ddl_writers)
HISTORY_ROWS = PV.HISTORY_ROWS_WRITTEN_BY_CORPUS
#: why a line of these prints on the row's host may not be among those held, () where every one is: from before the row
#: was there, since a pass that began long ago may be open, and one of the recorder's not held may be a row's, to the
#: this time
Missing = Callable[[frozenset[SiteKey], datetime.datetime], Sequence[str]]
#: none of the code that the map's census uncalled-code reads, which runs where no call is written, writes a row of a
#: followed history or of the table it follows (R2070; from keys 0.45.43 on).  Handed on with no verdict: the stamp's is
#: PinViews.judged's to read
UNCALLED = "uncalled-code-writes-no-followed-row"
#: what a pass that is said to have written, by the statement its call records, rests on beside what the code closed
_MADE_BY: tuple[PremisePair, ...] = ((LINES_KEPT, CENSUS_ASSUMED), (ONE_RUN, CENSUS_ASSUMED), (UNCALLED, None))
#: what a line's time is cut to, and how near another pass of the def on the row may not come
LOGGED, SECOND = datetime.timedelta(milliseconds=1), datetime.timedelta(seconds=1)
#: why the lines held show no pass of a def to be there or not
NAMES_NO_ROW = "no line before the call shows the row's id"
#: the ops that make a row
_ADDS = ("insert", "merge")


@dataclass(frozen=True)
class Insert:
    """A text of a recorder that writes the history: where it runs, whether it is put aside to run later, the *bind*
    that names the row it writes of (None: not read), and the column that row is *picked_by* in the table it is copied
    from (None: its values are handed over); *rests*: what the last two rest on."""

    at: StmtKey
    text: Any
    aside: bool
    bind: Optional[str]
    picked_by: Optional[ColumnKey]
    rests: tuple[PremisePair, ...]


@dataclass(frozen=True)
class Target:
    """A place in a def, the prints before it on every way and those past it, and the value that names its row there
    (None: not read).  *named*: those of the prints whose every line shows that value.  Each pass that comes to the place
    prints every one before it, so where one of these is named, the lines of the named alone show them all."""

    def_: DefKey
    statement: StmtKey
    before: frozenset[SiteKey]
    past: frozenset[SiteKey]
    holds: Optional[TargetHolds]
    named: frozenset[SiteKey] = frozenset()


@dataclass(frozen=True)
class Recording:
    """One call of a recorder (module docstring), and where its def's lines are cut.  *copied_by*: the column by which
    the recorder picks the row it copies, None where it is handed the value; *same_row*: what it rests on that its one
    statement takes the very row the call hands over, None where that is not shown; *inserts*: the recorder's texts."""

    site: SiteKey
    target: Target
    statements: tuple[StmtKey, ...]
    alone: Optional[tuple[PremisePair, ...]]
    matched: Optional[ownwrite.Matched]
    copied_by: Optional[ColumnKey] = None
    same_row: Optional[tuple[PremisePair, ...]] = None
    inserts: tuple[Insert, ...] = ()


@dataclass(frozen=True)
class Stayed:
    """The calls that may have written the row (*recorded*), the recorder's own pass matched with it (*match*, None
    where no line held is one of the recorder's on the row), and what the answer rests on, what sets a call or a pass
    aside included."""

    recorded: stays.Recorded
    match: Optional[stays.Match]
    premises: tuple[PremisePair, ...] = field(default=())
    #: the calls whose statement can write no value of the row's, and how many passes their own line sets aside
    by_value: tuple[SiteKey, ...] = ()
    by_line: int = 0


@dataclass(frozen=True)
class OwnRun:
    """A run of a statement by its own line (:meth:`Recorders.own_runs`): what the line *said*, None where it cannot be
    read; its time and place; the first line past the call that its pass shows (*by*), None for none, or where its pass
    is not told from another; *called*: whether it is shown to have called the recorder; *rows*: how many rows it
    changed, by a line past its commit, None where there is none that says so; *host*: the machine of its line."""

    said: Optional[Said]
    at: datetime.datetime
    place: stays.Place
    by: Optional[datetime.datetime] = None
    called: bool = False
    rows: Optional[int] = None
    host: str = ""


class Recorders:
    """See the module docstring; one per attribute and pin.  *history*: the followed HistoryOf of *attribute*."""

    def __init__(self, pin: PinViews, attribute: AttributeKey, history: Any) -> None:
        self.pin = pin
        self.history = history
        writers = pin.writes.writers_of(attribute)
        own: dict[Any, set[StmtKey]] = {}  # by the scope it stands in
        for write in writers.writes:
            if write.statement is not None:
                own.setdefault(write.scope, set()).add(self._statement(write.site))
        self._own = own
        self._leads: dict[tuple[StmtKey, StmtKey, StmtKey], bool] = {}
        self._runs: dict[StmtKey, set[SiteKey]] = {}
        self._writes: dict[StmtKey, list[Any]] = {}
        for write in writers.writes:
            if write.statement is not None and isinstance(write.site, SiteKey):
                self._runs.setdefault(self._statement(write.site), set()).add(write.site)
                self._writes.setdefault(self._statement(write.site), []).append(write)
        self._columns = frozenset(pin.columns_of(attribute))
        self._sure = {self._statement(site) for site in ownwrite.surely_set(writers.writes, pin.writes.statements,
                                                                            pin.columns_of(attribute))}  # fmt: skip
        self._texts: dict[StmtKey, list[Any]] = {}
        written_at = {write.site for write in writers.writes}
        for key, text in pin.writes.statements.items():
            if key.site in written_at:
                self._texts.setdefault(self._statement(key.site), []).append(text)
        premises: list[PremisePair] = [(HISTORY_ROWS, CENSUS_ASSUMED), *writers.statements_assumed]
        self.own_targets: list[Target] = []
        self.recordings: list[Recording] = []
        found, outside = self._recorders()
        tabled = {write.statement for write in pin.writes.writes if write.table is not None}
        #: the INSERTs whose table is not read: each may be one more recorder's
        self.unread = tuple(key for key, text in pin.writes.statements.items()
                            if text.op in _ADDS and key not in tabled)  # fmt: skip
        #: whether the statements that write the attribute, and those that write the history, are every one
        self.listed = bool(writers.statements_complete) and not outside and not self.unread
        #: whether every row of the history is put there by one statement, where it stands: a pass of the one recorder
        self.one_recorder = self.listed and [one.aside for inserts in found.values() for one in inserts] == [False]
        self._put_aside = any(one.aside for inserts in found.values() for one in inserts)
        for def_, inserts in found.items():
            callers = pin.sites.callers_of(def_)
            value, only, rests = self._row_value(inserts)
            premises += rests
            places = dict.fromkeys(one.at for one in inserts if not one.aside)
            self.own_targets += [self._target(def_, at, value, only) for at in places]
            self.recordings += [self._recording(caller, def_, inserts, value) for caller in callers.calls]
        every = [one for inserts in found.values() for one in inserts]
        #: where every row of the history is a copy of the row it is of, so that this one said the value then: what that
        #: rests on; None where one may be handed its value
        self.copies: Optional[tuple[PremisePair, ...]] = tuple(dict.fromkeys(
            [(HISTORY_ROWS, CENSUS_ASSUMED), *writers.statements_assumed, *(pair for one in every for pair in one.rests)]
        )) if self.listed and every and all(one.picked_by is not None for one in every) else None  # fmt: skip
        #: how a call's def says itself that it recorded: read where no pass of a recorder is matched with the row
        self._says = self._own_says(found)
        #: the prints a line is looked for at: a target whose row is not named reads none
        self._prints = {site for target in (*self.own_targets, *(one.target for one in self.recordings))
                        if target.holds is not None for site in target.before | target.past}  # fmt: skip
        self.premises = tuple(dict.fromkeys(premises))

    def _own_says(self, found: Mapping[DefKey, Sequence[Insert]]) -> dict[SiteKey, Own]:
        """By the call: how its def says by its own lines that it recorded (ownrecord)."""
        reads, out = OwnRecords(self.pin), {}
        for recorder, inserts in found.items():
            at_once = {one.text.key: one.text for one in inserts if not one.aside}
            given = filled_by(self.pin.flow, [
                ((), self.pin.fills_of(at_once[write.statement], write.value.bind))
                for write in self.pin.writes.writes if write.scope == recorder and write.statement in at_once
                and getattr(self.history, "value", None) in write.columns and write.value.bind is not None])  # fmt: skip
            calls = {caller.site.site for caller in self.pin.sites.callers_of(recorder).calls}
            for one in self.recordings:
                if given is None or one.site not in calls or len(one.statements) != 1:
                    continue
                said = reads.of(one, recorder, given.value, self.writes_at(one.statements[0]), self._texts.get(
                    one.statements[0], ()))  # fmt: skip
                if said is not None:
                    out[one.site] = said
        return out

    @property
    def surely_prints(self) -> bool:
        """Whether every pass that writes a row of the history prints a line before it that names the row: none is put there
        by an INSERT that is put aside to run later."""
        return bool(self.own_targets) and not self._put_aside and all(one.named & one.before for one in self.own_targets)

    def surely_writes(self, statement: StmtKey) -> bool:
        """Whether every text that *statement* may run sets the attribute, in the run itself."""
        return statement in self._sure

    def writes_at(self, statement: StmtKey) -> Sequence[Any]:
        """The Writes of the attribute that *statement* may run."""
        return self._writes.get(statement, ())

    def texts_at(self, site: Any) -> Sequence[Any]:
        """The texts that the statement at *site*, one that writes the attribute, may run."""
        return self._texts.get(self._statement(site), ())

    def _statement(self, site: Any) -> StmtKey:
        return self.pin.flow.statement_of(getattr(site, "span", site))

    # --- what the pin says ---

    def _recorders(self) -> tuple[dict[DefKey, list[Insert]], bool]:
        """The defs that write a row of the history's table, each with its texts that do; and whether a text that does
        stands outside a def."""
        found: dict[DefKey, dict[StatementKey, list[Any]]] = {}
        outside = False
        for write in self.pin.writes.writes:
            if write.statement is None or write.table != self.history.table:
                continue
            if isinstance(write.scope, DefKey):
                found.setdefault(write.scope, {}).setdefault(write.statement, []).append(write)
            else:
                outside = True
        inserts = {def_: [self._insert(key, writes) for key, writes in held.items()] for def_, held in found.items()}
        return inserts, outside

    def _insert(self, key: StatementKey, writes: Sequence[Any]) -> Insert:
        text = self.pin.writes.statements[key]
        aside = text.deferred is not None or text.queued is not None or any(one.runs_at is not None for one in writes)
        keys = {column.column for column in self.history.row_key}
        values = [one.value for one in writes if any(column.column in keys for column in one.columns)]
        at, copied = self._statement(key.site), values[0].value if len(values) == 1 else None
        if len(values) == 1 and values[0].bind is not None:
            return Insert(at, text, aside, values[0].bind, None, ())
        picked = ownwrite.picked_by(text, self.pin.whole_where) if isinstance(copied, E.Other) else None
        # the row is picked by the column its key is copied from: a name in SQL, whose case says nothing
        if picked is None or not isinstance(copied, E.Other) or picked.column.column != copied.text.lower():
            return Insert(at, text, aside, None, None, ())
        return Insert(at, text, aside, picked.bind, picked.column, picked.rests)

    def _row_value(self, inserts: Sequence[Insert]) -> tuple[Optional[Value], bool, list[PremisePair]]:
        """The value that names the row in every INSERT of a recorder that runs where it stands: a name, by its
        bindings; None where one is not read, or two differ.  With it, whether every row they write is named so: no
        constant may stand there as well."""
        got = filled_by(self.pin.flow, [
            (one.rests, self.pin.fills_of(one.text, one.bind) if one.bind is not None else None)
            for one in inserts if not one.aside])  # fmt: skip
        return (None, False, []) if got is None else (got.value, got.only, list(got.rests))

    def _target(self, def_: DefKey, statement: StmtKey, value: Optional[Value], only: bool) -> Target:
        path = self.pin.path
        before, past = frozenset(path.must_show(statement).before), frozenset(path.past(statement))
        if value is None:
            return Target(def_, statement, before, past, None)
        holds = TargetHolds(self.pin.flow, statement, value, only=only)
        return Target(def_, statement, before, past, holds, frozenset(
            one for one in before | past if shows_the_value(self.pin.logs.records.get(one, ()), holds, None)))  # fmt: skip

    def looked_for(self) -> list[Wanted]:
        """The prints whose lines the reading of a stay wants: the recorder's, and those of each def by whose lines a pass
        can be shown to have made the row; without these its maker is not."""
        def wanted(target: Target, needed: bool) -> Wanted:
            holds = () if target.holds is None else (target.holds,)
            return Wanted(dict.fromkeys(sorted(target.named, key=str), holds), {}, needed)

        return [*(wanted(one, True) for one in self.own_targets),
                *(wanted(one.target, False) for one in self.recordings if self._may_show(one)),
                *(Wanted(one.prints, {}, False) for one in self._says.values())]  # fmt: skip

    def _may_show(self, one: Recording) -> bool:
        """Whether two lines of a pass that name the row, or its own line, can show that it ran the call *one*."""
        target, at = one.target, self._statement
        if len(one.statements) != 1:
            return False
        return any(self.pin.path.only_through(target.statement, at(before), at(past)) for before in target.named & target.before
                   for past in target.named & target.past) or any(
            self._leads_to_the_call(mark.mark, one.statements[0], target.statement) for run in self._runs[one.statements[0]]
            for mark in self.pin.own_times.of(run))  # fmt: skip

    def _recording(self, caller: Any, recorder: DefKey, inserts: Sequence[Insert], value: Optional[Value]) -> Recording:
        pin, site = self.pin, caller.site.site
        statement = self._statement(site)
        def_ = pin.flow.function_of(statement)
        assert def_ is not None  # callers_of's calls stand in defs
        handed = None
        # what the call hands names the row only where the recorder's parameter still holds it: its binding is the def
        if value is not None and value.attribute is None and {one.stmt for one in value.bindings} == {
                pin.flow.index.records[recorder].span}:  # fmt: skip
            args = pin.flow.arguments_at(site, recorder, caller.via, launched=caller.launched)
            arg = args.get(value.name)
            handed = value_of(pin.flow.expr_of(arg.expr)) if arg is not None and arg.expr is not None else None
        own, ends = self._around(def_)
        last = pin.path.last_before(statement, own, ends, sure=self._sure)
        picked = {one.picked_by for one in inserts}
        by = next(iter(picked)) if len(picked) == 1 else None
        target = self._target(def_, statement, handed, True)
        alone = self._alone(site, def_, inserts, sure=self._sure, handed=by is None)
        if len(last) != 1:
            return Recording(site, target, last, alone, None, by, None, tuple(inserts))
        return Recording(site, target, last, alone,
                         self._matched(last[0], statement, self._texts.get(last[0], ()), by), by,
                         self._same_row(last[0], target, by), tuple(inserts))  # fmt: skip

    def _around(self, def_: DefKey) -> tuple[list[StmtKey], list[StmtKey]]:
        """The statements of *def_* that write the attribute, and its own commits and rollbacks."""
        commits, rollbacks = self.pin.ends_of(def_)
        return sorted(self._own.get(def_, ()), key=lambda one: one.line), [*commits, *rollbacks]

    def _matched(self, statement: StmtKey, call: StmtKey, texts: Sequence[Any],
                 by: Optional[ColumnKey]) -> Optional[ownwrite.Matched]:  # fmt: skip
        return ownwrite.matched(self.pin.flow, statement, call, texts, copied_by=by, whole=self.pin.whole_where)

    def _same_row(self, statement: StmtKey, target: Target, by: Optional[ColumnKey]
                  ) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """What it rests on that *statement* takes the very row the call at *target* hands over; None where that is not
        shown: the recorder copies no row, one of the texts takes its rows by more or by a name of its own, or the name
        may hold another value by then."""
        texts = self._texts.get(statement, ())
        if by is None or target.holds is None or not target.holds.sure or not texts:
            return None
        binds = []
        for text in texts:
            picked = ownwrite.takes_by(text, {by}, self.pin.whole_where) if text.op == "update" else None
            fills = self.pin.fills_of(text, picked.bind) if picked is not None else None
            if picked is None or fills is None or not all(
                    target.holds.same_at(self.pin.flow.statement_of(one.value)) for one in fills.fills):  # fmt: skip
                return None
            binds.append((picked.rests, fills))
        got = filled_by(self.pin.flow, binds)
        return got.rests if got is not None and got.only and got.value == target.holds.value else None

    def _alone(self, site: SiteKey, def_: DefKey, inserts: Sequence[Insert], *, sure: Collection[StmtKey],
               handed: bool) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """PATH.alone of the call, and PATH.quiet of each INSERT it leads to; None where one is put aside: its row is
        written when the runner comes to it, whatever stands before the call.  The assumptions are the names of the
        rules that closed the calls read: each is told by its premise key, assumed, and one that has none by its own
        name with no verdict, so that a claim on it is withheld."""
        if any(insert.aside for insert in inserts):
            return None
        own, ends = self._around(def_)
        parts = [self.pin.path.alone(site, own, ends, set(self._own), may_end=self.pin.may_end_of(def_), sure=sure,
                                     handed=handed),
                 *(self.pin.path.quiet(insert.at, set(self._own)) for insert in inserts)]  # fmt: skip
        held = [part for part in parts if part is not None]
        if len(held) != len(parts):
            return None
        return premises_of({name for part in held for name in part})

    # --- the lines ---

    def of_row(self, begins: stays.Beginning, held: HeldLines, skew: datetime.timedelta,
               key_premises: Sequence[PremisePair], *, ruled_out: Mapping[SiteKey, Sequence[PremisePair]],
               missing: Missing) -> Stayed:  # fmt: skip
        """The calls that may have written the row *begins* names, by the *held* lines of its host.  *ruled_out*: the
        runs that can write no value of the row's, each with what that rests on; *missing*: why a line of the prints it
        is asked of, on the row's host and in the time, may not be among those held."""
        lines = [one for one in held.at(self._prints) if one.record.machine == begins.row.host]
        rests: list[PremisePair] = []
        sure: list[stays.Pass] = []
        may: list[stays.Pass] = []
        loose: list[datetime.datetime] = []
        for target in self.own_targets:
            surely, both, neither = self._passes(target, lines, held, key_premises, rests)
            sure += surely
            may += [one for one in both if one not in surely]
            loose += neither
        match = stays.matched(begins, sorted(sure, key=lambda one: one.after), skew, may_be=may,
                              loose=loose) if sure or may or loose else None  # fmt: skip
        calls, by_value = [], []
        cuts: dict[SiteKey, tuple[tuple[stays.Pass, ...], tuple[stays.Pass, ...], list[datetime.datetime]]] = {}
        by_place = {(one.record.file, one.record.offset): one for one in lines}
        for one in self.recordings:
            never = self._never(one, ruled_out)
            if never is not None:
                by_value.append(one.site)
                rests += never
                continue
            cuts[one.site] = self._passes(one.target, lines, held, key_premises, rests)
            calls.append(stays.Call(one.site, one.statements, cuts[one.site][1]))
        own = match.one if match is not None else None
        places = {one.site: one for one in self.recordings}
        told = [self._told(call, places[call.site], by_place, held, begins.row.value, rests)
                for call in stays.recorded(begins, calls, skew, own)]  # fmt: skip
        kept = tuple(call for call, _dropped in told)

        def called(call: stays.Call, one: stays.Pass) -> Optional[tuple[PremisePair, ...]]:
            """What it rests on that the pass *one* ran *call*; None where that is not shown."""
            surely, both, loose = cuts[call.site]
            if one in surely and self._ran(places[call.site].target, one):
                return ()
            return self._marked(places[call.site], one, by_place, held, both, loose, skew)

        found = stays.made(kept, own, [one for one in (*sure, *may, *(stays.Pass(None, at, at) for at in loose))
                                       if one != own], skew, lambda call, one: called(call, one) is not None)  # fmt: skip
        said = self._said_itself(begins, held, skew, key_premises, missing) if isinstance(found, str) and (
            match is None or match.one is None) else None  # fmt: skip
        if said is not None:
            recorded = stays.Recorded(kept, self.listed, said[0], said[2])
            rests += [*said[1], *_MADE_BY]
        elif isinstance(found, str):
            recorded = stays.Recorded(kept, self.listed, found, ())
        else:
            assert match is not None and match.until is not None and found[1].by is not None  # one holds the matched
            by, target = self._made(places[found[0].site], found[1], by_place, held), places[found[0].site].target
            read = [target, *self.own_targets]
            gaps = missing(frozenset().union(*(one.named for one in read)), max(match.until, found[1].by))
            recorded = stays.Recorded(kept, self.listed, by, (*gaps, *(
                [] if all(one.named & one.before for one in read) else [NAMES_NO_ROW])))  # fmt: skip
            rests += [*(called(*found) or ()), *_MADE_BY]
        return Stayed(recorded, match, tuple(dict.fromkeys(
            [*begins.premises, *self.premises, *recorded.rests, *rests])), tuple(by_value),
                      sum(dropped for _call, dropped in told))  # fmt: skip

    def says_itself(self, statement: StmtKey) -> Optional[Own]:
        """How the def of the one call that records *statement* says by its own lines that it did; None where it does
        not, or two calls may record it."""
        calls = [one.site for one in self.recordings if statement in one.statements]
        return self._says.get(calls[0]) if len(calls) == 1 else None

    def _said_itself(self, begins: stays.Beginning, held: HeldLines, skew: datetime.timedelta,
                     key_premises: Sequence[PremisePair], missing: Missing
                     ) -> Optional[tuple[stays.Made, tuple[PremisePair, ...], tuple[str, ...]]]:  # fmt: skip
        """The one run that says itself that it made the row (ownrecord); None where none does, or two, or where a line
        that its recorder prints is not there."""
        reads = OwnRecords(self.pin)
        found = [(one, got) for one in self._says.values() if not isinstance(got := reads.made(
            one, begins, held, skew, key_premises, self._texts.get(one.one.statements[0], ()), missing), str)]  # fmt: skip
        if len(found) != 1:
            return None
        ((own, (made, rests, gaps)),) = found
        left = self._recorder_said(own.one, made.by, begins.row.host, held, key_premises)
        return (made, tuple(dict.fromkeys((*rests, *left))), gaps) if left is not None else None

    def _recorder_said(self, one: Recording, by: stays.Pass, host: Optional[str], held: HeldLines,
                       key_premises: Sequence[PremisePair]) -> Optional[list[PremisePair]]:  # fmt: skip
        """What it rests on that the run *by*, which says itself on *host* that it made the call *one*, holds the lines
        about its INSERT that a recorder prints and that name the row, between its line of what it changed and its last,
        on that machine (each machine has files of the same names): one of those on every way to it, and one of those
        that no run prints without it.  None where such a one is not there: lines are lost, though LINES_KEPT is what the
        run's own rest on, or the INSERT did not run.  A line that only may be the row's will do: none of these gives a
        name, they only take one back.  () where the recorder prints none such."""
        inserts = {insert.at for insert in one.inserts}
        (_first, said, last), shown = by.places, []
        lines = [line for line in held.at(self._prints)
                 if (line.record.machine, line.record.file) == (host, said[0]) and said[1] < line.record.offset < last[1]]  # fmt: skip
        for target in self.own_targets:
            if target.statement not in inserts:  # another recorder's
                continue
            ran = frozenset(self.pin.path.reached_by(target.statement))
            due = [sites for sites in (target.named & target.before, target.named & ran) if sites]
            rests = [self._named_there(target, sites, lines, held, key_premises) for sites in due]
            if None not in rests:
                shown.append([pair for each in rests if each is not None for pair in each])
        return shown[0] if shown else None

    def _named_there(self, target: Target, sites: frozenset[SiteKey], lines: Sequence[Held], held: HeldLines,
                     key_premises: Sequence[PremisePair]) -> Optional[list[PremisePair]]:  # fmt: skip
        """What it rests on that one of *lines* is of *sites*, prints of *target*'s def, and may be the asked row's; None
        for none."""
        assert target.holds is not None  # it has named prints
        for line in lines:
            if line.sites & sites:
                row, tied = row_said(line.record, line.placed, sites, held.identity, held.laid, target.holds,
                                     narrowed=line.removed, key_premises=key_premises)  # fmt: skip
                if row in (THIS_ROW, MAY_BE_THIS_ROW):
                    return pairs_of(tied)
        return None

    def made_after(self, got: Stayed, missing: Missing) -> Optional[tuple[stays.Pass, tuple[PremisePair, ...]]]:
        """The recorder's own pass that is matched with the row that *got* (:meth:`of_row`) is of, and what that rests on;
        None where none is, or a line of the recorder's may not be among those held.  Its last line before its INSERT
        (Pass.after) was printed before the row was made.  Where no pass of the recorder's is matched, the run that says
        itself that it made the row (ownrecord)."""
        match, made = got.match, got.recorded.made
        if (match is None or match.one is None) and not isinstance(made, str):
            return None if got.recorded.gaps else (made.by, got.premises)
        if match is None or match.one is None or match.until is None or not all(
                one.named & one.before for one in self.own_targets):  # fmt: skip
            return None
        if missing(frozenset().union(*(one.named for one in self.own_targets)), match.until):
            return None
        return match.one, tuple(dict.fromkeys((*got.premises, *_MADE_BY)))

    def newest_shown(self, begins: stays.Beginning, held: HeldLines, skew: datetime.timedelta,
                     key_premises: Sequence[PremisePair], missing: Missing, but: Any = None
                     ) -> Optional[tuple[HistoryRow, tuple[PremisePair, ...]]]:  # fmt: skip
        """The newest row before the one *begins* names whose maker is shown, by a statement whose row count says that it
        changed the row, and what that rests on (design 3.15.142, C): its run held the row then.  Not one that is shown
        to have matched by its identity alone: that rests on the history's premise, which this is to give.  *but*: a
        value whose rows are passed over."""
        for n in range(begins.n - 1, -1, -1):
            row = begins.rows[n]
            if row.value == but or n and begins.rows[n - 1].value == row.value:
                continue  # the second does not show that its run changed the value
            got = self.of_row(stays.Beginning(row, n, begins.rows, (), begins.read_at), held, skew, key_premises, ruled_out={},
                              missing=missing)  # fmt: skip
            made = got.recorded.made
            if got.recorded.one is not None and not isinstance(made, str) and made.matched == ownwrite.COUNTED:
                return row, got.premises
        return None

    def own_runs(self, one: Recording, held: HeldLines, key_premises: Sequence[PremisePair], skew: datetime.timedelta
                 ) -> tuple[list[OwnRun], tuple[PremisePair, ...]]:  # fmt: skip
        """Every run of *one*'s one statement that a held line of it shows, on any host, whatever row it is of; and what
        all that is said of them rests on: whose the lines are, whose row the run took, and that it called the recorder."""
        (statement,) = one.statements
        prints = {shown.print for run in self._runs[statement] for shown in self.pin.bind_prints.of(run)}
        lines = held.at(prints | one.target.before | one.target.past)
        found, rests = [], list[PremisePair]()
        for host in dict.fromkeys(line.record.machine for line in lines):
            by_place = {(line.record.file, line.record.offset): line for line in lines if line.record.machine == host}
            _surely, passes, loose = self._passes(one.target, by_place.values(), held, key_premises, rests)
            for place, line in by_place.items():
                if line.sites.isdisjoint(prints):
                    continue
                assert line.record.time is not None  # HeldLines holds no other
                said = self.pin.own_lines.said(line.record, line.placed, self._runs[statement], held.identity, held.laid,
                                               self._columns)  # fmt: skip
                rests += said.rests if said is not None else ()
                own = [each for each in passes if place in each.places and each.by is not None]
                if len(own) != 1:
                    found.append(OwnRun(said, line.record.time, place, host=host))
                    continue
                past = by_place[own[0].places[-1]]
                called = self._marked(one, own[0], by_place, held, passes, loose, skew)
                rests += called or ()
                found.append(OwnRun(said, line.record.time, place, own[0].by, called is not None,
                                    self._count_past_a_commit(statement, past), host))  # fmt: skip
        return found, tuple(dict.fromkeys(rests))

    def own_passes(self, held: HeldLines, key_premises: Sequence[PremisePair]
                   ) -> Optional[tuple[dict[str, tuple[stays.Pass, ...]], tuple[PremisePair, ...]]]:  # fmt: skip
        """Every pass of the history's one recorder on the row, by its host, with what the lines rest on; None where a
        line held may be one of its and is not surely of the row, and where one past its INSERT has no line before it in
        its file: that one is missing then, and so is its pass."""
        rests: list[PremisePair] = []
        (target,), found = self.own_targets, {}
        lines = held.at(target.before | target.past)
        for host in dict.fromkeys(line.record.machine for line in lines):
            surely, may_be, loose = self._passes(
                target, [line for line in lines if line.record.machine == host], held, key_premises, rests)  # fmt: skip
            if surely != may_be or loose or not self._begun(target, [one for one in lines if one.record.machine == host]):
                return None
            found[host] = surely
        return found, tuple(dict.fromkeys(rests))

    def _never(self, one: Recording, ruled_out: Mapping[SiteKey, Sequence[PremisePair]]
               ) -> Optional[list[PremisePair]]:  # fmt: skip
        """What it rests on that no pass of *one*'s def made it write the row's value; None where one may have."""
        if len(one.statements) != 1 or one.alone is None or one.matched is None or one.same_row is None:
            return None
        runs = self._runs[one.statements[0]]
        if not runs <= set(ruled_out):
            return None
        return [*one.alone, *one.matched.rests, *one.same_row, *(pair for run in runs for pair in ruled_out[run])]

    def _ran(self, target: Target, one: stays.Pass) -> bool:
        """Whether the pass *one*, seen past *target*, is shown to have run it (module docstring)."""
        *_before, last, to = map(self._statement, one.sites)
        return self.pin.path.only_through(target.statement, last, to)

    def _marked(self, one: Recording, by: stays.Pass, by_place: Mapping[stays.Place, Held], held: HeldLines,
                every: Sequence[stays.Pass], loose: Sequence[datetime.datetime], skew: datetime.timedelta
                ) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """What it rests on that the pass *by* ran the call *one*, by the time its own line shows (module docstring);
        None where that is not shown.  *every*: the passes of its def on the row and the host, and *loose* the times of
        its lines there that no tie gives to a row."""
        own = self._own_line(by, one, by_place, held)
        if own is None or not all(len(by_place[place].sites) == 1 for place in by.places):
            return None
        said, at, place = own
        (statement,), times = one.statements, dict(said.times)
        for run in self._runs[statement]:
            for mark in self.pin.own_times.of(run):
                taken = shown_at(mark, times)
                if taken is not None and by.first is not None and by.first <= taken < at + LOGGED \
                        and self._told_apart(one.target, by, (at, place), by_place, every, loose, skew) \
                        and self._leads_to_the_call(mark.mark, statement, one.target.statement) \
                        and self._count_past_a_commit(statement, by_place[by.places[-1]]):  # fmt: skip
                    return mark.rests
        return None

    @staticmethod
    def _told_apart(target: Target, by: stays.Pass, own: tuple[datetime.datetime, stays.Place],
                    by_place: Mapping[stays.Place, Held], every: Sequence[stays.Pass], loose: Sequence[datetime.datetime],
                    skew: datetime.timedelta) -> bool:  # fmt: skip
        """Whether no other pass of *target*'s def on the row stands on the host between *by*'s first line and its *own*
        one, or is open when it begins.  Each line of another is surely before the first of these or surely after the
        second (stays.surely_before), and by its stamp not in the second before *by* either; and one of *every* that is
        not surely after is seen past the target before *by* begins.  A line of *loose* may be one's, and its place is
        not known.  By the lines held: where they were asked for by the row's id
        (3.15.143), these are the passes on this row.  A pass on another row, whose object's state would have to come into
        this one's, is not seen then; that no code of the corpus does that in a pass stands in design 3.15.142 ("Another
        row", R2053), read in the source of both pins."""
        assert by.first is not None
        begins = (by.first, by.places[0])

        def after(time: datetime.datetime, place: Optional[stays.Place]) -> bool:
            return stays.surely_before(own, (time, place), skew)

        for place, one in by_place.items():
            if place not in by.places and one.sites & (target.before | target.past):
                time = one.record.time
                assert time is not None  # HeldLines holds no other
                if by.first - SECOND <= time <= own[0] or not (
                        after(time, place) or stays.surely_before((time, place), begins, skew)):  # fmt: skip
                    return False
        for each in every:
            if each.places[0] != by.places[0] and not after(cast(datetime.datetime, each.first), each.places[0]) and (
                    each.by is None or not stays.surely_before((each.by, each.by_place), begins, skew)):  # fmt: skip
                return False
        return all(after(time, None) for time in loose)

    def _leads_to_the_call(self, mark: StmtKey, statement: StmtKey, call: StmtKey) -> bool:
        """Whether a run that passed *mark* and changed a row by *statement* comes to *call* on every way to each commit of
        its own that it may come to.  Not of a loop's: the count at its end is of the last turn."""
        if (mark, statement, call) not in self._leads:
            flow = self.pin.flow
            commits = [one for one in self._commits(statement) if not flow.cannot_pass([one], one, start=mark, to_ran=True)]
            try:
                arms = PV.arms_where_changed(flow, statement, one_row=True)
                said = arms is not None and not self.pin.path.in_a_loop(statement) and all(
                    flow.must_pass([call], to=one, start=mark, taken=arms, flags=True) for one in commits)  # fmt: skip
            except ViewError:  # arms no way takes together
                said = False
            self._leads[mark, statement, call] = said
        return self._leads[mark, statement, call]

    @staticmethod
    def _begun(target: Target, lines: Sequence[Held]) -> bool:
        """Whether each of *lines*, one host's, that stands past *target* has a line before it since the last at its own
        print, in its file."""
        past: dict[str, set[SiteKey]] = {}
        for one in sorted(lines, key=lambda line: line.record.offset):
            if one.sites & target.before:
                past[one.record.file] = set()
            elif past.get(one.record.file, one.sites) & one.sites:
                return False
            else:
                past[one.record.file] |= one.sites
        return True

    def _count_past_a_commit(self, statement: StmtKey, line: Held) -> Optional[int]:
        """How many rows *statement* changed, by *line*, which stands past a commit of its def's own on every way from the
        statement; None where it does not, or gives no count."""
        if len(line.sites) != 1:
            return None
        (site,), commits = line.sites, self._commits(statement)
        to = self._statement(site)
        if not commits or to in commits or not self.pin.flow.must_pass(commits, to=to, start=statement):
            return None
        return self.count_said(statement, line)

    def count_said(self, statement: StmtKey, line: Held) -> Optional[int]:
        """How many rows *statement* changed, as *line* says it; None where it gives no count."""
        counts = {next((int(text) for hole, text in one.captures.items() if hole in one.sole and text.isdigit()
                        and self._shows_count(statement, hole_expr(one, hole))), None) for one in line.placed}  # fmt: skip
        return next(iter(counts)) if len(counts) == 1 else None

    def _commits(self, statement: StmtKey) -> Sequence[StmtKey]:
        """The commits of *statement*'s def of its own."""
        def_ = self.pin.flow.function_of(statement)
        return self.pin.ends_of(def_)[0] if def_ is not None else ()

    def _shows_count(self, statement: StmtKey, value: Any) -> bool:
        span = getattr(value, "span", None)
        return span is not None and PV.shows_count(self.pin.flow, statement, span)

    def _by_line(self, one: Recording, said: Said) -> tuple[Optional[tuple[PremisePair, ...]],
                                                             Optional[ownwrite.Matched]]:  # fmt: skip
        """Whether only *one*'s statement can be the last before the call, and how it matched a row, in a pass whose own
        line says *said*: it ran that one text, and set the attribute."""
        (statement,) = one.statements
        return (self._alone(one.site, one.target.def_, one.inserts, sure=self._sure | {statement}, handed=False),
                self._matched(statement, one.target.statement, (said.statement,), one.copied_by))  # fmt: skip

    def _told(self, call: stays.Call, one: Recording, by_place: Mapping[stays.Place, Held], held: HeldLines, value: Any,
              rests: list[PremisePair]) -> tuple[stays.Call, int]:  # fmt: skip
        """*call* without the passes whose own line gives another value than *value*, the row's, and how many those are;
        what that rests on goes into *rests*."""
        kept = []
        for each in call.passes:
            said = self._said(each, one, by_place, held)
            if said is not None and said.value is not None and said.value != printed_text(value):
                alone, matched = self._by_line(one, said)
                if alone is not None and matched is not None:
                    rests += [*alone, *matched.rests, *_MADE_BY]
                    continue
            kept.append(each)
        return replace(call, passes=tuple(kept)), len(call.passes) - len(kept)

    def _made(self, one: Recording, by: stays.Pass, by_place: Mapping[stays.Place, Held], held: HeldLines) -> stays.Made:
        """What is shown of the call *one* that its pass *by* made the row with: by the pass's own line where it holds one
        on the asked row that sets the attribute, else by the code."""
        said = self._said(by, one, by_place, held)
        alone, matched, row = one.alone, one.matched, one.same_row
        if said is not None and said.value is not None:
            (alone, matched), row = self._by_line(one, said), said.rests
        return stays.Made(one.site, by, one.statements, alone, matched.how if matched is not None else None, row,
                          matched.rests if matched is not None else ())  # fmt: skip

    def _said(self, by: stays.Pass, one: Recording, by_place: Mapping[stays.Place, Held], held: HeldLines
              ) -> Optional[Said]:  # fmt: skip
        own = self._own_line(by, one, by_place, held)
        return own[0] if own is not None else None

    def _own_line(self, by: stays.Pass, one: Recording, by_place: Mapping[stays.Place, Held], held: HeldLines
                  ) -> Optional[tuple[Said, datetime.datetime, stays.Place]]:  # fmt: skip
        """What the one own line of *one*'s one statement among the lines of the pass *by* says of the asked row, its time
        and its place; None for none and for more, where the pass is not seen past the call, and where the recorder copies no
        row."""
        if len(one.statements) != 1 or one.copied_by is None or by.by is None:
            return None
        found = [(said, by_place[place].record.time, place) for place in by.places if place in by_place
                 and (said := self.pin.own_lines.said(
                     by_place[place].record, by_place[place].placed, self._runs[one.statements[0]], held.identity,
                     held.laid, self._columns)) is not None]  # fmt: skip
        if len(found) != 1 or not found[0][0].row:
            return None
        said, at, place = found[0]
        assert at is not None  # HeldLines holds no other
        return said, at, place

    def _passes(self, target: Target, lines: Iterable[Held], held: HeldLines, key_premises: Sequence[PremisePair],
                rests: list[PremisePair]) -> tuple[tuple[stays.Pass, ...], tuple[stays.Pass, ...],
                                                   list[datetime.datetime]]:  # fmt: skip
        """The passes of *target*'s def on the asked row: those cut from lines that are surely its, those cut from any
        that may be, and the times of its lines that name the id and are neither.  What they rest on goes into *rests*:
        whose the lines are, and that the lines of a file stand in the order they were written in."""
        if target.holds is None:
            return (), (), []
        sites = target.before | target.past
        by_file: dict[str, list[Placement]] = {}
        neither = []
        for one in lines:
            at = one.sites & sites
            if not at:
                continue
            assert one.record.time is not None
            row, tied = row_said(one.record, one.placed, sites, held.identity, held.laid, target.holds,
                                 narrowed=one.removed, key_premises=key_premises)  # fmt: skip
            if row not in (THIS_ROW, MAY_BE_THIS_ROW) or (at & target.before and at & target.past):
                neither.append(one.record.time)
                continue
            rests += pairs_of(tied)
            by_file.setdefault(one.record.file, []).extend(
                Placement(site, one.record.time, row, one.record.token, (one.record.file, one.record.offset))
                for site in sorted(at, key=lambda key: (key.span.line, key.span.col)))  # fmt: skip
        if by_file:
            rests += stays.IN_ORDER

        def cut(rows: Collection[str]) -> tuple[stays.Pass, ...]:
            return tuple(sorted((one for found in by_file.values() for one in stays.passes(
                target.def_, sorted(found, key=lambda line: line.place or ("", 0)), target.before, target.past, rows)),
                key=lambda one: one.after))  # fmt: skip

        return cut((THIS_ROW,)), cut((THIS_ROW, MAY_BE_THIS_ROW)), neither
