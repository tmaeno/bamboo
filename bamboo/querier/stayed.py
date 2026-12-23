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

The calls are every one (``whole``) where the map says so of the statements that write the attribute and of the callers
of each recorder, no statement outside a def writes the history, and none is ``unread``: an INSERT may write it whose
table no Write of the map names, in the text or by what fills it.

That no other client of the database wrote the row is a premise, HISTORY_ROWS, assumed.  No other premise gives a part of
it: that the row's transaction changed the attribute (status-log-records-commits) does not hold for a run that ends its
transaction between the write and the recorder's call.

``Recorders.of_row`` sets these against the held lines of the host that wrote the row, and gives the calls that may have
made it, as stays.recorded does.  Where a recorder prints around its INSERT, its own passes are matched with the rows
first (stays.matched), and a call's pass must hold the one matched; its lines that name the row and are not surely of it
leave no match.  With no match the row's time decides, and not the recorder's passes that may have written it: the one
that did may be missing from the files.  A line that may stand at a print before the target or at one past it cuts no
pass, and counts as one that is not surely of the row.

What the answer rests on is in one list, ``Stayed.premises``: for the row that begins the stay, for the calls being
every one, for each call kept that it is alone and matched (Recorded.rests), and for what the lines rest on."""

from __future__ import annotations

import datetime
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import AttributeKey, DefKey, SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, premise_key
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql.keys import ColumnKey, StatementKey
from bamboo.querier import ownwrite, stays
from bamboo.querier.heldlines import Held, HeldLines
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair
from bamboo.querier.ran import MAY_BE_THIS_ROW, THIS_ROW, Placement
from bamboo.querier.targetholds import TargetHolds, Value, row_said, value_of

#: no client but the corpus puts a row into a history's table (R1853 1); what the database itself does there is to drop
#: old partitions (the map's ddl_writers)
HISTORY_ROWS = PV.HISTORY_ROWS_WRITTEN_BY_CORPUS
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
    (None: not read)."""

    def_: DefKey
    statement: StmtKey
    before: frozenset[SiteKey]
    past: frozenset[SiteKey]
    holds: Optional[TargetHolds]


@dataclass(frozen=True)
class Recording:
    """One call of a recorder (module docstring), and where its def's lines are cut."""

    site: SiteKey
    target: Target
    statements: tuple[StmtKey, ...]
    alone: Optional[tuple[PremisePair, ...]]
    matched: Optional[ownwrite.Matched]


@dataclass(frozen=True)
class Stayed:
    """The calls that may have written the row (*recorded*), the recorder's own pass matched with it (*match*, None
    where no line held is one of the recorder's on the row), and what the answer rests on."""

    recorded: stays.Recorded
    match: Optional[stays.Match]
    premises: tuple[PremisePair, ...] = field(default=())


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
        whole = bool(writers.statements_complete) and not outside and not self.unread
        for def_, inserts in found.items():
            callers = pin.sites.callers_of(def_)
            whole = whole and callers.complete
            premises += [(key, None) for key in callers.premises]
            value, only, rests = self._row_value(inserts)
            premises += rests
            places = dict.fromkeys(one.at for one in inserts if not one.aside)
            self.own_targets += [self._target(def_, at, value, only) for at in places]
            self.recordings += [self._recording(caller, def_, inserts, value) for caller in callers.calls]
        #: the prints a line is looked for at: a target whose row is not named reads none
        self._prints = {site for target in (*self.own_targets, *(one.target for one in self.recordings))
                        if target.holds is not None for site in target.before | target.past}  # fmt: skip
        #: whether the calls and the statements that write the attribute are every one
        self.whole = whole
        self.premises = tuple(dict.fromkeys(premises))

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
        values: set[Value] = set()
        only = True
        premises: list[PremisePair] = []
        for insert in inserts:
            if insert.aside:
                continue
            got = self.pin.fills_of(insert.text, insert.bind) if insert.bind is not None else None
            if got is None or not got.whole:
                return None, False, []
            read = [self.pin.flow.expr_of(one.value) for one in got.fills]
            named = [value for one in read if (value := value_of(one)) is not None]
            if len(named) != 1 or any(value_of(one) is None and not isinstance(one, E.Constant) for one in read):
                return None, False, []
            values.add(named[0])
            only = only and len(read) == 1
            premises += [*insert.rests, *got.premises]
        return (next(iter(values)), only, premises) if len(values) == 1 else (None, False, [])

    def _target(self, def_: DefKey, statement: StmtKey, value: Optional[Value], only: bool) -> Target:
        path = self.pin.path
        return Target(def_, statement, frozenset(path.must_show(statement).before), frozenset(path.past(statement)),
                      None if value is None else TargetHolds(self.pin.flow, statement, value, only=only))  # fmt: skip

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
        commits, rollbacks = pin.ends_of(def_)
        ends = [*(commits or ()), *rollbacks]
        own = sorted(self._own.get(def_, ()), key=lambda one: one.line)
        last = pin.path.last_before(statement, own, ends, sure=self._sure)
        picked = {one.picked_by for one in inserts}
        by = next(iter(picked)) if len(picked) == 1 else None
        matched = ownwrite.matched(pin.flow, last[0], statement, self._texts.get(last[0], ()), copied_by=by,
                                   whole=pin.whole_where) if len(last) == 1 else None  # fmt: skip
        return Recording(site, self._target(def_, statement, handed, True), last,
                         self._alone(site, own, ends, pin.may_end_of(def_), inserts, handed=by is None),
                         matched)  # fmt: skip

    def _alone(self, site: SiteKey, own: Sequence[StmtKey], ends: Sequence[StmtKey],
               may_end: Optional[Sequence[StmtKey]], inserts: Sequence[Insert], *,
               handed: bool) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """PATH.alone of the call, and PATH.quiet of each INSERT it leads to; None where one is put aside: its row is
        written when the runner comes to it, whatever stands before the call.  The assumptions are the names of the
        rules that closed the calls read: each is told by its premise key, assumed, and one that has none by its own
        name with no verdict, so that a claim on it is withheld."""
        if any(insert.aside for insert in inserts):
            return None
        parts = [self.pin.path.alone(site, own, ends, set(self._own), may_end=may_end, sure=self._sure, handed=handed),
                 *(self.pin.path.quiet(insert.at, set(self._own)) for insert in inserts)]  # fmt: skip
        held = [part for part in parts if part is not None]
        if len(held) != len(parts):
            return None
        names = sorted({name for part in held for name in part})
        return tuple((key, CENSUS_ASSUMED) if (key := premise_key(name)) is not None else (name, None)
                     for name in names)  # fmt: skip

    # --- the lines ---

    def of_row(self, begins: stays.Beginning, held: HeldLines, skew: datetime.timedelta,
               key_premises: Sequence[PremisePair]) -> Stayed:
        """The calls that may have written the row *begins* names, by the *held* lines of its host."""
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
        calls = []
        for one in self.recordings:
            _surely, both, _neither = self._passes(one.target, lines, held, key_premises, rests)
            how, on = (one.matched.how, one.matched.rests) if one.matched is not None else (None, ())
            calls.append(stays.Call(one.site, one.statements, both, one.alone, how, rests=on))
        found = stays.recorded(begins, calls, skew, match.one if match is not None else None, whole=self.whole)
        return Stayed(found, match, tuple(dict.fromkeys([*begins.premises, *self.premises, *found.rests, *rests])))

    def _passes(self, target: Target, lines: Iterable[Held], held: HeldLines, key_premises: Sequence[PremisePair],
                rests: list[PremisePair]) -> tuple[tuple[stays.Pass, ...], tuple[stays.Pass, ...],
                                                   list[datetime.datetime]]:  # fmt: skip
        """The passes of *target*'s def on the asked row: those cut from lines that are surely its, those cut from any
        that may be, and the times of its lines that name the id and are neither."""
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
            rests += _pairs(tied)
            by_file.setdefault(one.record.file, []).extend(
                Placement(site, one.record.time, row, one.record.token, (one.record.file, one.record.offset))
                for site in sorted(at, key=lambda key: (key.span.line, key.span.col)))  # fmt: skip

        def cut(rows: Collection[str]) -> tuple[stays.Pass, ...]:
            return tuple(sorted((one for found in by_file.values() for one in stays.passes(
                target.def_, sorted(found, key=lambda line: line.place or ("", 0)), target.before, target.past, rows)),
                key=lambda one: one.after))  # fmt: skip

        return cut((THIS_ROW,)), cut((THIS_ROW, MAY_BE_THIS_ROW)), neither


def _pairs(tied: Any) -> list[PremisePair]:
    """A tie's keys with the verdicts it carries, None for a census key (place.Tie)."""
    verdicts = dict(tied.verdicts)
    return [(key, verdicts.get(key)) for key in tied.premises]
