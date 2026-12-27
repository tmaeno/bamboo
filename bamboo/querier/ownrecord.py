"""The run that made a history row, by its own lines, where no pass of the recorder is matched with it (design 3.15.149, A).

stays.made wants the recorder's own pass matched with the row R.  A recorder that prints nothing on success has none.  But
its caller U may say all of it itself: it prints how many rows its statement S changed, what the value was and what it
is to be, and later a line that no run prints before its commit.

**What the code must show** (:class:`Own`, of one call of the recorder):

- S is the one statement whose write the call may record, and no run of U comes to it twice; every text of it gives the value, by the very name that the
  call hands over for the history's value column, and nothing binds that name again between them;
- *says*, a print that every way from S to the call passes where S changed one row, and none comes to but past S.  It
  shows S's row count, the new value N, and the old one O that the call's guard reads;
- the guard of the call, past S, holds of such a run: each part of it is ``O != N``, ``O is not None``, or a flag that the
  way of a changed row has just set.  So a line with one row changed, O and N two texts and O not ``None`` says that the
  call ran, or that the run ended before it.  Texts that differ are of values that differ.  **O is used for this alone**,
  and never as what the row held: it may have been read with no lock;
- *ends*, a print that every way from S to it passes a commit that stood, and from which none leads back.  A run prints it
  once.  A commit that raises where it fails is not passed then; one that says so by what it returns is held only
  where the def asks and no way of a failed one comes to the print (:meth:`OwnRecords._stood`);
- *begins*, a print before S that every run comes to once;
- nothing undid S before the commit: no rollback of U's stands on a way between them, and each statement with a call that
  may end the transaction is shown not to have run (:class:`Undoes`): O or N is not one of the values its guard asks for,
  or the first line of the def it calls, which no run of that def fails to print, is not there.  One that ran is shown to
  have ended none by the line of a print that says so (:mod:`bamboo.querier.keptopen`);
- the recorder ran its INSERT where it stands: each way out of it that passes none is shut by what the call hands over, or
  by the machine's setting, which is a premise (:data:`SETTINGS`).  An INSERT that raises is not taken for a row: from
  there no way leads to a return.

**What the lines must show** (:meth:`Own.made`).  In one file of R's host: *begins*, *says* with one row changed and N the
value of R, *ends*, in that order, with no other of the three between.  Every other line of U on the row there is surely
before the first or surely after the last, and each run begun before is seen to end: else one of the three may be
another run's.  A run that failed prints no *ends*, so from it on nothing is said on that host.

R is that run's where R is the one row of the history, of any value, that this host may have made between *says* and
*ends*: the run made one row there, committed it, and the history was read surely after *ends*, which is asked.  A second row, whatever it says, leaves
it open: two runs may have made them, or this one had another statement write past S, by a call that is not read.  So no
call between S and the recorder's is asked about.  What else may have brought the value and left no row is
aside.Asides' to say, as before."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import ArmKey, DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED, ArmsInconsistent, ViewError
from bamboo.codemap.panda import view as PV
from bamboo.querier import ownwrite, stays
from bamboo.querier.assumed import RECORDING_ON
from bamboo.querier.heldlines import Held, HeldLines
from bamboo.querier.keptopen import Kept, KeptOpen, ending_at, parts_of, truth_of
from bamboo.querier.path import leads
from bamboo.querier.place import PremisePair, pairs_of, printed_text
from bamboo.querier.ran import THIS_ROW
from bamboo.querier.targetholds import (
    TargetHolds,
    Value,
    filled_by,
    row_said,
    shows_the_value,
    value_of,
)
from bamboo.querier.tieholds import hole_expr

if TYPE_CHECKING:
    from bamboo.querier.pinviews import PinViews
    from bamboo.querier.stayed import Recording

#: the settings a recorder may be switched off by, each with the premise that it is on
SETTINGS: Mapping[str, PremisePair] = {"record_statuschange": (RECORDING_ON, CENSUS_ASSUMED)}
#: why no run is shown to have made R
NO_LINES = "the call's def does not say by its own lines that it recorded"
NO_RUN, TWO_RUNS = "no run says that it recorded the value", "two runs say that they recorded the value"
NOT_READ_SINCE = "the history is not shown to be read after the run ended"
NOT_ONE_ROW = "the run's host may have made another row of the history in its time"
MIXED = "another run of the def may be open beside it, or a line may be one's"
UNDONE = "a call before the commit may have undone the write"
ANOTHER_ROW = "the statement is not shown to take the asked row"
#: how a def's line shows that a name held None
_NONE = str(None)

Missing = Callable[[frozenset[SiteKey], datetime.datetime], Sequence[str]]


@dataclass(frozen=True)
class Undoes:
    """A statement *at* between the write and the commit with a call that may end the transaction.  It runs only where
    each of *asks* holds: the value is printed as one of the texts.  *first*: the first print of the def that may end it,
    which every run of that def comes to; None where that is not shown.  *holds*: the value by which that names the row.
    *kept*: the print that a run in which it ran comes to only where it ended none (keptopen); None where there is none."""

    at: StmtKey
    asks: tuple[tuple[Value, frozenset[str]], ...]
    first: Optional[SiteKey] = None
    holds: Optional[TargetHolds] = None
    kept: Optional[Kept] = None


@dataclass(frozen=True)
class Own:
    """The prints by which the def of the call *one* says that it recorded (module docstring), the values its line shows,
    and what that rests on."""

    one: Recording
    begins: SiteKey
    says: SiteKey
    ends: SiteKey
    old: Value
    new: Value
    undoes: tuple[Undoes, ...]
    rests: tuple[PremisePair, ...]

    @property
    def prints(self) -> dict[SiteKey, tuple[TargetHolds, ...]]:
        """The prints whose lines the reading wants, each with the value by which they show the row."""
        holds = self.one.target.holds
        return {**{site: (holds,) for site in (self.begins, self.says, self.ends) if holds is not None},
                **{one.first: (one.holds,) for one in self.undoes if one.first is not None and one.holds is not None},
                **{one.kept.site: (holds,) for one in self.undoes if one.kept is not None and holds is not None}}


@dataclass(frozen=True)
class Wrote:
    """What a line of the def says of one run of its statement: how many rows it changed, from what value to what, each as
    printed and None where it is not read; when, where and on which *host*."""

    at: datetime.datetime
    place: stays.Place
    host: str
    rows: Optional[str] = None
    old: Optional[str] = None
    new: Optional[str] = None

    @property
    def recorded(self) -> bool:
        """Whether the run came to the recorder's call, if it went on: it changed the value to another."""
        return self.old not in (self.new, _NONE)


class OwnRecords:
    """See the module docstring; one per pin."""

    def __init__(self, pin: PinViews) -> None:
        self.pin = pin

    # --- what the code shows ---

    def of(self, one: Recording, recorder: DefKey, given: Optional[Value], writes: Sequence[Any],
           texts: Sequence[Any]) -> Optional[Own]:  # fmt: skip
        """How *one*'s def says that it recorded; None where it does not.  *given*: the recorder's parameter that fills
        the history's value column; *writes* and *texts*: those of *one*'s statement."""
        try:
            return self._of(one, recorder, given, writes, texts)
        except ViewError:  # arms no way takes together, or a value the views do not place
            return None

    def _of(self, one: Recording, recorder: DefKey, given: Optional[Value], writes: Sequence[Any],
            texts: Sequence[Any]) -> Optional[Own]:  # fmt: skip
        flow, path, call = self.pin.flow, self.pin.path, one.target.statement
        commits, rollbacks = self.pin.ends_of(one.target.def_)
        may_end = self.pin.may_end_of(one.target.def_)
        if len(one.statements) != 1 or one.target.holds is None or not one.target.holds.sure or not commits or may_end is None:
            return None
        (write,), new = one.statements, self._handed(one, recorder, given)
        arms = PV.arms_where_changed(flow, write, one_row=True)
        if new is None or arms is None:
            return None
        given_by, rests = self._writes(new, writes, texts), self._recorded(one, recorder)
        guard = self._guard(write, call, new, arms, commits)
        if given_by is None or rests is None or guard is None:
            return None
        at, old = guard
        prints = [(site, flow.statement_of(site.span)) for site in path.stand_in.prints_of(one.target.def_)]
        says = [(site, stmt) for site, stmt in prints
                if stmt != write and all(flow.must_pass([stmt], to=one, start=write, taken=arms) for one in (call, *commits))
                and TargetHolds(flow, at, old, only=True).same_at(stmt)
                and self._shows(site, write, old, new)]  # fmt: skip
        if not says:
            return None
        said, line = says[0]
        named = [(site, stmt) for site, stmt in prints if shows_the_value(self.pin.logs.records.get(site, ()), one.target.holds, None)]
        begins = [site for site, stmt in named if not self._leads(stmt, stmt) and flow.must_pass([stmt], to=write)]
        ends = [site for site, stmt in named if self._leads(write, stmt) and flow.must_pass(self._stood(one.target.def_, commits, stmt), to=stmt, start=write)
                and not self._leads(stmt, stmt)]  # fmt: skip
        # a turn that failed was rolled back, and the next might come to the commit without the write
        if not begins or not ends or said not in dict(named) or self._leads(write, write):
            return None

        def between(stmt: StmtKey) -> bool:
            return stmt != write and self._leads(write, stmt) and any(path.comes(stmt, one) for one in commits)

        if any(between(stmt) for stmt in rollbacks):
            return None
        undoes = tuple(self._undoes(one, stmt, old, new, line, named) for stmt in may_end if between(stmt))
        return Own(one, begins[0], said, ends[0], old, new, undoes, (*given_by, *rests))

    def _leads(self, start: StmtKey, to: StmtKey) -> bool:
        return leads(self.pin.flow, start, to, None)

    def _stood(self, def_: DefKey, commits: Sequence[StmtKey], to: StmtKey) -> list[StmtKey]:
        """Those of *commits* that a run which came past them to *to* surely made: the connection's own ``commit()``, which
        raises where it fails, or ``if not <commit>():`` with no way from its body to *to*."""
        flow = self.pin.flow
        own = {flow.statement_of(one.site.span) for one in self.pin.sites.calls_from(def_)
               if isinstance(call := flow.expr_of(one.site.span), E.Call) and isinstance(call.func, E.Attribute)
               and call.func.attr == "commit"}  # fmt: skip
        failed: dict[StmtKey, list[StmtKey]] = {}
        for one in flow.stmts_of(def_):
            for arm in flow.arms_of(one.key):
                if arm.kind == "if-body" and arm.test is not None and isinstance(test := flow.expr_of(arm.test), E.UnaryOp) \
                        and test.op == "Not" and isinstance(test.operand, E.Call):  # fmt: skip
                    failed.setdefault(arm.key.stmt, []).append(one.key)
        return [one for one in commits if one in own or one in failed and not any(
            self.pin.path.comes(each, to) for each in failed[one])]  # fmt: skip

    def _handed(self, one: Recording, recorder: DefKey, given: Optional[Value]) -> Optional[Value]:
        """The name the call hands over for the history's value column."""
        flow = self.pin.flow
        if given is None or given.attribute is not None or {held.stmt for held in given.bindings} != {
                flow.index.records[recorder].span}:  # fmt: skip
            return None
        found = [caller for caller in self.pin.sites.callers_of(recorder).calls if caller.site.site == one.site]
        if len(found) != 1:
            return None
        arg = flow.arguments_at(one.site, recorder, found[0].via, launched=found[0].launched).get(given.name)
        value = value_of(flow.expr_of(arg.expr)) if arg is not None and arg.expr is not None else None
        return value if value is not None and value.attribute is None else None

    def _writes(self, new: Value, writes: Sequence[Any], texts: Sequence[Any]
                ) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """What it rests on that every text of *write* gives the attribute the value of the call's *new*: the
        same name by the same bindings, and no statement runs twice."""
        by_key = {text.key: text for text in texts}
        if not writes or {one.statement for one in writes} != set(by_key) or any(one.value.bind is None for one in writes):
            return None
        got = filled_by(self.pin.flow, [((), self.pin.fills_of(by_key[one.statement], one.value.bind)) for one in writes])
        return got.rests if got is not None and got.only and got.value == new else None  # by the same bindings

    def _guard(self, write: StmtKey, call: StmtKey, new: Value, arms: Sequence[ArmKey], commits: Sequence[StmtKey]
               ) -> Optional[tuple[StmtKey, Value]]:  # fmt: skip
        """The one test past *write* that the *call* runs under, and the old value it compares with *new*; None where a
        part of it is not read, or a run it lets through may come to a commit with no call."""
        flow = self.pin.flow
        tests = [one for one in flow.guards_of(call) if not one.exit and one.runs_on and self._leads(write, one.at)]
        if len(tests) != 1:
            return None
        (test,) = tests
        old: Optional[Value] = None
        parts = parts_of(flow.expr_of(test.test))
        for part in parts:
            if isinstance(part, E.Compare) and part.ops == ("NotEq",):
                two = {value_of(part.left), value_of(part.comparators[0])}
                other = next(iter(two - {new}), None)
                if len(two) != 2 or new not in two or other is None or old not in (None, other):
                    return None
                old = other
            elif not self._is_set(part, write, test.at, arms) and not self._is_not_none(part):
                return None
        asked = [value_of(part.left) for part in parts if self._is_not_none(part)]
        taken = [*arms, ArmKey(test.at, "body")]
        if old is None or old.attribute is not None or any(one != old for one in asked) or not all(
                flow.must_pass([call], to=commit, start=write, taken=taken, flags=True) for commit in commits):  # fmt: skip
            return None
        return test.at, old

    @staticmethod
    def _is_not_none(part: Any) -> bool:
        return isinstance(part, E.Compare) and part.ops == ("IsNot",) and isinstance(
            part.comparators[0], E.Constant) and part.comparators[0].value is None  # fmt: skip

    def _is_set(self, part: Any, write: StmtKey, at: StmtKey, arms: Sequence[ArmKey]) -> bool:
        """Whether *part* is a flag that every way of a changed row from *write* to *at* sets to True, the last thing any
        does to it."""
        flow = self.pin.flow
        for one in part.bindings if isinstance(part, E.Name) else ():
            value = flow.value_of(one)
            held = flow.expr_of(value) if isinstance(value, Span) else None
            if isinstance(held, E.Constant) and held.value is True and flow.must_pass(
                    [one.stmt], to=at, start=write, taken=arms) and not any(
                    self._leads(one.stmt, other.stmt) and self._leads(other.stmt, at)
                    for other in part.bindings if other != one):  # fmt: skip
                return True
        return False

    def _shows(self, site: SiteKey, write: StmtKey, old: Value, new: Value) -> bool:
        """Whether every line of the print at *site* shows the row count of *write*, and both values."""
        records = self.pin.logs.records.get(site, ())
        for one in records:
            values = [part.value for part in one.template.parts if isinstance(part, E.Hole) and part.value is not None]
            if not {old, new} <= {value_of(value) for value in values} or not any(
                    self._is_count(write, value) for value in values):  # fmt: skip
                return False
        return bool(records)

    def _is_count(self, write: StmtKey, value: Any) -> bool:
        span = getattr(value, "span", None)
        return span is not None and PV.shows_count(self.pin.flow, write, span)

    def _undoes(self, one: Recording, stmt: StmtKey, old: Value, new: Value, line: StmtKey,
                named: Sequence[tuple[SiteKey, StmtKey]]) -> Undoes:  # fmt: skip
        """What must hold for *stmt* to run, as far as the def's line at *line* shows it, and the one of *named*, the
        def's prints that name the row, that says that it ended no transaction."""
        flow = self.pin.flow
        asks = []
        for guard in flow.guards_of(stmt):
            for part in parts_of(flow.expr_of(guard.test)):
                texts = self._texts(part) if guard.runs_on and not guard.exit else None
                value = value_of(part.left) if texts is not None else None
                if texts is not None and value is not None and value in (old, new) and TargetHolds(flow, guard.at, value, only=True).same_at(line):
                    asks.append((value, texts))
        return Undoes(stmt, tuple(asks), *self._first(one, stmt), KeptOpen(self.pin).of(one.target.def_, stmt, named))

    @staticmethod
    def _texts(part: Any) -> Optional[frozenset[str]]:
        """The texts of the constants that the test *part* asks its left side to be one of; None for another test."""
        if not isinstance(part, E.Compare) or len(part.ops) != 1:
            return None
        to = part.comparators[0]
        held = [to] if part.ops == ("Eq",) else to.elts if part.ops == ("In",) and isinstance(to, E.Container) else ()
        texts = frozenset(each.value for each in held if isinstance(each, E.Constant) and isinstance(each.value, str))
        return texts if held and all(isinstance(each, E.Constant) and isinstance(each.value, str) for each in held) else None

    def _first(self, one: Recording, stmt: StmtKey) -> tuple[Optional[SiteKey], Optional[TargetHolds]]:
        """The first print of the one def called at *stmt* that may end the transaction, where every run of that def comes
        to it before anything that may fail, and its line names the row by the value given with it."""
        flow, call = self.pin.flow, ending_at(self.pin, one.target.def_, stmt)
        if call is None or one.target.holds is None:
            return None, None
        to = call.to
        for name, arg in flow.arguments_at(call.site, to.def_, to.via).items():
            if arg.expr is None or value_of(flow.expr_of(arg.expr)) != one.target.holds.value or not one.target.holds.same_at(stmt):
                continue
            for site in self.pin.path.stand_in.prints_of(to.def_):
                holds = self._parameter(site, to.def_, name)
                if self.pin.path.comes_first(site) and shows_the_value(self.pin.logs.records.get(site, ()), holds, None):
                    return site, holds
        return None, None

    def _parameter(self, site: SiteKey, def_: DefKey, name: str) -> TargetHolds:
        """What *def_*'s parameter *name* was handed, as the print at *site* would show it."""
        flow = self.pin.flow
        own = frozenset(one.binding for one in flow.bindings_of(def_) if one.binding.name == name
                        and one.binding.stmt == flow.index.records[def_].span)  # fmt: skip
        return TargetHolds(flow, flow.statement_of(site.span), Value(name, None, own), only=True)

    # --- the recorder ---

    def _recorded(self, one: Recording, recorder: DefKey) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that the call ran the recorder's INSERT where it stands, or raised; None where that is not
        shown: a way out of the recorder that passes none is open to what the call hands over."""
        flow, inserts = self.pin.flow, [each.at for each in one.inserts if not each.aside]
        returns = [way.exit.stmt for way in flow.exits_of(recorder) if way.exit.kind == "return" and way.exit.stmt is not None]
        if any(self.pin.path.comes_raised(insert, to) for insert in inserts for to in returns):
            return None
        found = [caller for caller in self.pin.sites.callers_of(recorder).calls if caller.site.site == one.site]
        args = flow.arguments_at(one.site, recorder, found[0].via, launched=found[0].launched)
        tests = {arm.key.stmt: arm.test for stmt in flow.stmts_of(recorder) for arm in flow.arms_of(stmt.key)
                 if arm.kind in ("if-body", "if-else") and arm.test is not None}  # fmt: skip
        known = {stmt: truth_of(self.pin, recorder, test, args) for stmt, test in tests.items()}
        taken = [ArmKey(stmt, "body" if truth else "orelse") for stmt, truth in known.items() if truth is not None]
        rests: list[PremisePair] = []
        for way in flow.exits_of(recorder):
            if way.exit.kind == "raise":
                continue
            if way.exit.kind != "return" or way.exit.stmt is None:
                return None
            if any(arm.key.stmt == each.stmt and arm.key.part != each.part for arm in way.arms for each in taken):
                continue
            if self._must_pass(inserts, way.exit.stmt, taken):
                continue
            pairs = [pair for arm in way.arms if arm.kind == "if-body" and arm.test is not None
                     for name, pair in SETTINGS.items() if self._is_off(flow.expr_of(arm.test), name)]  # fmt: skip
            if not pairs:
                return None
            rests += pairs[:1]
        return tuple(dict.fromkeys(rests))

    def _must_pass(self, inserts: Sequence[StmtKey], to: StmtKey, taken: Sequence[ArmKey]) -> bool:
        """Whether every way to *to* along the arms *taken* passes one of *inserts*; so too where there is none."""
        try:
            return self.pin.flow.must_pass(inserts, to=to, taken=[one for one in taken if self._leads(one.stmt, to)])
        except ArmsInconsistent:
            return True

    @staticmethod
    def _is_off(test: Any, name: str) -> bool:
        """Whether *test* is false wherever the setting *name* is there and True: ``not hasattr(cfg, name) or cfg.name is
        not True``."""
        def off(part: Any) -> bool:
            if isinstance(part, E.UnaryOp) and part.op == "Not" and isinstance(part.operand, E.Call):
                func, args = part.operand.func, part.operand.args
                return isinstance(func, E.Name) and func.id == "hasattr" and len(args) == 2 and isinstance(
                    args[1], E.Constant) and args[1].value == name  # fmt: skip
            return isinstance(part, E.Compare) and part.ops == ("IsNot",) and isinstance(
                part.left, E.Attribute) and part.left.attr == name and isinstance(
                part.comparators[0], E.Constant) and part.comparators[0].value is True  # fmt: skip

        return all(map(off, test.values if isinstance(test, E.BoolOp) and test.op == "Or" else (test,)))

    # --- what the lines show ---

    def takes(self, own: Own, texts: Sequence[Any], identity: Collection[Any]) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that the statement takes the very row the def's lines name, by its *identity*; None where that
        is not shown."""
        (write,), holds = own.one.statements, own.one.target.holds
        assert holds is not None
        binds = []
        for text in texts:
            picked = ownwrite.takes_by(text, identity, self.pin.whole_where) if text.op == "update" else None
            if picked is None:
                return None
            binds.append((picked.rests, self.pin.fills_of(text, picked.bind)))
        got = filled_by(self.pin.flow, binds)
        return got.rests if got is not None and got.only and got.value == holds.value and holds.same_at(write) else None

    def made(self, own: Own, begins: stays.Beginning, held: HeldLines, skew: datetime.timedelta,
             key_premises: Sequence[PremisePair], texts: Sequence[Any], missing: Missing
             ) -> Union[tuple[stays.Made, tuple[PremisePair, ...], tuple[str, ...]], str]:  # fmt: skip
        """The run that made the row *begins* names, by *held*, with what that rests on and why a line may be missing; or
        why there is none (module docstring)."""
        row = self.takes(own, texts, held.identity)
        if row is None:
            return ANOTHER_ROW
        mine, loose, rests = self._lines(own, held, begins.row.host, key_premises)
        value = printed_text(begins.row.value)
        runs = [run for run in self._runs(own, mine) if self._new(own, run[1]) == value and stays.Pass(
            None, _time(run[1]), _time(run[2])).may_have_written(begins.row, skew)]  # fmt: skip
        if len(runs) != 1:
            return TWO_RUNS if runs else NO_RUN
        first, said, last = run = runs[0]
        if not self._told_apart(own, run, mine, loose, skew):
            return MIXED
        span = stays.Pass(own.one.target.def_, _time(said), _time(last), tuple(line.record.token for line in run),
                          _place(said), _place(last), tuple(map(_place, run)), (own.begins, own.says, own.ends), _time(first))  # fmt: skip
        if begins.read_at is None or _time(last) + skew > begins.read_at:
            return NOT_READ_SINCE
        if any(other != begins.row and other.host == begins.row.host and span.may_have_written(other, skew) for other in begins.rows):
            return NOT_ONE_ROW
        for each in own.undoes:
            if not self._not_run(own, each, run, held, begins.row.host, skew):
                kept = self._kept(own, each, run, held, key_premises)
                if kept is None:
                    return UNDONE
                rests += kept
        made = stays.Made(own.one.site, span, own.one.statements, (), ownwrite.COUNTED, row)
        return made, tuple(dict.fromkeys((*rests, *stays.IN_ORDER, *own.rests))), tuple(
            missing(frozenset(own.prints), _time(last) + skew))  # fmt: skip

    def writes(self, own: Own, held: HeldLines, key_premises: Sequence[PremisePair]
               ) -> tuple[list[Wrote], list[PremisePair]]:  # fmt: skip
        """Every run of the statement on the asked row that its def's line shows, on any host, with whose the lines are
        rests on.  A line that may be such a one and is not surely gives a :class:`Wrote` that shows nothing."""
        assert own.one.target.holds is not None
        (write,), found, rests = own.one.statements, [], list[PremisePair]()
        for line in held.at({own.says}):
            row, tied = row_said(line.record, line.placed, {own.says}, held.identity, held.laid, own.one.target.holds,
                                 narrowed=line.removed, key_premises=key_premises)  # fmt: skip
            at, place, host = _time(line), _place(line), line.record.machine
            if row != THIS_ROW or len(line.sites) != 1:
                found.append(Wrote(at, place, host))
                continue
            rests += pairs_of(tied)
            found.append(Wrote(at, place, host, self._shown(line, lambda value: self._is_count(write, value)),
                               self._shown(line, lambda value: value_of(value) == own.old), self._new(own, line)))  # fmt: skip
        return found, rests

    def _lines(self, own: Own, held: HeldLines, host: Optional[str], key_premises: Sequence[PremisePair]
               ) -> tuple[dict[str, list[tuple[SiteKey, Held]]], list[Held], list[PremisePair]]:  # fmt: skip
        """The def's lines on the asked row and the *host*, each with its one print, by their file and in its order; those
        that may be one's and are not surely; and what whose they are rests on."""
        assert own.one.target.holds is not None
        sites, rests = frozenset({own.begins, own.says, own.ends}), list[PremisePair]()
        mine: dict[str, list[tuple[SiteKey, Held]]] = {}
        loose = []
        for line in held.at(sites):
            if line.record.machine != host:
                continue
            row, tied = row_said(line.record, line.placed, sites, held.identity, held.laid, own.one.target.holds,
                                 narrowed=line.removed, key_premises=key_premises)  # fmt: skip
            if row != THIS_ROW or len(line.sites) != 1:
                loose.append(line)
                continue
            rests += pairs_of(tied)
            mine.setdefault(line.record.file, []).append((next(iter(line.sites)), line))
        for found in mine.values():
            found.sort(key=lambda one: one[1].record.offset)
        return mine, loose, rests

    def _runs(self, own: Own, mine: Mapping[str, Sequence[tuple[SiteKey, Held]]]) -> Iterator[tuple[Held, Held, Held]]:
        """Each three lines that stand in one file as one run that kept its write prints them: it began, changed one row
        from one value to another, and ended, with none of the three again between."""
        for found in mine.values():
            for n, (site, line) in enumerate(found):
                if site != own.says or not self._changed(own, line):
                    continue
                around = found[n - 1:n + 2] if n else []
                if [one[0] for one in around] == [own.begins, own.says, own.ends]:
                    yield around[0][1], line, around[2][1]

    def _shown(self, line: Held, is_it: Callable[[Any], bool]) -> Optional[str]:
        """The one text by which *line* shows the value that *is_it* takes; None for none, or two."""
        texts = {text for placed in line.placed for hole, text in placed.captures.items()
                 if hole in placed.sole and is_it(hole_expr(placed, hole))}  # fmt: skip
        return next(iter(texts)) if len(texts) == 1 else None

    def _new(self, own: Own, line: Held) -> Optional[str]:
        return self._shown(line, lambda value: value_of(value) == own.new)

    def _changed(self, own: Own, line: Held) -> bool:
        (write,) = own.one.statements
        old, new = self._shown(line, lambda value: value_of(value) == own.old), self._new(own, line)
        return self._shown(line, lambda value: self._is_count(write, value)) == "1" and None not in (
            old, new) and old not in (new, _NONE)  # fmt: skip

    @staticmethod
    def _told_apart(own: Own, run: tuple[Held, Held, Held], mine: Mapping[str, Sequence[tuple[SiteKey, Held]]],
                    loose: Sequence[Held], skew: datetime.timedelta) -> bool:  # fmt: skip
        """Whether no other run of the def on the row may be open beside *run*, on its host.  Each of its other lines is
        surely before the first of these or surely after the last, and before the first as many runs ended as began.  An
        end that none began, on either side, is of a run whose first line is not held: how old it is is not known."""
        first, _said, last = ((_time(line), _place(line)) for line in run)
        if not all(stays.surely_before(last, (_time(line), _place(line)), skew) for line in loose):
            return False
        open_ = {True: 0, False: 0}  # the runs begun and not seen to end, by whether the lines come before
        for found in sorted(mine.values(), key=lambda lines: _time(lines[0][1])):
            for site, line in found:
                at = _time(line), _place(line)
                if any(line is one for one in run):
                    continue
                before = stays.surely_before(at, first, skew)
                if not before and not stays.surely_before(last, at, skew):
                    return False
                open_[before] += (site == own.begins) - (site == own.ends)
                if open_[before] < 0:
                    return False
        return open_[True] == 0

    def _not_run(self, own: Own, each: Undoes, run: tuple[Held, Held, Held], held: HeldLines, host: Optional[str],
                 skew: datetime.timedelta) -> bool:  # fmt: skip
        """Whether *run* did not come to the statement *each*, or not into the def it calls."""
        shown = {own.old: self._shown(run[1], lambda got: value_of(got) == own.old), own.new: self._new(own, run[1])}
        if any(shown[value] not in texts for value, texts in each.asks):  # each is shown: the run was cut by them
            return True
        begun, ended = _time(run[0]), _time(run[2])
        return each.first is not None and not any(
            line.record.machine == host and begun - 2 * skew <= _time(line) <= ended + 2 * skew for line in held.at({each.first}))  # fmt: skip

    def _kept(self, own: Own, each: Undoes, run: tuple[Held, Held, Held], held: HeldLines,
              key_premises: Sequence[PremisePair]) -> Optional[tuple[PremisePair, ...]]:  # fmt: skip
        """What it rests on that the statement *each* ended no transaction in *run*, which came to it: one line of the print
        that says so, on the row, stands in the run's file between the line of its write and its last; None for no such
        line, or two."""
        if each.kept is None:
            return None
        assert own.one.target.holds is not None
        found, (_first, said, last) = [], run
        for line in held.at({each.kept.site}):
            if line.record.machine != said.record.machine or line.record.file != said.record.file or not (
                    said.record.offset < line.record.offset < last.record.offset):  # fmt: skip
                continue
            row, tied = row_said(line.record, line.placed, {each.kept.site}, held.identity, held.laid, own.one.target.holds,
                                 narrowed=line.removed, key_premises=key_premises)  # fmt: skip
            if row == THIS_ROW and len(line.sites) == 1:
                found.append((*each.kept.rests, *pairs_of(tied)))
        return found[0] if len(found) == 1 else None


def _time(line: Held) -> datetime.datetime:
    assert line.record.time is not None  # HeldLines holds no other
    return line.record.time


def _place(line: Held) -> stays.Place:
    return line.record.file, line.record.offset
