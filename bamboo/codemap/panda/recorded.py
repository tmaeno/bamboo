"""Where a status is written and its history may not say so (HistoryOf.recorded; R1904, R1906; design_v38 section 5).

A recorder's row and the status it records are to stand or fall together: the def writes the status, calls the recorder,
and commits both.  :func:`read` follows each write of a followed attribute through its def and names

- each end of the transaction a way meets between the write and the recorder's call (:class:`Between`):
  ``insertNewJob`` inserts the job, calls ``setScoreSiteToEs``, below which ``load_resource_types`` commits -- or, where
  its SELECT fails, rolls back and tells nobody -- and then records the status;
- each write with a way on which it is committed, or left to the caller, and no recorder's call is met
  (:class:`Unrecorded`).  Why a def does so is not read, and no reason is given: ``updateJob`` compares the status with
  the row's first.  Behind a commit below a call an exception is enough: ``killJob``'s own rollback then undoes nothing;
- each write whose ways are not read (:class:`NotRead`);
- each recorder's call a write comes to first that is not shown to be handed the write's own row
  (:class:`RowNotShown`; :mod:`panda.rowids`);

beside every write it took (``writes``), so that one in none of the four was read and has nothing to say.  A run whose
text is not read makes no Write; the build stops at one unless its every text starts with SELECT or it runs statements
stored elsewhere, whose Writes stand where they are stored (:func:`sqlqueue.refuse_unread_runs`).

**The ways.**  From the write once it has run (one that raised wrote nothing), any statement able to raise, in one turn
of the loops around it: a recorder's call that only the next turn reaches records another row, and is not this write's.
Nor is a call in a loop that does not hold the write, a later one or one inside its turn: it runs for that loop's rows.
A write that changed no row is none: a test of its row count (:func:`rowcounts.tests_from`) does not go the way of no
row, nor, where its statement changes one row at most (:meth:`moves._Reader.one_row`), the way of any other number but
one; and a test of a name that holds one constant on every way there from the write goes that way.  The parameter the
def's own commits are conditional on (``useCommit``), found by the tests around them, a flag never bound again in the
def, has one value in every test: the ways are read once for each, by the moves' own reading (:func:`moves._owner`,
:func:`moves._decided`).  A call handed it may commit under either (FunctionTransactions.through).
Any other test goes both ways.  An exception out of the def hands the transaction to the caller, who is told: where no
commit went before, such a way is not named.

What a kind of end breaks depends on how the recorder came by the value (HistoryOf.derivations): one that copies the row
records what the row holds, after a rollback too; one handed the value does not.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.keys import DefKey, KeyFormError, ModuleTable, SiteKey, Span
from bamboo.codemap.core.keys import from_json as key_from_json
from bamboo.codemap.core.keys import to_json as key_json
from bamboo.codemap.core.models import ROWS_NONE, ROWS_NOT_ONE, ThroughEnd
from bamboo.codemap.core.reaching import catches_all, may_raise, reaching, reaching_end
from bamboo.codemap.panda import flow, moves, rowcounts, rowids, rowsshown, transactions

COMMIT, ROLLBACK = "commit", "rollback"
KINDS = (COMMIT, ROLLBACK)
#: Why the ways of a write are not read: another def runs the statement (``insertNewJob`` hands its INSERT on to
#: ``bulk_insert_new_jobs``); the def has an end that comes as a ``with`` is left, at no statement; the statement is not
#: found in a def; or it is not read whether it sets the status: it writes a table of the class and the columns it sets
#: are not read, or its table is not; or it sets a column of the status's name on a table the stamped DDL does not
#: create, whose rows may be the class's.
ELSEWHERE, WHERE_LEFT, NO_STATEMENT = "runs in another def", "an end as a with is left", "no statement of a def"
NO_COLUMNS, NO_TABLE = "its columns are not read", "its table is not read"
UNDECLARED = "its table is not one the DDL creates"
WHYS = (ELSEWHERE, WHERE_LEFT, NO_STATEMENT, NO_COLUMNS, NO_TABLE, UNDECLARED)
#: Why a call is no record of the write at all, beside what :mod:`panda.rowids` says of one that is.
LATER_LOOP = "the call of another loop"
ROW_WHYS = (*rowids.WHYS, LATER_LOOP)

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Taken = list[tuple[ast.AST, str, int]]


@dataclass(frozen=True)
class Between:
    """An end of the transaction on a way from *write* to the recorder's call *record*, both of *def_*: its line,
    whether it is the def's *own* commit or rollback, else a call's (FunctionTransactions.through), and the *kinds* open
    to it.  No other status write stands between *write* and the end; one may between the end and *record*."""

    write: SiteKey
    def_: DefKey
    end: int
    own: bool
    kinds: tuple[str, ...]
    record: SiteKey


@dataclass(frozen=True)
class Unrecorded:
    """A *write* with ways on which no recorder's call is met, from *write* to where they leave *def_*, by a ``return``,
    its end or an exception.  *commits*: the lines of the first commit of *def_* 's own on each, and of the calls
    before it that may commit, whatever is rolled back behind; *out*: the lines at which one leaves with no end of
    *def_* 's own met (a ``return``'s, the def's last where it runs off its end).  No other status write stands between
    *write* and the commit or the way out."""

    write: SiteKey
    def_: DefKey
    commits: tuple[int, ...]
    out: tuple[int, ...]


@dataclass(frozen=True)
class NotRead:
    """A status *write* whose ways are not read, and *why* (:data:`WHYS`); *def_*: None for one in no def."""

    write: SiteKey
    def_: Optional[DefKey]
    why: str

    def __post_init__(self) -> None:
        if self.why not in WHYS:
            raise KeyFormError(f"why a write's ways are not read is one of {WHYS}: {self.why!r}")


@dataclass(frozen=True)
class RowNotShown:
    """A recorder's call *record* that a way from *write* comes to before any other, and *why* it is not shown to be
    handed the id of the row *write* changes (:data:`rowids.WHYS`, :data:`LATER_LOOP`)."""

    write: SiteKey
    record: SiteKey
    why: str

    def __post_init__(self) -> None:
        if self.why not in ROW_WHYS:
            raise KeyFormError(f"why a row is not shown is one of {ROW_WHYS}: {self.why!r}")


@dataclass(frozen=True)
class Recorded:
    """What was read of the *writes* of one followed attribute, each statement that sets it once.  An empty part says
    that there is none."""

    writes: tuple[SiteKey, ...]
    between: tuple[Between, ...]
    unrecorded: tuple[Unrecorded, ...]
    not_read: tuple[NotRead, ...]
    row_not_shown: tuple[RowNotShown, ...]


@dataclass(frozen=True)
class Write:
    """A statement that sets the status: its *site*, its def, that def's node, and where it *runs* if elsewhere.
    *open*: why it may not be one (:data:`NO_COLUMNS`, :data:`NO_TABLE`, :data:`UNDECLARED`), "" for one that is.
    *one_row*: it changes one at most."""

    site: SiteKey
    def_: Optional[DefKey]
    func: Optional[_Function]
    runs: Optional[Span] = None
    open: str = ""
    one_row: bool = False


#: The calls below which a def's transaction may end, each with its expression.
Below = Callable[[DefKey], Sequence[tuple[ast.expr, ThroughEnd]]]
#: Why the recorder's call (the third) is not shown to be handed the row that the run (the second) writes, both of the
#: def; "" where it is.
Rows = Callable[[_Function, ast.Call, ast.Call], str]


def read(writes: Iterable[Write], records: Mapping[DefKey, Sequence[tuple[SiteKey, ast.Call]]],
         below: Below, rows: Rows) -> Recorded:  # fmt: skip
    """The reading of *writes*; *records*: every call of the attribute's recorders, by the def making it."""
    not_shown: list[RowNotShown] = []
    between: list[Between] = []
    unrecorded: list[Unrecorded] = []
    not_read: list[NotRead] = []
    by_def: dict[DefKey, list[tuple[Write, ast.stmt]]] = {}
    every: dict[SiteKey, Write] = {}
    for one in writes:  # a statement on a table named at run time holds a Write for each
        before = every.get(one.site)
        every[one.site] = one if before is None else replace(
            one, open=one.open and before.open, one_row=one.one_row and before.one_row)  # fmt: skip
    for one in every.values():
        statement = _statement(one)
        if one.open:
            not_read.append(NotRead(one.site, one.def_, one.open))
        elif one.def_ is None or one.func is None or statement is None:
            not_read.append(NotRead(one.site, one.def_, NO_STATEMENT))
        elif one.runs is not None and not _holds(one, one.runs):
            not_read.append(NotRead(one.site, one.def_, ELSEWHERE))
        elif any(end.leaves for _call, end in below(one.def_)):
            not_read.append(NotRead(one.site, one.def_, WHERE_LEFT))
        else:
            by_def.setdefault(one.def_, []).append((one, statement))
    for def_, held in by_def.items():
        func = held[0][0].func
        assert func is not None
        ways = _Ways(func, [two for _one, two in held], records.get(def_, ()), below(def_))
        for one, statement in held:
            for record, call, own in ways.first_met(statement, one.one_row):
                run = _call_at(func, one.site.span)
                why = LATER_LOOP if not own else rows(func, run, call) if run is not None else rowids.VALUE_NOT_READ
                if why:
                    not_shown.append(RowNotShown(one.site, record, why))
            found, commits, out = ways.of(statement, one.one_row)
            between += [Between(one.site, def_, line, own, kinds, record) for line, own, kinds, record in found]
            if commits or out:
                unrecorded.append(Unrecorded(one.site, def_, commits, out))
    return Recorded(tuple(sorted(every, key=_place)),
                    tuple(sorted(between, key=lambda one: (_place(one.write), one.end, _place(one.record)))),
                    tuple(sorted(unrecorded, key=lambda one: _place(one.write))),
                    tuple(sorted(not_read, key=lambda one: _place(one.write))),
                    tuple(sorted(not_shown, key=lambda one: (_place(one.write), _place(one.record)))))  # fmt: skip


def _place(site: SiteKey) -> tuple[str, int, int]:
    return site.span.module.path, site.span.line, site.span.col


def _statement(write: Write) -> Optional[ast.stmt]:
    """The innermost statement of the write's def that holds its site."""
    span, found = write.site.span, None
    for one in C.own_nodes(write.func) if write.func is not None else ():
        if isinstance(one, ast.stmt) and (one.lineno, one.col_offset) <= (span.line, span.col) and (
                (span.end_line, span.end_col) <= (one.end_lineno or 0, one.end_col_offset or 0)):  # fmt: skip
            if found is None or (one.lineno, one.col_offset) >= (found.lineno, found.col_offset):
                found = one
    return found


def _call_at(func: _Function, span: Span) -> Optional[ast.Call]:
    at = span.line, span.col, span.end_line, span.end_col
    return next((one for one in C.own_nodes(func) if isinstance(one, ast.Call)
                 and (one.lineno, one.col_offset, one.end_lineno, one.end_col_offset) == at), None)  # fmt: skip


def _holds(write: Write, span: Span) -> bool:
    func = write.func
    assert func is not None
    return span.module == write.site.span.module and func.lineno <= span.line <= (func.end_lineno or 0)


class _Ways:
    """The ways of one def from its status writes."""

    def __init__(self, func: _Function, writes: list[ast.stmt], records: Sequence[tuple[SiteKey, ast.Call]],
                 below: Sequence[tuple[ast.expr, ThroughEnd]]) -> None:  # fmt: skip
        self.func, self.writes = func, writes
        self.records = [(site, one, call) for site, call in records
                        if (one := transactions._statement_of(call)) is not None]  # fmt: skip
        begins, commits, rollbacks = transactions._ends_of(func)
        self.own = [*commits, *rollbacks]
        flag = moves._owner(func, begins, commits)[1]
        self.values = moves._decided(func, flag if flag is not None and _is_a_flag(func, flag) else None)
        self.ends: list[tuple[ast.stmt, bool, tuple[str, ...]]] = [
            *((one, True, (COMMIT,)) for one in commits), *((one, True, (ROLLBACK,)) for one in rollbacks),
            *((one, False, tuple(two.kind for two in end.ends)) for call, end in below
              if (one := transactions._statement_of(call)) is not None)]  # fmt: skip
        self.returns = [one for one in C.own_nodes(func) if isinstance(one, ast.Return)]

    def _own(self, write: ast.stmt) -> list[tuple[SiteKey, ast.stmt]]:
        """The recorder's calls that may be *write*'s: those in no loop that does not hold it."""
        around = flow.loops_around(write)
        return [(site, one) for site, one, _call in self.records
                if all(any(loop is two for two in around) for loop in flow.loops_around(one))]  # fmt: skip

    def first_met(self, write: ast.stmt, one_row: bool) -> list[tuple[SiteKey, ast.Call, bool]]:
        """The recorder's calls a way from *write* comes to before any other of its own, each with whether it may be
        its own (:meth:`_own`)."""
        once, own = flow.loops_around(write), [one for _site, one in self._own(write)]
        found: list[tuple[SiteKey, ast.Call, bool]] = []
        for site, one, call in self.records:
            stops = [two for two in own if two is not one]
            if any(reaching(one, [write], stops, taken=_taken(self.func, write, once, value, one_row), once=once)
                   for value in self.values):  # fmt: skip
                found.append((site, call, any(one is two for two in own)))
        return found

    def of(self, write: ast.stmt, one_row: bool) -> tuple[list[tuple[int, bool, tuple[str, ...], SiteKey]],
                                                          tuple[int, ...], tuple[int, ...]]:  # fmt: skip
        """What :class:`Between` says for *write*, the commits and the ways out :class:`Unrecorded` does."""
        once = flow.loops_around(write)
        others = [one for one in self.writes if one is not write]
        records = self._own(write)
        called = [one for _site, one in records]
        between: dict[tuple[int, bool, SiteKey], tuple[str, ...]] = {}
        commits: set[int] = set()
        out: set[int] = set()
        for value in self.values:
            taken = _taken(self.func, write, once, value, one_row)
            self._ends(write, others, records, taken, once, between, commits)
            stops = [*called, *self.own, *others]
            out |= {one.lineno for one in self.returns if reaching(one, [write], stops, taken=taken, once=once)}
            if reaching_end(self.func, [write], stops, taken=taken, once=once):
                out.add(self.func.end_lineno or self.func.lineno)
        return [(line, own, kinds, site) for (line, own, site), kinds in between.items()], \
            tuple(sorted(commits)), tuple(sorted(out))  # fmt: skip

    def _ends(self, write: ast.stmt, others: list[ast.stmt], records: list[tuple[SiteKey, ast.stmt]], taken: _Taken,
              once: Sequence[ast.AST], between: dict[tuple[int, bool, SiteKey], tuple[str, ...]],
              commits: set[int]) -> None:  # fmt: skip
        """The ends a way from *write* meets before any recorder's call of its own, into *between* and *commits*."""
        called = [one for _site, one in records]
        for end, own, kinds in self.ends:
            stops = [one for one in (*called, *self.own, *others) if one is not end]
            if end is not write and not reaching(end, [write], stops, taken=taken, once=once):
                continue
            # past the end another status write or end may stand before the call: this one was ended before either
            for site, call in records:
                further = [one for one in called if one is not call]
                if call is end or reaching(call, [end], further, entered=[end], taken=taken, once=once):
                    held = between.get((end.lineno, own, site), ())
                    between[end.lineno, own, site] = tuple(one for one in KINDS if one in (*held, *kinds))
            if COMMIT in kinds and self._leaves(end, called, taken, once):
                commits.add(end.lineno)

    def _leaves(self, end: ast.stmt, called: list[ast.stmt], taken: _Taken, once: Sequence[ast.AST]) -> bool:
        """Whether a way leaves the def after *end* with no recorder's call: by a return, its end or an exception."""
        return bool(reaching_end(self.func, [end], called, entered=[end], taken=taken, once=once)) or any(
            (isinstance(one, ast.Return) or (may_raise(one) and _escapes(one)))
            and (one is end or reaching(one, [end], called, entered=[end], taken=taken, once=once))
            for one in C.own_nodes(self.func) if isinstance(one, ast.stmt) and one not in called)  # fmt: skip


def _is_a_flag(func: _Function, name: str) -> bool:
    """Whether the parameter *name* is True or False by its default or its annotation: what the def is handed, a list
    say, may test otherwise once it is changed."""
    args = func.args
    plain = [*args.posonlyargs, *args.args]
    given = [*zip(plain[len(plain) - len(args.defaults) :], args.defaults, strict=True),
             *zip(args.kwonlyargs, args.kw_defaults, strict=True)]  # fmt: skip
    return any(one.arg == name and isinstance(default, ast.Constant) and isinstance(default.value, bool)
               for one, default in given) or any(
        one.arg == name and one.annotation is not None and ast.unparse(one.annotation) == "bool"
        for one in (*plain, *args.kwonlyargs))  # fmt: skip


def _escapes(node: ast.AST) -> bool:
    """Whether what *node* raises may leave its def: no ``try`` whose body holds it catches everything."""
    child, current = node, getattr(node, "parent", None)
    while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        if isinstance(current, ast.Try) and any(child is one for one in current.body) and any(
                catches_all(handler) for handler in current.handlers):  # fmt: skip
            return False
        child, current = current, getattr(current, "parent", None)
    return True


def _taken(func: _Function, write: ast.stmt, once: Sequence[ast.AST], given: _Taken, one_row: bool) -> _Taken:
    """The sides of the ``if``s that a way from *write*, which changed a row, takes: by its row count
    (:func:`rowcounts.tests_from`), and by a name that holds one constant there on every way (:func:`_constant`);
    *given*: the sides taken beside."""
    taken: _Taken = list(given)
    for call in [one for one in ast.walk(write) if isinstance(one, ast.Call)]:
        if isinstance(call.func, ast.Attribute) and call.func.attr == "execute":
            for test, body, other in rowcounts.tests_from(func, call):
                if not rowsshown.counts_the_run(func, write, test):
                    continue  # another statement may have run before the count is read
                for side, said in (("orelse", body), ("body", other)):
                    if said == ROWS_NONE or (said == ROWS_NOT_ONE and one_row):
                        taken.append((test, side, 0))
    tests = [one for one in C.own_nodes(func) if isinstance(one, ast.If)]
    while True:
        done = {id(test) for test, _side, _at in taken}
        more: _Taken = []
        for test in tests:
            if id(test) in done:
                continue
            values: dict[str, object] = {}
            for name in {one.id for one in ast.walk(test.test) if isinstance(one, ast.Name)}:
                held = _constant(func, name, write, test, taken, once)
                if held is not None:
                    values[name] = held.value
            told = pathcond.decided(test.test, values) if values else None
            if isinstance(told, bool):
                more.append((test, "body" if told else "orelse", 0))
        if not more:
            return taken
        taken = [*taken, *more]


def _constant(func: _Function, name: str, write: ast.stmt, test: ast.If, taken: _Taken,
              once: Sequence[ast.AST]) -> Optional[ast.Constant]:  # fmt: skip
    """The one constant *name* holds at *test* on every way there from *write*; None where it may hold another thing."""
    bound = pathcond.bindings(func, name)
    if not bound or any(one.nested for one in bound):
        return None
    sites = [one.site for one in bound]
    by_site = {id(one.site): one for one in bound}
    after = [one for one in sites if one is not write and reaching(one, [write], taken=taken, once=once)]
    held = [one for one in after
            if reaching(test, [one], [two for two in sites if two is not one], taken=taken, once=once)]  # fmt: skip
    if reaching(test, [write], sites, taken=taken, once=once):  # bound on no way there: what it held at the write
        held += reaching(write, sites)
        if reaching(write, [func.args], sites):
            return None  # bound on no way to the write either: a parameter's
    found = [by_site[id(one)] for one in held]
    values = [one.value for one in found if isinstance(one.value, ast.Constant) and not one.unpacked
              and one.kind in (pathcond.BIND_ASSIGN, pathcond.BIND_ANNOTATED)]  # fmt: skip
    if not values or len(values) != len(found) or len({(type(one.value), one.value) for one in values}) != 1:
        return None
    return values[0]


# --- the record ---


def recorded_json(one: Recorded, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    return {
        "writes": [key_json(site, table) for site in one.writes],
        "between": [{"write": key_json(two.write, table), "def": key_json(two.def_, table), "end": two.end,
                     "own": two.own, "kinds": list(two.kinds), "record": key_json(two.record, table)}
                    for two in one.between],
        "unrecorded": [{"write": key_json(two.write, table), "def": key_json(two.def_, table),
                        "commits": list(two.commits), "out": list(two.out)} for two in one.unrecorded],
        "not_read": [{"write": key_json(two.write, table), "why": two.why,
                      "def": key_json(two.def_, table) if two.def_ is not None else None} for two in one.not_read],
        "row_not_shown": [{"write": key_json(two.write, table), "record": key_json(two.record, table), "why": two.why}
                          for two in one.row_not_shown],
    }  # fmt: skip


def recorded_from_json(value: Mapping[str, Any], table: Optional[ModuleTable] = None) -> Recorded:
    if set(value) != {"writes", "between", "unrecorded", "not_read", "row_not_shown"}:
        raise KeyFormError(f"a Recorded's fields: {sorted(value)}")

    def site(held: Any) -> SiteKey:
        found = key_from_json(held, "SiteKey", table)
        assert isinstance(found, SiteKey)
        return found

    def def_(held: Any) -> DefKey:
        found = key_from_json(held, "DefKey", table)
        assert isinstance(found, DefKey)
        return found

    return Recorded(
        tuple(site(one) for one in value["writes"]),
        tuple(Between(site(one["write"]), def_(one["def"]), one["end"], one["own"], tuple(one["kinds"]),
                      site(one["record"])) for one in value["between"]),
        tuple(Unrecorded(site(one["write"]), def_(one["def"]), tuple(one["commits"]), tuple(one["out"]))
              for one in value["unrecorded"]),
        tuple(NotRead(site(one["write"]), def_(one["def"]) if one["def"] is not None else None, one["why"])
              for one in value["not_read"]),
        tuple(RowNotShown(site(one["write"]), site(one["record"]), one["why"]) for one in value["row_not_shown"]),
    )  # fmt: skip
