"""What every way to a place says of the rows a run changed (the querier's 3.15.129; design rows_shown d1).

``keepJob`` runs its ``UPDATE``, reads the count, and records the status change only under a flag::

    updatedFlag = False
    ...
    self.cur.execute(sql1 + comment, varMap)
    n = self.cur.rowcount
    if n == 0:
        tmp_log.debug("Not found")
    else:
        ...
        updatedFlag = True
    if updatedFlag:
        self.record_job_status_change(...)

Wherever the recorder runs, the ``UPDATE`` ran before it in the same try and changed a row: :func:`rows_shown`.

A way to the place is **open** where nothing on it says so.  The ways start at the turn's start and after each run, and
each ends at the next run, where that one's start.  They are cut at the side of an ``if`` that says "some rows" of the
count of the run they start from (:func:`rowcounts.tests_from`), and at the side of one that needs a flag which is
itself shown.  The answer is given where no way is left.

**The count is the run's own** where nothing that may run a statement stands between the run and the read of
``rowcount``: a cursor's count is its last run's, whoever runs it.  :func:`rowcounts.tests_from` leaves out a test with
another run of the def between; a call of something else there, which may run one, leaves the test out here: any call
but one of a builtin that formats or converts (:data:`_NO_RUN`).  A method by its name alone is no logger's print.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Optional, Union

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import flagways, pathcond
from bamboo.codemap.core.flowview import FlowView, StmtKey, ViewError
from bamboo.codemap.core.keys import ArmKey, Span
from bamboo.codemap.core.models import ROWS_NONE, ROWS_NOT_ONE, ROWS_ONE, ROWS_SOME
from bamboo.codemap.core.reaching import (
    is_the_builtin,
    reaching,
    reaching_from,
    runs_exactly_once,
)
from bamboo.codemap.panda import flow as panda_flow
from bamboo.codemap.panda import rowcounts

_Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]
_SOME = frozenset({ROWS_SOME, ROWS_ONE})
BODY, ORELSE = "body", "orelse"
#: Arms as core.reaching takes them: the statement, the part and its number.
Taken = list[tuple[ast.AST, str, int]]
#: The builtins a call of which between a run and the read of its count runs no statement: they format and convert.
#: What they call themselves with no call written, an object's ``__str__`` or a property, is not read.
_NO_RUN = frozenset({"str", "int", "len", "repr", "format", "print"})
#: What gives another's code its turn with no call written: an iterator, a context manager, whoever waits for this def.
_HANDS_ON = (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.comprehension, ast.Starred, ast.Yield, ast.YieldFrom,
             ast.Await)  # fmt: skip


@dataclass(frozen=True)
class RowsShown:
    """One of the runs ran before the place in the same turn and changed at least one row.  *tests*: the lines of the
    ``if``s that say it, each with the side (``body``, ``orelse``); *flags*: the flags they need, each with the lines
    of the bindings that make it true."""

    tests: tuple[tuple[int, str], ...]
    flags: tuple[tuple[str, tuple[int, ...]], ...] = ()


def rows_shown(flow: FlowView, runs: Sequence[StmtKey], place: StmtKey) -> Optional[RowsShown]:
    """What every way to *place* says of *runs*, statements of its def that run SQL: that one of them ran before it, in
    the same turn of the innermost loop that holds them all, and changed at least one row.  None where that is not
    shown, never "no row"; for an ``executemany``, whose count is of many runs; and for a statement put aside to run
    later, which has no count here.  :class:`ViewError` for a run of another def."""
    at = flow._stmt(place)
    func = flow._enclosing_scope(at)
    ran = [flow._stmt(one) for one in runs]
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or not ran:
        raise ViewError("a place of a def, and at least one run")
    if any(flow._enclosing_scope(one) is not func for one in ran):
        raise ViewError("a run of another def than the place's")
    if any(_run_of(one) is None for one in ran):
        return None
    return _Reading(func, ran, at).answer()


def counts_the_run(func: _Function, run: ast.stmt, test: ast.If) -> bool:
    """Whether the count *test* reads (:func:`rowcounts.tests_from`) is *run*'s and nobody else's (see the module)."""
    return _Reading(func, [run], test)._is_own(run, test.test)


def shows_count(flow: FlowView, run: StmtKey, value: Span) -> bool:
    """Whether the expression at *value*, a print's hole of *run*'s def (``Hole.value`` of its template), is the row
    count of *run*, a statement that runs SQL, and of no other: ``updated {nRows} rows`` below ``nRows =
    self.cur.rowcount``.  The count itself (:func:`_counts`), or a name that every way to the hole binds to it, one the
    def binds by plain statements alone (:func:`flagways.plain_bindings`).  What another thread runs on the same cursor
    is not read.  :class:`ViewError` where the two are not of one def."""
    write, node = flow._stmt(run), flow._expr(value)
    func = flow._enclosing_scope(write)
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or flow._enclosing_scope(node) is not func:
        raise ViewError("a run and a value of one def")
    counts: list[Optional[ast.expr]] = [node]
    if isinstance(node, ast.Name):
        plain, other = flagways.plain_bindings(func)
        if node.id in other:
            return False
        held = reaching(node, [func.args, *plain.get(node.id, ())])  # past every binding: a parameter's own value
        counts = [one.value if isinstance(one, (ast.Assign, ast.AnnAssign)) else None for one in held]
    return bool(counts) and all(one is not None and _counts(func, write, one) for one in counts)


def _counts(func: _Function, write: ast.stmt, count: ast.expr) -> bool:
    """Whether *count* is the ``rowcount`` of the cursor that *write* runs on, as *write* left it: every way to it
    passes *write* (a loop's first turn is a way too), and nothing between makes a call that may run a statement (see
    the module), hands on to other code (:data:`_HANDS_ON`), binds the cursor's name or stores an attribute of the name
    it goes by.  An attribute's own code, a property's or an operator's, is not read."""
    run = _run_of(write)
    if run is None or not isinstance(run.func, ast.Attribute) or not isinstance(count, ast.Attribute):
        return False
    if count.attr != "rowcount" or ast.dump(count.value) != ast.dump(run.func.value):
        return False
    cursor = [one for one in ast.walk(count.value) if isinstance(one, ast.expr)]
    root = cursor[-1]
    if not isinstance(root, ast.Name) or not all(isinstance(one, ast.Attribute) for one in cursor[:-1]):
        return False  # an element, or what a call gives: another each time, for all that is read here
    plain, other = flagways.plain_bindings(func)
    if root.id in other or not (root.id in plain or root.id in C.parameter_names(func)):
        return False
    names = {one.attr for one in cursor if isinstance(one, ast.Attribute)}
    moved = [*plain.get(root.id, ()), *(pathcond.site_of(one) for one in C.own_nodes(func) if isinstance(
        one, ast.Attribute) and not isinstance(one.ctx, ast.Load) and one.attr in names)]  # fmt: skip
    read = pathcond.site_of(count)
    if any(one is write for one in moved) or any(one is not write for one in reaching_from(write, read, moved)):
        return False
    inside = {id(one) for one in pathcond.ancestors(count)}  # the print itself runs after its hole
    return not (reaching(read, [func.args], [write])
                or _Reading(func, [write], write)._stands_between(write, read, _may_run)
                or any(not _runs_nothing(one) for one in _calls_of(read) if id(one) not in inside))  # fmt: skip


def _may_run(statement: ast.AST) -> bool:
    """Whether *statement* makes a call that may run SQL, or hands on to code that may."""
    return isinstance(statement, _HANDS_ON) or any(
        isinstance(one, _HANDS_ON) or isinstance(one, ast.Call) and not _runs_nothing(one) for one in _own(statement))


def arms_where_changed(flow: FlowView, run: StmtKey, one_row: bool = False) -> Optional[tuple[ArmKey, ...]]:
    """The arms of its def's ``if``s that a run of *run*, a statement that runs SQL, takes when it changed at least one
    row, wherever it comes to them after *run* in the same turn (:func:`arms_taken`): for
    :meth:`FlowView.must_pass` along them.  *one_row*: the caller knows that the statement changes one row at most.  An
    ``if`` that says nothing of it has no arm here.  None for an ``executemany``, whose count is of many runs, and for a
    statement put aside to run later, which has no count here; :class:`ViewError` where *run* is in no def."""
    write = flow._stmt(run)
    func = flow._enclosing_scope(write)
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ViewError("a run of a def")
    if _run_of(write) is None:
        return None
    taken = arms_taken(func, write, panda_flow.loops_around(write), [], one_row)
    return tuple(sorted((ArmKey(flow._span(test), side, at) for test, side, at in taken), key=str))


def _run_of(run: ast.stmt) -> Optional[ast.Call]:
    """The ``execute`` that is the whole of what the statement *run* does, after which nothing of it runs; None for any
    other: an ``executemany``, one in a comprehension, under an ``and``, or handed to a call."""
    value = getattr(run, "value", None)
    return value if isinstance(value, ast.Call) and getattr(value.func, "attr", None) == "execute" else None


def arms_taken(func: _Function, write: ast.stmt, once: Sequence[ast.AST], given: Taken, one_row: bool,
               known: Sequence[tuple[ast.If, bool]] = ()) -> Taken:  # fmt: skip
    """The sides of the ``if``s that a way from *write*, which changed a row, takes: by its row count
    (:func:`rowcounts.tests_from`), by a name that holds one constant there on every way (:func:`_constant`), and by
    *known*, the ``if``s passed before it with what their tests gave (:func:`_as_before`); *given*: the sides taken
    beside.  HistoryOf.recorded reads its ways along them (panda.recorded)."""
    taken: Taken = list(given)
    for call in [one for one in ast.walk(write) if isinstance(one, ast.Call)]:
        if isinstance(call.func, ast.Attribute) and call.func.attr == "execute":
            for test, body, other in rowcounts.tests_from(func, call):
                if not counts_the_run(func, write, test):
                    continue  # another statement may have run before the count is read
                for side, said in ((ORELSE, body), (BODY, other)):
                    if said == ROWS_NONE or (said == ROWS_NOT_ONE and one_row):
                        taken.append((test, side, 0))
    tests = [one for one in C.own_nodes(func) if isinstance(one, ast.If)]
    while True:
        done = {id(test) for test, _side, _at in taken}
        more: Taken = []
        for test in tests:
            if id(test) in done:
                continue
            values: dict[str, object] = {}
            for name in {one.id for one in ast.walk(test.test) if isinstance(one, ast.Name)}:
                held = _constant(func, name, write, test, taken, once)
                if held is not None:
                    values[name] = held.value
            told = pathcond.decided(test.test, values) if values else None
            if not isinstance(told, bool):
                told = _told(test.test, partial(_term, func, write, test, values, known, one_row))
            if isinstance(told, bool):
                more.append((test, BODY if told else ORELSE, 0))
        if not more:
            return taken
        taken = [*taken, *more]


def _told(test: ast.expr, of: Callable[[ast.expr], Optional[bool]]) -> Optional[bool]:
    """The truth of *test* by that of its terms, where they tell it."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        held = _told(test.operand, of)
        return None if held is None else not held
    if isinstance(test, ast.BoolOp):
        parts = [_told(one, of) for one in test.values]
        decides = isinstance(test.op, ast.Or)
        return decides if decides in parts else None if None in parts else not decides
    return of(test)


def _term(func: _Function, write: ast.stmt, test: ast.If, values: dict[str, object],
          known: Sequence[tuple[ast.If, bool]], one_row: bool, term: ast.expr) -> Optional[bool]:  # fmt: skip
    """The truth of *term*, of the ``if`` *test*, on a way from *write*, which changed a row."""
    for before, held in known:
        if (said := _as_before(func, before, held, test, term)) is not None:
            return said
    for call in [one for one in ast.walk(write) if isinstance(one, ast.Call)]:
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "execute"):
            continue
        reading = rowcounts.arms(term, func, write)
        if reading is not None and _Reading(func, [write], test)._is_own(write, term) and _of_run(func, write, term):
            for truth, said_of in ((False, reading[0]), (True, reading[1])):
                if said_of == ROWS_NONE or (said_of == ROWS_NOT_ONE and one_row):
                    return truth
    told = pathcond.decided(term, values) if values else None
    return told if isinstance(told, bool) else None


def _of_run(func: _Function, write: ast.stmt, term: ast.expr) -> bool:
    """Whether the count *term* reads is *write*'s run alone, of the runs of *func*."""
    count = rowcounts._count_of(term, func, write)
    read_at = (rowcounts._read_at(count, func, write) if count is not None else None) or []
    runs = rowcounts._tests(func)[0]
    return bool(read_at) and all(rowcounts._one_run(site, runs) is write for site in read_at)


def _as_before(func: _Function, before: ast.If, held: bool, test: ast.If, term: ast.expr) -> Optional[bool]:
    """The truth of *term* at *test* where the ``if`` *before*, whose test gave *held*, asked the same of the same name:
    whether it ``is`` a constant, which runs no code and no change of the object moves, the name the def's own and bound
    on no way between the two."""
    found: Optional[bool] = None
    for one, truth in _terms(before.test, held):
        if ast.dump(one) == ast.dump(term):
            found = truth
        elif (turned := _turned(one)) is not None and ast.dump(turned) == ast.dump(term):
            found = not truth
    name = term.left.id if isinstance(term, ast.Compare) and isinstance(term.left, ast.Name) else None
    bound = _own_bindings(func, name) if name is not None else None
    if found is None or bound is None:
        return None
    return None if any(reaching(one.site, [before]) and reaching(test, [one.site]) for one in bound) else found


def _terms(test: ast.expr, held: bool) -> Iterator[tuple[ast.expr, bool]]:
    """The terms of *test* that ask whether a name ``is`` a constant, each with its truth where *test* gave *held*."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        yield from _terms(test.operand, not held)
    elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And if held else ast.Or):
        for one in test.values:
            yield from _terms(one, held)
    elif _turned(test) is not None:
        yield test, held


def _turned(term: ast.expr) -> Optional[ast.expr]:
    """``x is None`` for ``x is not None``, and back; None for any other expression."""
    if not (isinstance(term, ast.Compare) and len(term.ops) == 1 and isinstance(term.left, ast.Name) and isinstance(
            term.comparators[0], ast.Constant) and isinstance(term.ops[0], (ast.Is, ast.IsNot))):  # fmt: skip
        return None
    return ast.Compare(term.left, [ast.IsNot() if isinstance(term.ops[0], ast.Is) else ast.Is()], term.comparators)


def _own_bindings(func: _Function, name: str) -> Optional[list[pathcond.Binding]]:
    """The statements that bind *name*, a name of *func*'s own that no other code binds -- a parameter's def not among
    them; None for any other: another thread or a call may bind a module's name at any time."""
    bound = pathcond.bindings(func, name)
    args = func.args
    taken = {one.arg for one in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if one}
    elsewhere = {two for one in C.own_nodes(func) if isinstance(one, (ast.Global, ast.Nonlocal)) for two in one.names}
    if any(one.nested for one in bound) or name in elsewhere or not (bound or name in taken):
        return None
    return bound


def _constant(func: _Function, name: str, write: ast.stmt, test: ast.If, taken: Taken,
              once: Sequence[ast.AST]) -> Optional[ast.Constant]:  # fmt: skip
    """The one constant *name* holds at *test* on every way there from *write*; None where it may hold another thing."""
    bound = _own_bindings(func, name)
    if not bound:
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


def _own(statement: ast.AST) -> Iterator[ast.AST]:
    """The nodes of *statement*'s own expressions, a compound statement's body apart."""
    for name, value in ast.iter_fields(statement):
        if name not in ("body", "orelse", "finalbody", "handlers", "cases"):
            for one in value if isinstance(value, list) else [value]:
                yield from ast.walk(one) if isinstance(one, ast.AST) else ()


def _calls_of(statement: ast.AST) -> Iterator[ast.Call]:
    """The calls *statement* makes itself (:func:`_own`)."""
    return (one for one in _own(statement) if isinstance(one, ast.Call))


#: The lines of the bindings that make a flag true, and the values that make it false.
_Flag = tuple[tuple[int, ...], tuple[object, ...]]


def _other(cut: tuple[ast.If, str]) -> tuple[ast.AST, str, int]:
    """The arm left where the side *cut* of an ``if`` is cut, as core.reaching takes it."""
    return cut[0], ORELSE if cut[1] == BODY else BODY, 0


@dataclass
class _Reading:
    func: _Function
    runs: list[ast.stmt]
    place: ast.stmt
    _loop: Optional[ast.AST] = field(init=False)
    _flags: dict[tuple[int, str], Optional[_Flag]] = field(default_factory=dict)
    _own: dict[tuple[int, int], bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        around = [panda_flow.loops_around(one) for one in (self.place, *self.runs)]
        self._loop = next((one for one in around[0] if all(any(one is two for two in some) for some in around)), None)

    def answer(self) -> Optional[RowsShown]:
        tests: dict[tuple[int, str], None] = {}
        flags: dict[tuple[str, tuple[int, ...]], None] = {}
        if not reaching(self.place, [self._start()]) or self._open(self.place, tests, flags):
            return None
        return RowsShown(tuple(sorted(tests)), tuple(sorted(flags)))

    # --- the ways ---

    def _start(self) -> ast.AST:
        return self._loop if self._loop is not None else self.func.args

    def _open(self, place: ast.stmt, tests: dict[tuple[int, str], None],
              flags: dict[tuple[str, tuple[int, ...]], None]) -> bool:  # fmt: skip
        """Whether a way to *place* says nothing of the rows; *tests* and *flags* gain what cuts the others.  A way over
        the loop's head goes on as one from the turn's start, which is followed too."""
        by_flag = self._flag_cuts()
        for origin in (self._start(), *self.runs):
            stops = [one for one in self.runs if one is not origin]
            counts = [] if not any(origin is one for one in self.runs) else [
                (test, side) for test, body, other in rowcounts.tests_from(self.func, origin)
                for side, said in ((BODY, body), (ORELSE, other)) if said in _SOME and self._is_own(origin, test.test)]
            cuts = [*counts, *((test, side) for test, side, _flag in by_flag if (test, side) not in counts)]
            if reaching(place, [origin], stops, taken=[_other(one) for one in cuts]):
                return True
            kept = sorted(cuts, key=lambda one: one[0].lineno)
            for cut in list(kept):  # those that are enough, the nearest to the place before the others
                rest = [one for one in kept if one is not cut]
                if not reaching(place, [origin], stops, taken=[_other(one) for one in rest]):
                    kept = rest
            for test, side in kept:
                tests[test.lineno, side] = None
                flags.update({flag: None for one, on, flag in by_flag if one is test and on == side
                              and (test, side) not in counts})  # fmt: skip
        return False

    def _is_own(self, run: ast.AST, test: ast.expr) -> bool:
        """Whether the count *test* reads is *run*'s and nobody else's: no call between the two may run a statement."""
        key = (id(run), id(test))
        if key not in self._own:
            count = rowcounts._count_of(test, self.func, run)
            read_at = (rowcounts._read_at(count, self.func, run) if count is not None else None) or []
            self._own[key] = bool(read_at) and not any(self._may_run_between(run, one) for one in read_at)
        return self._own[key]

    def _may_run_between(self, run: ast.AST, read: ast.AST) -> bool:
        return self._stands_between(run, read) or any(not _runs_nothing(call) for call in _calls_of(read))

    def _stands_between(self, run: ast.AST, read: ast.AST,
                        may_run: Optional[Callable[[ast.AST], bool]] = None) -> bool:  # fmt: skip
        """Whether a way from *run* to *read* passes a statement that *may_run* another: by its calls, if not given."""
        may_run = may_run or (lambda one: any(not _runs_nothing(call) for call in _calls_of(one)))
        around = panda_flow.loops_around(read)
        loops = [one for one in panda_flow.loops_around(run) if any(one is two for two in around)]
        for one in C.own_nodes(self.func):
            if isinstance(one, ast.stmt) and one is not run and one is not read and may_run(one) and reaching(
                    one, [run], loops) and reaching(read, [one], [run, *loops], entered=[one]):  # fmt: skip
                return True
        return False

    # --- the flags ---

    def _flag_cuts(self) -> list[tuple[ast.If, str, tuple[str, tuple[int, ...]]]]:
        """The sides of the ``if``s, in the turn, that need a shown flag, each with the flag."""
        found = []
        for test in C.own_nodes(self.func):
            if not isinstance(test, ast.If) or (self._loop is not None and not panda_flow._under(test, self._loop)):
                continue
            for name in sorted({one.id for one in ast.walk(test.test) if isinstance(one, ast.Name)}):
                shown = self._shown_flag(name, test)
                if shown is None:
                    continue
                # what the test says of each value it is false by: a count's 0, a comparison's False, a constant's own
                said = [pathcond.decided(test.test, {name: one}) for one in shown[1]]
                if all(one is True for one in said) or all(one is False for one in said):
                    found.append((test, ORELSE if said[0] is True else BODY, (name, shown[0])))
        return found

    def _shown_flag(self, name: str, test: ast.If) -> Optional[_Flag]:
        """The lines of the bindings that make *name* true at *test*, each at a place that is itself shown, or bound to
        a count or its test, and the values that make it false there; None where another value may be there."""
        key = (id(test), name)
        if key not in self._flags:
            self._flags[key] = None  # a flag that rests on itself is not shown
            self._flags[key] = self._read_flag(name, test)
        return self._flags[key]

    def _read_flag(self, name: str, test: ast.If) -> Optional[_Flag]:
        every = [one for one in pathcond.bindings(self.func, name) if not one.nested]
        sites = [one.site for one in every]
        if not sites or any(one.nested for one in pathcond.bindings(self.func, name)):
            return None
        held = {id(one) for one in reaching(test, sites, [self._loop] if self._loop is not None else [])}
        if reaching(test, [self._start()], sites):  # a way of the turn that binds it nowhere: what it held before
            if self._loop is None:
                return None  # a parameter, a name of another scope, or none
            for one in every:
                inside = panda_flow._under(one.site, self._loop)
                if not (inside and runs_exactly_once(self._loop)) and not _false(one):
                    return None  # an earlier turn's value, or one from before the loop
        shown: list[int] = []
        falses: list[object] = []
        for one in every:
            if _false(one):  # one from before the turn too
                falses.append(one.value.value if isinstance(one.value, ast.Constant) else False)
            elif id(one.site) in held:
                if not self._shown_binding(one):
                    return None
                shown.append(getattr(one.site, "lineno", 0))
                if not isinstance(one.value, ast.Constant):
                    falses.append(False if isinstance(one.value, (ast.Compare, ast.UnaryOp)) else 0)
        return (tuple(sorted(shown)), tuple(falses)) if shown and falses else None

    def _shown_binding(self, one: pathcond.Binding) -> bool:
        value = one.value
        if one.unpacked or one.kind not in (pathcond.BIND_ASSIGN, pathcond.BIND_ANNOTATED) or value is None:
            return False
        if isinstance(value, ast.Constant):
            return isinstance(one.site, ast.stmt) and not self._open(one.site, {}, {})
        if isinstance(value, ast.BoolOp):
            return False  # what it holds where it is false is not one value
        every = rowcounts._tests(self.func)[0]
        for run in self.runs:
            reading, count = rowcounts.arms(value, self.func, run), rowcounts._count_of(value, self.func, run)
            if reading is None or reading[0] not in _SOME or count is None:
                continue
            read_at = rowcounts._read_at(count, self.func, run) or []
            if read_at and all(rowcounts._one_run(site, every) is run for site in read_at) and self._is_own(run, value):
                return True
        return False


def _runs_nothing(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Name) and call.func.id in _NO_RUN and is_the_builtin(call.func, call.func.id)


def _false(one: pathcond.Binding) -> bool:
    return isinstance(one.value, ast.Constant) and not one.value.value and not one.unpacked
