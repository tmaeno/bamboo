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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Optional, Union

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.flowview import FlowView, StmtKey, ViewError
from bamboo.codemap.core.models import ROWS_ONE, ROWS_SOME
from bamboo.codemap.core.reaching import is_the_builtin, reaching, runs_exactly_once
from bamboo.codemap.panda import flow as panda_flow
from bamboo.codemap.panda import rowcounts

_Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]
_SOME = frozenset({ROWS_SOME, ROWS_ONE})
BODY, ORELSE = "body", "orelse"
#: The builtins a call of which between a run and the read of its count runs no statement: they format and convert.
#: What they call themselves with no call written, an object's ``__str__`` or a property, is not read.
_NO_RUN = frozenset({"str", "int", "len", "repr", "format", "print"})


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
    kinds = [{one.func.attr for one in _calls_of(run) if isinstance(one.func, ast.Attribute)} for run in ran]
    if any("execute" not in kind or "executemany" in kind for kind in kinds):
        return None
    return _Reading(func, ran, at).answer()


def counts_the_run(func: _Function, run: ast.stmt, test: ast.If) -> bool:
    """Whether the count *test* reads (:func:`rowcounts.tests_from`) is *run*'s and nobody else's (see the module)."""
    return _Reading(func, [run], test)._is_own(run, test.test)


def _calls_of(statement: ast.AST) -> Iterator[ast.Call]:
    """The calls *statement* makes itself: those of its own expressions, a compound statement's body apart."""
    for name, value in ast.iter_fields(statement):
        if name not in ("body", "orelse", "finalbody", "handlers", "cases"):
            for one in value if isinstance(value, list) else [value]:
                yield from (node for node in ast.walk(one) if isinstance(node, ast.Call)) if isinstance(
                    one, ast.AST) else ()  # fmt: skip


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
        around = panda_flow.loops_around(read)
        loops = [one for one in panda_flow.loops_around(run) if any(one is two for two in around)]
        for one in C.own_nodes(self.func):
            if isinstance(one, ast.stmt) and one is not run and one is not read and any(
                    not _runs_nothing(call) for call in _calls_of(one)) and reaching(one, [run], loops) and reaching(
                    read, [one], [run, *loops], entered=[one]):  # fmt: skip
                return True
        return any(not _runs_nothing(call) for call in _calls_of(read))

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
