"""The ways of a def that its own flags allow (the querier's 3.15.142; must_pass's *flags*).

:mod:`bamboo.codemap.core.reaching` walks every branch both ways.  ``getTasksToExecCommand_JEDI`` sets
``toSkip = True`` where its lock fails, and writes under ``if not toSkip:``; ``updateTask_JEDI`` sets
``statusUpdated = True`` in one arm and records under ``if statusUpdated:`` far below.  Here the walk carries, beside
whether it has passed the start, **the constant that each tested name was last given on the way**, and leaves the side
of an ``if`` or a ``while`` that those constants rule out.

- **A name that is read so** is the def's own: no ``global``, no ``nonlocal``, in it or in a def inside; and it is
  bound by plain statements alone: ``x = ..``, ``x: T = ..``, ``x += ..``, ``for x in ..``, ``except .. as x``, an
  import, a def.  One that is a part of a tuple, a ``with``'s, a ``:=``'s, a pattern's or deleted is not read: a raise
  half-way through such a statement leaves it changed or not.
- **Its value** is a constant after ``x = <constant>``, and not known after any other binding, and before the first.
- **A test** is decided where the constants known decide it alone (:func:`pathcond.decided`): ``x``, ``not x``,
  ``x is None``, ``x == 1``, and an ``and`` or an ``or`` of which they tell enough.
- **A raise** goes to its handlers with the values from before its statement, as the state of :mod:`reaching` does.
- The walk carries the combinations of the values, of at most :data:`_AT_MOST`; the names whose tests stand around the
  places asked come first, and one past that number is not read.  Not reading a name only adds ways.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator, Sequence
from typing import Optional

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.reaching import _Flow, _join, _raises

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: The combinations of the names' values that a walk carries at most.
_AT_MOST = 256
#: A constant as a value of a name: its type beside it, as True == 1.
_Value = tuple[type, object]
_Bound = dict[str, dict[ast.AST, Optional[_Value]]]
#: Held on a def: :func:`plain_bindings`, read once.
_HELD = "_plain_bindings"


def reaches(scope: ast.AST, target: Optional[ast.stmt], origin: ast.AST, killers: Sequence[ast.AST] = (),
            taken: Sequence[tuple[ast.AST, str, int]] = (), entered: Sequence[ast.AST] = (),
            near: Sequence[ast.AST] = (), flags: bool = True) -> bool:  # fmt: skip
    """Whether a way that the flags of *scope* allow goes from *origin* to *target*, or to the end of its body where
    that is None, past none of *killers*: as ``reaching(target, [origin], killers, ..)`` and ``reaching_end`` ask.
    *near*: the places whose tests' names are read first.  *flags* False: no name is read, and every branch goes both
    ways; for an *origin* that is a handler, which :mod:`reaching` reads as the write of its ``as`` name."""
    flow = _FlagFlow(scope, origin, killers, taken, entered, _names(scope, near) if flags else {})
    state = flow.end if target is None else flow.entry.get(id(target))
    return state is not None and bool(state >> flow.size)


def _names(scope: ast.AST, near: Sequence[ast.AST]) -> _Bound:
    """The names of *scope* that are read, the nearest first: each with what every statement binding it gives, None
    where that is no constant."""
    if not isinstance(scope, _FUNCTIONS):
        return {}  # a module's names, and a class's, are anyone's
    bound = plain_bindings(scope)[0]
    tests = [one for one in C.own_nodes(scope) if isinstance(one, (ast.If, ast.While))]
    around = {id(up) for one in near for up in pathcond.ancestors(one)}
    tests.sort(key=lambda one: (id(one) not in around, one.lineno, one.col_offset))
    found: _Bound = {}
    size = 1
    for test in tests:
        for name in sorted({one.id for one in ast.walk(test.test) if isinstance(one, ast.Name)} - set(found)):
            values = {one for one in bound.get(name, {}).values() if one is not None}
            if values and size * (len(values) + 1) <= _AT_MOST:
                size *= len(values) + 1
                found[name] = bound[name]
    return found


def plain_bindings(func: ast.AST) -> tuple[_Bound, set[str]]:
    """Each name *func* binds by plain statements alone (the module), with the constant each gives; and the names that
    it binds some other way too, or that it or a def inside it names ``global`` or ``nonlocal``: anyone may change
    those."""
    held: Optional[tuple[_Bound, set[str]]] = getattr(func, _HELD, None)
    if held is not None:
        return held
    found: _Bound = {}
    other: set[str] = set()
    plain: set[int] = set()
    for one in ast.walk(func):
        if isinstance(one, (ast.Global, ast.Nonlocal)):  # a def inside may name one of this def's
            other |= set(one.names)
    for one in (*C.own_nodes(func), *C.bound_defs(func)):
        for name, value, target in _binds(one):
            found.setdefault(name, {})[one] = value
            if target is not None:
                plain.add(id(target))
    for one in C.own_nodes(func):
        if isinstance(one, ast.Name) and not isinstance(one.ctx, ast.Load) and id(one) not in plain:
            other.add(one.id)
        elif isinstance(one, (ast.MatchAs, ast.MatchStar)) and one.name:
            other.add(one.name)
        elif isinstance(one, ast.MatchMapping) and one.rest:
            other.add(one.rest)
    held = {name: at for name, at in found.items() if name not in other}, other
    setattr(func, _HELD, held)
    return held


def _binds(one: ast.AST) -> Iterator[tuple[str, Optional[_Value], Optional[ast.Name]]]:
    """The names the statement *one* binds plainly, each with the constant it gives, None for any other value, and the
    target."""
    if isinstance(one, ast.Assign) and all(isinstance(target, ast.Name) for target in one.targets):
        yield from ((target.id, _constant(one.value), target) for target in one.targets if isinstance(target, ast.Name))
    elif isinstance(one, ast.AnnAssign) and isinstance(one.target, ast.Name):
        yield one.target.id, _constant(one.value), one.target  # with no value it binds nothing: no more is said of it
    elif isinstance(one, (ast.AugAssign, ast.For, ast.AsyncFor)) and isinstance(one.target, ast.Name):
        yield one.target.id, None, one.target
    elif isinstance(one, ast.ExceptHandler) and one.name:
        yield one.name, None, None
    elif isinstance(one, (ast.Import, ast.ImportFrom)):
        yield from (((alias.asname or alias.name).split(".")[0], None, None) for alias in one.names)
    elif isinstance(one, (*_FUNCTIONS, ast.ClassDef)):
        yield one.name, None, None


def _constant(value: Optional[ast.expr]) -> Optional[_Value]:
    return (type(value.value), value.value) if isinstance(value, ast.Constant) else None


class _FlagFlow(_Flow):
    """:class:`reaching._Flow` over other states: a bit for each combination of the names' values, and as many again,
    above them, for the ways that passed the origin and since then none of the killers."""

    def __init__(self, scope: ast.AST, origin: ast.AST, killers: Iterable[ast.AST],
                 taken: Sequence[tuple[ast.AST, str, int]], entered: Iterable[ast.AST],
                 names: _Bound) -> None:  # fmt: skip
        self.origin, self.killers = id(origin), frozenset(id(one) for one in killers)
        self.at_entry = frozenset(id(one) for one in entered)
        #: every combination, by its number: what each name holds; the first says nothing of any
        self.held: list[dict[str, _Value]] = [{}]
        for name, by in names.items():
            values = list(dict.fromkeys(one for one in by.values() if one is not None))
            self.held += [{**before, name: value} for value in values for before in self.held]
        self.size = len(self.held)
        self._low = (1 << self.size) - 1
        numbers = {frozenset(one.items()): at for at, one in enumerate(self.held)}
        #: by a statement: the number that each combination becomes by what it binds
        self._after: dict[int, list[int]] = {}
        for name, by in names.items():
            for statement, value in by.items():
                now = self._after.get(id(statement), list(range(self.size)))
                self._after[id(statement)] = [self._with(numbers, self.held[at], name, value) for at in now]
        self._allowed: dict[tuple[int, bool], int] = {}
        start = getattr(scope, "args", None)
        begun = 1 << self.size if start is not None and start is origin else 1
        super().__init__(scope, {id(start): begun}, 0, taken=frozenset((id(one), part, at) for one, part, at in taken))

    @staticmethod
    def _with(numbers: dict[frozenset, int], held: dict[str, _Value], name: str, value: Optional[_Value]) -> int:
        now = {key: one for key, one in held.items() if key != name}
        return numbers[frozenset(now.items() if value is None else {**now, name: value}.items())]

    # --- what a statement does to a state -----------------------------------------------------------------------------

    def _dead(self, state: int) -> int:
        return (state | state >> self.size) & self._low

    def _gen(self, state: Optional[int], node: ast.AST) -> Optional[int]:
        if state is None:
            return None
        if id(node) in self.killers:
            state = self._dead(state)
        after = self._after.get(id(node))
        if after is not None:
            state = sum({1 << after[at] + above for above in (0, self.size) for at in range(self.size)
                         if state >> at + above & 1})  # fmt: skip
        return self._dead(state) << self.size if id(node) == self.origin else state

    def _statement(self, node: ast.stmt, state: Optional[int]) -> Optional[int]:
        if state is not None and id(node) in self.at_entry:
            self._record(node, state)
            state = self._dead(state)
        return super()._statement(node, state)

    def _when(self, state: Optional[int], test: ast.expr, truth: bool) -> Optional[int]:
        """*state* without the combinations under which *test* surely goes the other way; None where none is left."""
        if state is None:
            return None
        key = id(test), truth
        if key not in self._allowed:
            left = sum(1 << at for at, held in enumerate(self.held) if pathcond.decided(
                test, {name: value for name, (_type, value) in held.items()}) is not (not truth))  # fmt: skip
            self._allowed[key] = left | left << self.size
        return state & self._allowed[key] or None

    # --- the statements that test -------------------------------------------------------------------------------------

    def _If(self, node: ast.If, state: Optional[int]) -> Optional[int]:
        state = self._gen(state, node)
        sides = [self._block(block, self._when(state, node.test, truth)) for part, block, truth in (
            ("body", node.body, True), ("orelse", node.orelse, False))
            if (id(node), {"body": "orelse", "orelse": "body"}[part], 0) not in self.taken]  # fmt: skip
        return sides[0] if len(sides) == 1 else _join(*sides)

    def _block(self, statements: list[ast.stmt], state: Optional[int]) -> Optional[int]:
        up = getattr(statements[0], "parent", None) if statements else None
        if isinstance(up, ast.While) and statements is up.body:  # each turn of it
            state = self._when(state, up.test, True)
        return super()._block(statements, state)

    def _While(self, node: ast.While, state: Optional[int]) -> Optional[int]:
        if state is None:
            return None
        head, breaks, passed = self._loop(node, state)
        self._record(node, head)
        if _raises(node):
            self._raise(head)
        ended = self._when(self._gen(passed if (id(node), "body", 0) in self.taken else head, node), node.test, False)
        out = self._block(node.orelse, ended)
        return out if (id(node), "orelse", 0) in self.taken else _join(out, breaks)
