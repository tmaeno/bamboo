"""What the corpus's own statement runners do besides the statement they are handed (R1937; closing_texts d2).

The rule ``runner_runs_only_sql`` (:mod:`panda.closing`) ends the walk at a call by a runner's name.  Of a cursor's
``execute`` and ``executemany`` it is an assumption, and those names are left out here (:data:`sql.CURSOR_RUNNERS`):
the driver's own, and what of the corpus runs inside it, which the rule's text names: the bodies of ``WrappedCursor``
and ``SQLDumper``, and ``OutputTypeHandler``, which the driver calls back.  Any other runner of the corpus --
``TaskBuffer.querySQLS`` -- is read, and what the rule says of it is asked at each build, over every function its calls
reach:

- it runs no statement but the one it was handed, and leaves no call open;
- it changes no object of a class of the corpus but what holds the connection: an attribute of a driver's object, by
  the name it is held under (``self.cur.arraysize``: ``cur`` and ``conn``, on whatever object), an object of
  :data:`HOLDERS` itself (a rollback that finds the connection lost makes a new one, ``DBProxy.connect``), and an
  object as it is made (``__init__``).  A container it stores into is one it bound itself, to a display or to what a
  call outside the corpus gave.

A runner that does more stops the build (:class:`RunnerDoesMore`): its calls would be closed by a sentence that is not
so.  **Not read**: what code outside the corpus does with what it is handed, as everywhere
(``outside_calls_back_only_handed``); so nothing is said of a file or a service it writes to.
"""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterator
from typing import Optional

from bamboo.codemap.core import callfacts, pathcond
from bamboo.codemap.core import calls as C
from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import closing, sql

#: The classes whose objects hold the database's connection, or the queue one is taken from.
HOLDERS = frozenset({"BaseModule", "DBProxy", "DBProxyPool"})
_DRIVER_NAMES = callfacts.CURSOR_NAMES | callfacts.CONNECTION_NAMES
#: The rules that end a call at the database with no statement of the function's own.
_NO_STATEMENT = frozenset({closing.DRIVER_TALKS_ONLY_TO_DB, closing.RUNNER_RUNS_CALLERS_SQL})
_CLOSED_AT_A_RUNNER = frozenset({
    closing.RUNNER_RUNS_ONLY_SQL, closing.RUNNER_RUNS_CALLERS_SQL, closing.RUNNER_RUNS_CALLEES_SQL})  # fmt: skip

#: The displays that make a new container.
_NEW = (ast.Dict, ast.List, ast.Set, ast.Tuple, ast.DictComp, ast.ListComp, ast.SetComp)

_Place = tuple[int, int, Optional[int], Optional[int]]
_Function = ast.FunctionDef | ast.AsyncFunctionDef


class RunnerDoesMore(RuntimeError):
    """A statement runner of the corpus that does what the rule closing its calls says it does not."""

    def __init__(self, found: list[str]) -> None:
        self.found = found
        super().__init__(
            "a statement runner does more than the rule runner_runs_only_sql says, so its calls may not be closed by "
            "it (panda.runnerbodies): " + "; ".join(found)
        )


def check(sites: Sites) -> int:
    """Read every runner of the corpus a call was closed at; how many functions they reach.  Raises
    :class:`RunnerDoesMore`."""
    index = sites.index
    assert index is not None  # a build's sites are made over it
    nodes = {record.key: node for tree in index.trees.values() for node in ast.walk(tree)
             if isinstance(node, _Function) and (record := index.record_of(node)) is not None}  # fmt: skip
    names = {str((site.callee or {}).get("attr")) for scope in sites.scopes() for site in sites.calls_from(scope)
             if any(one.closed is not None and one.closed.name in _CLOSED_AT_A_RUNNER for one in site.outcomes)}
    names -= sql.CURSOR_RUNNERS
    todo = [(key, "") for key in sorted(nodes, key=str) if key.qualname.rpartition(".")[2] in names]
    met: set[DefKey] = set()
    found: list[str] = []
    while todo:
        at, runner = todo.pop(0)
        if at in met:
            continue
        met.add(at)
        made = sites.calls_from(at)
        lands = {(one.site.span.line, one.site.span.col, one.site.span.end_line, one.site.span.end_col) for one in made
                 if any(outcome.targets for outcome in one.outcomes)}  # fmt: skip
        said = list(_changes(at, nodes[at], lands))
        for site in made:
            line = site.site.span.line
            for one in site.outcomes:
                todo += [(target.def_, runner or at.qualname) for target in one.targets if target.def_ in nodes]
                if one.open is not None:
                    said.append((line, f"a call not read ({one.open})"))
                elif one.closed is not None and one.closed.name in closing.DATABASE and (
                        one.closed.name not in _NO_STATEMENT):  # fmt: skip
                    said.append((line, "a statement of its own"))
        found += [f"{at.module.path}:{line} {at.qualname}{f', run by {runner}' if runner else ''}: {what}"
                  for line, what in said]  # fmt: skip
    if found:
        raise RunnerDoesMore(sorted(found))
    return len(met)


def _changes(key: DefKey, func: _Function, lands: Collection[_Place]) -> Iterator[tuple[int, str]]:
    """What *func*, the definition *key*, changes that is none of the module docstring's, each with its line; *lands*:
    its calls that run a function of the corpus."""
    args = func.args
    handed = {one.arg for one in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if one}
    holds = key.qualname.rpartition(".")[0].rpartition(".")[2] in HOLDERS or func.name == "__init__"

    def of_an_object(changed: ast.expr) -> bool:
        """Whether an attribute of *changed* may be stored."""
        if isinstance(changed, ast.Attribute):
            return changed.attr in _DRIVER_NAMES or of_an_object(changed.value)
        return isinstance(changed, ast.Name) and (changed.id in _DRIVER_NAMES or (changed.id == "self" and holds))

    def of_a_container(changed: ast.expr) -> bool:
        """Whether an entry of *changed* may be stored, or a method that changes it called."""
        return of_an_object(changed) or (isinstance(changed, ast.Name) and bound_here(changed.id, frozenset()))

    def bound_here(name: str, seen: frozenset[str]) -> bool:
        """Whether every value of *name* is a container the def made, or came by from outside the corpus."""
        bound = pathcond.bindings(func, name)
        return bool(bound) and name not in handed | seen and all(
            given_here(one.site.iter if isinstance(one.site, (ast.For, ast.AsyncFor)) else one.value, seen | {name},
                       one.unpacked or isinstance(one.site, (ast.For, ast.AsyncFor))) for one in bound)  # fmt: skip

    def given_here(value: Optional[ast.expr], seen: frozenset[str], in_part: bool) -> bool:
        if isinstance(value, ast.Name):
            return bound_here(value.id, seen)
        if isinstance(value, ast.Call):
            return (value.lineno, value.col_offset, value.end_lineno, value.end_col_offset) not in lands
        return isinstance(value, _NEW) and not in_part  # a part of one may be anything put there

    for node in C.own_nodes(func):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            yield node.lineno, f"binds {', '.join(node.names)} outside itself"
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if not of_an_object(node.value):
                yield node.lineno, f"changes {ast.unparse(node.value)}"
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if not of_a_container(node.value):
                yield node.lineno, f"changes {ast.unparse(node.value)}"
        elif isinstance(node, ast.Call):
            called = node.func
            if isinstance(called, ast.Attribute) and called.attr in callfacts.CHANGING:
                if not of_a_container(called.value):
                    yield node.lineno, f"may change {ast.unparse(called.value)}"
            elif isinstance(called, ast.Name) and called.id in ("setattr", "delattr", "vars") and node.args:
                if not of_an_object(node.args[0]):
                    yield node.lineno, f"may change {ast.unparse(node.args[0])}"
