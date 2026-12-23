"""The way a run takes from a commit that went well, and what it says where the commit raised (the querier's 3.15.142).

``updateTask_JEDI`` commits by a method that catches what the commit raises, and prints below the test::

    if not self._commit():
        raise RuntimeError("Commit error")
    ...
    tmpLog.debug(f"updated {nRows} rows")

:func:`arms_where_committed` gives the arm that a run takes at the test when the connection's ``commit()`` returned, for
:meth:`FlowView.must_pass` and ``cannot_pass`` along it, beside :func:`panda.rowsshown.arms_where_changed`'s.

**That a commit returned is not that it happened.**  One that raised may stand: the database commits, and the
connection is lost before the driver hears of it.  Then the method takes its handler, and the run goes the other way.
:func:`prints_where_raised` gives the prints the method makes there, each surely, so that a reader can ask whether
such a run was.

**What the absence of those prints leaves open.**  ``except Exception`` takes what the driver raises as an
``Exception``.  A ``BaseException`` at the commit -- ``KeyboardInterrupt``, or the ``SystemExit`` of a signal's handler
in the main thread -- passes it, and nothing is printed: the process that stops between its commit and its next line,
which no print of its own can show.
"""

from __future__ import annotations

import ast
from functools import partial
from typing import Optional, Union

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.flowview import FlowView, StmtKey, ViewError
from bamboo.codemap.core.keys import ArmKey, SiteKey
from bamboo.codemap.core.reaching import catches_all, reaching, reaching_end
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import transactions
from bamboo.codemap.panda.rowsshown import BODY, ORELSE, _calls_of, _told

_Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]


def arms_where_committed(flow: FlowView, sites: Sites, statement: StmtKey) -> Optional[tuple[ArmKey, ...]]:
    """The arm that a run takes at *statement*, which commits, when the connection's ``commit()`` returned: of an ``if``
    whose test calls a method that commits, by what every def the call may run returns after its own ``commit()``.  ()
    where the statement's ways need none: it tests nothing of the commit.  None where it is not read: a call left open
    or more than one commit in the statement, a def that does not return one constant's truth then, a test the commit
    does not decide, a commit whose answer is kept in a name.  :class:`ViewError` where *statement* makes no commit."""
    node = flow._stmt(statement)
    call = _commit_of(node)
    if call is None:
        return None
    if isinstance(node, ast.Expr) and node.value is call:
        return ()
    defs = _committers(sites, flow, call)
    truths = {_after(def_) for def_ in defs} if defs else {None}
    truth = truths.pop() if len(truths) == 1 else None
    if truth is None or not isinstance(node, ast.If):
        return None
    told = _told(node.test, partial(_is_the_call, call, truth))
    return (ArmKey(statement, BODY if told else ORELSE, 0),) if told is not None else None


def prints_where_raised(flow: FlowView, sites: Sites, statement: StmtKey) -> Optional[tuple[SiteKey, ...]]:
    """The calls that every def committing for *statement* makes first where its ``commit()`` raised, in the order they
    run: those that stand, each a statement of its own, at the head of the handler that catches whatever the commit
    raises.  A reader finds the prints among them by their sites.  None where a def has no such handler, or none is
    read (:func:`arms_where_committed`)."""
    call = _commit_of(flow._stmt(statement))
    defs = _committers(sites, flow, call) if call is not None else None
    if not defs:
        return None
    found: list[SiteKey] = []
    for def_ in defs:
        handler = _handler(def_)
        if handler is None:
            return None
        for one in handler.body:
            if not (isinstance(one, ast.Expr) and isinstance(one.value, ast.Call)):
                break
            found.append(SiteKey(flow._span(one.value), "call"))
    return tuple(found)


def _is_the_call(call: ast.Call, truth: bool, term: ast.expr) -> Optional[bool]:
    return truth if term is call else None


def _commit_of(node: ast.stmt) -> Optional[ast.Call]:
    """The one call of *node*'s own expressions that commits, by its name; None where it makes several."""
    found = [one for one in _calls_of(node) if transactions.ends_by_name(one) and not transactions.rolls_back(one)]
    if not found:
        raise ViewError("a statement that commits")
    return found[0] if len(found) == 1 else None


def _committers(sites: Sites, flow: FlowView, call: ast.Call) -> Optional[list[_Function]]:
    """Every def *call* may run, each committing on a connection itself; None where one may be missed, or it is no def's
    (``self.conn.commit()``, whose return says nothing)."""
    key, scope = SiteKey(flow._span(call), "call"), flow.function_of(flow.statement_of(flow._span(call)))
    site = next((one for one in sites.calls_from(scope) if one.site == key), None) if scope is not None else None
    if site is None or any(one.open is not None or not one.targets for one in site.outcomes):
        return None
    found: list[_Function] = []
    for def_ in dict.fromkeys(target.def_ for one in site.outcomes for target in one.targets):
        node = flow.node_of(def_)
        if not isinstance(node, ast.FunctionDef) or len(_own_commits(node)) != 1:
            return None
        found.append(node)
    return found


def _own_commits(func: _Function) -> list[ast.stmt]:
    """The statements of *func* that are a connection's ``commit()``: not a call of another method that commits."""
    return [one for one in transactions._ends_of(func)[1] if isinstance(one, ast.Expr)
            and isinstance(one.value, ast.Call) and getattr(one.value.func, "attr", "") == "commit"]  # fmt: skip


def _after(func: _Function) -> Optional[bool]:
    """The truth of what *func* returns on every way from its commit, once that returned; None where it is not one."""
    (commit,) = _own_commits(func)
    given = [one.value for one in C.own_nodes(func) if isinstance(one, ast.Return) and reaching(one, [commit])]
    if not given or reaching_end(func, [commit]) or not all(isinstance(one, ast.Constant) for one in given):
        return None
    truths = {bool(one.value) for one in given if isinstance(one, ast.Constant)}
    return truths.pop() if len(truths) == 1 else None


def _handler(func: _Function) -> Optional[ast.ExceptHandler]:
    """The handler of *func* that takes whatever its commit raises: the first of the nearest ``try`` around it."""
    (commit,) = _own_commits(func)
    below: ast.AST = commit
    for up in pathcond.ancestors(commit):
        if isinstance(up, ast.Try) and any(one is below for one in up.body):
            first = up.handlers[0] if up.handlers else None
            return first if first is not None and catches_all(first) else None
        below = up
    return None
