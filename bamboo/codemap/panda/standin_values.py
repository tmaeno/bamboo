"""Transitional stand-ins for step 9's increment (ii), RunHanded (tmaeno 2026-12-09; the map's design
x13_cx/p223/inc2/ii_design.md 2.5.1, section 4).  Each reads today's source reading behind the interface its spec
element keeps, and goes when that element lands, behind the same call.  Their replacements are core's
:class:`~bamboo.codemap.core.decisions.PointStandIns` (7.6a, over Expr and Point): since 7.6a2's commit 1 core.handed
reads those, not these; since commit 2 sqlruns' readers are handed core's display_element; ORIGIN / ENTRY read
these until commit 4, and this module goes at commit 5 (7.6a's design 5.2).


- :meth:`ValueStandIns.ruled_out` -- today's ``pathcond.ruled_out_by``: the route's constants decide a test against
  the statement.  Replaced by 7.6's evaluator over a PathCondition (step 9a).
- :meth:`ValueStandIns.arms_taken` -- the arms of a def's ``if`` statements its tests take under the constants
  (``pathcond.decided``), handed to ``values_along`` for a parameter bound again.  Replaced as ``ruled_out``.
- :meth:`ValueStandIns.display_shape` -- today's ``Displayed``: a list, tuple or set display's kind and length, its
  elements constants or not.  Replaced by 7.2's ``Container``, when ``Expr`` exists (spec v0.20).
- :meth:`ValueStandIns.expr_facts` -- an expression's unparse text, its kind (constant / name / display / other) and a
  bare name's id.  Replaced by ``Expr`` (7.2).
- :meth:`ValueStandIns.params_tested` -- today's ``pathcond.tests_on``: the def's parameters the tests deciding a
  statement read.  Replaced by ``uses_of`` over path_conditions' tests, when ``Expr`` exists.

And one tuning constant, not a stand-in: :func:`route_hops`, today's ``Calls.ROUTE_HOPS``, kept to match
``Waker.routes`` until Waker is replaced (step 10; tmaeno's Q-A, B.15's one exception).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Mapping, Optional

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import ArmKey, DefKey, Span, StmtKey


@dataclass(frozen=True, slots=True)
class ExprFacts:
    """What a reader that parses no source needs of an expression until ``Expr``: its text (``ast.unparse``'s form),
    its kind -- ``constant`` (a literal), ``name`` (a bare name), ``display`` (a list, tuple or set display),
    ``other`` -- and a bare name's id."""

    text: str
    kind: str
    name: Optional[str]


def route_hops() -> int:
    """Today's cap on a route's calls outward (``Calls.ROUTE_HOPS``): a tuning constant kept to match
    ``Waker.routes``, which today's ``Calls.routes`` builds with the same cap, until Waker is replaced (step 10)."""
    return C.Calls.ROUTE_HOPS


class ValueStandIns:
    """The stand-ins over one reader's :class:`FlowView`."""

    def __init__(self, view: FlowView) -> None:
        self.view = view

    def ruled_out(self, statement: StmtKey, def_: DefKey, constants: Mapping[str, object]) -> bool:
        """Whether *def_* never runs *statement* when its parameters hold *constants* (``pathcond.ruled_out_by``).
        *statement* may be a Binding's ``stmt``: a statement, a ``:=`` or an ``except ... as`` handler, the site
        today's reading takes (the querier's P-W)."""
        return pathcond.ruled_out_by(self.view._binder(statement), self.view.node_of(def_), dict(constants))

    def arms_taken(self, def_: DefKey, at: StmtKey, constants: Mapping[str, object]) -> list[ArmKey]:
        """The arms of *def_*'s own ``if`` statements before *at* whose tests *constants* decide
        (``pathcond.decided``): the body where the test holds, the else where it does not."""
        found: list[ArmKey] = []
        for ref in self.view.stmts_of(def_):
            if ref.stmt_type != "If" or ref.key.line >= at.line:
                continue
            node = self.view._stmt(ref.key)
            assert isinstance(node, ast.If)
            result = pathcond.decided(node.test, dict(constants))
            if result is True:
                found.append(ArmKey(ref.key, "body"))
            elif result is False:
                found.append(ArmKey(ref.key, "orelse"))
        return found

    def display_shape(self, expr: Span) -> Optional[C.Displayed]:
        """Today's ``Displayed`` for a star-less list, tuple or set display at *expr*, its elements constants or not;
        None for any other expression."""
        return C._displayed(self.view._expr(expr))

    def display_element(self, expr: Span, steps: tuple[object, ...]) -> Optional[Span]:
        """The element of the display at *expr* that *steps* name, each an index into a list or tuple display with no
        starred item up to it, or a key of a dict display whose keys are all constants (``return (status, value)``
        read at ``(1,)``); None where a step meets anything else.  Expr's Container (7.2) gives this when it is built
        (spec v0.20; the map's 7.5 design, the auditor's Q295 7)."""
        node: ast.AST = self.view._expr(expr)
        for step in steps:
            if isinstance(node, (ast.Tuple, ast.List)) and isinstance(step, int) and not isinstance(step, bool):
                starred = any(isinstance(one, ast.Starred) for one in node.elts[: step + 1])
                if step < 0 or step >= len(node.elts) or starred:
                    return None
                node = node.elts[step]
            elif isinstance(node, ast.Dict):
                # A ``**`` or a computed key may hold the same key at run time and win (the auditor's Q312 4).
                if any(not isinstance(key, ast.Constant) for key in node.keys):
                    return None
                held = [
                    value
                    for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant) and key.value == step
                ]
                if len(held) != 1:
                    return None
                node = held[0]
            else:
                return None
        return span_of(expr.module, node)

    def expr_facts(self, expr: Span) -> ExprFacts:
        """The expression at *expr*: its unparse text, its kind and a bare name's id."""
        node = self.view._expr(expr)
        if isinstance(node, ast.Constant):
            kind = "constant"
        elif isinstance(node, ast.Name):
            kind = "name"
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            kind = "display"
        else:
            kind = "other"
        return ExprFacts(ast.unparse(node), kind, node.id if isinstance(node, ast.Name) else None)

    def params_tested(self, statement: StmtKey, def_: DefKey) -> list[str]:
        """*def_*'s parameters the tests deciding whether *statement* runs read (``pathcond.tests_on``), sorted.
        *statement* may be a Binding's ``stmt``, as for :meth:`ruled_out`."""
        func = self.view.node_of(def_)
        parameters = set(C.parameter_names(func))
        return sorted(
            {
                name.id
                for test in pathcond.tests_on(self.view._binder(statement), func)
                for name in ast.walk(test)
                if isinstance(name, ast.Name) and name.id in parameters
            }
        )
