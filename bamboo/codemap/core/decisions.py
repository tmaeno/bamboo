"""The decisions the value stand-ins answer, re-expressed on Expr and Point (7.6a's design section 4; spec v0.35):
:class:`PointStandIns`, over one :class:`FlowView`, which replaced panda's value stand-ins (gone at 7.6a2's
commit 5).

7.6a1: built and checked against the stand-ins' answers call by call (the differential check); read since
7.6a2's switches.  The stand-ins' answers over the decisions fixture stay as literals in
tests/test_codemap_decisions.py.  The decisions that read values take an
:class:`~bamboo.codemap.core.evaluator.Env` -- a Name's value by its bindings (v0.35) -- not today's constants
by bare name.

- :meth:`PointStandIns.ruled_out`: a test of :meth:`FlowView.guards_of` decided against the value its statement
  runs on;
- :meth:`PointStandIns.arms_taken`: the def's ``if`` s above a statement whose tests the Env decides;
- :meth:`PointStandIns.params_tested`: the parameters a statement's guards read -- a Name reached by one of the
  parameter's bindings (its own or one binding it again), not a bare name;
- :meth:`PointStandIns.display_shape` / :meth:`PointStandIns.display_element`: a display's Shape, an element of it;
- :meth:`PointStandIns.expr_facts`: an expression's text (render) and kind.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.evaluator import UNKNOWN, Env, Shape, truth
from bamboo.codemap.core.flowview import FlowView, Guard
from bamboo.codemap.core.keys import ArmKey, DefKey, Span, StmtKey


@dataclass(frozen=True, slots=True)
class Facts:
    """An expression's text for display (render), its kind -- constant, name, display or other, as today's -- and a
    bare name's id: the fields the value stand-ins' ExprFacts had, which ORIGIN reads since 7.6a2's commit 4."""

    text: str
    kind: str
    name: Optional[str]


class PointStandIns:
    """The decisions over one view, read by Point."""

    def __init__(self, view: FlowView) -> None:
        self.view = view
        self._guards: dict[tuple[StmtKey, DefKey], list[Guard]] = {}
        #: the raised Reasons its decisions met, by detail -- decision 9's count (spec 7.6; the auditor's R191): an
        #: Env's error ("env.value: ...") is the reader's bug and must be 0; an expression's own is a fact, read
        self.raised: Counter[str] = Counter()

    def guards(self, statement: StmtKey, def_: DefKey) -> list[Guard]:
        """*statement*'s guards (8.3 guards_of) where it is *def_*'s own; none where it is another function's."""
        key = (statement, def_)
        found = self._guards.get(key)
        if found is None:
            own = self.view.function_of(statement) == def_
            found = self._guards[key] = self.view.guards_of(statement) if own else []
        return found

    def ruled_out(self, statement: StmtKey, def_: DefKey, env: Env) -> bool:
        """Whether *def_* never runs *statement* by what *env* knows: one of its guards decided against the value the
        statement runs on."""
        for guard in self.guards(statement, def_):
            answer = self._truth(self.view.expr_of(guard.test), env)
            if answer is not UNKNOWN and answer is not guard.runs_on:
                return True
        return False

    def arms_taken(self, def_: DefKey, at: StmtKey, env: Env) -> list[ArmKey]:
        """The arms of *def_*'s own ``if`` statements on lines above *at* (any nesting, today's rule) whose tests *env*
        decides: the body where it holds, the else where it does not."""
        found: list[ArmKey] = []
        for ref in self.view.stmts_of(def_):
            if ref.stmt_type != "If" or ref.key.line >= at.line:
                continue
            node = self.view._stmt(ref.key)
            assert isinstance(node, ast.If)
            answer = self._truth(self.view.expr_of(self.view._span(node.test)), env)
            if answer is True:
                found.append(ArmKey(ref.key, "body"))
            elif answer is False:
                found.append(ArmKey(ref.key, "orelse"))
        return found

    def _truth(self, x: E.Expr, env: Env) -> object:
        """Point's truth of *x*, its raised Reasons counted (decision 9)."""
        verdict = truth(x, None, env)
        for reason in verdict.why:
            if reason.rule == "raised":
                self.raised[reason.detail or "?"] += 1
        return verdict.value

    def params_tested(self, statement: StmtKey, def_: DefKey) -> list[str]:
        """*def_*'s parameters the guards of *statement* read, sorted: a Name one of the parameter's bindings in
        *def_* reaches -- its own, or a binding of its name again (Handed reads those) -- by the Name's bindings."""
        own = {param.name for param in self.view.params_of(def_)}
        found: set[str] = set()
        for guard in self.guards(statement, def_):
            for name in _names(self.view.expr_of(guard.test)):
                # A guard's test is the def's own code: the Name's bindings are the def's, of the parameter's name.
                if name.id in own and name.bindings:
                    found.add(name.id)
        return sorted(found)

    def display_shape(self, expr: Span) -> Optional[Shape]:
        """The Shape of a list, tuple or set display at *expr* with no starred item; None for anything else."""
        x = self.view.expr_of(expr)
        if isinstance(x, E.Container) and x.kind != "dict" and not any(_starred(one) for one in x.elts):
            return Shape(x.kind, len(x.elts))
        return None

    def display_element(self, expr: Span, steps: tuple[object, ...]) -> Optional[Span]:
        """The element of the display at *expr* that *steps* name (today's rules): an index into a list or tuple
        display with no starred item up to it, or a key of a dict display whose keys are all constants and hold it
        once; None where a step meets anything else."""
        x: E.Expr = self.view.expr_of(expr)
        for step in steps:
            index = isinstance(step, int) and not isinstance(step, bool)
            if isinstance(x, E.Container) and x.kind in ("list", "tuple") and index:
                assert isinstance(step, int)
                if step < 0 or step >= len(x.elts) or any(_starred(one) for one in x.elts[: step + 1]):
                    return None
                x = x.elts[step]
            elif isinstance(x, E.Container) and x.kind == "dict":
                assert x.keys is not None
                if any(not isinstance(key, E.Constant) for key in x.keys):
                    return None
                held = [
                    value
                    for key, value in zip(x.keys, x.elts, strict=True)
                    if isinstance(key, E.Constant) and key.value == step
                ]
                if len(held) != 1:
                    return None
                x = held[0]
            else:
                return None
        return x.span

    def expr_facts(self, expr: Span) -> Facts:
        x = self.view.expr_of(expr)
        if isinstance(x, E.Constant) or (isinstance(x, E.Other) and x.ast_type == "Constant"):
            kind = "constant"  # a complex literal too, as today's
        elif isinstance(x, E.Name):
            kind = "name"
        elif isinstance(x, E.Container) and x.kind != "dict":
            kind = "display"
        else:
            kind = "other"
        return Facts(E.render(x), kind, x.id if isinstance(x, E.Name) else None)


def _starred(x: E.Expr) -> bool:
    return isinstance(x, E.Other) and x.ast_type == "Starred"


def _names(x: object) -> list[E.Name]:
    """The Names in *x* outside Other, in order."""
    if isinstance(x, E.Name):
        return [x]
    if isinstance(x, E.Other):
        return []
    if isinstance(x, E.Keyword):
        return _names(x.value)
    found: list[E.Name] = []
    for name in getattr(x, "__slots__", ()):
        value = getattr(x, name)
        for one in value if isinstance(value, tuple) else (value,):
            if isinstance(one, E.Hole):
                found.extend(_names(one.value))
            elif isinstance(one, (E.Keyword, *E.NODES)):
                found.extend(_names(one))
    return found
