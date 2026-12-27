"""Whether a value put into an SQL text from outside the def that runs it can only be an SQL comment (keys v0.45.57).

PanDA ends its statements in a tracing comment (``comment = " /* DBProxy.f */"``), and a def may be handed it, or read it
off its module or its object.  The renderings (core.evaluator.renderings) read a def's own text, so such a value was a hole
that might add any condition, and the statement's WHERE was not read.  One question is asked of it here, however the
comment is made or handed on: can every value that may stand there only be a comment?

- Where the value was put is the logger walk's reading, one step of it (:class:`Origins`): the calls into the def, the
  stores of the module's name or of the object's attribute.  Two places that walk stops at are read: a name another
  module of the corpus is asked for (``from m import TAG``), and an attribute the class's body binds, where each binding
  that the instance-stores census marks is a plain assignment whose value is here.
- What an expression put there says is the renderings' own reading of it, which asks this question in turn.

A comment is blanks and closed ``/* ... */``, nothing else: a ``--`` runs to the line's end, past the value's own.  A value not
known is let stand inside a comment only, on the premise that it does not end it (movers.FILLED_STAYS); a tag not known never
is, as its own ``*/`` would.
"""

from __future__ import annotations

import ast
import re
from typing import Callable, Optional, Sequence, Union

from bamboo.codemap.core import census
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.calls import imports_of
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.declared import bound_in
from bamboo.codemap.core.evaluator.renderings import Hooks, renderings
from bamboo.codemap.core.flowview import ViewError
from bamboo.codemap.core.keys import Binding, DefKey, Module, SiteKey, Span
from bamboo.codemap.panda.loggerbuild import (
    DEPTH,
    OUTSIDE,
    WALKED_PAST,
    Reached,
    WrapsWalk,
)
from bamboo.codemap.panda.movers import FILLED_STAYS

#: How a hole and a part a loop repeats are written here, beside T.COMMENT.
_HOLE, _REPEAT = "\ue003", "\ue004"
_ONLY = re.compile(rf"(?:[^\S{T.COMMENT}{_HOLE}{_REPEAT}]|{T.COMMENT}|/\*(?:(?!\*/|/\*)[^{T.COMMENT}{_REPEAT}])*\*/)*")
#: How many questions one question may ask in turn.
_TURNS = 8


def only_comment(template: T.SqlTemplate) -> Optional[tuple[str, ...]]:
    """What it rests on that *template* is nothing but comments; None where it may hold anything else."""
    text = "".join(part.text if isinstance(part, T.Literal) else _HOLE if isinstance(part, T.Hole) else _REPEAT
                   for part in template.parts)  # fmt: skip
    if _ONLY.fullmatch(text) is None:
        return None
    rests = {one for part in template.parts if isinstance(part, T.Literal) for one in part.comment or ()}
    return tuple(sorted({*rests, *((FILLED_STAYS,) if _HOLE in text else ())}))


class Origins(WrapsWalk):
    """The logger walk, stopped one step from where it starts: :attr:`Reached.ends`, the expressions whose values may
    stand where it does."""

    def asked(self, value: Union[E.Expr, Binding]) -> Reached:
        """Where the values of *value* were put: a parameter's binding, or a name or an attribute read."""
        if isinstance(value, Binding):
            return self._binding(value, 0, frozenset())
        if isinstance(value, E.Name) and value.span is not None:
            return self._name(value, value.span, 0, frozenset())
        if isinstance(value, E.Attribute) and value.span is not None:
            return self._attribute(value, value.span, 0, frozenset())
        return Reached().stop(OUTSIDE)

    def _value(self, span: Span, depth: int, seen: frozenset) -> Reached:
        return Reached().stop(WALKED_PAST) if self.walked_past(span.module) else Reached(ends=[span])

    def _name(self, x: E.Name, span: Span, depth: int, seen: frozenset) -> Reached:
        reached = super()._name(x, span, depth, seen)
        return reached.stop(OUTSIDE) if reached.through_global and self._starred(span.module) else reached

    def _starred(self, module: Module) -> bool:
        """Whether *module* binds names it does not write (``from m import *``)."""
        tree = self.flow.index.trees.get(module)
        return tree is None or any(isinstance(node, ast.ImportFrom) and any(one.name == "*" for one in node.names)
                                   for node in ast.walk(tree))  # fmt: skip

    def _binding(self, binding: Binding, depth: int, seen: frozenset) -> Reached:
        value = self.flow.value_of(binding)
        if isinstance(value, Span) or value.kind != "imported":
            return super()._binding(binding, depth, seen)
        node = self.flow._stmt(binding.stmt)
        if not isinstance(node, ast.ImportFrom) or depth >= DEPTH:
            return Reached().stop(OUTSIDE)
        path, name = imports_of(binding.stmt.module.path, ast.Module([node], [])).get(binding.name, ("", ""))
        files = {f"{path.replace('.', '/')}{end}" for end in (".py", "/__init__.py")}
        there = [module for module in self.flow.index.trees if module.path in files]
        if not name or len(there) != 1 or there[0].path in self._rebound or self._starred(there[0]):
            return Reached().stop(OUTSIDE)
        found = self._module_bindings(there[0], name)
        reached = Reached(through_global=True)
        if not found:
            return reached.stop(OUTSIDE)  # a submodule, or a name put there by another module
        for one in found:
            reached.add(self._binding(one, depth + 1, seen))
        for stored in self._global_stores.get((there[0].path, name), []):
            reached.add(self._value(stored, depth, seen))
        return reached

    def _attribute(self, x: E.Attribute, span: Span, depth: int, seen: frozenset) -> Reached:
        return self._class_attribute(x, span) or super()._attribute(x, span, depth, seen)

    def _class_attribute(self, x: E.Attribute, span: Span) -> Optional[Reached]:
        """``self.<attr>`` where a class of the object's family binds it in its body and the census marks nothing else that may
        set it: the bodies' values and the methods' stores.  None where a body's binding is no plain assignment."""
        method = self._def_around(span)
        record = self.flow.index.records.get(method) if method is not None else None
        if method is None or record is None or record.cls is None or not isinstance(x.value, E.Name):
            return None
        params, holder = self.flow.params_of(method), x.value.span and self._bare_parameter(x.value.span)
        if not params or not holder or holder.name != params[0].name:
            return None
        family, marked = self.related(record.cls), self.instances
        if (marked.every_name or x.attr in marked.names
                or any(one in marked.classes or one in marked.unordered for one in family)):  # fmt: skip
            return None
        reached = Reached(through_attribute=True)
        for cls in family:
            values = _plainly_bound(self.flow.node_of(cls), x.attr)
            if values is None or len(values) != len(marked.pairs.get((cls, x.attr), ())):
                return None  # a binding of another form, or a mark that is no binding of the body
            reached.ends.extend(span_of(cls.module, one) for one in values)
            reached.ends.extend(self._stores(cls, x.attr))
        return reached if reached.ends else None


def _plainly_bound(cls: ast.AST, name: str) -> Optional[list[ast.expr]]:
    """The values that *cls*'s body gives *name*, each by an assignment to the bare name standing in the body itself; None
    where any binding of it there is of another form."""
    if not isinstance(cls, ast.ClassDef):
        return None
    given = {id(target): stmt.value for stmt in cls.body if isinstance(stmt, ast.Assign) for target in stmt.targets}
    values = [given.get(id(one)) for one in bound_in(cls).get(name, ())]
    return None if None in values else [one for one in values if one is not None]


class TagValues:
    """The question's answers over one build."""

    def __init__(self, origins: Origins, callees: Callable[[SiteKey], Sequence[tuple[DefKey, str]]]) -> None:
        self.origins, self.callees = origins, callees
        self._open: list[Union[Span, Binding]] = []
        #: The answers to the questions asked by no other: one asked in turn may be shut by one still open.
        self._said: dict[Union[Span, Binding], Optional[tuple[str, ...]]] = {}

    def only_comment(self, value: Union[E.Expr, Binding]) -> Optional[tuple[str, ...]]:
        """The premises it rests on that every value of *value* is only a comment; None where that is not shown."""
        key = value if isinstance(value, Binding) else value.span
        if key is None or key in self._open or len(self._open) >= _TURNS:
            return None
        if self._open:
            return self._asked(key, value)
        if key not in self._said:
            self._said[key] = self._asked(key, value)
        return self._said[key]

    def _asked(self, key: Union[Span, Binding], value: Union[E.Expr, Binding]) -> Optional[tuple[str, ...]]:
        self._open.append(key)
        try:
            reached = self.origins.asked(value)
            if reached.reasons or not reached.ends:
                return None
            rests = set(census.record_premises(reached.through_global, reached.through_callers, reached.through_attribute))
            for one in reached.ends:
                found = self._says(one)
                if found is None:
                    return None
                rests |= found
            return tuple(sorted(rests))
        except ViewError:
            return None
        finally:
            self._open.pop()

    def _says(self, span: Span) -> Optional[set[str]]:
        """The premises it rests on that the expression at *span* gives only comments."""
        flow = self.origins.flow
        run = flow.function_of(flow.statement_of(span))
        got = renderings(flow, span, Hooks(run, self.callees, only_comment=self.only_comment))  # type: ignore[arg-type]
        told = [only_comment(one) for one in got.templates]
        if not got.complete or not told or None in told:
            return None
        return {key for one in told for key in one or ()}
