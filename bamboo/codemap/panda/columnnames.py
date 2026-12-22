"""The names a computed column may have (M3 row 3, plan_row3 d1, R1642): what the code may write at a hole of a SET's
column place (``f",{key}=:{key}"``), read off the pin's sources and the CallSites.

- :meth:`ColumnNames.names`, a text: a constant, a text joined of texts, a name by the bindings reaching it -- what it
  is assigned, a parameter over every caller, a loop's element.  A test on the same binding narrows it: ``if key in
  ["corruptedFiles"]: continue`` above the read, ``if name not in valid: return``.
- :meth:`ColumnNames.iterated`, what a loop over an expression gives: a dict's keys, a list's elements -- of a display,
  a local container, a parameter's, the one a call returns, a value of a container (``counts[dataset_id]``).

The answer is a may-set.  A container is read without order: every key stored anywhere in the function counts, every
item a callee puts into the parameter it is handed as, every one a second name of it takes.  So a run may write fewer.

Fail closed.  Each use of a container is on a positive list; any other -- stored on an object, handed to a call that is
open or outside the corpus, a method not listed -- opens the answer at its place (:attr:`Names.open`), as does a
parameter whose caller list is not whole.  An open answer keeps the names found; it never says they are all."""

from __future__ import annotations

import ast
import builtins
import re
import string
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional, Union

from bamboo.codemap.core.flowview import ViewError
from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span
from bamboo.codemap.sql.statement import Statement

#: Methods that read a container and put nothing into it, and those that only take out.
_READS = frozenset({"items", "keys", "values", "get", "copy", "index", "count"})
_REMOVES = frozenset({"pop", "popitem", "clear", "remove", "discard"})
#: Builtins that read a container they are handed and keep nothing of it, and those giving its items in some order.
_BUILTIN_READS = frozenset({"len", "str", "repr", "bool", "any", "all", "min", "max", "sum", "isinstance", "print"})
_SAME_ITEMS = frozenset({"list", "tuple", "set", "sorted", "reversed", "frozenset", "iter"})
#: Texts one joined text may have, at most; past it the text is open.
TEXTS_CAP = 4096

#: What a container's sources and uses say of its kind, each with how many values above the items asked about it sits.
#: A loop over a dict gives its keys, over a list its elements: so a store under a subscript puts in its key or its
#: value, and a loop over the holder of the container asked about hands the container on or not.
_LISTED, _KEYED, _WALKED = "listed", "keyed", "walked"
#: A use that hands the container back to the caller, whole or inside a tuple: a callee doing so gives its caller a
#: second name of what it was handed.
_GIVEN, _GIVEN_IN = "given", "given in"
_SET_PART = re.compile(r"\bset\b(.*?)(\bwhere\b|$)", re.I | re.S)  # sqlwrites' reading of a SET

Path = tuple[None, ...]  # how many values down the container asked about sits: ``d[k]`` of d is one


@dataclass(frozen=True)
class Names:
    """The texts found, and where the answer is *open*: (place, why)."""

    names: frozenset[str] = frozenset()
    open: tuple[tuple[str, str], ...] = ()
    kinds: frozenset[tuple[str, int]] = frozenset()

    def __or__(self, other: Names) -> Names:
        return Names(self.names | other.names, tuple(dict.fromkeys(self.open + other.open)), self.kinds | other.kinds)

    @property
    def closed(self) -> bool:
        return not self.open


NONE = Names()


class ColumnNames:
    """The reader over one build's or one dump's views: *view*, a FlowView; *calls_from*, a scope's CallSites;
    *callers_of*, the calls into a definition (:class:`bamboo.codemap.core.view.Sites`)."""

    def __init__(self, view: Any, calls_from: Callable[[Any], list[Any]], callers_of: Callable[[DefKey], Any]) -> None:
        self.view = view
        self.calls_from = calls_from
        self.callers_of = callers_of
        self._held: dict[Any, Names] = {}
        self._running: set[Any] = set()

    # --- a statement's column holes ---

    def of_statement(self, statement: Statement) -> Optional[Names]:
        """The names the column holes of *statement*'s SET may write; None where it has none.  Each hole is found in the
        source by the literal the text goes on with (``=...``), whose place the text's pieces say."""
        out: Optional[Names] = None
        for hole in _column_holes(statement):
            try:
                got = self._hole(hole)
            except ViewError as error:
                got = Names(open=(("", f"a source the view does not read: {error}"),))
            out = got if out is None else out | got
        return out

    def _hole(self, hole: _Hole) -> Names:
        """What the source of the literal after *hole* puts before it: every text part it stands after there."""
        if hole.written is None:
            return Names(open=(("", "a hole whose source is not said"),))
        try:
            node: ast.AST = self.view._stmt(hole.written)
        except ViewError:
            node = self.view._expr(hole.written)
        out: Optional[Names] = None
        for lead, part, after in _named_parts(node):
            if not hole.before.endswith(lead) or not (after.startswith(hole.after) or hole.after.startswith(after)):
                continue  # another text of the same statement
            read = self.names(part) if part is not None else self._stop(node, "a column's text not read")
            got = Names(frozenset(lead + one for one in read.names), read.open)
            out = got if out is None else out | got
        return out if out is not None else self._stop(node, "no column's text found in its source")

    # --- a text ---

    def names(self, node: ast.expr) -> Names:
        """The texts *node* may be, as a text holds them (``None`` is "None")."""
        parts = _parts(node)
        if parts is not None:
            return self._joined(parts, node)
        if isinstance(node, ast.Constant):
            return Names(frozenset({str(node.value)}))
        if isinstance(node, ast.IfExp):
            return self.names(node.body) | self.names(node.orelse)
        if isinstance(node, ast.Name):
            return self._narrowed(node, self._once(("name", self.view._span(node)), lambda: self._bound(node)))
        return self._stop(node, f"a text not read: {type(node).__name__}")

    def _joined(self, parts: list[Union[str, ast.expr, None]], node: ast.AST) -> Names:
        out, opened = {""}, Names()
        for part in parts:
            if part is None:
                return self._stop(node, "a text's part not read")
            got = Names(frozenset({part})) if isinstance(part, str) else self.names(part)
            opened |= Names(open=got.open)
            out = {one + other for one in out for other in got.names}
            if len(out) > TEXTS_CAP:
                return self._stop(node, "too many texts")
        return Names(frozenset(out), opened.open)

    def _bound(self, node: ast.Name) -> Names:
        bindings = self._bindings(node)
        if not bindings:
            return self._stop(node, "a name its scope does not bind")
        out = NONE
        for one in sorted(bindings, key=lambda each: (each.stmt.line, each.stmt.col)):
            value = self.view.value_of(one)
            if isinstance(value, Span):
                out |= self.names(self.view._expr(value))
            elif value.kind == "parameter":
                out |= self._parameter(self._scope(node), one.name, node, self.names)
            elif value.kind == "loop-target" and value.steps is not None:
                out |= self.iterated(self.view._expr(value.value), value.steps)
            else:
                out |= self._stop(node, f"a binding not read: {value.kind}")
        return out

    def _bindings(self, node: ast.Name) -> frozenset[Binding]:
        """The bindings of its scope reaching the read *node*; none where the scope stop says they are not read."""
        span = self.view._span(node)
        if self.view.name_stop(span) is not None:
            return frozenset()
        read = self.view.expr_of(span)
        held = [getattr(read, "binding", None), *(getattr(read, "bindings", None) or ())]
        return frozenset(one for one in held if one is not None)

    def _parameter(self, scope: Any, name: str, node: ast.AST, read: Callable[[ast.expr], Names]) -> Names:
        """What every caller hands *scope*'s parameter *name*, or its default; open where the list is not whole."""
        if not isinstance(scope, DefKey):
            return self._stop(node, "a parameter of no def")
        callers = self.callers_of(scope)
        out = NONE
        if not callers.complete or not callers.calls:
            why = ", ".join(callers.stops) or "none"
            out |= Names(open=((f"{scope.module.path}::{scope.qualname}", f"callers not every one: {why}"),))
        for caller in callers.calls:
            site = caller.site.site
            try:
                bound = self.view.arguments_at(site, scope, caller.via, launched=caller.launched).get(name)
            except ViewError:
                bound = None
            if bound is None or bound.expr is None:
                out |= Names(open=((_place(site.span), f"the argument {name} not read"),))
            else:
                out |= read(self.view._expr(bound.expr))
        return out

    # --- the tests a read runs under ---

    def _narrowed(self, node: ast.Name, held: Names) -> Names:
        """*held* cut by the tests the read runs under that compare the same name with constants.  The same name: the
        same bindings reach the test and the read, and none of them stands between the two, so no other value can."""
        mine = self._bindings(node)
        if not mine:
            return held
        span = self.view._span(node)
        for guard in self.view.guards_of(self.view.statement_of(span)):
            test = self.view._expr(guard.test)
            if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.left, ast.Name):
                continue
            if test.left.id != node.id or self._bindings(test.left) != mine:
                continue
            above, here = (guard.test.line, guard.test.col), (span.line, span.col)
            if any(above < (one.stmt.line, one.stmt.col) <= here for one in mine):
                continue
            operator, other = test.ops[0], test.comparators[0]
            if isinstance(operator, (ast.In, ast.NotIn)):
                listed = self.iterated(other, ())
                exact = isinstance(other, (ast.List, ast.Tuple, ast.Set)) and all(_is_text(one) for one in other.elts)
            elif isinstance(operator, (ast.Eq, ast.NotEq)) and isinstance(other, ast.Constant):
                listed, exact = self.names(other), _is_text(other)
            else:
                continue
            if isinstance(operator, (ast.In, ast.Eq)) == guard.runs_on:
                if listed.closed:  # one of the listed, whatever the callers hand
                    held = Names(listed.names if held.open else held.names & listed.names)
            elif exact:
                held = Names(held.names - listed.names, held.open)
        return held

    # --- what a loop over an expression gives ---

    def iterated(self, node: ast.expr, steps: tuple[int, ...] = ()) -> Names:
        """What a loop's target at *steps* of each element of *node* may be (``()``: the element itself)."""
        got = self._items(node, steps, ())
        for kind, level in got.kinds:
            if kind in (_KEYED, _WALKED) and (_LISTED, level) in got.kinds:
                got |= self._stop(node, "a list stored into by subscript, or whose elements a loop hands on")
        return Names(got.names, got.open)

    def _items(self, node: ast.expr, steps: tuple[int, ...], path: Path) -> Names:
        """The items of the container *node* gives, *path* values down."""
        if isinstance(node, ast.Constant) and node.value is None:
            return NONE  # a loop over None raises: no item
        if isinstance(node, ast.Dict):
            out = Names(kinds=frozenset({(_KEYED, len(path))}))
            for key, value in zip(node.keys, node.values, strict=True):
                if key is None:
                    out |= self._items(value, steps, path)
                elif path:
                    out |= self._items(value, steps, path[1:])
                else:
                    out |= self._key(key, steps)
            return out
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            out = Names(kinds=frozenset({(_LISTED, len(path))}))
            for one in node.elts:
                if isinstance(one, ast.Starred):
                    out |= self._items(one.value, steps, path)
                else:
                    out |= self._items(one, steps, path[1:]) if path else self._element(one, steps)
            return out
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            return self._items(node.value, steps, (None, *path))
        if isinstance(node, ast.IfExp):
            return self._items(node.body, steps, path) | self._items(node.orelse, steps, path)
        if isinstance(node, ast.BoolOp):
            out = NONE
            for one in node.values:
                out |= self._items(one, steps, path)
            return out
        if isinstance(node, ast.Name):
            scope = self._scope(node)
            return self._once(("items", scope, node.id, steps, path), lambda: self._variable(scope, node, steps, path))
        if isinstance(node, ast.Call):
            return self._called(node, steps, path)
        return self._stop(node, f"a container not read: {type(node).__name__}")

    def _called(self, node: ast.Call, steps: tuple[int, ...], path: Path) -> Names:
        if isinstance(node.func, ast.Name) and self._builtin(node.func):
            if node.func.id in ("dict", "list", "set", "tuple") and not node.args and not node.keywords:
                return NONE
            if node.func.id in _SAME_ITEMS and len(node.args) == 1 and all(one.arg == "key" for one in node.keywords):
                got, level = self._items(node.args[0], steps, path), len(path)
                if path and (_KEYED, level) in got.kinds:
                    return self._stop(node, "a dict's keys taken for its values")
                # a new list of the same items: a store under its subscript is an element's
                kinds = {one for one in got.kinds if one[1] != level} | {(_LISTED, level)}
                return Names(got.names, got.open, frozenset(kinds))
        if isinstance(node.func, ast.Attribute) and not node.args and not node.keywords:
            if node.func.attr == "items" and steps[:1] == (0,) and not path:
                return self._items(node.func.value, steps[1:], path)
            if node.func.attr in ("keys", "copy") and (not path or node.func.attr == "copy"):
                return self._items(node.func.value, steps, path)
        return self._returned(node, (), steps, path)

    def _key(self, key: ast.expr, steps: tuple[int, ...]) -> Names:
        return self.names(key) if steps == () else self._stop(key, "a dict's key unpacked")

    def _element(self, node: ast.expr, steps: tuple[int, ...]) -> Names:
        for index in steps:
            if not isinstance(node, (ast.Tuple, ast.List)) or index >= len(node.elts) or any(
                    isinstance(one, ast.Starred) for one in node.elts[: index + 1]):  # fmt: skip
                return self._stop(node, "an element of another shape")
            node = node.elts[index]
        return self.names(node)

    def _returned(self, call: ast.Call, places: tuple[int, ...], steps: tuple[int, ...], path: Path) -> Names:
        """The items of what *call* returns, at *places* of a returned tuple."""
        out = NONE
        for outcome in self._outcomes(call):
            if outcome is None or outcome.open is not None or outcome.closed is not None or not outcome.targets:
                out |= self._stop(call, "a call not read")
                continue
            for target in outcome.targets:
                node = self.view.node_of(target.def_)
                if not isinstance(node, ast.FunctionDef) or not _gives_its_returns(node) or target.mode != "inline":
                    out |= self._stop(call, f"what {target.def_.qualname} gives back is not read")
                    continue
                for one in self.view.returns_of(target.def_):
                    value = self.view._expr(one.value) if one.value is not None else None
                    for index in places:
                        if value is None or not isinstance(value, ast.Tuple) or index >= len(value.elts) or any(
                                isinstance(each, ast.Starred) for each in value.elts[: index + 1]):  # fmt: skip
                            out |= self._stop(value or call, "a return of another shape")
                            value = None
                            break
                        value = value.elts[index]
                    if value is not None:
                        out |= self._items(value, steps, path)
        return out

    def _outcomes(self, call: ast.Call) -> list[Any]:
        """The call's outcomes by its record; ``[None]`` where it has not exactly one."""
        site = SiteKey(self.view._span(call), "call")
        found = [one for one in self.calls_from(self._scope(call)) if one.site == site]
        return list(found[0].outcomes) or [None] if len(found) == 1 else [None]

    # --- a local container: its bindings, and every use of its name ---

    def _variable(self, scope: Any, node: ast.Name, steps: tuple[int, ...], path: Path) -> Names:
        name = node.id
        bindings = [one.binding for one in self.view.bindings_of(scope) if one.binding.name == name]
        if not bindings or (isinstance(scope, DefKey) and self.view.rebinds_nonlocal(scope, name)):
            return self._stop(node, "a name its scope does not bind, or another scope rebinds")
        out = NONE
        for one in bindings:
            value = self.view.value_of(one)
            if isinstance(value, Span):
                out |= self._items(self.view._expr(value), steps, path)
            elif value.kind == "parameter":
                out |= self._parameter(scope, name, node, lambda given: self._items(given, steps, path))
            elif value.kind == "unpacked" and value.steps is not None and value.value is not None:
                given = self.view._expr(value.value)
                out |= (self._returned(given, value.steps, steps, path) if isinstance(given, ast.Call)
                        else self._stop(given, "an unpacked value"))  # fmt: skip
            elif value.kind != "annotated-only":
                out |= self._stop(node, f"a binding not read: {value.kind}")
        return out | self._uses(self.view._scope_node(scope), name, steps, path)

    def _uses(self, func: ast.AST, name: str, steps: tuple[int, ...], path: Path) -> Names:
        """What every use of *name* in *func* puts into the container it names; a nested scope's own name of it is
        another."""
        out = NONE
        for use in ast.walk(func):
            if not isinstance(use, ast.Name) or use.id != name:
                continue
            up = getattr(use, "parent", None)
            if isinstance(up, ast.AugAssign) and up.target is use:
                out |= self._stop(up, "a container added to by an operator")
            elif isinstance(use.ctx, ast.Load) and not self._another(use, func):
                out |= self._use(use, func, steps, path)
        return out

    def _another(self, use: ast.Name, func: ast.AST) -> bool:
        scope = self.view._enclosing_scope(use)
        while scope is not func and not isinstance(scope, ast.Module):
            if any(one.binding.name == use.id for one in self.view.bindings_of(self.view._scope_key(scope))):
                return True
            scope = self.view._enclosing_scope(scope)
        return False

    def _use(self, use: ast.expr, func: ast.AST, steps: tuple[int, ...], path: Path) -> Names:
        """What the use *use* of a container puts into it, or into a value of it *path* down."""
        up: Any = getattr(use, "parent", None)
        if isinstance(up, ast.Subscript) and up.value is use:
            return self._subscript(up, func, steps, path)
        if isinstance(up, ast.Attribute) and up.value is use:
            return self._method(up, steps, path)
        if isinstance(up, ast.Call) and up.func is not use:
            if isinstance(up.func, ast.Name) and self._builtin(up.func):
                if up.func.id in _BUILTIN_READS:
                    return NONE
                if up.func.id in _SAME_ITEMS:
                    return self._walked(path)
            return self._handed(use, up, func, steps, path)
        holder: Any = getattr(up, "parent", None)
        if isinstance(up, ast.keyword) and up.arg is not None and isinstance(holder, ast.Call):
            return self._handed(use, holder, func, steps, path)
        if isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)) and up.iter is use:
            return self._walked(path)
        if isinstance(up, (ast.Compare, ast.FormattedValue, ast.Expr, ast.Delete)) or _is_test(use):
            return NONE
        kind = _GIVEN if isinstance(up, ast.Return) else _GIVEN_IN
        while isinstance(up, ast.Tuple) and isinstance(holder, (ast.Tuple, ast.Return)):
            up, holder = holder, getattr(holder, "parent", None)
        if isinstance(up, ast.Return) and self.view._enclosing_scope(up) is func:
            # handed back: what the caller puts in, the caller's own uses of the call's value say
            return Names(kinds=frozenset({(kind, len(path))}))
        if isinstance(up, (ast.Assign, ast.AnnAssign)) and up.value is use:
            targets = up.targets if isinstance(up, ast.Assign) else [up.target]
            seconds = [target.id for target in targets if isinstance(target, ast.Name)]
            if len(seconds) == len(targets):
                out = NONE  # a second name of it: what that name's uses put in
                for second in seconds:
                    out |= self._inside(func, second, steps, path)
                return out
        return self._stop(use, f"a use not read: {type(up).__name__}")

    @staticmethod
    def _walked(path: Path) -> Names:
        """A loop over the container asked about reads it; over the holder of it, it hands a list's elements on and only
        a dict's keys."""
        return Names(kinds=frozenset({(_WALKED, len(path))})) if path else NONE

    def _subscript(self, up: ast.Subscript, func: ast.AST, steps: tuple[int, ...], path: Path) -> Names:
        if isinstance(up.ctx, ast.Del):
            return NONE
        if isinstance(up.ctx, ast.Load):
            # a value taken: what is done with it puts nothing into the container itself, only into the value
            return self._use(up, func, steps, path[1:]) if path else NONE
        if not path:
            return self._key(up.slice, steps) | Names(kinds=frozenset({(_KEYED, 0)}))
        stored = getattr(up, "parent", None)
        if isinstance(stored, (ast.Assign, ast.AnnAssign)) and stored.value is not None:
            return self._items(stored.value, steps, path[1:])
        return self._stop(up, "a value stored otherwise")

    def _method(self, up: ast.Attribute, steps: tuple[int, ...], path: Path) -> Names:
        call = getattr(up, "parent", None)
        if not isinstance(call, ast.Call) or call.func is not up:
            return self._stop(up, "a method taken as a value")
        if up.attr in _REMOVES or up.attr == "keys" or (up.attr in _READS and not path):
            return NONE
        if any(isinstance(one, ast.Starred) for one in call.args) or call.keywords:
            return self._stop(up, f"a method's arguments not read: {up.attr}")
        if up.attr in ("update", "extend") and len(call.args) == 1:
            return self._items(call.args[0], steps, path)
        if up.attr == "setdefault" and call.args and not path:
            return self._key(call.args[0], steps) | Names(kinds=frozenset({(_KEYED, 0)}))
        if up.attr in ("append", "add") and len(call.args) == 1:
            return self._items(call.args[0], steps, path[1:]) if path else self._element(call.args[0], steps)
        return self._stop(up, f"a method not read: {up.attr}")

    def _handed(self, use: ast.expr, call: ast.Call, func: ast.AST, steps: tuple[int, ...], path: Path) -> Names:
        """The container handed to *call*, in *func*: what each callee puts into the parameter it comes in as, and,
        where a callee gives it back, what the uses of the call's value do."""
        site, mine, out = SiteKey(self.view._span(call), "call"), self.view._span(use), NONE
        for outcome in self._outcomes(call):
            if outcome is None or outcome.open is not None or not outcome.targets:
                out |= self._stop(call, "handed to a call not read")
                continue
            for target in outcome.targets:
                try:
                    bound = self.view.arguments_at(site, target.def_, target.via)
                except ViewError:
                    bound = {}
                params = [name for name, one in bound.items() if one.expr == mine]
                if len(params) != 1:
                    out |= self._stop(call, f"handed to {target.def_.qualname}, not as one parameter")
                    continue
                got, level = self._inside(self.view.node_of(target.def_), params[0], steps, path), len(path)
                out |= Names(got.names, got.open, got.kinds - {(_GIVEN, level), (_GIVEN_IN, level)})
                if (_GIVEN, level) in got.kinds:
                    out |= self._use(call, func, steps, path)
                if (_GIVEN_IN, level) in got.kinds and not isinstance(getattr(call, "parent", None), ast.Expr):
                    out |= self._stop(call, f"given back by {target.def_.qualname} inside a tuple")
        return out

    def _inside(self, func: ast.AST, name: str, steps: tuple[int, ...], path: Path) -> Names:
        """What *func*'s uses of *name* put into the container it is, by another name or as a parameter."""
        return self._once(("inside", self.view._span(func), name, steps, path),
                          lambda: self._uses(func, name, steps, path))  # fmt: skip

    # --- helpers ---

    def _builtin(self, node: ast.Name) -> bool:
        """Whether *node* is Python's builtin: no scope around it, nor its module, binds the name."""
        if not hasattr(builtins, node.id):
            return False
        scope: ast.AST = self.view._enclosing_scope(node)
        while True:
            held = () if isinstance(scope, ast.ClassDef) else self.view.bindings_of(self.view._scope_key(scope))
            if any(one.binding.name == node.id for one in held):
                return False
            if isinstance(scope, ast.Module):
                return True
            scope = self.view._enclosing_scope(scope)

    def _scope(self, node: ast.AST) -> Any:
        return self.view._scope_key(self.view._enclosing_scope(node))

    def _stop(self, node: ast.AST, why: str) -> Names:
        return Names(open=((_place(self.view._span(node)), why),))

    def _once(self, key: Any, read: Callable[[], Names]) -> Names:
        """*read*'s answer, once per *key*.  A question met again while it is being read adds nothing: the sets grow
        only from what the first reading of it finds.  What is read inside such a round is not kept."""
        if key in self._held:
            return self._held[key]
        if key in self._running:
            return NONE
        self._running.add(key)
        try:
            got = read()
        finally:
            self._running.discard(key)
        if not self._running:
            self._held[key] = got
        return got


def _place(span: Span) -> str:
    return f"{span.module.path}:{span.line}"


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_test(node: ast.expr) -> bool:
    """Whether *node* is only asked for its truth: the test of an ``if`` / ``while`` / ``assert``, under ``not`` too."""
    up: Any = getattr(node, "parent", None)
    while isinstance(up, ast.BoolOp) or (isinstance(up, ast.UnaryOp) and isinstance(up.op, ast.Not)):
        if isinstance(up, ast.UnaryOp):
            return True
        node, up = up, getattr(up, "parent", None)
    return isinstance(up, (ast.If, ast.While, ast.Assert, ast.IfExp)) and up.test is node


def _gives_its_returns(node: ast.FunctionDef) -> bool:
    """Whether a call of *node* gives what its ``return`` s say: no constructor, no generator, and no decorator that may
    put another value in their place."""
    return (node.name not in ("__init__", "__new__")
            and not any(isinstance(one, (ast.Yield, ast.YieldFrom)) for one in ast.walk(node))
            and all(isinstance(one, ast.Name) and one.id in ("staticmethod", "classmethod")
                    for one in node.decorator_list))  # fmt: skip


def _parts(node: ast.AST) -> Optional[list[Union[str, ast.expr, None]]]:
    """The parts of a joined text in order, a literal as its text, None for a part not read (a conversion, a format
    spec); None where *node* joins nothing: an f-string, a ``+``, ``"...".format(...)``."""
    if isinstance(node, ast.JoinedStr):
        out: list[Union[str, ast.expr, None]] = []
        for one in node.values:
            if isinstance(one, ast.FormattedValue):
                out.append(one.value if one.conversion == -1 and one.format_spec is None else None)
            else:
                out.append(str(one.value) if isinstance(one, ast.Constant) else None)
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        sides: list[Union[str, ast.expr, None]] = []
        for side in (node.left, node.right):
            sides += _parts(side) or [str(side.value) if _is_text(side) and isinstance(side, ast.Constant) else side]
        return sides
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format"
            and _is_text(node.func.value) and isinstance(node.func.value, ast.Constant)):  # fmt: skip
        return _formatted(str(node.func.value.value), node)
    return None


def _formatted(text: str, call: ast.Call) -> list[Union[str, ast.expr, None]]:
    if any(isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords):
        return [None]
    named = {one.arg: one.value for one in call.keywords}
    out: list[Union[str, ast.expr, None]] = []
    try:
        pieces = list(string.Formatter().parse(text))
    except ValueError:
        return [None]
    for count, (literal, field, spec, conversion) in enumerate(pieces):
        if literal:
            out.append(literal)
        if field is None:
            continue
        place = field if field else str(sum(one[1] == "" for one in pieces[:count]))
        if spec or conversion:
            out.append(None)
        elif place.isdigit():
            out.append(call.args[int(place)] if int(place) < len(call.args) else None)
        else:
            out.append(named.get(place))
    return out


def _named_parts(node: ast.AST) -> list[tuple[str, Optional[ast.expr], str]]:
    """Each part of a text in *node* that a literal starting with ``=`` follows: the literal letters right before it
    (``merge`` of ``f"merge{key}=..."``), the part -- None where another computed one touches it --, and the literal."""
    found: list[tuple[str, Optional[ast.expr], str]] = []
    inner: set[int] = set()
    for one in ast.walk(node):
        parts = _parts(one) if id(one) not in inner else None
        if parts is None:
            continue
        inner.update(id(each) for each in ast.walk(one) if each is not one)
        for index, part in enumerate(parts[:-1]):
            after = parts[index + 1]
            if isinstance(part, str) or not isinstance(after, str) or not after.lstrip().startswith("="):
                continue
            before = parts[index - 1] if index else ""
            if isinstance(before, str):
                found.append((_lead(before), part, after))
            else:
                found.append(("", None, after))
    return found


def _lead(before: str) -> str:
    """The letters of a column's name right before a hole."""
    found = re.search(r"[\w$#]*\Z", before)
    return found.group(0) if found is not None else ""


@dataclass(frozen=True)
class _Hole:
    """A hole in a column's place: the text *before* it, the literal *after* it as the text holds it, and where that
    literal was *written* (None: the text's pieces do not say)."""

    before: str
    after: str
    written: Optional[Span]


def _column_holes(statement: Statement) -> list[_Hole]:
    text, part = statement.text, _SET_PART.search(statement.text)
    if statement.op != "update" or part is None:
        return []
    out = []
    for hole in statement.text_spans:
        if hole.kind != "hole" or not part.start(1) <= hole.at.start < part.end(1):
            continue
        if not text[hole.at.end :].lstrip().startswith("="):
            continue
        after = [one for one in statement.text_spans if one.kind == "literal" and one.at.start == hole.at.end]
        out.append(_Hole(text[: hole.at.start], text[after[0].at.start : after[0].at.end], after[0].span)
                   if len(after) == 1 else _Hole(text[: hole.at.start], "", None))  # fmt: skip
    return list({(_lead(one.before), one.after, one.written): one for one in out}.values())
