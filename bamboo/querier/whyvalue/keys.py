"""The task's parameters in a def: which of their keys it, or a def it hands them to, may change, and what an expression
that reads one key gives today."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

from .panda import PARAMETERS
from .source import above_of, called_name, def_of, nodes, parent

if TYPE_CHECKING:
    from .pin import Pin

_CHANGES = frozenset(
    "append extend update pop setdefault insert remove clear sort popitem reverse add discard".split()
)
#: Builtins that give back only numbers or a text: every other shares what is inside.
_GIVES_PLAIN = frozenset(
    "int str float len bool isinstance round abs range any all print repr type".split()
)
_LOGS = ("dumps", "debug", "info", "warning", "error")
_ONLY_ASKS = (ast.Compare, ast.UnaryOp, ast.If, ast.While, ast.FormattedValue)


def _one_key(e: ast.expr) -> Optional[tuple[str, tuple[Any, ...], Any]]:
    """(the key, what is asked for under it, what to give where there is no such key) of an expression that reads the
    parameters by constants; the last is an Exception where there is none to give."""
    if isinstance(e, ast.Subscript):
        way: list[Any] = []
        on: ast.expr = e
        while isinstance(on, ast.Subscript) and isinstance(on.slice, ast.Constant):
            way.insert(0, on.slice.value)
            on = on.value
        if _is_parameters(on) and way and isinstance(way[0], str):
            return way[0], tuple(way[1:]), KeyError
    if (
        isinstance(e, ast.Call)
        and isinstance(e.func, ast.Attribute)
        and e.func.attr == "get"
    ):
        given = [a.value for a in e.args if isinstance(a, ast.Constant)]
        if (
            _is_parameters(e.func.value)
            and not e.keywords
            and len(given) == len(e.args)
            and len(given) in (1, 2)
        ):
            if isinstance(given[0], str):
                return given[0], (), given[1] if len(given) > 1 else None
    return None


def _is_parameters(e: ast.AST) -> bool:
    return isinstance(e, ast.Name) and e.id == PARAMETERS


class ParameterKeys:
    """changed: the keys that may be changed
    listed: whether all that is changed could be listed
    shared: what goes on under another name, as the way to it; None for a key not spelled
    """

    def __init__(self, pin: Pin, d: Any, k: Any) -> None:
        self.pin, self.d = pin, d
        self.changed: set[Any] = set()
        self.listed = True
        self.shared: set[tuple[Any, ...]] = set()
        seen = set()
        self._todo = [(d, k, PARAMETERS)]
        while self._todo:
            one = self._todo.pop()
            if (id(one[0]), one[2]) not in seen:
                seen.add((id(one[0]), one[2]))
                self._follow(*one)

    def read(
        self, e: Any, parameters: Optional[Mapping[str, Any]]
    ) -> Optional[tuple[str, Any]]:
        """(key, its value today) of an expression that reads one key that nothing here may change; None for any other."""
        if parameters is None or not self.listed:
            return None
        if (
            isinstance(e, ast.Compare)
            and len(e.ops) == 1
            and isinstance(e.ops[0], (ast.In, ast.NotIn))
        ):
            left = e.left.value if isinstance(e.left, ast.Constant) else None
            if (
                not _is_parameters(e.comparators[0])
                or not isinstance(left, str)
                or left in self.changed
            ):
                return None
            return left, (left in parameters) == isinstance(e.ops[0], ast.In)
        one = _one_key(e)
        if one is None or one[0] in self.changed:
            return None
        key, way, other = one
        try:
            value = parameters[key] if other is KeyError else parameters.get(key, other)
            for step in way:
                value = value[step]
        except (KeyError, IndexError, TypeError):
            return None
        return (
            None
            if self._may_differ(key, bool(way), value, parameters)
            else (key, value)
        )

    def _may_differ(
        self, key: str, deep: bool, value: Any, parameters: Mapping[str, Any]
    ) -> bool:
        """What goes on under another name can be changed there, where it is a list or a dict."""
        for start, *way in self.shared:
            if start not in (None, key):
                continue
            held: Any = parameters if start is None else parameters.get(key)
            try:
                for step in way:
                    held = held[step]
            except (KeyError, IndexError, TypeError):
                held = []
            if isinstance(held, (list, dict)) and (
                deep
                or isinstance(value, (list, dict))
                or start is None
                and isinstance(parameters.get(key), (list, dict))
            ):
                return True
        return False

    # --- where the name goes

    def _follow(self, d: Any, k: Any, name: str) -> None:
        for n in nodes(d):
            if not (isinstance(n, ast.Name) and n.id == name):
                continue
            if not isinstance(n.ctx, ast.Load):
                if d is self.d and not self._only_reads_in(d, k, n, name):
                    self.listed = False
                continue
            self._use(n, d, k)

    def _use(self, n: ast.Name, d: Any, k: Any) -> None:
        over: Any
        over, held, _ = above_of(n)
        beyond: Any = parent(over) if over is not None else None
        if isinstance(over, ast.keyword):
            over, held = beyond, "keywords"
        is_get = isinstance(over, ast.Attribute) and over.attr == "get"
        if isinstance(over, ast.Subscript) and held == "value":
            self._item(over, over.slice)
        elif is_get and isinstance(beyond, ast.Call) and beyond.func is over:
            self._item(beyond, beyond.args[0] if beyond.args else None)
        elif isinstance(over, ast.Attribute):
            self._method(over, beyond)
        elif isinstance(over, ast.Call) and held != "func":
            self._handed(n, over, k)
        elif isinstance(over, ast.Return):
            self.listed = self.listed and d is self.d
        elif not isinstance(over, (*_ONLY_ASKS, ast.For)):
            self.listed = False  # another name of the same dict

    def _item(self, item: ast.expr, key: Optional[ast.expr]) -> None:
        name = key.value if isinstance(key, ast.Constant) else None
        top: Any = item
        while isinstance(parent(top), ast.Subscript) and above_of(top)[1] == "value":
            top = parent(top)
        over, held, _ = above_of(top)
        if (
            isinstance(top, ast.Subscript)
            and not isinstance(top.ctx, ast.Load)
            or isinstance(over, ast.AugAssign)
            and held == "target"
            or isinstance(over, ast.Attribute)
            and over.attr in _CHANGES
        ):
            if name is None:
                self.listed = False
            else:
                self.changed.add(name)
            return
        plain = (
            isinstance(over, (*_ONLY_ASKS, ast.Expr))
            or isinstance(over, ast.Attribute)
            and over.attr not in ("values", "items", "get", "copy")
            or isinstance(over, ast.Call)
            and isinstance(over.func, ast.Name)
            and over.func.id in _GIVES_PLAIN
        )
        if not plain:  # what is under the key goes on under another name
            way: list[Any] = []
            while top is not item:
                way.insert(
                    0, top.slice.value if isinstance(top.slice, ast.Constant) else None
                )
                top = top.value
            self.shared.add((name, *way))

    def _method(self, of: ast.Attribute, call: Any) -> None:
        spelled = (
            isinstance(call, ast.Call)
            and call.args
            and isinstance(call.args[0], ast.Constant)
        )
        if of.attr in ("pop", "setdefault") and spelled:
            self.changed.add(call.args[0].value)
        elif of.attr in ("values", "items", "copy"):
            self.shared.add((None,))
        elif of.attr != "keys":
            self.listed = False

    def _handed(self, n: ast.Name, call: ast.Call, k: Any) -> None:
        name = called_name(call)
        if isinstance(call.func, ast.Name) and name in _GIVES_PLAIN or name in _LOGS:
            return
        calls = self.pin.calls
        to = calls.called_by(k, call)
        for one in to:
            d = calls.node(one)
            if d is None or any(isinstance(a, ast.Starred) for a in call.args):
                self.listed = False
                return
            has = [a.arg for a in d.args.args]
            skips = int(calls.first_argument_is_python_s(call, has))
            into = [w.arg for w in call.keywords if w.value is n]
            into += [
                has[i + skips]
                for i, a in enumerate(call.args)
                if a is n and i + skips < len(has)
            ]
            if len(into) != 1 or into[0] is None:
                self.listed = False
                return
            self._todo.append((d, one, into[0]))
        if not to:
            self.listed = False

    def _only_reads_in(self, d: Any, k: Any, n: ast.Name, name: str) -> bool:
        """This store of the name only reads the parameters in: None, the decoded text of them, or what a def gives back that
        was handed them and gives back that very dict."""
        top: Any = n
        while isinstance(parent(top), (ast.Tuple, ast.List)):
            top = parent(top)
        put = parent(top)
        value = put.value if isinstance(put, (ast.Assign, ast.AnnAssign)) else None
        if isinstance(value, ast.Constant):
            return value.value is None and top is n
        if not isinstance(value, ast.Call):
            return False
        if top is n:
            return called_name(value) in ("loads", "decodeJSON")
        to = self.pin.calls.called_by(k, value)
        if n not in top.elts or not to:
            return False
        return all(self._gives_it_back(one, top.elts.index(n), name) for one in to)

    def _gives_it_back(self, k: Any, place: int, name: str) -> bool:
        d = self.pin.calls.node(k)
        if d is None:
            return False
        for n in nodes(d):
            if isinstance(n, ast.Return) and n.value is not None and def_of(n) is d:
                several = n.value.elts if isinstance(n.value, ast.Tuple) else []
                one = several[place] if place < len(several) else None
                same = isinstance(one, ast.Name) and one.id == name
                if not same and not (
                    isinstance(one, ast.Constant) and one.value is None
                ):
                    return False
            if (
                isinstance(n, ast.Name)
                and n.id == name
                and not isinstance(n.ctx, ast.Load)
            ):
                if not self._only_reads_in(d, k, n, name):
                    return False
        return True
