"""The inputs of a formula as it stands at a line, each with where its value comes from.

Nothing is guessed: what is not at hand is :data:`NO`, with why, and with where to look on.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from typing import Any, NamedTuple, Optional

from .line import Line, combined, may_change
from .panda import PARAMETERS, Told, is_module_or_class
from .pin import SPECS, is_builtin
from .source import READS, called_name, last_set, nodes, parameters, parent

#: The row as it was written shows it, and nothing between the line and the write may have put it.
THEN = "then"
#: The print before this one shows it.
BEFORE = "before"
#: The task, the site or the parameters as they are now.
TODAY = "today"
#: Fixed in the source.
CODE = "code"
#: Not to be had.
NO = "no"

#: How many names deep an input is followed.
DEEP = 6
#: How many lines, or callers, are named.
NAMED = 8
_CUT = "the row keeps it cut or in another form"
_PUTS_MORE = (
    "append",
    "extend",
    "insert",
    "update",
    "add",
    "pop",
    "setdefault",
    "sort",
    "remove",
)


class Input(NamedTuple):
    what: str
    mark: str
    value: Any  #: for NO, why
    more: tuple[str, ...] = ()


def inputs_of(
    line: Line, e: ast.AST, at: int, before: Optional[Mapping[str, Any]]
) -> list[Input]:
    """before: the row as the print before this one showed it"""
    found = _Inputs(line, before)
    found.go(e, at, 0)
    return list({(one.what, one.mark): one for one in found.found}.values())


def as_kept(value: Any, held: list[Any]) -> tuple[str, ...]:
    """What to say beside a value of the row: it is as the database keeps it, the thing in memory may have held another."""
    odd = [
        repr(h)
        for h in held
        if (h is None or isinstance(h, str) and h in ("", "NULL"))
        and repr(h) != repr(value)
    ]
    said = []
    if odd:
        said.append("in memory it may have been " + " or ".join(dict.fromkeys(odd)))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if any(isinstance(h, float) and h != value for h in held):
            said.append("a fraction may have been rounded")
    return (f"as the DB keeps it: {'; '.join(said)}",) if said else ()


def _several(said: list[str]) -> str:
    return "; ".join(said[:NAMED]) + (
        f" ... {len(said)} in all" if len(said) > NAMED else ""
    )


def where_put(d: Any, name: str) -> tuple[str, ...]:
    """Where the def puts the name or may change it, for whoever looks further."""
    found: dict[int, ast.AST] = {}
    for n in nodes(d):
        if isinstance(n, ast.ExceptHandler) and n.name == name:
            found[n.lineno] = n
        if not (isinstance(n, ast.Name) and n.id == name):
            continue
        over = parent(n)
        changes = (
            isinstance(over, ast.Subscript)
            and not isinstance(over.ctx, ast.Load)
            or isinstance(over, ast.Attribute)
            and over.attr in _PUTS_MORE
        )
        if isinstance(n.ctx, ast.Load) and not changes:
            continue
        top: Optional[ast.AST] = n
        while top is not None and not isinstance(
            top, (ast.stmt, ast.comprehension, ast.ExceptHandler)
        ):
            top = parent(top)
        if top is not None:
            found[n.lineno] = top
    lines = [
        f"{at}: {ast.unparse(one).partition(chr(10))[0][:160]}"
        for at, one in sorted(found.items())
    ]
    return (f"where: {_several(lines)}",)


def who_hands(line: Line, name: str) -> tuple[str, ...]:
    """What each caller known to the map hands for this name."""
    said: tuple[str, ...] = line.pin.once(
        ("who hands", line.k, name), lambda: (_who_hands(line, name),)
    )
    return said


def _who_hands(line: Line, name: str) -> str:
    calls, k = line.pin.calls, line.k
    if k is None:
        return "callers: none known to the map"
    said = []
    for by, at in calls.callers.get(k, ()):
        for n in nodes(line.pin.source.tree(by.path)):
            if (
                isinstance(n, ast.Call)
                and n.lineno <= at <= (n.end_lineno or 0)
                and called_name(n) == k.last
            ):
                said.append(
                    f"{by.path.split('/')[-1]}:{n.lineno}: {_handed(line, n, name)}"
                )
    said = list(dict.fromkeys(said))
    return f"callers: {_several(said) if said else 'none known to the map'}"


def _handed(line: Line, call: ast.Call, name: str) -> str:
    a = line.d.args
    has = [x.arg for x in a.args]
    given = next((k.value for k in call.keywords if k.arg == name), None)
    if (
        given is None
        and any(k.arg is None for k in call.keywords)
        or any(isinstance(x, ast.Starred) for x in call.args)
    ):
        return "(handed in a bundle)"
    if given is None and name in has:
        place = has.index(name) - int(
            line.pin.calls.first_argument_is_python_s(call, has)
        )
        if 0 <= place < len(call.args):
            given = call.args[place]
    if given is not None:
        return ast.unparse(given)[:100]
    defaults = dict(zip(has[len(has) - len(a.defaults) :], a.defaults, strict=False))
    defaults |= {
        x.arg: v
        for x, v in zip(a.kwonlyargs, a.kw_defaults, strict=False)
        if v is not None
    }
    return "left out" + (
        f", so {ast.unparse(defaults[name])[:60]}" if name in defaults else ""
    )


class _Inputs:
    def __init__(self, line: Line, before: Optional[Mapping[str, Any]]) -> None:
        self.line, self.rows, self.before = line, line.rows, before or {}
        self.found: list[Input] = []

    def _add(
        self, what: str, mark: str, value: Any, more: tuple[str, ...] = ()
    ) -> None:
        self.found.append(Input(what, mark, value, more))

    def go(self, e: Any, at: int, deep: int) -> None:
        if isinstance(e, ast.Constant):
            return
        key = self.line.keys.read(e, self.rows.parameters)
        if key is not None:
            self._add(ast.unparse(e), TODAY, key[1])
        elif isinstance(e, ast.Subscript) and self._parameter(e):
            pass
        elif isinstance(e, ast.Name):
            self._name(e, at, deep)
        elif isinstance(e, ast.Attribute):
            self._attribute(e, at, deep)
        elif isinstance(e, ast.Call):
            self._call(e, at, deep)
        elif isinstance(
            e, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp, ast.Lambda)
        ):
            self._add(ast.unparse(e)[:120], NO, "gone over in a loop")
        else:
            for x in ast.iter_child_nodes(e):
                if isinstance(x, (ast.expr, ast.keyword)):
                    self.go(x.value if isinstance(x, ast.keyword) else x, at, deep)

    def _parameter(self, e: ast.Subscript) -> bool:
        """A key of the parameters that cannot be told."""
        keys, held = self.line.keys, self.rows.parameters
        if (
            ast.unparse(e.value) != PARAMETERS
            or not isinstance(e.slice, ast.Constant)
            or held is None
            or not keys.listed
        ):
            return False
        changed = e.slice.value in keys.changed or e.slice.value in held
        why = (
            "may be changed in this def, or in one it is handed to"
            if changed
            else "the parameters of today have no such key"
        )
        self._add(ast.unparse(e), NO, why)
        return True

    def _name(self, e: ast.Name, at: int, deep: int) -> None:
        line, name = self.line, e.id
        if name == line.thing or line.types.get(name) in SPECS:
            self._add(name, NO, "the whole thing is handed on")
            return
        if name == PARAMETERS and self.rows.parameters is not None:
            listed = "the whole of the parameters is handed on"
            self._add(
                name,
                NO,
                (
                    listed
                    if line.keys.listed
                    else "may be changed in this def, or in one it is handed to"
                ),
            )
            return
        one = last_set(name, line.pin.statement(line.path, at), line.d)
        if one is not None:
            grows = (ast.List, ast.Dict, ast.Set, ast.Call, ast.ListComp, ast.DictComp)
            if isinstance(one.value, grows) and may_change(line.d, name):
                self._add(
                    name,
                    NO,
                    "may be changed in place after it was made",
                    where_put(line.d, name),
                )
                return
            if deep < DEEP:
                self.go(one.value, one.lineno, deep + 1)
                return
        if any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
            for n in nodes(line.d)
        ):
            self._add(
                name, NO, "put in several places of this def", where_put(line.d, name)
            )
        elif name in parameters(line.d):
            self._add(name, NO, "handed by the caller", who_hands(line, name))
        elif is_builtin(name):
            pass
        elif not hasattr(line.module, name):
            self._add(name, NO, "not known")
        else:
            try:
                value = line.pin.panda.fixed(line.module, name)
            except Told as why:
                self._add(name, NO, str(why))
                return
            if not (is_module_or_class(value) or callable(value)):
                self._add(name, CODE, value)

    def _attribute(self, e: ast.Attribute, at: int, deep: int) -> None:
        line, text = self.line, ast.unparse(e)
        if ast.unparse(e.value) == line.thing:
            self._column(e, text, at, deep)
            return
        if isinstance(e.value, ast.Name):
            kind = line.types.get(e.value.id)
            thing = self.rows.of_today.get(kind or "")
            if thing is not None and (e.value.id, e.attr) in line.put_here:
                self._add(text, NO, "put in this def")
                return
            if thing is not None and not callable(getattr(thing, e.attr, len)):
                self._add(text, TODAY, getattr(thing, e.attr))
                return
            if kind:
                self._add(text, NO, f"of a {kind} that is not at hand")
                return
        if not self._of_module(e, text, at):
            self._add(text, NO, "not a column of the rows")

    def _of_module(self, e: ast.Attribute, text: str, at: int) -> bool:
        line = self.line
        root: ast.AST = e
        while isinstance(root, ast.Attribute):
            root = root.value
        if (
            not isinstance(root, ast.Name)
            or root.id in line.types
            or not hasattr(line.module, root.id)
        ):
            return False
        if any(
            isinstance(n, ast.Name) and n.id == root.id and isinstance(n.ctx, ast.Store)
            for n in nodes(line.d)
        ):
            return False
        try:
            value = line.values(e, at)[0]
        except Told as why:
            self._add(text, NO, str(why))
            return True
        except Exception:
            return False
        if not (is_module_or_class(value) or callable(value)):
            self._add(text, CODE, value)
        return True

    def _column(self, e: ast.Attribute, text: str, at: int, deep: int) -> None:
        line, rows, column = self.line, self.rows, e.attr.lower()
        if column not in rows:
            self._add(text, NO, "not in the row")
            return
        if column in {a.lower() for a in getattr(rows.spec, "_suppAttrs", None) or ()}:
            self._add(text, NO, "kept in another table, not printed")
            return
        if line.still_shown(column, at - 1):
            value = rows.shown(column)
            try:
                self._add(text, THEN, value, as_kept(value, rows.held(column)))
            except Told:
                self._add(text, NO, f"{_CUT}: {value!r}")
            return
        one = line.last_put(e, line.pin.statement(line.path, at))
        if one is not None and deep < DEEP:
            self.go(one.value, one.lineno, deep + 1)
            return
        was = [v for name, v in self.before.items() if name.lower() == column]
        if was and line.as_it_came(column, at):
            self._add(text, BEFORE, was[0], ("as the DB keeps it",))
            return
        showed = f"; the print before this one showed {was[0]!r}" if was else ""
        self._add(text, NO, f"may be put again on the way{showed}")

    def _call(self, e: ast.Call, at: int, deep: int) -> None:
        line, of, text = self.line, e.func, ast.unparse(e)
        if isinstance(of, ast.Attribute) and isinstance(of.value, ast.Name):
            kind = line.types.get(of.value.id)
            thing = self.rows.of_today.get(kind or "")
            if thing is not None and line.pin.panda.calm(type(thing), of.attr):
                try:
                    given = [[line.values(a, at)[0]] for a in e.args]
                    self._add(text, TODAY, combined(getattr(thing, of.attr), given)[0])
                except Exception:
                    self._add(
                        text,
                        NO,
                        "worked out by a method; its arguments are not all known",
                    )
                return
            if kind or of.value.id in ("self", "cls", line.thing):
                self._add(text[:120], NO, "what a method gives back")
                for a in e.args:
                    self.go(a, at, deep)
                return
        if isinstance(of, ast.Name) and not is_builtin(of.id):
            self._add(text[:120], NO, "what a def gives back")
        elif isinstance(of, ast.Attribute):
            if self._only_works_out(of, at):
                self.go(of.value, at, deep)
            else:
                self._add(text[:120], NO, "what a def or an outside thing gives back")
        for x in [*e.args, *(k.value for k in e.keywords)]:
            self.go(x, at, deep)

    def _only_works_out(self, of: ast.Attribute, at: int) -> bool:
        try:
            on = self.line.values(of.value, at)
        except Exception:
            return of.attr in READS
        return all(
            type(b).__name__ == "module" for b in on
        ) and self.line.pin.source.quiet(of.attr)
