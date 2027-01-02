"""Whether every statement of PanDA's that puts a column puts a whole number there, or nothing, as far as the code and
its type declarations say.  One that cannot be told counts against."""

from __future__ import annotations

import ast
import functools
import re
from collections.abc import Iterator
from typing import Any, NamedTuple, Optional

from .source import Source, called_name

#: What is put is one of several that a call gives back, or that a loop goes over.
_GOES_OVER = object()


class _OneOf(NamedTuple):
    value: ast.AST
    place: int
    of: int


class _Put(NamedTuple):
    within: Any  #: the def, or what stands outside of any
    into: Optional[ast.AST]
    value: Any


def _puts(n: Any) -> Iterator[tuple[ast.AST, Any]]:
    """(what is put into, what is put) of a statement"""
    if isinstance(n, ast.Assign):
        for t in n.targets:
            if not isinstance(t, (ast.Tuple, ast.List)):
                yield t, n.value
                continue
            several = n.value.elts if isinstance(n.value, (ast.Tuple, ast.List)) else []
            for i, one in enumerate(t.elts):
                yield one, (
                    several[i]
                    if len(several) == len(t.elts)
                    else _OneOf(n.value, i, len(t.elts))
                )
    elif isinstance(n, ast.AnnAssign) and n.value:
        yield n.target, n.value
    elif isinstance(n, ast.AugAssign):
        yield n.target, ast.BinOp(n.target, n.op, n.value)
    elif isinstance(n, ast.NamedExpr):
        yield n.target, n.value
    elif isinstance(n, (ast.For, ast.comprehension)):
        for place in ast.walk(n.target):
            if isinstance(place, (ast.Name, ast.Attribute)) and isinstance(
                place.ctx, ast.Store
            ):
                yield place, _GOES_OVER


def _declared(said: Optional[str], any_number: bool) -> bool:
    """Whether a declaration lets nothing but whole numbers (or any numbers) and None stand there."""
    if not said:
        return False
    words = set(
        re.findall(r"\w+", re.sub(r"SpecColumn|Optional|Mapped|\"|'", "", said))
    )
    return bool(words & {"int", "float"}) and words <= {
        "int",
        "None",
        *(["float"] if any_number else []),
    }


def _declared_arguments(d: Any, name: str) -> list[ast.arg]:
    if not hasattr(d, "args"):
        return []
    return [
        a for a in d.args.args + d.args.kwonlyargs + d.args.posonlyargs if a.arg == name
    ]


def _values_of(d: Any, name: str) -> list[Any]:
    return [
        v
        for n in ast.walk(d)
        for t, v in _puts(n)
        if isinstance(t, ast.Name) and t.id == name
    ]


class WholeNumbers:
    def __init__(self, source: Source) -> None:
        self.source = source
        self._places: list[Any] = []
        self._returns: dict[str, list[str]] = {}
        self._attributes: dict[str, list[str]] = {}
        for path in source.paths:
            if "/test" in path:
                continue
            self._read(source.tree(path))

    def _read(self, tree: ast.Module) -> None:
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._returns.setdefault(n.name, []).append(
                    ast.unparse(n.returns) if n.returns else "?"
                )
                self._places.append(n)
            elif isinstance(n, ast.ClassDef):
                for one in n.body:
                    if isinstance(one, ast.AnnAssign) and isinstance(
                        one.target, ast.Name
                    ):
                        self._attributes.setdefault(one.target.id, []).append(
                            ast.unparse(one.annotation)
                        )
        outside = [
            n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]
        self._places.append(ast.Module(outside, []))

    @functools.lru_cache(maxsize=None)  # noqa: B019 - one a process
    def level(self, column: str, spec: str) -> int:
        """2: only whole numbers are put there; 1: only numbers; 0: not told.  A Spec's own ways of taking a whole row
        hand on what they get: what the database gives is of the column's type."""
        puts = [
            p
            for p in self._puts_by_column.get(column, ())
            if p.into is None or not self._of_another(p, spec)
        ]
        if all(self._whole(p.within, p.value, False) for p in puts):
            return 2
        return 1 if all(self._whole(p.within, p.value, True) for p in puts) else 0

    @functools.cached_property
    def _puts_by_column(self) -> dict[str, list[_Put]]:
        found: dict[str, list[_Put]] = {}
        for d in self._places:
            for n in ast.walk(d):
                for into, value in _puts(n):
                    if isinstance(into, ast.Attribute):
                        found.setdefault(into.attr, []).append(
                            _Put(d, into.value, value)
                        )
                if (
                    isinstance(n, ast.Call)
                    and len(n.args) == 3
                    and isinstance(n.args[1], ast.Constant)
                    and ast.unparse(n.func).split(".")[-1] in ("setattr", "__setattr__")
                ):
                    found.setdefault(str(n.args[1].value), []).append(
                        _Put(d, None, n.args[2])
                    )
        return found

    def _whole(
        self, d: Any, e: Any, any_number: bool, seen: tuple[str, ...] = ()
    ) -> bool:
        def go(one: Any) -> bool:
            return self._whole(d, one, any_number, seen)

        if e is _GOES_OVER:
            return False
        if isinstance(e, _OneOf):
            if not isinstance(e.value, ast.Call):
                return False
            gives = self._returns.get(called_name(e.value) or "") or ["?"]
            return all(_declared(_nth(said, e), any_number) for said in gives)
        if isinstance(e, ast.Constant):
            numbers = (int, float) if any_number else (int,)
            return e.value is None or e.value == "NULL" or type(e.value) in numbers
        if isinstance(e, ast.IfExp):
            return go(e.body) and go(e.orelse)
        if isinstance(e, ast.BoolOp):
            return all(go(v) for v in e.values)
        if isinstance(e, ast.UnaryOp):
            return go(e.operand)
        if isinstance(e, ast.BinOp):
            keeps: tuple[type, ...] = (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.FloorDiv,
                ast.Mod,
            )
            keeps += (ast.Div,) if any_number else ()
            return isinstance(e.op, keeps) and go(e.left) and go(e.right)
        if isinstance(e, ast.Attribute):
            said = self._attributes.get(e.attr)
            return bool(said) and all(_declared(a, any_number) for a in said or ())
        if isinstance(e, ast.Call):
            name = called_name(e) or ""
            if isinstance(e.func, ast.Name):
                if name in ("int", "len") or any_number and name == "float":
                    return True
                if name == "round" and (any_number or len(e.args) == 1):
                    return True
                if name in ("min", "max", "abs", "sum"):
                    return all(go(a) for a in e.args)
            given = self._returns.get(name)
            return bool(given) and all(_declared(a, any_number) for a in given or ())
        if isinstance(e, ast.Name):
            if e.id in seen:
                return True
            handed, values = _declared_arguments(d, e.id), _values_of(d, e.id)
            return (
                bool(handed or values)
                and all(
                    a.annotation and _declared(ast.unparse(a.annotation), any_number)
                    for a in handed
                )
                and all(self._whole(d, v, any_number, (*seen, e.id)) for v in values)
            )
        return False

    @functools.lru_cache(maxsize=None)  # noqa: B019
    def _slots(self, spec: str) -> frozenset[str]:
        """Every name that a thing of a class with ``__slots__`` may be given; none where the class has no slots."""
        for path in self.source.paths:
            if not path.endswith(f"/{spec}.py"):
                continue
            for c in ast.walk(self.source.tree(path)):
                if not isinstance(c, ast.ClassDef) or c.name != spec:
                    continue
                puts = {
                    ast.unparse(n.targets[0]): n
                    for n in c.body
                    if isinstance(n, ast.Assign)
                }
                if "__slots__" in puts and all(
                    ast.unparse(b) == "object" for b in c.bases
                ):
                    return frozenset(
                        x.value
                        for name in ("_attributes", "__slots__")
                        if name in puts
                        for x in ast.walk(puts[name])
                        if isinstance(x, ast.Constant) and isinstance(x.value, str)
                    )
        return frozenset()

    def _of_another(self, put: _Put, spec: str) -> bool:
        """Whether what is put into is for sure a thing of another class: a name that is only ever made by calling another
        Spec, or declared as one."""
        if not isinstance(put.into, ast.Name):
            return False
        name, d = put.into.id, put.within
        handed, values = _declared_arguments(d, name), _values_of(d, name)
        slots = self._slots(spec)
        if len(values) == 1 and not handed and slots:
            given = {
                n.attr
                for n in ast.walk(d)
                if isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Store)
                and isinstance(n.value, ast.Name)
                and n.value.id == name
            }
            if given - slots:
                return True  # the same thing is given a column that the class has no slot for
        return (
            bool(handed or values)
            and all(
                a.annotation and _another(_last_word(a.annotation), spec)
                for a in handed
            )
            and all(_makes_another(d, v, spec) for v in values)
        )


def _nth(said: str, one: _OneOf) -> Optional[str]:
    """The type of one place of a declared tuple."""
    try:
        e = ast.parse(said, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(e, ast.Subscript) or ast.unparse(e.value) != "tuple":
        return None
    places = getattr(e.slice, "elts", [])
    return ast.unparse(places[one.place]) if len(places) == one.of else None


def _another(name: str, spec: str) -> bool:
    return name.endswith("Spec") and name != spec


def _last_word(annotation: ast.AST) -> str:
    return re.sub(r"['\" ]|\|None", "", ast.unparse(annotation)).split(".")[-1]


def _makes_another(d: Any, value: Any, spec: str) -> bool:
    """Whether what is given is a new thing of another Spec, a copy of one, or comes out of a container declared to hold
    only such things."""
    if isinstance(value, ast.Call):
        name = called_name(value) or ""
        if name in ("copy", "deepcopy") and len(value.args) == 1:
            return _makes_another(d, value.args[0], spec)
        return _another(name, spec)
    if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
        handed = _declared_arguments(d, value.value.id)
        if (
            _values_of(d, value.value.id)
            or len(handed) != 1
            or handed[0].annotation is None
        ):
            return False
        words = set(re.findall(r"\w+", ast.unparse(handed[0].annotation)))
        words -= {"dict", "list", "int", "str", "tuple", "None"}
        return bool(words) and all(_another(w, spec) for w in words)
    return False
