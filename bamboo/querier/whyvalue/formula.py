"""What a line says of the value, apart from where it stands: the formula with the local names opened and the things named
by their class.  Two lines with the same formula on the same inputs are one answer."""

from __future__ import annotations

import ast
import re
from typing import Any, NamedTuple, Optional

from .panda import ENTITIES
from .pin import NAMED_SPECS, Pin
from .place import BIND, DICT, METHOD, SQL, Place
from .source import last_set, nodes, parameters, parent, targets

#: How many names deep a formula, and a text, is opened.
DEEP, DEEP_TEXT = 4, 3
#: A LOB read in either of its two forms.
_FROM_A_LOB = re.compile(r"^str\((\w+)\)$|^(\w+)\.read\(\)$")


class Meaning(NamedTuple):
    formulas: tuple[str, ...]
    whole: bool  #: whether every text it can be was read to the end


def _clone(e: ast.AST) -> Any:
    """A copy without what stands round it."""
    return ast.parse(ast.unparse(e), mode="eval").body


def _one_wording(text: str) -> str:
    return "text read from the table" if _FROM_A_LOB.match(text) else text


def assigned(statement: Any) -> Any:
    """The formula of an assignment, ``x.c += e`` read as ``x.c + e``."""
    if isinstance(statement, ast.AugAssign):
        before = _clone(statement.target)
        return ast.BinOp(before, statement.op, statement.value)
    return statement.value


class Formula:
    """The formulas of one place's def."""

    def __init__(self, pin: Pin, place: Place, column: str) -> None:
        self.pin, self.place, self.column = pin, place, column
        self.spec = ENTITIES[place.entity].spec
        self.whole = True

    def meaning(self) -> Meaning:
        found = self._formulas()
        return Meaning(tuple(found), self.whole)

    def _formulas(self) -> list[str]:
        place = self.place
        if place.how == SQL:
            sent = self.pin.sent.get((place.path, place.line, self.column), [])
            named = sorted({(s.value, s.text) for s in sent}) or [("sql", "?")]
            return [
                f"<{self.spec}>.{text.lower()}" if value == "column" else text
                for value, text in named
            ]
        if place.constant and place.constant[0] == "=":
            return [repr(place.constant[1])]
        if place.how == METHOD:
            return self._of_method()
        statement = self.pin.statement(place.path, place.line)
        d = self.pin.def_at(place.path, place.line)
        if not isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            return []  # put by a for or a with
        value: Any = statement.value
        thing = None
        if place.how in (BIND, DICT):
            for n in ast.walk(statement):
                if isinstance(n, ast.Dict):
                    for key, one in zip(n.keys, n.values, strict=False):
                        if isinstance(
                            key, ast.Constant
                        ) and key.lineno <= place.line <= (one.end_lineno or 0):
                            if str(key.value).lower() == place.bind:
                                value = one
        else:
            value = assigned(statement)
            into = [t for t in targets(statement) if isinstance(t, ast.Attribute)]
            thing = ast.unparse(into[0].value) if into else None
        types = self.pin.types(d)
        found = self._texts(value, d, statement, types, thing)
        return list(dict.fromkeys(_one_wording(text) for text in found))

    def _of_method(self) -> list[str]:
        """A method of the thing's own: what its lines put, with what the call hands."""
        calls, name = self.pin.calls, self.place.formula
        k = next((k for k in calls.puts if k.name == name), None)
        if k is None:
            return [f"{name}()"]
        spec, last = name.split(".")
        found = []
        for line in sorted(p.line for p in calls.puts[k] if p.column == self.column):
            statement = self.pin.statement(k.path, line)
            d = self.pin.def_at(k.path, line)
            text = _one_wording(
                ast.unparse(
                    self._shown(statement.value, d, statement, {"self": spec}, "self")
                )
            )
            found.append(text if isinstance(statement, ast.Assign) else f"+{text}")
        handed = self._handed(k, last)
        return [f"{one} [{handed}]" if handed else one for one in dict.fromkeys(found)]

    def _handed(self, k: Any, last: str) -> str:
        at = self.pin.statement(self.place.path, self.place.line)
        call = next(
            (
                n
                for n in ast.walk(at)
                if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == last
            ),
            None,
        )
        d = self.pin.calls.node(k)
        if call is None or d is None or len(d.args.args) < 2:
            return ""
        return ", ".join(ast.unparse(a) for a in call.args)

    def _shown(
        self,
        e: ast.AST,
        d: Any,
        statement: Any,
        types: dict[str, str],
        thing: Optional[str],
        deep: int = 0,
    ) -> Any:
        """The expression with the local names opened where one line surely set them, and a thing of a known class called by
        its class."""
        outer = self

        class Opened(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if thing and n.id == thing:
                    return ast.Name(f"<{outer.spec}>", ast.Load())
                if types.get(n.id) in NAMED_SPECS:
                    return ast.Name(f"<{types[n.id]}>", ast.Load())
                if deep < DEEP and isinstance(n.ctx, ast.Load):
                    one = last_set(n.id, statement, d)
                    if one is not None and not _names(one.value, n.id):
                        opened: ast.AST = outer._shown(
                            one.value, d, one, types, thing, deep + 1
                        )
                        return opened
                    own = n.id in parameters(d) or any(
                        isinstance(z, ast.Name)
                        and z.id == n.id
                        and isinstance(z.ctx, ast.Store)
                        for z in nodes(d)
                    )
                    if own and n.id not in ("self", "cls"):
                        # not opened: the same letters in another def are another thing
                        return ast.Name(f"{d.name}.{n.id}", ast.Load())
                return n

        return Opened().visit(_clone(e))

    def _texts(
        self,
        e: Any,
        d: Any,
        statement: Any,
        types: dict[str, str],
        thing: Optional[str],
        deep: int = 0,
    ) -> list[str]:
        """What the expression can be, where it is a local name, or ``D[k]``, that the def puts in several places."""
        if deep >= DEEP_TEXT:
            self.whole = False
        elif (
            isinstance(e, ast.Name)
            and (one := last_set(e.id, statement, d)) is not None
        ):
            return self._texts(one.value, d, one, types, thing, deep + 1)
        else:
            entry = isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name)
            name = e.id if isinstance(e, ast.Name) else e.value.id if entry else None
            if name:
                if not _all_read(d, name, entry):
                    self.whole = False
                if name not in parameters(d):
                    found = self._from_several(d, name, entry, types, thing, deep)
                    if found:
                        return found
        return [ast.unparse(self._shown(e, d, statement, types, thing))]

    def _from_several(
        self,
        d: Any,
        name: str,
        entry: bool,
        types: dict[str, str],
        thing: Optional[str],
        deep: int,
    ) -> list[str]:
        puts = []
        for n in nodes(d):
            if (
                not isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                or n.value is None
            ):
                continue
            into = n.targets if isinstance(n, ast.Assign) else [n.target]
            if not any(_is_put(t, name, entry) for t in into) or isinstance(
                n.value, (ast.Dict, ast.List)
            ):
                continue
            if not (isinstance(n.value, ast.Constant) and n.value.value in ("", None)):
                puts.append(n)
        found: list[str] = []
        for n in puts:
            # one that goes on from the text above it is no answer of its own where that one is known
            if not isinstance(n, ast.AugAssign) or len(puts) == 1:
                found += self._texts(n.value, d, n, types, thing, deep + 1)
        return found


def _names(e: ast.AST, name: str) -> bool:
    return any(isinstance(z, ast.Name) and z.id == name for z in ast.walk(e))


def _is_put(t: ast.AST, name: str, entry: bool) -> bool:
    if entry:
        return (
            isinstance(t, ast.Subscript)
            and isinstance(t.value, ast.Name)
            and t.value.id == name
        )
    return isinstance(t, ast.Name) and t.id == name


def _all_read(d: Any, name: str, entry: bool) -> bool:
    """Whether every place of the def that puts this name, or an entry of it, is a plain assignment that is read."""
    added = empty = False
    for n in nodes(d):
        if isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names:
            return False
        if isinstance(
            n, (ast.MatchAs, ast.MatchStar, ast.MatchMapping, ast.ExceptHandler)
        ):
            if name in (getattr(n, "name", None), getattr(n, "rest", None)):
                return False
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split(".")[0]) == name for a in n.names):
                return False
        if not (isinstance(n, ast.Name) and n.id == name):
            continue
        over = parent(n)
        if isinstance(n.ctx, (ast.Store, ast.Del)):
            if isinstance(over, ast.AugAssign):
                added = True
                continue
            if not isinstance(over, (ast.Assign, ast.AnnAssign)) or over.value is None:
                return False
            if entry:
                if not (isinstance(over.value, ast.Dict) and not over.value.keys):
                    return False
            elif isinstance(over.value, ast.Constant) and over.value.value in (
                "",
                None,
            ):
                empty = True
        elif entry and not _only_entries(over):
            return False
    return not (added and empty)


def _only_entries(over: Any) -> bool:
    """A use of a dict that puts one entry by a plain assignment, or changes nothing."""
    if isinstance(over, ast.Subscript):
        return not isinstance(over.ctx, ast.Store) or isinstance(
            parent(over), (ast.Assign, ast.AnnAssign)
        )
    if isinstance(over, ast.Attribute):
        return over.attr in ("get", "keys", "values", "items")
    return isinstance(over, (ast.Compare, ast.For))


def head_of(text: str) -> str:
    """The fixed head of the text that the formula gives, "" where there is none."""
    try:
        e: Any = ast.parse(re.sub(r"<(\w+)>", r"\1", text), mode="eval").body
    except SyntaxError:
        return ""
    while isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
        e = e.left
    if isinstance(e, ast.JoinedStr) and e.values:
        e = e.values[0]
    return e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else ""


def never_empty(e: Any) -> bool:
    """Whether the expression is a text that always has something in it that the row would show."""
    if isinstance(e, ast.JoinedStr):
        return any(
            _shows(str(z.value)) for z in e.values if isinstance(z, ast.Constant)
        )
    if isinstance(e, ast.Constant):
        return isinstance(e.value, str) and _shows(e.value)
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
        return never_empty(e.left) or never_empty(e.right)
    if (
        isinstance(e, ast.BinOp)
        and isinstance(e.op, ast.Mod)
        and isinstance(e.left, ast.Constant)
    ):
        if isinstance(e.left.value, str):
            return _shows(re.sub(r"%[^a-zA-Z%]*[a-zA-Z%]", "", e.left.value))
    return False


def _shows(text: str) -> bool:
    return bool(text.strip()) and text not in "NULL"
