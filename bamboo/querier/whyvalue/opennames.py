"""Once per pin: the lines that put a column whose NAME is worked out at run time, which no list by name can hold.

- A statement: an UPDATE of a task's or a job's table to whose SET a name is added from a variable.  The name is
  followed to the keys of a dict (the lines that fill it, also in the def that gives it back), to a constant set before,
  or to the caller.
- ``setattr(thing, name, value)``: the loop round it is run once on an empty thing where it uses nothing else;
  otherwise it may be any column.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple, Optional

from .calls import Calls, DefKey
from .panda import ENTITIES, Panda, running
from .place import OPEN_BIND, SETATTR, Place
from .source import FAR, Source, ancestors, def_of, nodes

OF_TABLE = {t: e.name for e in ENTITIES.values() for t in e.tables}
_UPDATE = re.compile(r"\bUPDATE\s+(?:\S*?\.)?(\w+)\b", re.I)
_OPEN = "x0x"
#: The binds of a statement are looked for from this many lines before it.
NEAR = 60


class _Text(NamedTuple):
    """A text, or a list of pieces, that a statement is put together from."""

    line: int
    name: str
    value: ast.AST
    anew: bool
    statement: Any


class _Key(NamedTuple):
    """A line that fills a dict, and the key it puts (None: not spelled)."""

    key: Any
    line: int
    of: DefKey


class _Name(NamedTuple):
    """An open name in a text: what stands before it, and the expression that gives it."""

    before: str
    given: ast.AST


class OpenNames:
    def __init__(
        self, source: Source, panda: Panda, calls: Calls, written_by: Any
    ) -> None:
        self.source, self.panda, self.calls, self.written_by = (
            source,
            panda,
            calls,
            written_by,
        )
        self._found: dict[tuple[Any, ...], tuple[Optional[str], Place]] = {}

    def all(self) -> list[tuple[Optional[str], Place]]:
        """(the column, or None where it may be any, its place)"""
        paths = sorted({k.path for k in self.calls.spans if "test" not in k.path})
        for path in paths:
            for d in nodes(self.source.tree(path)):
                if isinstance(d, ast.FunctionDef):
                    k = self.calls.at(path, d.lineno)
                    if k is not None:
                        self._statements(path, d, k)
        by_name = [one for path in paths for one in self._by_setattr(path)]
        return [*self._found.values(), *by_name]

    # --- statements

    def _statements(self, path: str, d: ast.FunctionDef, k: DefKey) -> None:
        texts = self._texts(path, d)
        for one in texts:
            names = list(_open_names(one.value))
            if not names:
                continue
            ends = _Ends(texts, one)
            if not ends.entities:
                continue
            statements = ends.statements(d)
            for entity in ends.entities:
                for name in names:
                    _Follow(self, path, d, k, one, ends, statements, entity, name).put()

    def _texts(self, path: str, d: ast.FunctionDef) -> list[_Text]:
        found = []
        for n in nodes(d):
            if def_of(n) is not d:
                continue
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, (ast.Name, ast.Attribute)):
                        found.append(_Text(n.lineno, ast.unparse(t), n.value, True, n))
            elif isinstance(n, ast.AugAssign) and isinstance(
                n.target, (ast.Name, ast.Attribute)
            ):
                found.append(_Text(n.lineno, ast.unparse(n.target), n.value, False, n))
            elif (
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.args
            ):
                at = self.source.statement(path, n.lineno)
                if n.func.attr in ("append", "extend", "insert", "add"):
                    found.append(
                        _Text(
                            n.lineno, ast.unparse(n.func.value), n.args[-1], False, at
                        )
                    )
                elif n.func.attr in ("execute", "executemany"):
                    found.append(
                        _Text(n.lineno, f"(the call){n.lineno}", n.args[0], True, at)
                    )
        return sorted(found, key=lambda t: t.line)

    def add(self, column: Optional[str], place: Place) -> None:
        key = (place.path, place.line, place.entity, column, place.statements)
        self._found.setdefault(key, (column, place))

    # --- setattr

    def _by_setattr(self, path: str) -> Iterator[tuple[Optional[str], Place]]:
        for n in nodes(self.source.tree(path)):
            if not (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "setattr"
            ):
                continue
            if (
                len(n.args) != 3
                or isinstance(n.args[1], ast.Constant)
                or ast.unparse(n.args[0]) == "self"
            ):
                continue
            k, d = self.calls.at(path, n.lineno), def_of(n)
            if k is None or d is None:
                continue
            thing, value = ast.unparse(n.args[0]), n.args[2]
            used = {
                z.attr
                for z in nodes(d)
                if isinstance(z, ast.Attribute) and ast.unparse(z.value) == thing
            }
            for entity in ("job", "task"):
                spec = self.panda.specs[ENTITIES[entity].spec]
                empty = spec()
                if not all(hasattr(empty, a) or hasattr(spec, a) for a in used):
                    continue  # of another class, by the attributes the def asks of it
                columns = self._run_on_empty(path, n, d, thing, empty)
                for column in sorted(columns) if columns is not None else [None]:
                    yield column, Place(
                        entity,
                        path,
                        n.lineno,
                        k.name,
                        SETATTR,
                        ast.unparse(value),
                        ("=", value.value) if isinstance(value, ast.Constant) else None,
                        written_by=self.written_by(entity, ENTITIES[entity].status, k),
                        any_column=column is None,
                        name=f"<{ast.unparse(n.args[1])}>",
                        how_named=(
                            "the name was not followed"
                            if columns is None
                            else "the loop round it was run on an empty thing"
                        ),
                    )

    def _run_on_empty(
        self, path: str, call: ast.Call, d: Any, thing: str, empty: Any
    ) -> Optional[set[str]]:
        """The columns that the loop round this call goes over, where it uses nothing but the thing."""
        loops = [
            q
            for q, *_ in ancestors(self.source.statement(path, call.lineno), d)
            if isinstance(q, ast.For)
        ]
        if not loops:
            return None
        loop = loops[-1]
        names = [z for z in ast.walk(loop) if isinstance(z, ast.Name)]
        own = {z.id for z in names if isinstance(z.ctx, ast.Store)}
        if (
            {z.id for z in names if isinstance(z.ctx, ast.Load)}
            - own
            - {"setattr", thing}
        ):
            return None
        asks = ("endswith", "startswith", "lower", "upper")
        for z in ast.walk(loop):
            if isinstance(z, ast.Call) and not (
                getattr(z.func, "id", None) == "setattr"
                or getattr(z.func, "attr", None) in asks
            ):
                return None
        found: set[str] = set()
        space = {thing: empty, "setattr": lambda _, name, __: found.add(name.lower())}
        with running():
            exec(compile(ast.parse(ast.unparse(loop)), "loop", "exec"), space)
        return found


class _Ends:
    """The statements that a piece of text ends in."""

    def __init__(self, texts: list[_Text], one: _Text) -> None:
        self.one = one
        own = _table(one.value)
        found, self.names = self._whole(texts, one.name)
        if own is not None:
            ends = [(one.line, own, one.name)]
        else:
            before = [f for f in found if f[2] == one.name and f[0] < one.line]
            ends = ([max(before)] if before else []) + [
                f for f in found if f[2] != one.name
            ]
        self.entities = sorted({e for end in ends for e in end[1]})
        self._lines = {end[0] for end in ends}
        self.first = min([one.line, *self._lines])
        #: where the same name begins another text
        self.next = min(
            [
                t.line
                for t in texts
                if t.anew
                and t.name == one.name
                and t.line > one.line
                and not _mentions(one.name, t.value)
            ],
            default=FAR,
        )

    @staticmethod
    def _whole(
        texts: list[_Text], name: str
    ) -> tuple[list[tuple[int, list[str], str]], set[str]]:
        """The texts with an UPDATE that this name goes into, and the names on the way."""
        names, todo = {name}, [name]
        while todo:
            one = todo.pop()
            for t in texts:
                if t.name not in names and _mentions(one, t.value):
                    names.add(t.name)
                    todo.append(t.name)
        ends = []
        for t in texts:
            entities = _table(t.value) if t.name in names else None
            if entities is not None:
                ends.append((t.line, entities, t.name))
        return ends, names

    def statements(self, d: ast.AST) -> tuple[int, ...]:
        """The lines of the texts and of the calls that send them."""
        lines = {self.one.line, *self._lines}
        for n in nodes(d):
            if not (
                isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") in ("execute", "executemany")
            ):
                continue
            if self.first <= n.lineno < self.next:
                if n.lineno == self.one.line or any(
                    _mentions(name, n) for name in self.names
                ):
                    lines |= set(range(n.lineno, (n.end_lineno or n.lineno) + 1))
        return tuple(sorted(lines))


def _mentions(name: str, e: ast.AST) -> bool:
    return any(
        isinstance(z, (ast.Name, ast.Attribute)) and ast.unparse(z) == name
        for z in ast.walk(e)
    )


def _table(e: ast.AST) -> Optional[list[str]]:
    """The entities of the table that an UPDATE in this text names: both where the name is open, none where it is another
    table.  None where there is no UPDATE."""
    for n in ast.walk(e):
        if isinstance(n, (ast.Constant, ast.JoinedStr)):
            pieces = n.values if isinstance(n, ast.JoinedStr) else [n]
            text = "".join(
                (
                    p.value
                    if isinstance(p, ast.Constant) and isinstance(p.value, str)
                    else "\0"
                )
                for p in pieces
            )
            found = _UPDATE.search(re.sub(r"\0|%s|\{\w*\}", _OPEN, text))
            if found:
                table = found.group(1).lower()
                if table in OF_TABLE:
                    return [OF_TABLE[table]]
                return ["job", "task"] if _OPEN in table else []
    return None


def _open_names(e: ast.AST) -> Iterator[_Name]:
    """Each name before an ``=`` that the text leaves open, in the four ways a text is put together."""
    for n in ast.walk(e):
        if isinstance(n, ast.JoinedStr):
            yield from _in_fstring(n.values)
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "format"
        ):
            if isinstance(n.func.value, ast.Constant) and n.args:
                for m in re.finditer(r"(\w*)\{(\d?)\}\s*=", str(n.func.value.value)):
                    yield _Name(m.group(1), n.args[int(m.group(2) or 0)])
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod):
            if isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
                given = n.right.elts if isinstance(n.right, ast.Tuple) else [n.right]
                for i, m in enumerate(re.finditer(r"(\w*)%s(\s*=)?", n.left.value)):
                    if m.group(2) and i < len(given):
                        yield _Name(m.group(1), given[i])
        elif (
            isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Add)
            and isinstance(n.right, ast.Constant)
        ):
            if re.match(r"\s*=", str(n.right.value)) and not isinstance(
                n.left, ast.Constant
            ):
                yield _Name(
                    "", n.left.right if isinstance(n.left, ast.BinOp) else n.left
                )


def _in_fstring(values: list[ast.expr]) -> Iterator[_Name]:
    for i, (one, after) in enumerate(zip(values, values[1:], strict=False)):
        if not (
            isinstance(one, ast.FormattedValue) and isinstance(after, ast.Constant)
        ):
            continue
        if not re.match(r"\s*=", str(after.value)):
            continue
        text = "".join(str(v.value) for v in values[:i] if isinstance(v, ast.Constant))
        if re.search(r"\bWHERE\b|\bAND\b", text):
            continue
        last = values[i - 1] if i else None
        before = str(last.value) if isinstance(last, ast.Constant) else ""
        ends = re.search(r"[\w.]*$", before)
        yield _Name(ends.group(0) if ends else "", one.value)


def _let_through(statement: ast.AST, d: ast.AST, name: str) -> Optional[set[Any]]:
    """The constants that a test round this statement lets the name be, or None."""
    for q, held, _, _ in ancestors(statement, d):
        if not (isinstance(q, ast.If) and held == "body"):
            continue
        both = isinstance(q.test, ast.BoolOp) and isinstance(q.test.op, ast.And)
        for t in q.test.values if both else [q.test]:  # type: ignore[attr-defined]
            if not (
                isinstance(t, ast.Compare)
                and len(t.ops) == 1
                and ast.unparse(t.left) == name
            ):
                continue
            to = t.comparators[0]
            if isinstance(t.ops[0], ast.Eq) and isinstance(to, ast.Constant):
                return {to.value}
            if isinstance(t.ops[0], ast.In) and isinstance(
                to, (ast.List, ast.Tuple, ast.Set)
            ):
                if all(isinstance(z, ast.Constant) for z in to.elts):
                    return {z.value for z in to.elts if isinstance(z, ast.Constant)}
    return None


def _parameters(d: ast.FunctionDef) -> set[str]:
    more = [a for a in (d.args.vararg, d.args.kwarg) if a]
    return {a.arg for a in [*d.args.args, *d.args.kwonlyargs, *more]}


class _Follow:
    """One open name of one text, followed to what it can be."""

    def __init__(
        self,
        names: OpenNames,
        path: str,
        d: ast.FunctionDef,
        k: DefKey,
        text: _Text,
        ends: _Ends,
        statements: tuple[int, ...],
        entity: str,
        name: _Name,
    ) -> None:
        self.names, self.path, self.d, self.k, self.text = names, path, d, k, text
        self.statements, self.entity, self.given = statements, entity, name.given
        self.shown = ast.unparse(name.given)
        self.before = name.before.split(".")[-1]
        self.lets = _let_through(text.statement, d, self.shown)
        self.binds = [
            (n, _let_through(n, d, self.shown))
            for n in self._binds()
            if ends.first - NEAR <= n.lineno < ends.next
        ]
        self.callers = tuple(
            f"{c.path.split('/')[-1]}:{line}"
            for c, line in names.calls.callers.get(k, ())
        )[:12]

    def _binds(self) -> Iterator[ast.Assign]:
        """The lines that put a value into the binds under that same name."""
        alias = {self.shown}
        for n in nodes(self.d):
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                if isinstance(
                    n.value, (ast.JoinedStr, ast.BinOp)
                ) and ":" in ast.unparse(n.value):
                    if any(ast.unparse(z) == self.shown for z in ast.walk(n.value)):
                        alias.add(n.targets[0].id)
        for n in nodes(self.d):
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript):
                key = n.targets[0].slice
                text = ast.unparse(key)
                if (
                    text in alias
                    or ":" in text
                    and any(ast.unparse(z) == self.shown for z in ast.walk(key))
                ):
                    yield n

    def put(self) -> None:
        loop = self._loop()
        if loop is not None and self._over(loop.iter):
            return
        if isinstance(self.given, ast.Name):
            constant = self.names.panda.constant(
                self.given, self.d, self.text.statement
            )
            if constant and constant[0] == "=":
                same = [
                    n
                    for n, _ in self.binds
                    if (
                        self.names.panda.constant(self.given, self.d, n) or [None, None]
                    )[1]
                    == constant[1]
                ]
                for n in same or [self.text.statement]:
                    self._add(
                        constant[1], n.lineno, self.k, n.value, "a name set in this def"
                    )
                return
            puts = [
                n
                for n in nodes(self.d)
                if isinstance(n, ast.Assign) and _puts(n, self.shown)
            ]
            plain = all(isinstance(n.value, ast.Constant) for n in puts)
            if puts and plain and self.shown not in _parameters(self.d):
                before = {n.value.value for n in puts if n.lineno <= self.text.line}  # type: ignore[attr-defined]
                self._several("a name set in this def", sorted(before))
                return
        handed = isinstance(self.given, ast.Name) and self.given.id in _parameters(
            self.d
        )
        said = "the caller names the column" if handed else "the name was not followed"
        self._several(said, sorted(self.lets) if self.lets else None, self.callers)

    def _loop(self) -> Any:
        """The loop, or the comprehension, that gives the name its values."""
        within = [
            g
            for c in ast.walk(self.text.value)
            if isinstance(c, (ast.GeneratorExp, ast.ListComp, ast.SetComp))
            for g in c.generators
        ]
        for q in [*within, *(q for q, *_ in ancestors(self.text.statement, self.d))]:
            if isinstance(q, (ast.For, ast.comprehension)):
                if any(
                    isinstance(z, ast.Name) and z.id == self.shown
                    for z in ast.walk(q.target)
                ):
                    return q
        return None

    def _over(self, goes_over: ast.expr) -> bool:
        """Whether what the loop goes over could be read: a list in the code, or a dict."""
        while isinstance(goes_over, ast.Call):
            name, on = goes_over.func, goes_over.args
            if getattr(name, "id", None) in ("list", "sorted", "set", "tuple") and on:
                goes_over = on[0]
            elif isinstance(name, ast.Attribute) and name.attr in ("items", "keys"):
                goes_over = name.value
            else:
                break
        if isinstance(goes_over, (ast.List, ast.Tuple)) and all(
            isinstance(z, ast.Constant) for z in goes_over.elts
        ):
            self._several("a list in the code", [z.value for z in goes_over.elts])  # type: ignore[attr-defined]
            return True
        if not isinstance(goes_over, (ast.Name, ast.Attribute)):
            return False
        shown = ast.unparse(goes_over)
        keys, others = _Keys(self.names.source, self.names.calls).of(
            shown, self.d, self.k
        )
        for one in dict.fromkeys(keys):
            if self.lets and one.key is not None and one.key not in self.lets:
                continue
            value = getattr(
                self.names.source.statement(one.of.path, one.line), "value", None
            )
            self._add(one.key, one.line, one.of, value, f"a key of the dict {shown}")
        if others:
            said = f"{'; '.join(sorted(others))} fills {shown}"
            self._several(said, sorted(self.lets) if self.lets else None, self.callers)
        return True

    def _several(
        self, said: str, only: Optional[list[Any]], callers: tuple[str, ...] = ()
    ) -> None:
        """Each name at each line that puts a value under it."""
        for name in only or [None]:
            at = [
                (n, lets)
                for n, lets in self.binds
                if name is None or lets is None or name in lets
            ]
            for n, lets in at or [(self.text.statement, None)]:
                for one in [name] if name is not None or lets is None else sorted(lets):
                    self._add(one, n.lineno, self.k, n.value, said, callers)

    def _add(
        self,
        name: Any,
        line: int,
        k: DefKey,
        value: Optional[ast.AST],
        said: str,
        callers: tuple[str, ...] = (),
    ) -> None:
        column = None if name is None else (self.before + str(name)).lower()
        self.names.add(
            column,
            Place(
                self.entity,
                k.path,
                line,
                k.name,
                OPEN_BIND,
                ast.unparse(value) if value is not None else "",
                statements=self.statements,
                any_column=column is None,
                name=f"{self.before}<{self.shown}>",
                how_named=said,
                callers=callers,
                statement_of=self.k.name,
            ),
        )


def _puts(n: ast.Assign, name: str) -> bool:
    return any(
        isinstance(z, ast.Name) and z.id == name for t in n.targets for z in ast.walk(t)
    )


class _Keys:
    """The lines that fill a dict, and who else may fill it."""

    def __init__(self, source: Source, calls: Calls) -> None:
        self.source, self.calls = source, calls

    def of(
        self, name: str, d: ast.FunctionDef, k: DefKey, deep: int = 0
    ) -> tuple[list[_Key], set[str]]:
        keys: list[_Key] = []
        others: set[str] = set()
        if name in _parameters(d):
            others.add("the caller")
        if "." in name:
            others.add("another def")
        for n in nodes(d):
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.ctx, ast.Store)
                and ast.unparse(n.value) == name
            ):
                key = n.slice.value if isinstance(n.slice, ast.Constant) else None
                keys.append(
                    _Key(key, self.source.statement(k.path, n.lineno).lineno, k)
                )
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    for i, one in enumerate(
                        t.elts if isinstance(t, ast.Tuple) else [t]
                    ):
                        if ast.unparse(one) == name:
                            place = i if isinstance(t, ast.Tuple) else None
                            self._given(n.value, place, d, k, deep, keys, others)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if (
                    n.func.attr in ("update", "setdefault")
                    and ast.unparse(n.func.value) == name
                ):
                    others.add("update")
        return keys, others

    def _given(
        self,
        value: ast.expr,
        place: Optional[int],
        d: ast.FunctionDef,
        k: DefKey,
        deep: int,
        keys: list[_Key],
        others: set[str],
    ) -> None:
        if isinstance(value, ast.Dict):
            keys += _spelled(value, k)
        elif isinstance(value, ast.Call):
            to = self.calls.called_by(k, value)
            if not to or deep > 3:
                others.add("a call that was not read")
            for one in to:
                self._given_back(one, place, deep, keys, others)
        elif isinstance(value, ast.Name):
            more, who = (
                self.of(value.id, d, k, deep + 1) if deep < 4 else ([], {"deep"})
            )
            keys += more
            others |= who
        elif not isinstance(value, ast.Constant):
            others.add("an assignment that was not read")

    def _given_back(
        self,
        k: DefKey,
        place: Optional[int],
        deep: int,
        keys: list[_Key],
        others: set[str],
    ) -> None:
        """What the def gives back, at this place of the tuple where it gives one."""
        d = self.calls.node(k)
        if d is None:
            others.add("a call that was not read")
            return
        names = set()
        for n in nodes(d):
            if not (
                isinstance(n, ast.Return) and n.value is not None and def_of(n) is d
            ):
                continue
            for e in self._opened(n.value, place, d):
                if (
                    place is not None
                    and isinstance(e, ast.Tuple)
                    and place < len(e.elts)
                ):
                    e = e.elts[place]
                if isinstance(e, ast.Name):
                    names.add(e.id)
                elif isinstance(e, ast.Dict):
                    keys += _spelled(e, k)
                elif not (isinstance(e, ast.Constant) and e.value is None):
                    others.add("a return that was not read")
        for name in names:
            more, who = self.of(name, d, k, deep + 1)
            keys += more
            others |= who

    @staticmethod
    def _opened(
        value: ast.expr, place: Optional[int], d: ast.AST
    ) -> Iterable[ast.expr]:
        """A tuple given back under a name: what the name was given."""
        if place is None or not isinstance(value, ast.Name):
            return [value]
        puts = [
            n.value
            for n in nodes(d)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == value.id for t in n.targets)
        ]
        return puts or [value]


def _spelled(value: ast.Dict, k: DefKey) -> list[_Key]:
    return [
        _Key(key.value if isinstance(key, ast.Constant) else None, one.lineno, k)
        for key, one in zip(value.keys, value.values, strict=False)
    ]
