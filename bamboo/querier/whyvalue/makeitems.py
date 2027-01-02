"""Once per pin: of a column that is items joined by ",", which call puts which item.

Each def called that comes to a line that puts the column is RUN once on an empty thing, and the items that turn up name
the call.  No table of items is read.  An argument that is a plain constant, or that the module fixes, is taken as it is;
anything else is stood in for.
"""

from __future__ import annotations

import ast
import collections
import inspect
import re
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Optional

from .calls import Calls, DefKey, Put
from .panda import ENTITIES, Panda, running
from .place import ATTRIBUTE, BIND, DICT, Place
from .source import Source, called_name, def_of, nodes

#: (where the call stands and its def, the def called)
By = tuple[str, str]
LOCAL = "local text"
#: The length a formula is shown to.
SHORT = 90


class _EveryKey(dict):  # type: ignore[type-arg]
    """A mapping that has every key."""

    def __contains__(self, key: object) -> bool:
        return True

    def __getitem__(self, key: Any) -> Any:
        return 7

    def get(self, key: Any, default: Any = None) -> Any:
        return 7

    def __bool__(self) -> bool:
        return True


class _Seven:
    """Gives itself for anything asked of it, and reads as 7."""

    def __getattr__(self, name: str) -> Any:
        return (
            self if not name.startswith("__") else object.__getattribute__(self, name)
        )

    def __call__(self, *_: Any, **__: Any) -> Any:
        return self

    def __str__(self) -> str:
        return "7"

    def __format__(self, _: str) -> str:
        return "7"

    def __int__(self) -> int:
        return 7


def name_of(item: str) -> str:
    return re.split("[=:]", item)[0]


def _value(
    e: ast.AST, space: dict[str, Any], own: Optional[dict[str, Any]] = None
) -> Any:
    whole = ast.fix_missing_locations(
        ast.Expression(ast.parse(ast.unparse(e), mode="eval").body)
    )
    return eval(compile(whole, "given", "eval"), space, own)


class MakeItems:
    def __init__(
        self,
        source: Source,
        panda: Panda,
        calls: Calls,
        typed: Mapping[DefKey, Iterable[Put]],
        entity: str,
        column: str,
        places: Sequence[Place],
    ) -> None:
        """typed: what each def puts into a thing that the map knows the class of"""
        self.source, self.panda, self.calls, self.places = source, panda, calls, places
        self.spec: Any = panda.specs[ENTITIES[entity].spec]
        self.column = next(a for a in panda.columns(self.spec) if a.lower() == column)
        self.empty = str(getattr(self.spec(), self.column))
        self.items: dict[str, list[By]] = collections.defaultdict(list)
        self.away: dict[str, list[By]] = collections.defaultdict(list)
        #: the items met so far, in the order they were
        self.met: list[str] = []
        self.silent: list[By] = []
        self.failed: list[By] = []
        self.rest: list[tuple[str, str]] = []
        self.stand_in: Any = 7
        puts = {
            k
            for k, v in typed.items()
            if any(p.entity == entity and p.column == column for p in v)
        }
        self.family = set(puts)
        for k in puts:
            if self._own_method(k):
                self.family |= {u for u in calls.above(k) if self._own_method(u)}

    def made(self) -> dict[str, Any]:
        """items: item -> the calls that put it; taken_away: item -> the calls that take it away; any: calls that may
        have put any of them; whole: lines that put the whole text, not item by item"""
        # the second time over the items met are known, to see what takes them away
        for k in sorted(self.family) * 2:
            for by, line in self.calls.callers.get(k, ()):
                if not (
                    by in self.family and self._own_method(k) and self._own_method(by)
                ):
                    self._call(k, by, line)
        seen: set[tuple[str, int, str]] = set()
        for place in self.places:
            self._local_text(place, seen)
        any_of = self._any()
        return {
            "items": dict(self.items),
            "any": any_of,
            "taken_away": dict(self.away),
            "whole": self.rest,
        }

    def _own_method(self, k: DefKey) -> bool:
        return bool(k.name.split(".")[0] == self.spec.__name__)

    def _names(self, text: Any) -> list[str]:
        if text in (None, "", "NULL"):
            return []
        return sorted(
            {name_of(i) for i in str(text).split(",") if i and i != self.empty}
        )

    # --- a call

    def _call(self, k: DefKey, by: DefKey, line: int) -> None:
        statement = self.source.statement(by.path, line)
        d, module = def_of(statement), self.panda.module(by.path)
        call = next(
            (
                n
                for n in ast.walk(statement)
                if isinstance(n, ast.Call)
                and called_name(n) == k.last
                and n.lineno <= line <= (n.end_lineno or 0)
            ),
            None,
        )
        if call is None:
            return
        one = (f"{by.path.split('/')[-1]}:{line} {by.last}", k.last)
        try:
            with running():
                items, gone = self._tried(k, call, module, d)
        except Exception:
            self.failed.append(one)
            return
        for item in items:
            if one not in self.items[item]:
                self.items[item].append(one)
            if item not in self.met:
                self.met.append(item)
        for item in gone:
            if one not in self.away[item]:
                self.away[item].append(one)
        if not items and not gone:
            self.silent.append(one)

    def _tried(
        self, k: DefKey, call: ast.Call, module: Any, d: Any
    ) -> tuple[list[str], list[str]]:
        """(the items it puts, the items it takes away)"""
        found: set[str] = set()
        gone: set[str] = set()
        ran, error = False, None
        for value in self._to_hand(k):
            self.stand_in = value
            try:
                found |= set(self._run(k, call, module, d))
                ran = True
            except Exception as e:
                error = e
            if found and value in (7, "7"):
                break
        if not found and ran and self.met:
            full = ",".join(f"{i}=7" for i in self.met)
            for value in (7, "7"):
                self.stand_in = value
                try:
                    gone |= set(self.met) - set(self._run(k, call, module, d, full))
                except Exception as e:
                    error = e
        self.stand_in = 7
        if not ran and error:
            raise error
        return sorted(found), sorted(gone)

    def _def(self, k: DefKey) -> tuple[Any, Any]:
        """(the def, what holds it)"""
        holder: Any = None
        found: Any = self.panda.module(k.path)
        for name in k.name.split("."):
            holder, found = found, getattr(found, name)
        return found, holder

    def _to_hand(self, k: DefKey) -> list[Any]:
        """What to hand for an argument that is not known: a number, a text, and whatever the def itself compares with:
        its own texts and the things its class calls by a name it uses."""
        found, holder = self._def(k)
        values: list[Any] = [7, "7", True, 1, 0]
        for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(found)))):
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and 0 < len(n.value) < 30
            ):
                values.append(n.value)
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
            ):
                table = getattr(holder, n.attr, None)
                if isinstance(table, dict):
                    values += [
                        v
                        for v in [*table.values(), *table]
                        if isinstance(v, (str, int))
                    ][:60]
        return list(dict.fromkeys(values))

    def _run(
        self,
        k: DefKey,
        call: ast.Call,
        module: Any,
        d: Any,
        start: Optional[str] = None,
    ) -> list[str]:
        """The items that the thing holds after this call, begun with nothing or with *start*."""
        found, holder = self._def(k)
        thing = self.spec()
        if start:
            setattr(thing, self.column, start)
        given = [self._given(a, module, d) for a in call.args]
        named: dict[str, Any] = {
            str(a.arg): self._given(a.value, module, d) for a in call.keywords
        }
        first: list[Any] = []
        if "." in k.name:
            first = [
                thing if self._own_method(k) else self._holding(thing, found, holder)
            ]
        else:
            handed = inspect.signature(found).parameters.values()
            name = self.spec.__name__
            given = [
                thing if name in str(p.annotation) else a
                for p, a in zip(handed, given, strict=False)
            ]
        found(*first, *given, **named)
        return self._names(getattr(thing, self.column))

    @staticmethod
    def _holding(thing: Any, method: Callable[..., Any], holder: Any) -> Any:
        """One of another class that keeps the thing."""
        one = object.__new__(holder)
        for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(method)))):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
            ):
                if n.attr.lower().endswith("spec"):
                    setattr(one, n.attr, thing)
        return one

    def _given(self, a: ast.expr, module: Any, d: Any) -> Any:
        try:
            return _value(a, dict(module.__dict__))
        except Exception:
            pass
        if isinstance(a, ast.Name):
            said = next(
                (
                    ast.unparse(x.annotation)
                    for x in d.args.args + d.args.kwonlyargs
                    if x.arg == a.id and x.annotation
                ),
                "",
            )
            said = said.split("|")[0].strip().strip("'\"")
            if (
                "param" in said.lower()
                or "param" in a.id.lower()
                or said.startswith("dict")
            ):
                return _EveryKey()
        return self.stand_in

    # --- a text put together in the def

    def _local_text(self, place: Place, seen: set[tuple[str, int, str]]) -> None:
        """Each statement that adds to the text is worked out with an empty text and stand-ins."""
        if place.how not in (ATTRIBUTE, DICT, BIND):
            return
        d, module = def_of(
            self.source.statement(place.path, place.line)
        ), self.panda.module(place.path)
        k = self.calls.at(place.path, place.line)
        if (
            k is None
            or d is None
            or k in self.family
            and place.how == ATTRIBUTE
            and self._own_method(k)
        ):
            return
        try:
            value = ast.parse(place.formula, mode="eval").body
        except SyntaxError:
            return
        if self._joined(value, d, module, k):
            return
        if not isinstance(value, ast.Name):
            self.rest.append((place.id, place.formula[:SHORT]))
            return
        found = False
        for n in nodes(d):
            into = (
                n.targets
                if isinstance(n, ast.Assign)
                else [n.target] if isinstance(n, ast.AugAssign) else []
            )
            if not any(isinstance(t, ast.Name) and t.id == value.id for t in into):
                continue
            line: int = n.lineno  # type: ignore[attr-defined]
            if (place.path, line, value.id) in seen:
                found = True
                continue
            seen.add((place.path, line, value.id))
            one = (f"{place.path.split('/')[-1]}:{line}", k.last)
            try:
                items = self._added(n.value, value.id, module)  # type: ignore[attr-defined]
            except Exception:
                self.failed.append((one[0], ast.unparse(n)))
                continue
            found = found or bool(items)
            for item in items:
                self.items[item].append((" ".join(one), LOCAL))
        if not found:
            self.rest.append((place.id, f"handed or read: {value.id}"))

    def _added(self, value: ast.expr, name: str, module: Any) -> list[str]:
        space: dict[str, Any] = collections.defaultdict(_Seven)
        space.update(module.__dict__)
        space[name] = ""
        for z in ast.walk(value):
            if isinstance(z, ast.Name) and z.id != name and not hasattr(module, z.id):
                if not hasattr(__import__("builtins"), z.id):
                    space[z.id] = _Seven()
        return self._names(_value(value, dict(space)))

    def _joined(self, value: ast.expr, d: Any, module: Any, k: DefKey) -> bool:
        """A list joined: what is added to it.  A name that the def is handed is looked up at each call."""
        if not (
            isinstance(value, ast.Call)
            and called_name(value) == "join"
            and isinstance(value.func, ast.Attribute)
        ):
            return False
        if not value.args or not isinstance(value.args[0], ast.Name):
            return False
        adds = [
            n.args[0]
            for n in nodes(d)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "append"
            and ast.unparse(n.func.value) == value.args[0].id
            and isinstance(n.args[0], ast.JoinedStr)
        ]
        names = [a.arg for a in d.args.args][1:]
        for add in adds:
            for by, line in self.calls.callers.get(k, ()):
                statement, there = self.source.statement(
                    by.path, line
                ), self.panda.module(by.path)
                call = next(
                    (
                        n
                        for n in ast.walk(statement)
                        if isinstance(n, ast.Call)
                        and getattr(n.func, "attr", None) == k.last
                    ),
                    None,
                )
                if call is None:
                    continue
                own = {
                    n: self._given(a, there, def_of(statement))
                    for n, a in zip(names, call.args, strict=False)
                }
                spelled = len(call.args) > 1 and isinstance(
                    call.args[1], (ast.Constant, ast.Subscript)
                )
                one = (f"{by.path.split('/')[-1]}:{line} {by.last}", k.last)
                if spelled:
                    for item in self._names(_value(add, dict(module.__dict__), own)):
                        self.items[item].append(one)
                else:
                    self.items[_NAMED_BY_CALLER].append(one)
        return bool(adds)

    # --- what may be any

    def _any(self) -> list[By]:
        """The calls that did not run, or put nothing, may have put any item: they stand beside every one."""
        named = {one for several in self.items.values() for one in several}
        away = {one for several in self.away.values() for one in several}
        found = {one for one in self.silent if one not in away and one not in named}
        lines = {one[0] for one in named}
        found |= {(where, last) for where, last in self.failed if where not in lines}
        for item in [i for i in self.items if i in ("7", _NAMED_BY_CALLER)]:
            found |= set(self.items.pop(item))
        # a def that is no method of the thing adds nothing of its own where each of its lines is accounted for by itself
        accounted = {
            where.split(" ")[0]
            for several in [*self.items.values(), *self.away.values()]
            for where, _ in several
        }
        accounted |= {where for where, _ in self.rest}
        own: dict[str, set[str]] = collections.defaultdict(set)
        for place in self.places:
            k = self.calls.at(place.path, place.line)
            if k:
                own[k.last].add(place.id)
        methods = {k.last for k in self.family if self._own_method(k)}
        return sorted(
            one
            for one in found
            if one[1] == LOCAL
            or not own.get(one[1])
            or one[1] in methods
            or not own[one[1]] <= accounted
        )


_NAMED_BY_CALLER = "(any: named by the caller)"
