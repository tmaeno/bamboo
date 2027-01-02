"""Which def calls which, and which def puts which column of a Spec: what the map says, as :mod:`.makecalls` took it."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple, Optional

from .source import Source, called_name, nodes


class DefKey(NamedTuple):
    path: str
    name: str  #: with its class: ``JobSpec.setErrDiag``

    @property
    def last(self) -> str:
        return self.name.split(".")[-1]


class Put(NamedTuple):
    entity: str
    column: str
    line: int


class Calls:
    def __init__(
        self,
        source: Source,
        spans: Mapping[DefKey, tuple[int, int]],
        calls: Mapping[DefKey, Iterable[tuple[int, DefKey]]],
        puts: Mapping[DefKey, Iterable[Put]],
    ) -> None:
        self.source = source
        self.spans = dict(spans)
        self.calls = {k: frozenset(v) for k, v in calls.items()}
        self.puts = {k: frozenset(v) for k, v in puts.items()}
        into: dict[DefKey, set[tuple[DefKey, int]]] = defaultdict(set)
        for k, several in self.calls.items():
            for line, to in several:
                into[to].add((k, line))
        self.callers = {k: sorted(v) for k, v in into.items()}
        self._in_file: dict[str, list[tuple[int, int, DefKey]]] = defaultdict(list)
        for k, (first, last) in self.spans.items():
            self._in_file[k.path].append((first, last, k))
        self._reach: dict[Optional[DefKey], frozenset[Any]] = {}
        self._above: dict[Optional[DefKey], frozenset[Any]] = {}
        self._nodes: dict[DefKey, Optional[ast.FunctionDef]] = {}

    def to_json(self) -> dict[str, Any]:
        return {
            "spans": [[*k, *v] for k, v in sorted(self.spans.items())],
            "calls": [
                [*k, line, *to]
                for k, v in sorted(self.calls.items())
                for line, to in sorted(v)
            ],
            "puts": [[*k, *p] for k, v in sorted(self.puts.items()) for p in sorted(v)],
        }

    @classmethod
    def from_json(cls, source: Source, data: Mapping[str, Any]) -> Calls:
        calls: dict[DefKey, set[tuple[int, DefKey]]] = defaultdict(set)
        puts: dict[DefKey, set[Put]] = defaultdict(set)
        for path, name, line, *to in data["calls"]:
            calls[DefKey(path, name)].add((line, DefKey(*to)))
        for path, name, *put in data["puts"]:
            puts[DefKey(path, name)].add(Put(*put))
        spans = {DefKey(p, n): (a, b) for p, n, a, b in data["spans"]}
        return cls(source, spans, calls, puts)

    def at(self, path: str, line: int) -> Optional[DefKey]:
        """The innermost def that holds the line."""
        found = [
            (b - a, k) for a, b, k in self._in_file.get(path, ()) if a <= line <= b
        ]
        return min(found)[1] if found else None

    def calls_of(self, k: Optional[DefKey], first: int, last: int) -> list[DefKey]:
        """What the calls on these lines of the def may come to."""
        return (
            [to for line, to in self.calls.get(k, ()) if first <= line <= last]
            if k
            else []
        )

    def called_by(self, k: Optional[DefKey], call: ast.Call) -> list[DefKey]:
        """What this very call may come to."""
        name = called_name(call)
        found = self.calls_of(k, call.lineno, call.end_lineno or call.lineno)
        return [to for to in found if to.last == name]

    def reach(self, k: Optional[DefKey]) -> frozenset[Any]:
        """Every def that the def comes to, itself with it."""
        if k not in self._reach:
            self._reach[k] = self._closure(
                k, lambda one: (to for _, to in self.calls.get(one, ()))
            )
        return self._reach[k]

    def above(self, k: Optional[DefKey]) -> frozenset[Any]:
        """Every def that comes to the def, itself with it."""
        if k not in self._above:
            self._above[k] = self._closure(
                k, lambda one: (by for by, _ in self.callers.get(one, ()))
            )
        return self._above[k]

    @staticmethod
    def _closure(k: Optional[DefKey], next_to: Any) -> frozenset[Any]:
        found, todo = {k}, [k]
        while todo:
            for one in next_to(todo.pop()):
                if one not in found:
                    found.add(one)
                    todo.append(one)
        return frozenset(found)

    def unseen_start(self, k: Any) -> bool:
        """A method that no call the map knows comes to: who calls it, and when, is not known."""
        return "." in k.name and not self.callers.get(k)

    def node(self, k: DefKey) -> Optional[ast.FunctionDef]:
        if k not in self._nodes:
            self._nodes[k] = self._find(k)
        return self._nodes[k]

    def _find(self, k: DefKey) -> Optional[ast.FunctionDef]:
        try:
            tree = self.source.tree(k.path)
        except (OSError, SyntaxError):
            return None
        for n in nodes(tree):
            if (
                isinstance(n, ast.FunctionDef)
                and n.name == k.last
                and self.at(k.path, n.lineno) == k
            ):
                return n
        return None

    def first_argument_is_python_s(self, call: ast.Call, arguments: list[str]) -> bool:
        """Whether python itself puts the first argument: it does for ``x.f(..)``, and not for ``Base.f(self, ..)``,
        where x is a class."""
        if arguments[:1] not in (["self"], ["cls"]) or not isinstance(
            call.func, ast.Attribute
        ):
            return False
        on: ast.AST = call.func.value
        name = getattr(on, "attr", getattr(on, "id", None))
        while isinstance(on, ast.Attribute):
            on = on.value
        if arguments[0] == "self" and isinstance(on, ast.Name) and on.id != "self":
            if self._true_name(call, name) in self.source.class_names:
                return False
        return True

    @staticmethod
    def _true_name(node: ast.AST, name: Optional[str]) -> Optional[str]:
        """What the file imported under this name."""
        top = node
        while (over := getattr(top, "_above", (None,))[0]) is not None:
            top = over
        for n in nodes(top):
            if isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.asname and a.asname == name:
                        name = a.name
        return name
