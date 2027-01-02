"""One pin as the answering side sees it: its source, its classes, the calls the map knows, and what the names of a def
are things of."""

from __future__ import annotations

import ast
import builtins
import functools
from collections import defaultdict
from typing import Any, NamedTuple, Optional

from .calls import Calls, DefKey
from .panda import ENTITIES, JOB, OTHER_SPECS, SITE, TASK, Panda
from .source import Source, called_name, def_of, nodes
from .wholenumbers import WholeNumbers

#: The Specs whose things are known as such in a def.
SPECS = (TASK.spec, SITE, JOB.spec)
#: Builtins that work something out and change nothing.
TELLS = frozenset(
    "int str float len bool isinstance max min round abs sorted list tuple set range any all sum".split()
)


class Sent(NamedTuple):
    """What a statement's own text puts into a column: a literal, a column, an expression."""

    value: str
    text: str


def said(annotation: Optional[ast.AST]) -> Optional[str]:
    """The class that a declaration names first."""
    if annotation is None:
        return None
    return ast.unparse(annotation).split("|")[0].strip().strip("'\"")


class Pin:
    def __init__(
        self,
        source: Source,
        panda: Panda,
        calls: Calls,
        sent: dict[tuple[str, int, str], list[Sent]],
    ) -> None:
        """sent: (file, line of the statement, column) -> what its own text puts there"""
        self.source, self.panda, self.calls, self.sent = source, panda, calls, sent
        self.whole = WholeNumbers(source)
        self._kept: dict[Any, Any] = {}

    def once(self, key: tuple[Any, ...], make: Any) -> Any:
        """What is worked out once per pin."""
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def statement(self, path: str, line: int) -> Any:
        return self.source.statement(path, line)

    def def_at(self, path: str, line: int) -> Any:
        return def_of(self.source.statement(path, line))

    def gives(self, name: str) -> Optional[str]:
        """The one class that every def of this name says it gives."""
        said_ = {said(d.returns) for d in self.source.defs_named.get(name, ())}
        return next(iter(said_)) if len(said_) == 1 else None

    def types(self, d: Any) -> dict[str, str]:
        """name -> the class of what it holds all through the def"""
        found: dict[str, str] = self.once(("types", id(d)), lambda: self._types(d))
        return found

    def _types(self, d: Any) -> dict[str, str]:
        found = {
            a.arg: str(said(a.annotation))
            for a in d.args.args + d.args.kwonlyargs
            if a.annotation
        }
        given: dict[str, set[Optional[str]]] = defaultdict(set)
        for n in nodes(d):
            if (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
            ):
                given[n.targets[0].id].add(self._made_by(n.value, found))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                given[n.target.id].add(said(n.annotation))
        for name, several in given.items():
            one = next(iter(several))
            if name not in found and len(several) == 1 and one is not None:
                found[name] = one
            elif name in found and several != {found[name]}:
                del found[name]  # handed as one thing and then called another
        return found

    def _made_by(self, value: ast.expr, known: dict[str, str]) -> Optional[str]:
        name = called_name(value) if isinstance(value, ast.Call) else None
        if name is None or not isinstance(value, ast.Call):
            return None
        if name in (JOB.spec, TASK.spec):
            return name
        if name == "copy" and value.args and isinstance(value.args[0], ast.Name):
            if known.get(value.args[0].id) == JOB.spec:
                return JOB.spec
        return self.gives(name)

    def stores(self, k: DefKey) -> frozenset[str]:
        """The names of the attributes that the def puts, of whatever thing."""

        def made() -> frozenset[str]:
            d = self.calls.node(k)
            return (
                frozenset(
                    n.attr
                    for n in nodes(d)
                    if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load)
                )
                if d
                else frozenset()
            )

        found: frozenset[str] = self.once(("stores", k), made)
        return found

    def may_put(self, k: DefKey, entity: str, column: str) -> bool:
        """Whether the def, or one it comes to, has a line for the column."""
        return bool(
            self.once(
                ("may put", k, entity, column),
                lambda: any(
                    p.entity == entity and p.column == column
                    for to in self.calls.reach(k)
                    for p in self.calls.puts.get(to, ())
                ),
            )
        )


#: Every Spec that a formula calls by its class.
NAMED_SPECS = frozenset({*SPECS, *OTHER_SPECS})
ENTITY_OF = {e.spec: e for e in ENTITIES.values()}


@functools.lru_cache(maxsize=None)
def is_builtin(name: str) -> bool:
    return hasattr(builtins, name)
