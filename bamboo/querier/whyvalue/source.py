"""The pin's source as trees, and the small questions every other part asks of them.

Nothing here knows a class, a column or a def of PanDA by name.
"""

from __future__ import annotations

import ast
import functools
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional, Union

#: What stands round a node: the node above, the field it is held in, its place there where that is a list.
Above = tuple[Optional[ast.AST], Optional[str], Optional[int]]
Def = Union[ast.FunctionDef, ast.AsyncFunctionDef]

FAR = 10**9

#: Builtins that only work something out.
WORKS_OUT = frozenset(
    "int str float len bool isinstance max min round abs sorted list tuple set dict range enumerate zip any all sum"
    " type repr divmod pow".split()
)
#: Methods of texts and containers that change nothing.
READS = frozenset(
    "get keys values items index count group groups split rsplit strip lstrip rstrip lower upper replace startswith"
    " endswith find join format title capitalize isdigit copy".split()
)
_PURE_MODULES = ("re", "math")
_PURE = frozenset(
    "match search sub compile findall fullmatch split floor ceil sqrt log log10 exp pow".split()
)
#: Statements after which, or in which, a def does more than work something out.
ACTS = (
    ast.Global,
    ast.Nonlocal,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.With,
    ast.Import,
    ast.ImportFrom,
    ast.Delete,
)


def above_of(node: ast.AST) -> Above:
    found: Above = getattr(node, "_above", (None, None, None))
    return found


def parent(node: ast.AST) -> Optional[ast.AST]:
    return above_of(node)[0]


def nodes(node: ast.AST) -> list[ast.AST]:
    """``ast.walk``, kept on the node."""
    kept: Optional[list[ast.AST]] = getattr(node, "_nodes", None)
    if kept is None:
        kept = list(ast.walk(node))
        node._nodes = kept  # type: ignore[attr-defined]
    return kept


def def_of(node: Optional[ast.AST]) -> Optional[Def]:
    while node is not None and not isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        node = parent(node)
    return node


def ancestors(
    node: ast.AST, top: Optional[ast.AST]
) -> Iterator[tuple[Any, str, Optional[int], Any]]:
    """(the node above, its field, the place there, the node below), from the inside out, up to *top*."""
    below: Optional[ast.AST] = node
    while below is not top and below is not None:
        over, held, place = above_of(below)
        yield over, held or "", place, below
        below = over


def block(over: Any, held: str) -> Optional[list[Any]]:
    """The statements that stand in this field, where it is a block."""
    found = getattr(over, held, None)
    return found if isinstance(found, list) else None


def targets(statement: ast.AST) -> list[ast.expr]:
    """What an assignment puts into, a tuple opened."""
    if isinstance(statement, ast.Assign):
        held = statement.targets
    elif isinstance(statement, (ast.AugAssign, ast.AnnAssign)):
        held = [statement.target]
    else:
        return []
    return [x for t in held for x in (t.elts if isinstance(t, ast.Tuple) else [t])]


def called_name(call: ast.Call) -> Optional[str]:
    """``f`` of ``f()`` and of ``x.f()``."""
    return getattr(call.func, "attr", getattr(call.func, "id", None))


def stored(name: str, tree: ast.AST) -> bool:
    """Whether a statement in *tree* puts this name."""
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        for n in nodes(tree)
    )


def parameters(d: Def) -> set[str]:
    return {a.arg for a in d.args.args + d.args.kwonlyargs}


def last_set(name: str, at: Optional[ast.AST], d: Optional[ast.AST]) -> Any:
    """The one assignment that surely put this name last before the statement *at*, or None."""
    below = at
    while below is not d and below is not None:
        over, held, _ = above_of(below)
        here = block(over, held or "")
        if here is not None and isinstance(below, ast.stmt):
            for one in reversed(here[: here.index(below)]):
                if (
                    isinstance(one, (ast.Assign, ast.AnnAssign))
                    and one.value is not None
                ):
                    into = one.targets if isinstance(one, ast.Assign) else [one.target]
                    if [ast.unparse(t) for t in into] == [name]:
                        return one
                if stored(name, one):
                    return None
        if isinstance(over, (ast.For, ast.While)) and stored(name, over):
            return None
        below = over
    return None


class Source:
    """The trees of ``pandaserver`` and ``pandajedi`` under one root."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._trees: dict[str, ast.Module] = {}
        self._quiet: dict[tuple[str, tuple[str, ...]], bool] = {}

    def tree(self, path: str) -> ast.Module:
        if path not in self._trees:
            tree = ast.parse((self.root / path).read_text())
            for node in ast.walk(tree):
                for held, value in ast.iter_fields(node):
                    under = value if isinstance(value, list) else [value]
                    for place, child in enumerate(under):
                        if isinstance(child, ast.AST):
                            child._above = (node, held, place)  # type: ignore[attr-defined]
            self._trees[path] = tree
        return self._trees[path]

    @functools.cached_property
    def paths(self) -> list[str]:
        """Every file of the two packages, tests left out."""
        return [
            p.relative_to(self.root).as_posix()
            for top in ("pandaserver", "pandajedi")
            for p in sorted((self.root / top).rglob("*.py"))
            if "test" not in p.name
        ]

    @functools.cached_property
    def class_names(self) -> frozenset[str]:
        """Every name the source gives to a class, and python's own classes."""
        import builtins

        found = {k for k, v in vars(builtins).items() if isinstance(v, type)}
        for path in self.root.glob("panda*/**/*.py"):
            text = path.read_text(errors="replace")
            found |= set(re.findall(r"^\s*class\s+(\w+)", text, re.M))
        return frozenset(found)

    @functools.cached_property
    def defs_named(self) -> dict[str, list[ast.FunctionDef]]:
        found: dict[str, list[ast.FunctionDef]] = {}
        for path in self.paths:
            for node in ast.walk(self.tree(path)):
                if isinstance(node, ast.FunctionDef):
                    found.setdefault(node.name, []).append(node)
        return found

    def statement(self, path: str, line: int) -> Any:
        """The smallest statement that holds the line."""
        return self._statements(path).get(line)

    @functools.lru_cache(maxsize=None)  # noqa: B019 - one Source a process
    def _statements(self, path: str) -> dict[int, ast.stmt]:
        best: dict[int, ast.stmt] = {}
        for node in nodes(self.tree(path)):
            if isinstance(node, ast.stmt):
                end = node.end_lineno or node.lineno
                for line in range(node.lineno, end + 1):
                    had = best.get(line)
                    if (
                        had is None
                        or end - node.lineno <= (had.end_lineno or 0) - had.lineno
                    ):
                        best[line] = node
        return best

    def quiet(self, name: Optional[str], busy: tuple[str, ...] = ()) -> bool:
        """Whether every def of this name only works something out: it puts nothing into any thing, asks no DB, file or
        clock, and calls only such defs."""
        if name is None:
            return False
        key = (name, busy)
        if key not in self._quiet:
            found = self.defs_named.get(name, [])
            self._quiet[key] = (
                bool(found)
                and name not in busy
                and len(found) < 9
                and all(self._still(d, (*busy, name)) for d in found)
            )
        return self._quiet[key]

    def _still(self, d: ast.AST, busy: tuple[str, ...]) -> bool:
        own = {
            n.id
            for n in ast.walk(d)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        for n in ast.walk(d):
            if isinstance(n, (*ACTS, ast.Try)):
                return False
            if isinstance(n, (ast.Attribute, ast.Subscript)) and not isinstance(
                n.ctx, ast.Load
            ):
                return False
            if not isinstance(n, ast.Call):
                continue
            name, of = called_name(n), n.func
            if isinstance(of, ast.Name) and name in WORKS_OUT and name not in own:
                continue
            if isinstance(of, ast.Attribute):
                if name in READS and name not in self.defs_named:
                    continue
                if (
                    isinstance(of.value, ast.Name)
                    and of.value.id in _PURE_MODULES
                    and of.value.id not in own
                    and name in _PURE
                ):
                    continue
            if not self.quiet(name, busy):
                return False
        return True
