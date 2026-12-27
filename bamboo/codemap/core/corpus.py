"""The corpus's definitions, read once: a :class:`DefRecord` for each function, class and lambda (spec v0.6 1.1, 1.3;
design p216 3.1).  Python 3.11's rules, written so that they do not depend on the version:

- **qualname** is PEP 3155's: ``C.m`` for a method, ``f.<locals>.g`` for a function inside a function,
  ``f.<locals>.<lambda>`` for a lambda.  A comprehension makes no scope of its own here (Python 3.12 inlines list, set
  and dict comprehensions, PEP 709): a lambda inside one is the enclosing scope's.
- **ordinal**: the definition's place among the module's definitions of the same qualname, in source order, from 0.
- **scope**: a ``def`` or ``class`` statement's decorators, defaults, bases and annotations run in the enclosing scope,
  so a lambda written there belongs to the enclosing scope too.
- **binding**, among the definitions one scope binds a name with: ``bound`` -- at the scope's top level, with no later
  definition of the name in the scope; ``replaced`` -- a later definition at the scope's top level rebinds the name;
  ``alternative`` -- inside a branch (``if``, ``try``, a loop, ``with``, ``match``), or followed only by definitions
  inside branches, so which one the name holds depends on the run.  A property's ``.setter`` / ``.getter`` /
  ``.deleter`` extends the property instead of replacing it: the accessors share the property's binding, each with
  its ``accessor``.  A lambda binds no name; its binding is ``bound``.

Each definition's key is set on its node at parse time (``_cm_key``), so no reading keys a node by ``id()``.
"""

from __future__ import annotations

import ast
from bisect import bisect_right
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

from bamboo.codemap.core import trees
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    Scope,
    Span,
    StmtKey,
)

#: The attribute a definition's node carries its key under.
KEY_ATTRIBUTE = "_cm_key"

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_BRANCHING = (ast.If, ast.Try, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Match)
_TRY_STAR = getattr(ast, "TryStar", None)


@dataclass(frozen=True, slots=True)
class DefRecord:
    """What the map knows of one definition beside its key (the schema's ``DefRecord``)."""

    key: DefKey
    kind: str  # function | class | lambda
    span: Span
    name: str
    parent: Scope
    cls: Optional[DefKey]
    accessor: str  # getter | setter | deleter | none
    binding: str  # bound | alternative | replaced
    is_async: bool


@dataclass(frozen=True, slots=True)
class NotFound:
    """Why a path or a line names nothing of the corpus."""

    reason: str  # outside-corpus | no-such-line


def base_name(base: ast.expr) -> str:
    """The name a class's base is read by: its last dotted part, a subscript's value unwrapped (``FactoryBase[Y]`` is
    ``FactoryBase``, ``mod.Base`` is ``Base``) -- the one reading of every resolver that goes up or down a class's
    bases by name (core.view's __init__ stops, core.byname, panda.dispatch; R884 4)."""
    held = base.value if isinstance(base, ast.Subscript) else base
    return ast.unparse(held).rsplit(".", 1)[-1]


def span_of(module: Module, node: ast.AST) -> Span:
    """*node*'s Span in *module*, as ``ast`` places it."""
    return Span(
        module,
        node.lineno,  # type: ignore[attr-defined]
        node.col_offset,  # type: ignore[attr-defined]
        node.end_lineno or node.lineno,  # type: ignore[attr-defined]
        node.end_col_offset if node.end_col_offset is not None else node.col_offset,  # type: ignore[attr-defined]
    )


def _place(node: ast.AST) -> tuple[int, int]:
    """Where *node* starts: two definitions of one scope never start at one place."""
    return (node.lineno, node.col_offset)  # type: ignore[attr-defined]


def _decorator_names(node: ast.AST) -> list[str]:
    return [ast.unparse(one) for one in getattr(node, "decorator_list", [])]


def _accessor(node: ast.AST, name: str) -> str:
    names = _decorator_names(node)
    if "property" in names or f"{name}.getter" in names:
        return "getter"
    if f"{name}.setter" in names:
        return "setter"
    if f"{name}.deleter" in names:
        return "deleter"
    return "none"


def _extends_property(node: ast.AST, name: str) -> bool:
    return any(one in (f"{name}.setter", f"{name}.getter", f"{name}.deleter") for one in _decorator_names(node))


class _Scope:
    """One scope's own definitions while the module is read: the defs and classes its statements bind, in source
    order, each with whether it sits at the scope's top level."""

    def __init__(self, qualname: str, key: Scope, in_function: bool, cls: Optional[DefKey]) -> None:
        self.qualname = qualname
        self.key = key
        self.in_function = in_function
        self.cls = cls
        self.binds: list[tuple[ast.AST, bool]] = []  # (def or class node, at top level)
        self.lambdas: list[ast.Lambda] = []


class DefIndex:
    """Every definition of the corpus's modules, by key and by node, and the lookups of spec 1.3."""

    def __init__(self, modules: Iterable[tuple[Module, ast.Module]]) -> None:
        self.records: dict[DefKey, DefRecord] = {}
        self.trees: dict[Module, ast.Module] = {}
        self._by_path: dict[str, Module] = {}
        self._defs_by_module: dict[Module, list[DefRecord]] = {}
        self._stmts_by_module: dict[Module, tuple[list[int], list[ast.stmt]]] = {}
        for module, tree in modules:
            self.trees[module] = tree
            self._by_path[module.path] = module
            self._read(module, tree)

    # --- building ---------------------------------------------------------------------------------------------

    def _read(self, module: Module, tree: ast.Module) -> None:
        top = _Scope("", ModuleBody(module), False, None)
        self._scan_body(tree.body, top, top_level=True)
        counts: dict[str, int] = {}
        pending = [top]
        while pending:
            scope = pending.pop(0)
            bindings = self._bindings(scope)
            members: list[ast.AST] = sorted(
                [node for node, _top in scope.binds] + list(scope.lambdas),
                key=lambda node: (node.lineno, node.col_offset),  # type: ignore[attr-defined]
            )
            for node in members:
                is_lambda = isinstance(node, ast.Lambda)
                name = "<lambda>" if is_lambda else node.name  # type: ignore[attr-defined]
                joiner = ".<locals>." if scope.in_function else "."
                qualname = f"{scope.qualname}{joiner}{name}" if scope.qualname else name
                ordinal = counts.get(qualname, 0)
                counts[qualname] = ordinal + 1
                key = DefKey(module, qualname, ordinal)
                setattr(node, KEY_ATTRIBUTE, key)
                kind = "lambda" if is_lambda else "class" if isinstance(node, ast.ClassDef) else "function"
                record = DefRecord(
                    key=key,
                    kind=kind,
                    span=span_of(module, node),
                    name=name,
                    parent=scope.key,
                    cls=scope.cls,
                    accessor="none" if is_lambda or kind == "class" else _accessor(node, name),
                    binding="bound" if is_lambda else bindings[_place(node)],
                    is_async=isinstance(node, ast.AsyncFunctionDef),
                )
                self.records[key] = record
                self._defs_by_module.setdefault(module, []).append(record)
                inner = _Scope(
                    qualname,
                    ClassBody(key) if kind == "class" else key,
                    in_function=kind != "class",
                    cls=key if kind == "class" else None,
                )
                if is_lambda:
                    self._scan_expr(node.body, inner)  # type: ignore[attr-defined]
                else:
                    self._scan_body(node.body, inner, top_level=True)  # type: ignore[attr-defined]
                pending.append(inner)
        statements = sorted(
            (node for node in ast.walk(tree) if isinstance(node, ast.stmt)),
            key=lambda node: (node.lineno, node.col_offset),
        )
        self._stmts_by_module[module] = ([node.lineno for node in statements], statements)

    def _scan_body(self, body: list[ast.stmt], scope: _Scope, top_level: bool) -> None:
        """The definitions *body*'s statements bind in *scope*, and the lambdas its expressions hold."""
        for statement in body:
            if isinstance(statement, _DEFS):
                scope.binds.append((statement, top_level))
                # decorators, defaults, bases, keywords and annotations run in the enclosing scope
                for part in (
                    *statement.decorator_list,
                    *getattr(statement, "bases", []),
                    *(one.value for one in getattr(statement, "keywords", [])),
                ):
                    self._scan_expr(part, scope)
                arguments = getattr(statement, "args", None)
                if arguments is not None:
                    for default in [*arguments.defaults, *(one for one in arguments.kw_defaults if one is not None)]:
                        self._scan_expr(default, scope)
                    for argument in [
                        *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg,
                        arguments.kwarg,
                    ]:  # fmt: skip
                        if argument is not None and argument.annotation is not None:
                            self._scan_expr(argument.annotation, scope)
                returns = getattr(statement, "returns", None)
                if returns is not None:
                    self._scan_expr(returns, scope)
                continue
            branching = isinstance(statement, _BRANCHING) or (_TRY_STAR is not None and isinstance(statement, _TRY_STAR))
            for _field, value in ast.iter_fields(statement):
                if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                    self._scan_body(value, scope, top_level and not branching)
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, (ast.ExceptHandler, ast.match_case)):
                            for _sub_field, sub in ast.iter_fields(item):
                                if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                                    self._scan_body(sub, scope, False)
                                elif isinstance(sub, ast.AST):
                                    self._scan_expr(sub, scope)
                        elif isinstance(item, ast.AST):
                            self._scan_expr(item, scope)
                elif isinstance(value, ast.AST):
                    self._scan_expr(value, scope)

    def _scan_expr(self, node: ast.AST, scope: _Scope) -> None:
        """The lambdas *node* holds outside any nested lambda: the scope's own (a comprehension is transparent)."""
        pending = [node]
        while pending:
            here = pending.pop()
            if isinstance(here, ast.Lambda):
                scope.lambdas.append(here)
                # its defaults run here; its body is the lambda's own scope
                pending.extend(here.args.defaults)
                pending.extend(one for one in here.args.kw_defaults if one is not None)
                continue
            if isinstance(here, ast.stmt):
                continue
            pending.extend(ast.iter_child_nodes(here))

    @staticmethod
    def _bindings(scope: _Scope) -> dict[tuple[int, int], str]:
        """Each def or class node of *scope*, by its place, -> its binding (the module docstring's rule)."""
        by_name: dict[str, list[tuple[ast.AST, bool]]] = {}
        for node, top in scope.binds:
            by_name.setdefault(node.name, []).append((node, top))  # type: ignore[attr-defined]
        found: dict[tuple[int, int], str] = {}
        for name, defs in by_name.items():
            # a property's accessors join the definition they extend: one unit per binding statement that replaces
            units: list[list[tuple[ast.AST, bool]]] = []
            for node, top in defs:
                if units and _extends_property(node, name):
                    units[-1].append((node, top))
                else:
                    units.append([(node, top)])
            for i, unit in enumerate(units):
                top = all(one for _node, one in unit)
                later = units[i + 1 :]
                if not top:
                    binding = "alternative"
                elif any(all(one for _n, one in other) for other in later):
                    binding = "replaced"
                elif later:
                    binding = "alternative"
                else:
                    binding = "bound"
                for node, _top in unit:
                    found[_place(node)] = binding
        return found

    # --- reading ----------------------------------------------------------------------------------------------

    def record_of(self, node: ast.AST) -> Optional[DefRecord]:
        """The record of a definition's node, by the key its node carries."""
        key = getattr(node, KEY_ATTRIBUTE, None)
        return self.records.get(key) if key is not None else None

    def module_at(self, path: str, prefixes: Sequence[str] = ()) -> Union[Module, NotFound]:
        """The module of the corpus a path names: a corpus path as it is, or a path an installation gives (a
        traceback's ``File ...``) less the first of *prefixes* it starts with (the deployment's site-packages)."""
        for candidate in (path, *(path[len(one) :] for one in prefixes if path.startswith(one))):
            module = self._by_path.get(candidate.lstrip("/"))
            if module is not None:
                return module
        return NotFound("outside-corpus")

    def def_at(self, path: str, line: int, prefixes: Sequence[str] = ()) -> Union[Scope, NotFound]:
        """The innermost definition holding *line* of *path* -- a function, a class or a lambda --, the module's body
        where none does (spec 1.3).  A decorator's line is the enclosing scope's: the ``def`` statement runs there."""
        module = self.module_at(path, prefixes)
        if isinstance(module, NotFound):
            return module
        tree = self.trees[module]
        last = max((node.end_lineno or node.lineno) for node in tree.body) if tree.body else 0
        if not 1 <= line <= last:
            return NotFound("no-such-line")
        best: Optional[DefRecord] = None
        for record in self._defs_by_module.get(module, []):
            if record.span.line <= line <= record.span.end_line and (
                best is None or (record.span.line, -record.span.end_line) >= (best.span.line, -best.span.end_line)
            ):
                best = record
        return best.key if best is not None else ModuleBody(module)

    def stmt_at(self, path: str, line: int, prefixes: Sequence[str] = ()) -> Union[StmtKey, NotFound]:
        """The innermost statement holding *line* of *path* (spec 1.3)."""
        module = self.module_at(path, prefixes)
        if isinstance(module, NotFound):
            return module
        starts, statements = self._stmts_by_module[module]
        best: Optional[ast.stmt] = None
        for statement in statements[: bisect_right(starts, line)]:
            end = statement.end_lineno or statement.lineno
            if statement.lineno <= line <= end and (
                best is None or (statement.lineno, -end) >= (best.lineno, -(best.end_lineno or best.lineno))
            ):
                best = statement
        return span_of(module, best) if best is not None else NotFound("no-such-line")


def read_modules(sources: Iterable[tuple[Module, bytes]]) -> DefIndex:
    """A :class:`DefIndex` of *sources*, each parsed once, as they are written: no corpus's rule is laid on them, as they
    may be a part of one.  A pin is read by :func:`bamboo.codemap.core.flowview.read_pin`."""
    return DefIndex((module, trees.parse(source, filename=module.path)) for module, source in sources)
