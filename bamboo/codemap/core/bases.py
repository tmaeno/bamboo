"""What each class statement of the corpus is built on when Python runs it, and so its method resolution order and the
classes below it (:class:`ClassBases`; M3, the fix of row 2's class families, R1657).

- **A base clause is read through what binds its name**, never by its spelling: the scope the class statement is in (a
  class body, a function and those around it), then the module, then the module an import names, through any number of
  re-exports; an assignment is what its value names, a subscript (``FactoryBase[T]``) the class subscripted.  Every
  binding counts, in every arm: the class statement itself, an assignment of the name after it, and a store into the
  module's global from elsewhere (*stores*: core.rebound.module_stores).  An arm only a type checker runs binds nothing:
  ``typing.TYPE_CHECKING`` is False when Python runs the module (core.calls.checking_test, the reading the call resolver
  rests on too).  A decorated class statement binds its class only under :data:`KEEPS_ITS_CLASS`.
- **One binding, run always: the base is that class.**  Several, or one under a condition: it may be each of them.  A
  clause this does not follow (a call's value, a name a loop or an import ``*`` binds): it may be any class.
- :meth:`ClassBases.order` is Python's own (C3) over the corpus's classes, None where a clause of the line is not sure
  or names a class outside the corpus other than ``object``: that class's own code is not read.
- :meth:`ClassBases.below` keeps the two apart: the classes that are below one, and those that may be.
- **The files the corpus walks past** are read for the way through them only: a corpus class whose base is a class of
  such a file, itself below a corpus class, is below it.  Its order is None, as with any class outside the corpus.

mypy's order is not asked: it reads ``TYPE_CHECKING`` as true (``class TaskBuffer(_DBProxyAPI)`` is a DBProxy to it),
and of two bindings it keeps the one its own target runs.

Not seen (the boundary): a class a call makes (``type(name, bases, dict)``) or code outside the pin defines; a class
statement run by ``exec``; a metaclass's own ``mro``.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, NamedTuple, Optional, Union

from bamboo.codemap.core.calls import checking_test
from bamboo.codemap.core.corpus import DefIndex
from bamboo.codemap.core.keys import DefKey, Module

#: The decorators that hand back the class they are given, or one of the same body and bases (dataclass's ``slots``).
KEEPS_ITS_CLASS = ("dataclasses.dataclass", "enum.unique", "functools.total_ordering", "typing.final",
                   "typing.runtime_checkable")  # fmt: skip

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


class _Class(NamedTuple):
    """A class statement of the corpus or of a file walked past."""

    module: Module
    node: ast.ClassDef


@dataclass(frozen=True)
class _Outside:
    """A class outside the pin's files, by the name that leads to it."""

    name: str


@dataclass(frozen=True)
class _File:
    """A module a name is bound to: its dotted name."""

    dotted: str


@dataclass(frozen=True)
class _Unread:
    """A name or a value this does not follow, and why."""

    why: str


_Named = Union[_Class, _Outside, _File, _Unread]
_OBJECT = _Outside("builtins.object")


class _Bound(NamedTuple):
    """One binding of a name: its statement (None: a store from elsewhere, its value given), the value (None: not a
    value's), whether it always runs, and the module the value is read in."""

    node: Optional[ast.AST]
    value: Optional[ast.expr]
    always: bool
    module: Module


class _Clause(NamedTuple):
    """One base clause: what it may name, and whether it is surely the one it names."""

    named: tuple[_Named, ...]
    sure: bool


class ClassBases:
    """The orders and families of *index*'s classes.  *past*: the files the corpus walks past, as (module, tree);
    *stores*: the stores into a corpus module's global from elsewhere (core.rebound.ModuleStore)."""

    def __init__(self, index: DefIndex, past: Iterable[tuple[Module, ast.Module]] = (),
                 stores: Iterable[Any] = ()) -> None:  # fmt: skip
        self._trees: dict[Module, ast.Module] = {**dict(past), **index.trees}
        self._index = index
        self._paths = {module.path: module for module in self._trees}
        self._packages = {path.split("/", 1)[0] for path in self._paths}
        self._stored: dict[str, list[Any]] = {}
        for one in stores:
            self._stored.setdefault(one.target, []).append(one)
        self._names: dict[int, dict[str, list[_Bound]]] = {}
        self._outer: dict[int, set[str]] = {}
        self._parents: dict[Module, dict[int, ast.AST]] = {}
        self._clauses: dict[int, tuple[_Clause, ...]] = {}
        self._keys: dict[int, DefKey] = {}
        self._classes: list[tuple[DefKey, _Class]] = []
        for module, tree in index.trees.items():
            for node in ast.walk(tree):
                record = index.record_of(node) if isinstance(node, ast.ClassDef) else None
                if record is not None and isinstance(node, ast.ClassDef):
                    self._keys[id(node)] = record.key
                    self._classes.append((record.key, _Class(module, node)))
        self._node_of = dict(self._classes)
        self._orders: dict[int, Optional[list[_Class]]] = {}
        self._lines: dict[int, tuple[dict[int, _Class], dict[int, _Class], bool]] = {}

    # --- the answers ---

    def order(self, cls: DefKey) -> Optional[list[DefKey]]:
        """*cls*'s method resolution order over the corpus, itself first; None where it is not read (the module)."""
        held = self._node_of.get(cls)
        line = self._order(held, ()) if held is not None else None
        if line is None or any(id(one.node) not in self._keys for one in line):
            return None
        return [self._keys[id(one.node)] for one in line]

    def below(self, cls: DefKey) -> tuple[list[DefKey], list[DefKey]]:
        """The classes a method of *cls* may run as: *cls* and every corpus class below it; and those that may be below
        it, a clause on their way not sure."""
        held = self._node_of.get(cls)
        if held is None:
            return [cls], [cls]  # no class statement of the corpus: nothing is known of what is below it
        above = self._line(held, ())[0]
        sure, maybe = [cls], []
        for key, one in self._classes:
            if one.node is held.node:
                continue
            surely, possibly, unread = self._line(one, ())
            if id(held.node) in surely:
                sure.append(key)
            elif id(held.node) in possibly or (unread and id(one.node) not in above):
                maybe.append(key)
        return sure, maybe

    def not_sure(self) -> list[tuple[str, int, str, str]]:
        """The base clauses that are not surely one class, of the corpus's classes and of the walked-past ones above
        them, as (path, line, class and clause, why)."""
        found = []
        every = {id(one.node): one for _key, one in self._classes}
        for one in list(every.values()):
            every.update(self._line(one, ())[1])
        for one in every.values():
            for base, clause in zip(one.node.bases, self._clauses_of(one), strict=True):
                if not clause.sure:
                    unread = [named.why for named in clause.named if isinstance(named, _Unread)]
                    found.append((one.module.path, one.node.lineno, f"{one.node.name}({ast.unparse(base)})",
                                  "; ".join(unread) or "several bindings, or one under a condition"))  # fmt: skip
        return found

    def outside(self, module: Module, expr: ast.expr) -> frozenset[str]:
        """The names outside the pin's files *expr*, written in *module*, may be: ``copy.copy``, however imported."""
        named, _sure = self._named(module, expr, self._scopes_of(module, expr), ())
        return frozenset(one.name for one in named if isinstance(one, _Outside))

    def only_outside(self, module: Module, expr: ast.expr) -> bool:
        """Whether *expr*, written in *module*, names something outside the pin's files by each of its bindings."""
        named, _sure = self._named(module, expr, self._scopes_of(module, expr), ())
        return bool(named) and all(isinstance(one, _Outside) for one in named)

    def scopes_of(self, module: Module, node: ast.AST) -> tuple[ast.AST, ...]:
        """The scopes a name at *node* is looked up in before the module's, innermost first."""
        return self._scopes_of(module, node)

    def above(self, cls: DefKey) -> list[DefKey]:
        """The corpus's classes *cls* is below, or may be."""
        held = self._node_of.get(cls)
        return [self._keys[one] for one in (self._line(held, ())[1] if held is not None else ()) if one in self._keys]

    def outside_above(self, cls: DefKey) -> tuple[frozenset[str], bool]:
        """The classes outside the pin's files *cls* may be below, by name, and whether a clause on the way may be any
        class; a class of no statement of the corpus may be."""
        held = self._node_of.get(cls)
        if held is None:
            return frozenset(), True
        _surely, possibly, unread = self._line(held, ())
        lines = [held, *possibly.values()]
        return frozenset(named.name for one in lines for clause in self._clauses_of(one) for named in clause.named
                         if isinstance(named, _Outside)), unread  # fmt: skip

    def outside_of(self, module: Module, node: ast.ClassDef) -> frozenset[str]:
        """What :meth:`outside_above` names, for any class statement of *module*, a walked-past file's too."""
        held = _Class(module, node)
        return frozenset(named.name for one in (held, *self._line(held, ())[1].values())
                         for clause in self._clauses_of(one) for named in clause.named
                         if isinstance(named, _Outside))  # fmt: skip

    def binds_below(self, node: ast.ClassDef, names: Iterable[str]) -> Optional[bool]:
        """Whether a class an object of the class statement *node* may be of binds one of *names* in its body, itself or
        by a base; None where one of those classes, or its order, is not known."""
        key = self._keys.get(id(node))
        if key is None:
            return None
        below, maybe = self.below(key)
        orders = [self.order(one) for one in below]
        if maybe or any(one is None for one in orders):
            return None
        line = {one for order in orders for one in order or ()}
        return any(name in self._bindings(self._node_of[one].module, self._node_of[one].node)
                   for one in line for name in names)  # fmt: skip

    # --- a class's line ---

    def _order(self, one: _Class, seen: tuple[int, ...]) -> Optional[list[_Class]]:
        if id(one.node) in seen:
            return None
        if id(one.node) not in self._orders:
            self._orders[id(one.node)] = self._linearized(one, (*seen, id(one.node)))
        return self._orders[id(one.node)]

    def _linearized(self, one: _Class, seen: tuple[int, ...]) -> Optional[list[_Class]]:
        """Python's C3, None where a clause is not surely a class this reads, or the bases admit no order."""
        direct: list[_Class] = []
        for clause in self._clauses_of(one):
            (named,) = clause.named if len(clause.named) == 1 else (None,)
            if not clause.sure or not (isinstance(named, _Class) or named == _OBJECT):
                return None
            if isinstance(named, _Class):
                direct.append(named)
        lines: list[list[_Class]] = []
        for base in direct:
            line = self._order(base, seen)
            if line is None:
                return None
            lines.append(list(line))
        lines.append(list(direct))
        merged = [one]
        while any(lines):
            later = {id(two.node) for line in lines for two in line[1:]}
            head = next((line[0] for line in lines if line and id(line[0].node) not in later), None)
            if head is None:
                return None
            merged.append(head)
            lines = [[two for two in line if two.node is not head.node] for line in lines]
        return merged

    def _line(self, one: _Class, seen: tuple[int, ...]) -> tuple[dict[int, _Class], dict[int, _Class], bool]:
        """What is above *one*: the classes that surely are, those that may be (the sure ones too), and whether a clause
        on the way may be any class."""
        held = self._lines.get(id(one.node))
        if held is not None:
            return held
        surely: dict[int, _Class] = {}
        possibly: dict[int, _Class] = {}
        unread = False
        for clause in self._clauses_of(one):
            for named in clause.named:
                if isinstance(named, _Unread):
                    unread = True
                elif isinstance(named, _Class) and id(named.node) not in (*seen, id(one.node)):
                    up, may, open_ = self._line(named, (*seen, id(one.node)))
                    if clause.sure:
                        surely.update({id(named.node): named, **up})
                    possibly.update({id(named.node): named, **may})
                    unread = unread or open_
        if not seen:
            self._lines[id(one.node)] = (surely, possibly, unread)
        return surely, possibly, unread

    # --- a clause ---

    def _clauses_of(self, one: _Class) -> tuple[_Clause, ...]:
        if id(one.node) not in self._clauses:
            self._clauses[id(one.node)] = tuple(self._clause(one, base) for base in one.node.bases)
        return self._clauses[id(one.node)]

    def _clause(self, one: _Class, base: ast.expr) -> _Clause:
        named, sure = self._named(one.module, base, self._scopes_of(one.module, one.node), ())
        if any(isinstance(two, _File) for two in named):
            named = tuple(_Unread(f"a module, {two.dotted}") if isinstance(two, _File) else two for two in named)
        return _Clause(named, sure and len(named) == 1 and not isinstance(named[0], _Unread))

    def _named(self, module: Module, expr: ast.expr, scopes: tuple[ast.AST, ...],
               seen: tuple[tuple[int, str], ...]) -> tuple[tuple[_Named, ...], bool]:  # fmt: skip
        """What *expr*, written in *scopes* of *module* (innermost first), may name, and whether it surely names it."""
        if isinstance(expr, ast.Subscript):
            return self._named(module, expr.value, scopes, seen)
        if isinstance(expr, ast.Attribute):
            held, sure = self._named(module, expr.value, scopes, seen)
            found: list[_Named] = []
            for one in held:
                more, always = self._attribute(one, expr.attr, seen)
                found.extend(more)
                sure = sure and always
            return tuple(dict.fromkeys(found)), sure
        if not isinstance(expr, ast.Name):
            return (_Unread(f"{type(expr).__name__} {ast.unparse(expr)[:60]}"),), False
        for depth, scope in enumerate(scopes):
            bound = self._bindings(module, scope).get(expr.id)
            if bound:
                read, always = self._bound(module, scope, expr.id, bound, scopes[depth:], seen)
                if isinstance(scope, ast.ClassDef) and not any(one.always for one in bound):
                    # a class body's name it did not bind is read further out
                    further, _sure = self._named(module, expr, scopes[depth + 1:], seen)
                    return tuple(dict.fromkeys((*read, *further))), False
                return read, always
            if expr.id in self._outer.get(id(scope), ()):
                break  # declared global: the module's
        return self._global(module, expr.id, seen)

    def _attribute(self, one: _Named, attr: str, seen: tuple[tuple[int, str], ...]) -> tuple[tuple[_Named, ...], bool]:
        """What the attribute *attr* of what *one* names may be."""
        if isinstance(one, _Outside):
            return (_Outside(f"{one.name}.{attr}"),), True
        if isinstance(one, _File):
            return self._of_file(one.dotted, attr, seen)
        return (one if isinstance(one, _Unread) else _Unread(f"an attribute of the class {one.node.name}"),), False

    def _of_file(self, dotted: str, name: str, seen: tuple[tuple[int, str], ...]) -> tuple[tuple[_Named, ...], bool]:
        """What *name* is in the module *dotted* names: a name of its file, or a module of the package."""
        module = self._module(dotted)
        if module is not None and (self._stores(module, name) or
                                   any(self._bindings(module, self._trees[module]).get(one) for one in (name, "*"))):
            return self._global(module, name, seen)
        inner = f"{dotted}.{name}"
        folder = inner.replace(".", "/") + "/"
        if self._module(inner) is not None or any(path.startswith(folder) for path in self._paths):
            return (_File(inner),), True
        if dotted.split(".", 1)[0] in self._packages:
            return (_Unread(f"{inner} is in no file read"),), False
        return (_Outside(inner),), True

    def _global(self, module: Module, name: str, seen: tuple[tuple[int, str], ...]) -> tuple[tuple[_Named, ...], bool]:
        """What the name *name* is at *module*'s level: its bindings and the stores from elsewhere, else a builtin.  An
        import * of the module's may bind any name, and one bound beside it again (R1711 1): the order of the statements
        is not read, so that makes it any class whichever comes first."""
        tree = self._trees[module]
        table = self._bindings(module, tree)
        starred = (_Unread(f"{name}, by an import * in {module.path}"),) if "*" in table else ()
        bound = [*table.get(name, []), *self._stores(module, name)]
        if bound:
            found, sure = self._bound(module, tree, name, bound, (), seen)
            if hasattr(builtins, name) and not any(one.always for one in bound):
                found, sure = (*found, _Outside(f"builtins.{name}")), False
            return tuple(dict.fromkeys((*found, *starred))), sure and not starred
        if starred:
            return starred, False
        if hasattr(builtins, name):
            return (_Outside(f"builtins.{name}"),), True
        return (_Unread(f"{name} is not bound in {module.path}"),), False

    def _bound(self, module: Module, scope: ast.AST, name: str, bound: list[_Bound], scopes: tuple[ast.AST, ...],
               seen: tuple[tuple[int, str], ...]) -> tuple[tuple[_Named, ...], bool]:  # fmt: skip
        """What *bound*, every binding of *name* in *scope*, may name."""
        if (id(scope), name) in seen:
            return (_Unread(f"{name} by way of itself"),), False
        seen = (*seen, (id(scope), name))
        found: list[_Named] = []
        sure = len(bound) == 1 and bound[0].always
        for one in bound:
            named, always = self._binding(one, name, module, scopes, seen)
            found.extend(named)
            sure = sure and always
        return tuple(dict.fromkeys(found)), sure

    def _binding(self, one: _Bound, name: str, module: Module, scopes: tuple[ast.AST, ...],
                 seen: tuple[tuple[int, str], ...]) -> tuple[tuple[_Named, ...], bool]:  # fmt: skip
        if isinstance(one.node, ast.ClassDef):
            made = _Class(one.module, one.node)
            for decorator in one.node.decorator_list:
                called = decorator.func if isinstance(decorator, ast.Call) else decorator
                read, always = self._named(one.module, called, self._scopes_of(one.module, one.node), seen)
                if not always or any(not isinstance(two, _Outside) or two.name not in KEEPS_ITS_CLASS for two in read):
                    return (made, _Unread(f"{name}, decorated with {ast.unparse(decorator)[:60]}")), False
            return (made,), True
        if one.value is not None:
            if one.node is None:  # a store from elsewhere: its value is read where it is written
                scopes = self._scopes_of(one.module, one.value)
            return self._named(one.module, one.value, scopes, seen)
        if isinstance(one.node, ast.Import):
            alias = next(two for two in one.node.names if (two.asname or two.name.split(".", 1)[0]) == name)
            return self._as_module(alias.name if alias.asname else alias.name.split(".", 1)[0])
        if isinstance(one.node, ast.ImportFrom):
            alias = next(two for two in one.node.names if (two.asname or two.name) == name)
            package = one.module.path[: -len(".py")].split("/")[:-1]
            level = one.node.level
            head = package[: len(package) - (level - 1)] if level else []
            return self._of_file(".".join([*head, *([one.node.module] if one.node.module else [])]), alias.name, seen)
        return (_Unread(f"{name}, bound by {type(one.node).__name__} in {one.module.path}"),), False

    def _as_module(self, dotted: str) -> tuple[tuple[_Named, ...], bool]:
        inside = dotted.split(".", 1)[0] in self._packages
        return (_File(dotted) if inside else _Outside(dotted),), True

    # --- names ---

    def _module(self, dotted: str) -> Optional[Module]:
        base = dotted.replace(".", "/")
        return self._paths.get(f"{base}.py") or self._paths.get(f"{base}/__init__.py")

    def _stores(self, module: Module, name: str) -> list[_Bound]:
        """The stores into *module*'s global *name* from elsewhere; one of a name not read may be of any."""
        return [_Bound(None, one.node, False, one.module) if one.node is not None
                else _Bound(ast.Pass(), None, False, one.module)
                for one in self._stored.get(module.path, []) if one.name in (name, None)]  # fmt: skip

    def _scopes_of(self, module: Module, node: ast.AST) -> tuple[ast.AST, ...]:
        """The scopes a name written at *node* is looked up in before the module's: the class body it is directly in,
        and the functions around it, innermost first."""
        if module not in self._parents:
            tree = self._trees[module]
            self._parents[module] = {id(child): one for one in ast.walk(tree) for child in ast.iter_child_nodes(one)}
        parents = self._parents[module]
        found: list[ast.AST] = []
        inner = True
        one = parents.get(id(node))
        while one is not None:
            if isinstance(one, (*_FUNCTIONS, ast.Lambda)) or (inner and isinstance(one, ast.ClassDef)):
                found.append(one)
            inner = inner and not isinstance(one, (*_FUNCTIONS, ast.Lambda, ast.ClassDef))
            one = parents.get(id(one))
        return tuple(found)

    def _bindings(self, module: Module, scope: ast.AST) -> dict[str, list[_Bound]]:
        """Every binding a scope's own statements make when Python runs them, by name; ``*``: an import of every name.
        A name a function declares global or nonlocal is none of its own."""
        if id(scope) not in self._names:
            found: dict[str, list[_Bound]] = {}
            outer: set[str] = set()
            if isinstance(scope, (*_FUNCTIONS, ast.Lambda)):
                given = scope.args
                for arg in (*given.posonlyargs, *given.args, given.vararg, *given.kwonlyargs, given.kwarg):
                    if arg is not None:
                        found.setdefault(arg.arg, []).append(_Bound(arg, None, True, module))
            body = getattr(scope, "body", [])
            for statement, always in _statements(body if isinstance(body, list) else [], True):
                if isinstance(statement, (ast.Global, ast.Nonlocal)):
                    outer.update(statement.names)
                    if isinstance(statement, ast.Global):
                        self._outer.setdefault(id(scope), set()).update(statement.names)
                for name, value in _binds(statement):
                    found.setdefault(name, []).append(_Bound(statement, value, always, module))
            self._names[id(scope)] = {name: held for name, held in found.items() if name not in outer}
        return self._names[id(scope)]


def _statements(body: list[ast.stmt], always: bool) -> Iterator[tuple[ast.stmt, bool]]:
    """Every statement of one scope Python may run, each with whether it runs whenever the scope does: those a def, a
    class or an arm only a type checker runs holds are left out."""
    for one in body:
        yield one, always
        if isinstance(one, (*_FUNCTIONS, ast.ClassDef)):
            continue
        if isinstance(one, ast.If):
            checking = checking_test(one.test)
            if checking is not True:
                yield from _statements(one.body, always and checking is False)
            if checking is not False:
                yield from _statements(one.orelse, always and checking is True)
            continue
        for name in ("body", "orelse", "finalbody"):
            yield from _statements(getattr(one, name, None) or [], False)
        for part in (*getattr(one, "handlers", ()), *getattr(one, "cases", ())):
            yield from _statements(part.body, False)


def _binds(statement: ast.stmt) -> Iterator[tuple[str, Optional[ast.expr]]]:
    """The names *statement* itself binds, each with its value where it is given one whole; not those of the statements
    it holds."""
    if isinstance(statement, (*_FUNCTIONS, ast.ClassDef)):
        yield statement.name, None
    elif isinstance(statement, ast.Import):
        yield from (((one.asname or one.name.split(".", 1)[0]), None) for one in statement.names)
    elif isinstance(statement, ast.ImportFrom):
        yield from (((one.asname or one.name), None) for one in statement.names)
    elif isinstance(statement, ast.AnnAssign) and statement.value is None:
        return  # an annotation alone binds nothing
    whole = statement.targets if isinstance(statement, ast.Assign) else (
        [statement.target] if isinstance(statement, ast.AnnAssign) else [])  # fmt: skip
    for target in whole:
        if isinstance(target, ast.Name):
            yield target.id, statement.value  # type: ignore[attr-defined]
    # what else binds: a tuple's or a loop's target, `with ... as`, `except ... as`, a walrus, a case's names (a `del`
    # leaves nothing to build a class on)
    pending: list[ast.AST] = list(ast.iter_child_nodes(statement))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.stmt, ast.Lambda)):
            continue
        if isinstance(node, ast.comprehension):  # its target is its own scope's
            pending.extend((node.iter, *node.ifs))
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and not any(node is one for one in whole):
            yield node.id, None
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name, None
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.rest, None
        pending.extend(ast.iter_child_nodes(node))
