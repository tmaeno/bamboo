"""The census of references no CallSite holds (M1 step 5a-2; design x13_cx/p228/M1/step5/design_5a2.md section 2 and
amendments 2-4, as the auditor's R580 / R583 / R584 agreed them): for each corpus definition, every load of its name
the records hold as no site -- so a call under another spelling may reach it unseen, and the calls
:meth:`Sites.callers_of <bamboo.codemap.core.view.Sites.callers_of>` lists may not be every one.

The records hold a load where it is a call's callee (``call``) or a decorator (``decorate``).  A value a call hands
(:func:`~bamboo.codemap.core.callsites.handed_values`) is held for a definition only where a kept ``handed`` site at
its span names that definition, or the builtin it is handed to calls and keeps nothing (``isinstance(x, C)``:
callfacts.builds_nothing, the collector's ``handed_nothing``); the collector keeps no site for a value naming no
definition (R584 1).  Every other load of a definition's name is a hit, by its form:

- ``store`` (an assignment's, annotated, augmented or walrus value), ``return``, ``container`` (a display or a dict
  outside an argument, dict keys too), ``default`` (a parameter's), ``handed`` (a handed value no kept site names the
  definition for), ``other`` (any other load; :attr:`Unheld.parent` names its node);
- ``getattr``: getattr / attrgetter / methodcaller handed the name as a constant;
- ``import-alias``: ``from M import f as g``, g not f -- an unplaced ``g(...)`` escapes callers_of's missed rule,
  which looks for the spelling f;
- ``walked-past``: a load in a file the corpus walks past -- its calls are no CallSite either;
- ``decorated``: a definition whose decorators may keep it (``HANDLERS[name] = func``), unless every one is
  :data:`NON_KEEPING` (R584 2).

A load whose value flows to no call is none (R584 (i)): in an annotation, a class statement's bases or keywords (a
subclass's instances are counted by its order), an attribute's value (``C.CONST``: ``C.method(...)`` is its own call
site), an except clause's type, a comparison's operand, an f-string's value.  A subscript outside an annotation stays a
hit (``cls = C[int]; cls(log)``).

A Name load is read by its bindings, as Python's scoping places them (:func:`~bamboo.codemap.core.flowview._binders`,
the views' own; a ``global`` name at the module): a reference where some binding of the name in the scope the load
reads it from is the definition's own ``def`` / ``class`` statement, or an import binding the definition (``from M
import f [as g]``, relative too, through a package's re-export, or a ``*`` import of a corpus module); a binding of any
other kind is no reference.  Every binding of the scope counts, not only those reaching the load: an upper bound.  An
Attribute load, and a constant name handed to getattr, are read by spelling: every definition of that name -- a
same-named attribute of another object counts too (an upper bound) --, but none where the receiver is a name bound by
an import from outside the corpus (``ConfigParser.__init__``, R584 (ii)): a corpus definition put into an outside
object is a hit where it is stored.

A reference to a class is one to the ``__init__`` its order resolves to: ``cls = C; cls(log)`` runs it under another
spelling, and so does a subclass that does not override it (R583 1).  Where mypy knows no order, the class's syntactic
bases are read, recursively (R584).

What the census cannot see is its boundary (core.census): a name computed at run time, exec / eval, code outside the
pin calling in, and the corpus's test modules, which it does not read.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Collection, Iterable, Mapping, Optional, Sequence

from bamboo.codemap.core.callsites import CallSite, handed_values
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, span_of
from bamboo.codemap.core.flowview import _binders, _own_nodes
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    SiteKey,
    Span,
)
from bamboo.codemap.core.pathcond import attach_parents

FORMS = ("store", "return", "container", "default", "handed", "getattr", "import-alias", "decorated", "walked-past",
         "other")  # fmt: skip
#: The decorators that keep no reference to what they decorate (R584 2): the auditor's -- staticmethod, classmethod,
#: property's family, abstractmethod -- and those the corpus uses from the standard library (pins s and j: dataclass,
#: typing's overload -- its stub's body never runs --, contextlib's contextmanager, functools' wraps), by the name
#: spelled last; a decorator called (``dataclass(frozen=True)``) by its callee's.
NON_KEEPING = frozenset({"staticmethod", "classmethod", "property", "setter", "getter", "deleter", "abstractmethod",
                         "dataclass", "overload", "contextmanager", "wraps"})  # fmt: skip
#: The calls handed a name as a constant: (the call's name, the place of the constant among its arguments).
_GETATTRS = {"getattr": 1, "attrgetter": 0, "methodcaller": 0}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DISPLAYS = (ast.List, ast.Tuple, ast.Set, ast.Dict)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
#: How many re-exports an import is followed through (``from pkg import f`` where pkg's ``__init__`` imports f).
_REEXPORTS = 3


@dataclass(frozen=True)
class Unheld:
    """One hit: the definition *def_* whose name is loaded, where (*module*, *line*), its *form* (:data:`FORMS`) and
    the load's *parent* node type (the measure's split of ``other``; not written to the dump)."""

    def_: DefKey
    module: Module
    line: int
    form: str
    parent: str


def unheld_references(trees: Iterable[tuple[Module, ast.Module]], past: Iterable[tuple[Module, ast.Module]],
                      index: DefIndex, mro: Callable[[DefKey], object], sites: Iterable[CallSite] = (),
                      handed_nothing: Collection[SiteKey] = ()) -> tuple[list[Unheld], dict[str, int]]:  # fmt: skip
    """Every hit over the corpus's *trees* (the index's, their parents attached) and the walked-past files (*past*),
    with the census's figures (the classes whose order mypy did not know).  *mro*: mypy's order of a corpus class (a
    tuple, or anything else where none is known); *sites*: the kept CallSite records; *handed_nothing*: the handed
    values a builtin takes without calling or keeping them (the collector's)."""
    trees, past = list(trees), list(past)
    census = _Census(index, mro, sites, handed_nothing, trees)
    for module, tree in trees:
        census.module(module, tree, walked_past=False)
    for module, tree in past:
        attach_parents(tree)
        census.module(module, tree, walked_past=True)
    return census.hits, {"unknown orders": len(census.unknown_orders)}


def by_def(hits: Iterable[Unheld]) -> dict[DefKey, tuple[str, ...]]:
    """Each definition's hit forms, each once, in :data:`FORMS`' order."""
    forms: dict[DefKey, set[str]] = {}
    for one in hits:
        forms.setdefault(one.def_, set()).add(one.form)
    return {key: tuple(form for form in FORMS if form in held) for key, held in forms.items()}


def counts(hits: Sequence[Unheld], walked: Optional[set[DefKey]] = None) -> dict[str, object]:
    """The figures the build logs (the measure's): hits and definitions by form, and ``other`` by parent node --
    over every definition, and over ``__init__`` alone; over *walked* too where given."""
    def figures(chosen: Sequence[Unheld]) -> dict[str, object]:
        inits = [one for one in chosen if one.def_.qualname.endswith(".__init__")]
        return {"hits": len(chosen), "defs": len({one.def_ for one in chosen}),
                "by_form": dict(Counter(one.form for one in chosen).most_common()),
                "defs_by_form": dict(Counter(form for _, form in {(one.def_, one.form)
                                                                  for one in chosen}).most_common()),
                "other_by_parent": dict(Counter(one.parent for one in chosen if one.form == "other").most_common()),
                "init_defs": len({one.def_ for one in inits}),
                "init_other_by_parent": dict(Counter(one.parent for one in inits
                                                     if one.form == "other").most_common())}  # fmt: skip
    found: dict[str, object] = {"all": figures(hits)}
    if walked is not None:
        found["walked"] = figures([one for one in hits if one.def_ in walked])
    return found


class _Census:
    def __init__(self, index: DefIndex, mro: Callable[[DefKey], object], sites: Iterable[CallSite],
                 handed_nothing: Collection[SiteKey], trees: Sequence[tuple[Module, ast.Module]]) -> None:  # fmt: skip
        self.index, self.mro = index, mro
        self.hits: list[Unheld] = []
        self.unknown_orders: set[DefKey] = set()
        self._modules = {module.path: module for module in index.trees}
        self._by_name: dict[str, list[DefKey]] = {}
        self._top: dict[tuple[str, str], list[DefKey]] = {}
        self._own_init: dict[DefKey, DefKey] = {}
        for key, record in index.records.items():
            if record.kind == "lambda":
                continue
            self._by_name.setdefault(record.name, []).append(key)
            if isinstance(record.parent, ModuleBody):
                self._top.setdefault((record.parent.module.path, record.name), []).append(key)
            if record.name == "__init__" and record.kind == "function" and isinstance(record.parent, ClassBody):
                self._own_init.setdefault(record.parent.cls, key)
        self._class_nodes: dict[DefKey, tuple[Module, ast.ClassDef]] = {}
        for module, tree in trees:
            for node in ast.walk(tree):
                held = getattr(node, KEY_ATTRIBUTE, None)
                if isinstance(node, ast.ClassDef) and isinstance(held, DefKey):
                    self._class_nodes[held] = (module, node)
        self._inits: dict[DefKey, tuple[DefKey, ...]] = {}
        self._kept: dict[Span, set[DefKey]] = {}
        for site in sites:
            if site.site.kind == "handed":
                named = self._kept.setdefault(site.site.span, set())
                for outcome in site.outcomes:
                    for target in outcome.targets:
                        named.update(self._as_called(target.def_))
        self._nothing = {one.span for one in handed_nothing}
        self._binders: dict[int, dict[str, list[ast.AST]]] = {}
        self._globals: dict[int, set[str]] = {}
        self._stars: dict[str, list[str]] = {module.path: self._star_modules(module, tree) for module, tree in trees}

    # --- one module ---

    def module(self, module: Module, tree: ast.Module, walked_past: bool) -> None:
        self._module, self._walked_past = module, walked_past
        self._stars.setdefault(module.path, self._star_modules(module, tree))
        held: set[int] = set()
        handed: set[int] = set()
        if not walked_past:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    held.add(id(node.func))
                    handed.update(id(one) for one in handed_values(node))
                elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
                    held.update(id(one) for one in node.decorator_list)
                    self._decorated(node)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if id(node) not in held and not self._still(node):
                    self._add(self._name_targets(node), node, handed=id(node) in handed)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                if id(node) not in held and not self._still(node) and not self._outside_receiver(node):
                    self._add(self._spelled(node.attr), node, handed=id(node) in handed)
            elif isinstance(node, ast.Call):
                name = self._constant_name(node)
                if name is not None:
                    self._add(self._spelled(name), node, "getattr")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.asname is not None and alias.asname != alias.name:
                        self._add(self._expand(self._imported(module.path, node, alias.name)), node, "import-alias")

    def _star_modules(self, module: Module, tree: ast.Module) -> list[str]:
        """The corpus modules *tree* imports with ``*``: their top-level definitions are its names too."""
        return [path for statement in tree.body if isinstance(statement, ast.ImportFrom)
                and any(one.name == "*" for one in statement.names)
                for path in [self._module_path(module.path, statement.module, statement.level)]
                if path is not None]  # fmt: skip

    def _decorated(self, node: ast.AST) -> None:
        """A definition whose decorators may keep it: a ``decorated`` hit (R584 2)."""
        decorators = getattr(node, "decorator_list", [])
        if not decorators or all(_decorator_name(one) in NON_KEEPING for one in decorators):
            return
        key = getattr(node, KEY_ATTRIBUTE, None)
        if isinstance(key, DefKey):
            self._add(self._as_called(key), node, "decorated", parent="decorator")

    def _add(self, targets: Iterable[DefKey], node: ast.AST, form: Optional[str] = None, *, handed: bool = False,
             parent: Optional[str] = None) -> None:  # fmt: skip
        targets = list(dict.fromkeys(targets))
        if handed and targets:
            span = span_of(self._module, node)
            if span in self._nothing:
                return
            kept = self._kept.get(span, set())
            targets = [one for one in targets if one not in kept]
            form = form or "handed"
        if not targets:
            return
        above = getattr(node, "parent", None)
        if self._walked_past:
            form = "walked-past"
        elif form is None:
            form = _form(node, above)
        name = parent or (type(above).__name__ if above is not None else "Module")
        line = getattr(node, "lineno", 0)
        for key in targets:
            self.hits.append(Unheld(key, self._module, line, form, name))

    # --- loads that call nothing (R584 (i)) ---

    @staticmethod
    def _still(node: ast.AST) -> bool:
        """Whether the load's value flows to no call: an annotation's part, a class statement's base or keyword, an
        attribute's value, an except clause's type, a comparison's operand, an f-string's value."""
        above = getattr(node, "parent", None)
        if isinstance(above, ast.Attribute) and above.value is node:
            return True
        if isinstance(above, (ast.Compare, ast.FormattedValue)):
            return True
        child, current = node, above
        while current is not None and not isinstance(current, ast.Module):
            if getattr(current, "annotation", None) is child or getattr(current, "returns", None) is child:
                return True
            if isinstance(current, ast.ClassDef) and (any(child is one for one in current.bases)
                                                      or any(child is one for one in current.keywords)):  # fmt: skip
                return True
            if isinstance(current, ast.ExceptHandler) and current.type is child:
                return True
            if isinstance(current, (ast.stmt, ast.Lambda)) and not isinstance(current, ast.ClassDef):
                return False  # the statement holding the load, past which no annotation or base encloses it
            child, current = current, getattr(current, "parent", None)
        return False

    def _outside_receiver(self, node: ast.Attribute) -> bool:
        """Whether the attribute's receiver is a name bound only by imports from outside the corpus (R584 (ii))."""
        receiver = node.value
        if not isinstance(receiver, ast.Name):
            return False
        holders = self._holders(receiver)
        return bool(holders) and all(self._outside_import(holder, receiver.id) for holder in holders)

    def _outside_import(self, holder: ast.AST, name: str) -> bool:
        if isinstance(holder, ast.Import):
            for alias in holder.names:
                if (alias.asname or alias.name.split(".")[0]) == name:
                    dotted = alias.name if alias.asname else alias.name.split(".")[0]
                    return self._module_path(self._module.path, dotted, 0) is None and not self._package(dotted)
            return False
        if isinstance(holder, ast.ImportFrom):
            return (self._module_path(self._module.path, holder.module, holder.level) is None
                    and not self._package(self._dotted(self._module.path, holder.module, holder.level)))  # fmt: skip
        return False

    # --- what a load names ---

    def _spelled(self, name: str) -> list[DefKey]:
        return self._expand(self._by_name.get(name, ()))

    def _expand(self, keys: Iterable[DefKey]) -> list[DefKey]:
        found: list[DefKey] = []
        for key in keys:
            found.extend(self._as_called(key))
        return found

    def _as_called(self, key: DefKey) -> tuple[DefKey, ...]:
        record = self.index.records.get(key)
        return self._inits_of(key) if record is not None and record.kind == "class" else (key,)

    def _inits_of(self, cls: DefKey, seen: frozenset = frozenset()) -> tuple[DefKey, ...]:
        """The ``__init__`` a call of the class runs: the first corpus class in mypy's order that defines one; where
        no order is known, its own, else its syntactic bases' (the corpus classes its class statement names,
        recursively)."""
        held = self._inits.get(cls)
        if held is not None:
            return held
        order = self.mro(cls)
        if isinstance(order, tuple):
            classes = [one for one in order if isinstance(one, DefKey)]
            held = next(((self._own_init[one],) for one in classes if one in self._own_init), ())
        elif cls in self._own_init:
            self.unknown_orders.add(cls)
            held = (self._own_init[cls],)
        else:
            self.unknown_orders.add(cls)
            found: list[DefKey] = []
            for base in self._base_classes(cls):
                if base not in seen:
                    found.extend(self._inits_of(base, seen | {cls}))
            held = tuple(dict.fromkeys(found))
        self._inits[cls] = held
        return held

    def _base_classes(self, cls: DefKey) -> list[DefKey]:
        located = self._class_nodes.get(cls)
        if located is None:
            return []
        module, node = located
        saved = self._module
        self._module = module
        try:
            found: list[DefKey] = []
            for base in node.bases:
                keys = (self._name_keys(base) if isinstance(base, ast.Name) else
                        self._by_name.get(base.attr, []) if isinstance(base, ast.Attribute) else [])  # fmt: skip
                found.extend(one for one in keys if self._is_class(one))
            return found
        finally:
            self._module = saved

    def _is_class(self, key: DefKey) -> bool:
        record = self.index.records.get(key)
        return record is not None and record.kind == "class"

    def _name_targets(self, node: ast.Name) -> list[DefKey]:
        return self._expand(self._name_keys(node))

    def _name_keys(self, node: ast.Name) -> list[DefKey]:
        found: list[DefKey] = []
        holders = self._holders(node)
        for holder in holders:
            if isinstance(holder, (*_FUNCTIONS, ast.ClassDef)) and holder.name == node.id:
                key = getattr(holder, KEY_ATTRIBUTE, None)
                if isinstance(key, DefKey):
                    found.append(key)
            elif isinstance(holder, ast.ImportFrom):
                for alias in holder.names:
                    if (alias.asname or alias.name) == node.id:
                        found.extend(self._imported(self._module.path, holder, alias.name))
        if not holders:
            for path in self._stars.get(self._module.path, ()):
                found.extend(self._top.get((path, node.id), ()))
        return found

    def _holders(self, node: ast.Name) -> list[ast.AST]:
        """The bindings of *node*'s name in the scope it reads it from, by Python's scoping: its own scope where that
        binds the name, else the enclosing functions' (a class body encloses none), else the module's; a name a
        function declares ``global`` at the module."""
        scope = _scope_of(node)
        if _bound_by_comprehension(node, scope):
            return []
        first = True
        while scope is not None:
            if isinstance(scope, ast.Module):
                return self._bound(scope).get(node.id, [])
            if node.id in self._declared_global(scope):
                while scope is not None and not isinstance(scope, ast.Module):
                    scope = _scope_of(scope)
                continue
            if first or not isinstance(scope, ast.ClassDef):
                bound = self._bound(scope)
                if node.id in bound:
                    return bound[node.id]
            first = False
            scope = _scope_of(scope)
        return []

    def _declared_global(self, scope: ast.AST) -> set[str]:
        held = self._globals.get(id(scope))
        if held is None:
            held = self._globals[id(scope)] = ({name for node in _own_nodes(scope) if isinstance(node, ast.Global)
                                                for name in node.names}
                                               if isinstance(scope, _FUNCTIONS) else set())  # fmt: skip
        return held

    def _bound(self, scope: ast.AST) -> dict[str, list[ast.AST]]:
        held = self._binders.get(id(scope))
        if held is None:
            held = {}
            for holder, name in _binders(scope):
                held.setdefault(name, []).append(holder)
            if isinstance(scope, ast.Lambda):
                args = scope.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                    if arg is not None:
                        held.setdefault(arg.arg, []).append(args)
            self._binders[id(scope)] = held
        return held

    def _imported(self, importer: str, node: ast.ImportFrom, name: str, depth: int = 0) -> list[DefKey]:
        """The definitions ``from <node's module> import <name>`` in *importer* binds: the module's top-level ones of
        that name, or -- where the module imports the name itself -- what that import binds, a few re-exports deep."""
        module = self._module_path(importer, node.module, node.level)
        if module is None:
            return []
        found = list(self._top.get((module, name), ()))
        if found or depth >= _REEXPORTS:
            return found
        tree = self.index.trees.get(self._modules[module])
        for statement in tree.body if tree is not None else ():
            if isinstance(statement, ast.ImportFrom):
                for alias in statement.names:
                    if (alias.asname or alias.name) == name:
                        found.extend(self._imported(module, statement, alias.name, depth + 1))
        return found

    @staticmethod
    def _dotted(importer: str, dotted: Optional[str], level: int) -> Optional[str]:
        if level:
            parts = importer[: -len(".py")].split("/")[:-1]
            if level - 1 > len(parts):
                return None
            parts = parts[: len(parts) - (level - 1)]
            dotted = ".".join([*parts, *([dotted] if dotted else [])])
        return dotted or None

    def _module_path(self, importer: str, dotted: Optional[str], level: int) -> Optional[str]:
        """The corpus module path ``from <level dots><dotted> import ...`` in *importer* names, or None."""
        full = self._dotted(importer, dotted, level)
        if not full:
            return None
        base = full.replace(".", "/")
        for path in (f"{base}.py", f"{base}/__init__.py"):
            if path in self._modules:
                return path
        return None

    def _package(self, dotted: Optional[str]) -> bool:
        """Whether *dotted* names a package of the corpus with no module of its own (a namespace package): not
        outside."""
        if not dotted:
            return False
        prefix = dotted.replace(".", "/") + "/"
        return any(path.startswith(prefix) for path in self._modules)

    @staticmethod
    def _constant_name(node: ast.Call) -> Optional[str]:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        place = _GETATTRS.get(name or "")
        if place is None or len(node.args) <= place:
            return None
        given = node.args[place]
        if isinstance(given, ast.Constant) and isinstance(given.value, str):
            return given.value.rpartition(".")[2]
        return None


def _decorator_name(decorator: ast.expr) -> str:
    """A decorator's name as spelled last: ``property``, ``x.setter``'s ``setter``, ``dataclass(frozen=True)``'s
    ``dataclass``."""
    node = decorator.func if isinstance(decorator, ast.Call) else decorator
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _form(node: ast.AST, parent: Optional[ast.AST]) -> str:
    if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and getattr(
            parent, "value", None) is node:  # fmt: skip
        return "store"
    if isinstance(parent, ast.Return):
        return "return"
    if isinstance(parent, _DISPLAYS):
        return "container"
    if isinstance(parent, ast.arguments) and any(node is one for one in (*parent.defaults, *parent.kw_defaults)):
        return "default"
    return "other"


def _scope_of(node: ast.AST) -> Optional[ast.AST]:
    """The scope *node* runs in: the nearest function, lambda, class or module whose own code holds it -- a def's
    decorators, defaults and annotations, and a class's bases and keywords, run in the scope around it."""
    child, current = node, getattr(node, "parent", None)
    while current is not None:
        if isinstance(current, ast.Module):
            return current
        if isinstance(current, (*_FUNCTIONS, ast.ClassDef)) and any(child is one for one in current.body):
            return current
        if isinstance(current, ast.Lambda) and child is current.body:
            return current
        child, current = current, getattr(current, "parent", None)
    return None


def _bound_by_comprehension(node: ast.Name, scope: Optional[ast.AST]) -> bool:
    """Whether a comprehension between *node* and its scope binds its name (the comprehension's own scope)."""
    current = getattr(node, "parent", None)
    while current is not None and current is not scope:
        if isinstance(current, _COMPREHENSIONS) and any(
                isinstance(one, ast.Name) and one.id == node.id
                for generator in current.generators for one in ast.walk(generator.target)):  # fmt: skip
            return True
        current = getattr(current, "parent", None)
    return False


def hits_json(hits: Sequence[Unheld], key_json: Callable[[DefKey], object]) -> tuple[Mapping[str, object], ...]:
    """The census's hits as the stamp holds them: {module, line, form, def}, in the order found."""
    return tuple({"module": one.module.path, "line": one.line, "form": one.form, "def": key_json(one.def_)}
                 for one in hits)  # fmt: skip
