"""The census of references no CallSite holds (M1 step 5a-2; design x13_cx/p228/M1/step5/design_5a2.md section 2 and
amendments 2 / 3, as the auditor's R580 / R583 agreed them): for each corpus definition, every load of its name the
records hold as no site -- so a call under another spelling may reach it unseen, and the calls :meth:`Sites.callers_of
<bamboo.codemap.core.view.Sites.callers_of>` lists may not be every one.

The records hold a load as a site where it is a call's callee (``call``), a decorator (``decorate``), or a value a
call hands (``handed``: :func:`~bamboo.codemap.core.callsites.handed_values`).  Every other load of a definition's
name is a hit, by its form:

- ``store`` (an assignment's, annotated, augmented or walrus value), ``return``, ``container`` (a display or a dict
  outside an argument, dict keys too), ``default`` (a parameter's), ``other`` (any other load: an annotation, a base
  in a class statement, an attribute's value, a comparison's operand...; :attr:`Unheld.parent` names its node);
- ``getattr``: getattr / attrgetter / methodcaller handed the name as a constant;
- ``import-alias``: ``from M import f as g``, g not f -- an unplaced ``g(...)`` escapes callers_of's missed rule,
  which looks for the spelling f;
- ``walked-past``: any load in a file the corpus walks past -- its calls are no CallSite either.

A Name load is read by its bindings, as Python's scoping places them (:func:`~bamboo.codemap.core.flowview._binders`,
the views' own): a reference where some binding of the name in the scope the load reads it from is the definition's
own ``def`` / ``class`` statement, or an import binding the definition (``from M import f [as g]``, relative too,
through a package's re-export); a binding of any other kind is no reference.  Every binding of the scope counts, not
only those reaching the load: an upper bound.  An Attribute load, and a constant name handed to getattr, are read by
spelling: every definition of that name -- a same-named attribute of another object counts too (an upper bound).

A reference to a class is one to the ``__init__`` its order resolves to (*inits_of*): ``cls = C; cls(log)`` runs it
under another spelling, and so does a subclass that does not override it (the auditor's R583 1).

What the census cannot see is its boundary (core.census): a name computed at run time, exec / eval, code outside the
pin calling in, and the corpus's test modules, which it does not read.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence

from bamboo.codemap.core.callsites import handed_values
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex
from bamboo.codemap.core.flowview import _binders
from bamboo.codemap.core.keys import ClassBody, DefKey, Module, ModuleBody
from bamboo.codemap.core.pathcond import attach_parents

FORMS = ("store", "return", "container", "default", "getattr", "import-alias", "walked-past", "other")
#: The calls handed a name as a constant: (the call's name, the place of the constant among its arguments).
_GETATTRS = {"getattr": 1, "attrgetter": 0, "methodcaller": 0}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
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


def inits_from(index: DefIndex, mro: Callable[[DefKey], object]) -> Callable[[DefKey], tuple[DefKey, ...]]:
    """The ``__init__`` a call of each corpus class runs, by its order (*mro*: a tuple of the order's classes, the
    class first, or anything else where none is known): the first corpus class in it that defines one -- an outside
    class before it is passed over (it may define one: an upper bound).  Where no order is known, the class's own."""
    own: dict[DefKey, DefKey] = {}
    for key, record in index.records.items():
        if record.name == "__init__" and record.kind == "function" and isinstance(record.parent, ClassBody):
            own.setdefault(record.parent.cls, key)
    found: dict[DefKey, tuple[DefKey, ...]] = {}

    def inits_of(cls: DefKey) -> tuple[DefKey, ...]:
        held = found.get(cls)
        if held is None:
            order = mro(cls)
            classes = [one for one in order if isinstance(one, DefKey)] if isinstance(order, tuple) else [cls]
            held = next(((own[one],) for one in classes if one in own), ())
            found[cls] = held
        return held

    return inits_of


def unheld_references(trees: Iterable[tuple[Module, ast.Module]], past: Iterable[tuple[Module, ast.Module]],
                      index: DefIndex, inits_of: Callable[[DefKey], tuple[DefKey, ...]]) -> list[Unheld]:  # fmt: skip
    """Every hit over the corpus's *trees* (the index's, their parents attached) and the walked-past files (*past*)."""
    census = _Census(index, inits_of)
    for module, tree in trees:
        census.module(module, tree, walked_past=False)
    for module, tree in past:
        attach_parents(tree)
        census.module(module, tree, walked_past=True)
    return census.hits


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
                "other_by_parent": dict(Counter(one.parent for one in chosen if one.form == "other").most_common()),
                "init_defs": len({one.def_ for one in inits}),
                "init_other_by_parent": dict(Counter(one.parent for one in inits
                                                     if one.form == "other").most_common())}  # fmt: skip
    found: dict[str, object] = {"all": figures(hits)}
    if walked is not None:
        found["walked"] = figures([one for one in hits if one.def_ in walked])
    return found


class _Census:
    def __init__(self, index: DefIndex, inits_of: Callable[[DefKey], tuple[DefKey, ...]]) -> None:
        self.index, self.inits_of = index, inits_of
        self.hits: list[Unheld] = []
        self._modules = {module.path: module for module in index.trees}
        self._by_name: dict[str, list[DefKey]] = {}
        self._top: dict[tuple[str, str], list[DefKey]] = {}
        for key, record in index.records.items():
            if record.kind == "lambda":
                continue
            self._by_name.setdefault(record.name, []).append(key)
            if isinstance(record.parent, ModuleBody):
                self._top.setdefault((record.parent.module.path, record.name), []).append(key)
        self._binders: dict[int, dict[str, list[ast.AST]]] = {}

    # --- one module ---

    def module(self, module: Module, tree: ast.Module, walked_past: bool) -> None:
        self._module, self._walked_past = module, walked_past
        self._held: set[int] = set()
        if not walked_past:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    self._held.add(id(node.func))
                    self._held.update(id(one) for one in handed_values(node))
                elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
                    self._held.update(id(one) for one in node.decorator_list)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if id(node) not in self._held:
                    self._add(self._name_targets(node), node)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                if id(node) not in self._held:
                    self._add(self._spelled(node.attr), node)
            elif isinstance(node, ast.Call):
                name = self._constant_name(node)
                if name is not None:
                    self._add(self._spelled(name), node, "getattr")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.asname is not None and alias.asname != alias.name:
                        self._add(self._imported(module.path, node, alias.name), node, "import-alias")

    def _add(self, targets: Iterable[DefKey], node: ast.AST, form: Optional[str] = None) -> None:
        parent = getattr(node, "parent", None)
        if self._walked_past:
            form = "walked-past"
        elif form is None:
            form = _form(node, parent)
        line = getattr(node, "lineno", 0)
        for key in dict.fromkeys(targets):
            self.hits.append(Unheld(key, self._module, line, form, type(parent).__name__ if parent else "Module"))

    # --- what a load names ---

    def _spelled(self, name: str) -> list[DefKey]:
        found: list[DefKey] = []
        for key in self._by_name.get(name, ()):
            found.extend(self._as_called(key))
        return found

    def _as_called(self, key: DefKey) -> tuple[DefKey, ...]:
        record = self.index.records.get(key)
        return self.inits_of(key) if record is not None and record.kind == "class" else (key,)

    def _name_targets(self, node: ast.Name) -> list[DefKey]:
        found: list[DefKey] = []
        for holder in self._holders(node):
            if isinstance(holder, (*_FUNCTIONS, ast.ClassDef)) and holder.name == node.id:
                key = getattr(holder, KEY_ATTRIBUTE, None)
                if isinstance(key, DefKey):
                    found.extend(self._as_called(key))
            elif isinstance(holder, ast.ImportFrom):
                for alias in holder.names:
                    if (alias.asname or alias.name) == node.id:
                        found.extend(self._imported(self._module.path, holder, alias.name))
        return found

    def _holders(self, node: ast.Name) -> list[ast.AST]:
        """The bindings of *node*'s name in the scope it reads it from, by Python's scoping: its own scope where that
        binds the name, else the enclosing functions' (a class body encloses none), else the module's."""
        scope = _scope_of(node)
        if _bound_by_comprehension(node, scope):
            return []
        first = True
        while scope is not None:
            if first or not isinstance(scope, ast.ClassDef):
                bound = self._bound(scope)
                if node.id in bound:
                    return bound[node.id]
            if isinstance(scope, ast.Module):
                return []
            first = False
            scope = _scope_of(scope)
        return []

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
        found = [one for key in self._top.get((module, name), ()) for one in self._as_called(key)]
        if found or depth >= _REEXPORTS:
            return found
        tree = self.index.trees.get(self._modules[module])
        for statement in tree.body if tree is not None else ():
            if isinstance(statement, ast.ImportFrom):
                for alias in statement.names:
                    if (alias.asname or alias.name) == name:
                        found.extend(self._imported(module, statement, alias.name, depth + 1))
        return found

    def _module_path(self, importer: str, dotted: Optional[str], level: int) -> Optional[str]:
        """The corpus module path ``from <level dots><dotted> import ...`` in *importer* names, or None."""
        if level:
            parts = importer[: -len(".py")].split("/")[:-1]
            if level - 1 > len(parts):
                return None
            parts = parts[: len(parts) - (level - 1)]
            dotted = ".".join([*parts, *([dotted] if dotted else [])])
        if not dotted:
            return None
        base = dotted.replace(".", "/")
        for path in (f"{base}.py", f"{base}/__init__.py"):
            if path in self._modules:
                return path
        return None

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
