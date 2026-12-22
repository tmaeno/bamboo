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
import builtins
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from bamboo.codemap.core.callsites import CallSite, handed_values
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, span_of
from bamboo.codemap.core.flowview import _binders, _own_nodes
from bamboo.codemap.core.keys import (
    ClassBody,
    Corpus,
    DefKey,
    Module,
    ModuleBody,
    SiteKey,
    Span,
)
from bamboo.codemap.core.pathcond import attach_parents
from bamboo.codemap.core.rebound import ModuleStore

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
                      handed_nothing: Collection[SiteKey] = (),
                      stores: Iterable[ModuleStore] = ()) -> tuple[list[Unheld], dict[str, int]]:  # fmt: skip
    """Every hit over the corpus's *trees* (the index's, their parents attached) and the walked-past files (*past*),
    with the census's figures (the classes whose order mypy did not know, ...).  *mro*: mypy's order of a corpus class
    (a tuple, or anything else where none is known); *sites*: the kept CallSite records; *handed_nothing*: the handed
    values a builtin takes without calling or keeping them (the collector's); *stores*: the module-stores census -- a
    module global another file rebinds is no class receiver (R586 1)."""
    trees, past = list(trees), list(past)
    for _module, tree in past:
        attach_parents(tree)
    census = _Census(index, mro, sites, handed_nothing, trees, past, stores)
    for module, tree in trees:
        census.module(module, tree, walked_past=False)
    for module, tree in past:
        census.module(module, tree, walked_past=True)
    return census.hits, {"unknown orders": len(census.unknown_orders), "super fallbacks": len(census.super_fallbacks),
                         "stored receivers": census.stored_receivers, "super widened": census.super_widened,
                         "unreadable bases": census.unreadable_bases(),
                         "builtins stores": census.builtins_stores,
                         "local stores held": census.local_stores_held}  # fmt: skip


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
                 handed_nothing: Collection[SiteKey], trees: Sequence[tuple[Module, ast.Module]],
                 past: Sequence[tuple[Module, ast.Module]] = (),
                 stores: Iterable[ModuleStore] = ()) -> None:  # fmt: skip
        self.index, self.mro = index, mro
        self.hits: list[Unheld] = []
        self.unknown_orders: set[object] = set()
        self.super_fallbacks: set[object] = set()
        self.stored_receivers = 0
        self.super_widened = 0
        # the module globals another file rebinds (core.rebound): by (module, name), and the modules where a store's
        # name is not read (any global may be rebound)
        held_stores = list(stores)
        self._stored = {(one.target, one.name) for one in held_stores if one.name is not None}
        self._rebound = {one.target for one in held_stores if one.name is None}
        self._loose: Optional[set[object]] = None
        # the module whose names are read: set per module, and per class statement whose bases are read
        self._module: Module = trees[0][0] if trees else Module(Corpus("", ""), "")
        self._walked_past = False
        self._modules = {module.path: module for module in index.trees}
        self._past = {module.path: tree for module, tree in past}
        self._by_name: dict[str, list[DefKey]] = {}
        self._top: dict[tuple[str, str], list[DefKey]] = {}
        self._own_init: dict[DefKey, DefKey] = {}
        self._members: dict[tuple[object, str], list[DefKey]] = {}
        for key, record in index.records.items():
            if record.kind == "lambda":
                continue
            self._by_name.setdefault(record.name, []).append(key)
            if isinstance(record.parent, ModuleBody):
                self._top.setdefault((record.parent.module.path, record.name), []).append(key)
            if isinstance(record.parent, ClassBody):
                self._members.setdefault((record.parent.cls, record.name), []).append(key)
                if record.name == "__init__" and record.kind == "function":
                    self._own_init.setdefault(record.parent.cls, key)
        named = sorted(record.name for record in index.records.values()
                       if record.name in NON_KEEPING and record.kind != "lambda")  # fmt: skip
        if named:
            raise ValueError(f"corpus definitions named as non-keeping decorators ({named}): the decorated census "
                             f"would read them as the standard library's -- name them apart, or keep them out of "
                             f"NON_KEEPING")
        self._binders: dict[int, dict[str, list[ast.AST]]] = {}
        self._globals: dict[int, set[str]] = {}
        self._stars: dict[str, list[str]] = {module.path: self._star_modules(module, tree)
                                             for module, tree in [*trees, *past]}  # fmt: skip
        # a builtin name is an outside receiver only while no code the census reads stores into builtins (R588)
        self.builtins_stores = sum(_builtins_stores(tree) for _module, tree in [*trees, *past])
        # the classes, corpus (by DefKey) and walked past (by place): what their class statements name as bases
        self._class_of_node: dict[int, object] = {}
        self._class_info: dict[object, tuple[Module, ast.ClassDef]] = {}
        self._past_top: dict[tuple[str, str], object] = {}
        for module, tree in [*trees, *past]:
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    own = getattr(node, KEY_ATTRIBUTE, None)
                    ident: object = own if isinstance(own, DefKey) else (module.path, node.lineno, node.col_offset)
                    self._class_of_node[id(node)] = ident
                    self._class_info[ident] = (module, node)
                    if not isinstance(own, DefKey) and isinstance(getattr(node, "parent", None), ast.Module):
                        self._past_top[(module.path, node.name)] = ident
        self._bases: dict[object, tuple[tuple[object, ...], bool]] = {}
        self._children: Optional[dict[object, list[object]]] = None
        self._inits: dict[object, tuple[DefKey, ...]] = {}
        self._kept: dict[Span, set[DefKey]] = {}
        self._kept_calls: dict[Span, set[DefKey]] = {}
        #: a handed value's definitions where its site leaves nothing open (M3 row 3): the load is of these alone
        self._settled: dict[Span, set[DefKey]] = {}
        self.local_stores_held = 0
        for site in sites:
            if site.site.kind == "call":
                self._kept_calls.setdefault(site.site.span, set()).update(
                    target.def_ for outcome in site.outcomes for target in outcome.targets)  # fmt: skip
            if site.site.kind == "handed":
                held = self._kept.setdefault(site.site.span, set())
                for outcome in site.outcomes:
                    for target in outcome.targets:
                        held.update(self._as_called(target.def_))
                if site.outcomes and all(
                        one.targets and one.open is None and one.raised is None for one in site.outcomes):  # fmt: skip
                    self._settled[site.site.span] = {
                        target.def_ for one in site.outcomes for target in one.targets}  # fmt: skip
        self._nothing = {one.span for one in handed_nothing}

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
                    self._add(self._attribute_targets(node), node, handed=id(node) in handed)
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
            settled = self._settled.get(span) if isinstance(node, ast.Attribute) else None
            if settled:
                targets = [one for one in targets if self._may_run_as(one, settled)]
            form = form or "handed"
        if not targets:
            return
        above = getattr(node, "parent", None)
        if self._walked_past:
            form = "walked-past"
        elif form is None:
            form = _form(node, above)
            if form == "store":
                held = [one for one in targets if self._local_store_held(node, one)]
                self.local_stores_held += len(held)
                targets = [one for one in targets if one not in held]
                if not targets:
                    return
        name = parent or (type(above).__name__ if above is not None else "Module")
        line = getattr(node, "lineno", 0)
        for key in targets:
            self.hits.append(Unheld(key, self._module, line, form, name))

    def _may_run_as(self, one: DefKey, settled: set[DefKey]) -> bool:
        """Whether the load of a method the site settles on (*settled*) may run *one* of the same name: a class below
        the settled method's class defines it, or an order is not read (kept, the upper bound).  Any other definition
        of the name belongs to another object: TaskBuffer's ``updateJobStatus`` handed on is no load of DBProxy's."""
        record = self.index.records.get(one)
        owner = record.parent.cls if record is not None and isinstance(record.parent, ClassBody) else None
        if owner is None:
            return False  # a module's function, reached by no attribute of an object
        order = self.mro(owner)
        if not isinstance(order, tuple):
            return True
        owners = {held.parent.cls for each in settled if (held := self.index.records.get(each)) is not None
                  and isinstance(held.parent, ClassBody)}  # fmt: skip
        return any(each in order for each in owners)

    def _local_store_held(self, node: ast.AST, target: DefKey) -> bool:
        """Whether a store of *target*'s reference is read only by calls the records already place at it (the
        auditor's R595): the store is a plain Name target in a function, the function declares the name neither global
        nor nonlocal, binds it by no walrus, calls no locals / vars / exec / eval, and no nested scope reads it, and
        every load of the name in the function is the callee of a kept call site naming *target*, or in a position
        whose value flows to no call (R584 (i): a comparison's operand, an attribute's value, an f-string's value, an
        annotation, an except clause's type)."""
        store = getattr(node, "parent", None)
        if isinstance(store, ast.Assign):
            if store.value is not node or len(store.targets) != 1 or not isinstance(store.targets[0], ast.Name):
                return False
            name = store.targets[0].id
        elif isinstance(store, ast.AnnAssign) and store.value is node and isinstance(store.target, ast.Name):
            name = store.target.id
        else:
            return False
        scope = _scope_of(store)
        if not isinstance(scope, _FUNCTIONS):
            return False
        for one in ast.walk(scope):
            if isinstance(one, (ast.Global, ast.Nonlocal)) and name in one.names:
                return False
            if isinstance(one, ast.NamedExpr) and isinstance(one.target, ast.Name) and one.target.id == name:
                return False
            if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id in _NAME_READERS:
                return False
            if one is not scope and isinstance(one, (*_FUNCTIONS, ast.Lambda, ast.ClassDef, *_COMPREHENSIONS)) and any(
                    isinstance(inner, ast.Name) and inner.id == name and isinstance(inner.ctx, ast.Load)
                    for inner in ast.walk(one)):  # fmt: skip
                return False
        for one in _own_nodes(scope):
            if isinstance(one, ast.Name) and one.id == name and isinstance(one.ctx, ast.Load):
                call = getattr(one, "parent", None)
                if isinstance(call, ast.Call) and call.func is one:
                    if target not in self._kept_calls.get(span_of(self._module, call), ()):
                        return False
                elif not self._still(one):
                    return False
        return True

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
        """Whether the attribute's receiver chain is rooted at a name bound only by imports from outside the corpus
        (R584 (ii), read at the chain's root: R585 (a))."""
        receiver = node.value
        while isinstance(receiver, ast.Attribute):
            receiver = receiver.value
        if not isinstance(receiver, ast.Name):
            return False
        holders = self._holders(receiver)
        if not holders:
            # a builtin name no binding names (dict.get), unless a * import of a corpus module binds it, or code the
            # census reads stores into builtins (R588)
            return (hasattr(builtins, receiver.id) and not self.builtins_stores
                    and not any(self._top.get((path, receiver.id)) for path in self._stars.get(self._module.path, ())))
        return all(self._outside_import(holder, receiver.id) for holder in holders)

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

    def _attribute_targets(self, node: ast.Attribute) -> list[DefKey]:
        """An attribute load's definitions: a walked-past ``super().f``'s by the orders holding its class (R585 (c)); a
        corpus class's member by its order (R585 (b)); else every definition of the name (spelling)."""
        if self._walked_past and _is_super(node.value):
            found = self._super_targets(node)
            if found is not None:
                return found
        found = self._class_member_targets(node)
        return self._spelled(node.attr) if found is None else found

    def _class_member_targets(self, node: ast.Attribute) -> Optional[list[DefKey]]:
        """Where the receiver is a name bound only to classes (corpus or walked past): the member of that name the
        first class in each one's order defines -- none where no corpus class of the order does; None where the
        receiver is no such name, or an order read from the syntax holds a base that cannot be read."""
        receiver = node.value
        if not isinstance(receiver, ast.Name):
            return None
        classes = self._name_classes(receiver)
        if not classes:
            return None
        if self._rebound_global(receiver):
            self.stored_receivers += 1
            return None  # another file may rebind the global to another class (R586 1): spelling
        found: list[DefKey] = []
        for ident in classes:
            order = self._order(ident)
            if order is None:
                return None
            member = next((self._members[(one, node.attr)] for one in order if (one, node.attr) in self._members), [])
            found.extend(self._expand(member))
        return found

    def unreadable_bases(self) -> int:
        """How many classes, corpus or walked past, have a base their class statement names that cannot be read."""
        return sum(not self._bases_of(one)[1] for one in self._class_info)

    def _rebound_global(self, receiver: ast.Name) -> bool:
        """Whether *receiver* reads a module global the module-stores census lists as rebound from another file, or a
        from-import copy of one (R588: by import order the copy may hold the rebinding class, a stand-in by R525)."""
        holders = self._holders(receiver)
        if ((self._module.path, receiver.id) in self._stored or self._module.path in self._rebound) and any(
                isinstance(_scope_of(holder), ast.Module) for holder in holders):  # fmt: skip
            return True
        for holder in holders:
            if isinstance(holder, ast.ImportFrom):
                source = self._module_path(self._module.path, holder.module, holder.level)
                for alias in holder.names:
                    if (alias.asname or alias.name) == receiver.id and source is not None and (
                            (source, alias.name) in self._stored or source in self._rebound):  # fmt: skip
                        return True
        return False

    def _super_targets(self, node: ast.Attribute) -> Optional[list[DefKey]]:
        """``super().f`` in a walked-past class K: the corpus definitions f of the classes that may follow K in the
        order of K or of a class naming K among its bases, recursively -- an upper bound: every class of such a
        class's ancestry that is neither it, nor K, nor below K.  None (spelling) where K is not known or a base
        cannot be read (counted)."""
        call = node.value
        assert isinstance(call, ast.Call)
        ident = self._super_class(call)
        if ident is None:
            self.super_fallbacks.add(("unknown class", self._module.path, getattr(call, "lineno", 0)))
            return None
        below = set(self._descendants(ident))
        candidates: set[object] = set()
        for one in (ident, *below):
            ancestry, readable = self._ancestry(one)
            if not readable:
                self.super_fallbacks.add(ident)
                return None
            candidates |= {other for other in ancestry if other != ident and other not in below and other != one}
        found: list[DefKey] = []
        for other in candidates:
            found.extend(self._expand(self._members.get((other, node.attr), [])))
        # a class with a base that cannot be read may be below K: what it reads above may follow K (R586 2)
        widened = [one for other in self._loose_family() - candidates
                   for one in self._expand(self._members.get((other, node.attr), [])) if one not in found]  # fmt: skip
        if widened:
            self.super_widened += 1
        return found + widened

    def _loose_family(self) -> set[object]:
        """The classes above any class whose ancestry holds a base that cannot be read: such a class may be below a
        walked-past K, and each of them may then follow K in its order."""
        if self._loose is None:
            loose: set[object] = set()
            for one in self._class_info:
                ancestry, readable = self._ancestry(one)
                if not readable:
                    loose |= ancestry
            self._loose = loose
        return self._loose

    def _super_class(self, call: ast.Call) -> Optional[object]:
        if call.args:
            first = call.args[0]
            named = self._read_base(first) if isinstance(first, (ast.Name, ast.Attribute)) else None
            return named[0] if named and len(named) == 1 else None
        current = getattr(call, "parent", None)
        while current is not None and not isinstance(current, _FUNCTIONS):
            current = getattr(current, "parent", None)
        holder = getattr(current, "parent", None)
        return self._class_of_node.get(id(holder)) if isinstance(holder, ast.ClassDef) else None

    # --- classes: their syntactic bases and orders ---

    def _order(self, ident: object) -> Optional[list[DefKey]]:
        """A class's corpus classes in order: mypy's for a corpus class it knows; else read from the class
        statements (counted), None where a base cannot be read."""
        if isinstance(ident, DefKey):
            order = self.mro(ident)
            if isinstance(order, tuple):
                return [one for one in order if isinstance(one, DefKey)]
            self.unknown_orders.add(ident)
        if not self._ancestry(ident)[1]:
            return None
        return [one for one in self._linear(ident) if isinstance(one, DefKey)]

    def _inits_of(self, cls: object) -> tuple[DefKey, ...]:
        """The ``__init__`` a call of the class runs: the first corpus class in its order that defines one (an order
        read from the syntax that holds an unreadable base: every corpus class of it that does, an upper bound)."""
        held = self._inits.get(cls)
        if held is None:
            order = self._order(cls)
            if order is None:
                order = [one for one in self._linear(cls) if isinstance(one, DefKey)]
                held = tuple(self._own_init[one] for one in order if one in self._own_init)
            else:
                held = next(((self._own_init[one],) for one in order if one in self._own_init), ())
            self._inits[cls] = held
        return held

    def _linear(self, ident: object, seen: frozenset = frozenset()) -> list[object]:
        found = [ident]
        for base in self._bases_of(ident)[0]:
            if base not in seen and base != ident:
                found.extend(one for one in self._linear(base, seen | {ident}) if one not in found)
        return found

    def _ancestry(self, ident: object, seen: frozenset = frozenset()) -> tuple[set[object], bool]:
        """Every class above *ident* by its class statements, and whether every base on the way was read."""
        bases, readable = self._bases_of(ident)
        found: set[object] = set()
        for base in bases:
            if base in seen or base == ident:
                continue
            found.add(base)
            above, ok = self._ancestry(base, seen | {ident})
            found |= above
            readable = readable and ok
        return found, readable

    def _descendants(self, ident: object) -> list[object]:
        if self._children is None:
            children: dict[object, list[object]] = {}
            for one in self._class_info:
                for base in self._bases_of(one)[0]:
                    children.setdefault(base, []).append(one)
            self._children = children
        found: list[object] = []
        todo = list(self._children.get(ident, ()))
        while todo:
            one = todo.pop()
            if one not in found and one != ident:
                found.append(one)
                todo.extend(self._children.get(one, ()))
        return found

    def _bases_of(self, ident: object) -> tuple[tuple[object, ...], bool]:
        """The corpus and walked-past classes a class statement names as bases, and whether every base was read (an
        outside class names none of either)."""
        held = self._bases.get(ident)
        if held is None:
            located = self._class_info.get(ident)
            if located is None:
                held = ((), True)
            else:
                module, node = located
                saved = self._module, self._walked_past
                self._module = module
                try:
                    found: list[object] = []
                    readable = True
                    for base in node.bases:
                        named = self._read_base(base)
                        if named is None:
                            readable = False
                        else:
                            found.extend(named)
                    held = (tuple(dict.fromkeys(found)), readable)
                finally:
                    self._module, self._walked_past = saved
            self._bases[ident] = held
        return held

    def _read_base(self, expr: ast.expr) -> Optional[list[object]]:
        """The classes a base expression names: [] for an outside class, None where it cannot be read (computed, or
        neither imported nor defined)."""
        if isinstance(expr, ast.Subscript):
            return self._read_base(expr.value)
        if isinstance(expr, ast.Name):
            return self._name_classes(expr, strict=True)
        if isinstance(expr, ast.Attribute):
            chain: list[str] = []
            root: ast.expr = expr
            while isinstance(root, ast.Attribute):
                chain.append(root.attr)
                root = root.value
            if not isinstance(root, ast.Name):
                return None
            holders = self._holders(root)
            if not holders:
                return None
            if all(self._outside_import(holder, root.id) for holder in holders):
                return []
            found: list[object] = []
            for holder in holders:
                dotted = self._bound_dotted(holder, root.id)
                if dotted is None:
                    return None
                module = ".".join([dotted, *reversed(chain[1:])])
                classes = self._classes_in(self._any_path(module), chain[0])
                if not classes:
                    return None
                found.extend(classes)
            return found
        return None

    def _name_classes(self, node: ast.Name, strict: bool = False) -> Optional[list[object]]:
        """The classes (corpus or walked past) a name is bound to, where every binding is a class statement or an
        import of one; [] where every binding is an outside import (*strict*: a base), None otherwise."""
        holders = self._holders(node)
        if not holders:
            # a base no binding names: a builtin class (object, Exception) is outside; any other cannot be read
            return [] if strict and hasattr(builtins, node.id) else None
        if strict and all(self._outside_import(holder, node.id) for holder in holders):
            return []
        found: list[object] = []
        for holder in holders:
            if isinstance(holder, ast.ClassDef) and holder.name == node.id:
                found.append(self._class_of_node[id(holder)])
            elif isinstance(holder, ast.ImportFrom):
                alias = next((one for one in holder.names if (one.asname or one.name) == node.id), None)
                module = self._dotted(self._module.path, holder.module, holder.level)
                classes = self._classes_in(self._any_path(module), alias.name) if alias and module else []
                if not classes:
                    return None
                found.extend(classes)
            else:
                return None
        return found

    def _bound_dotted(self, holder: ast.AST, name: str) -> Optional[str]:
        """The dotted module name an import binds *name* to (``import pkg.mod`` binds pkg; ``from pkg import mod``
        binds pkg.mod), or None."""
        if isinstance(holder, ast.Import):
            for alias in holder.names:
                if alias.asname == name:
                    return alias.name
                if alias.asname is None and alias.name.split(".")[0] == name:
                    return name
        if isinstance(holder, ast.ImportFrom):
            module = self._dotted(self._module.path, holder.module, holder.level)
            for alias in holder.names:
                if (alias.asname or alias.name) == name and module:
                    return f"{module}.{alias.name}"
        return None

    def _any_path(self, dotted: Optional[str]) -> Optional[str]:
        """The corpus or walked-past module path of a dotted name, or None."""
        if not dotted:
            return None
        base = dotted.replace(".", "/")
        for path in (f"{base}.py", f"{base}/__init__.py"):
            if path in self._modules or path in self._past:
                return path
        return None

    def _classes_in(self, path: Optional[str], name: str) -> list[object]:
        """The top-level classes *name* binds in the module at *path*: a corpus module's (through its re-exports), a
        walked-past module's own."""
        if path is None:
            return []
        if path in self._modules:
            found: list[object] = [one for one in self._top.get((path, name), ()) if self._is_class(one)]
            if not found:
                tree = self.index.trees.get(self._modules[path])
                for statement in tree.body if tree is not None else ():
                    if isinstance(statement, ast.ImportFrom):
                        for alias in statement.names:
                            if (alias.asname or alias.name) == name:
                                found.extend(one for one in self._imported(path, statement, alias.name)
                                             if self._is_class(one))  # fmt: skip
            return found
        held = self._past_top.get((path, name))
        return [held] if held is not None else []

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


#: The calls that read a function's locals by name: a store read through them escapes the local-store rule.
_NAME_READERS = ("locals", "vars", "exec", "eval")


def _builtins_stores(tree: ast.AST) -> int:
    """How many stores into the builtins module *tree* makes, under its own spellings and any name an import binds
    the module to (``import builtins as b``; R593 2)."""
    names = {"builtins", "__builtins__"} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.Import)
                                             for alias in node.names if alias.name == "builtins" and alias.asname}
    return sum(_stores_builtins(node, names) for node in ast.walk(tree))


def _stores_builtins(node: ast.AST, names: Collection[str] = ("builtins", "__builtins__")) -> bool:
    """Whether *node* stores into the builtins module: ``builtins.x = v``, ``__builtins__.x = v``,
    ``__builtins__[k] = v``, ``setattr(builtins, ...)`` -- *names* the module's spellings (an upper bound)."""
    if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
        return isinstance(node.value, ast.Name) and node.value.id in names
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr" and node.args:
        return isinstance(node.args[0], ast.Name) and node.args[0].id in names
    return False


def _is_super(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super"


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


def forms_of(fragment: Any) -> Optional[dict[DefKey, tuple[str, ...]]]:
    """Each definition's hit forms as the fragment's stamp records them (the census unheld-references, every corpus
    definition's; the auditor's R586): what :class:`~bamboo.codemap.core.view.Sites` stops a definition's callers on.
    None where the stamp records no such census."""
    from bamboo.codemap.core import census
    from bamboo.codemap.core import keys as K

    stamped = census.census_of(fragment, census.UNHELD_REFERENCES)
    if stamped is None:
        return None
    forms: dict[DefKey, set[str]] = {}
    for one in stamped.hits or ():
        key = K.from_json(one["def"], "DefKey")
        if not isinstance(key, DefKey):
            raise ValueError("an unheld-references hit names a DefKey")
        forms.setdefault(key, set()).add(str(one["form"]))
    return {key: tuple(form for form in FORMS if form in held) for key, held in forms.items()}


def hits_json(hits: Sequence[Unheld], key_json: Callable[[DefKey], object]) -> tuple[Mapping[str, object], ...]:
    """The census's hits as the stamp holds them: {module, line, form, def}, sorted by those four -- the order found
    rides on set walks (a load's several definitions), which differ between two builds of one pin, and a dump is
    compared byte for byte (the auditor's R629)."""
    found = [{"module": one.module.path, "line": one.line, "form": one.form, "def": key_json(one.def_)} for one in hits]
    return tuple(sorted(found, key=lambda one: (one["module"], one["line"], one["form"],
                                                json.dumps(one["def"], sort_keys=True))))  # fmt: skip
